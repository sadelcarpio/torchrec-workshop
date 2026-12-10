"""Datos del workshop: carga de los parquet, split temporal global y pool de evaluación.

Nada de esto depende de TorchRec: devuelve arreglos de numpy que el `train.py` de cada
participante convierte en KeyedJaggedTensor como quiera.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from workshop.dist import log


@dataclass
class Data:
    meta: dict  # tamaño de cada vocabulario (= filas de cada tabla de embeddings), ver meta.json
    # Features estáticas, indexadas por user_idx / video_idx. -1 = relleno.
    user_profile: np.ndarray  # [n_users, 26] tokens del perfil del usuario
    video_author: np.ndarray  # [n_videos]
    video_music: np.ndarray  # [n_videos]
    video_tags: np.ndarray  # [n_videos, max_tags]
    video_profile: np.ndarray  # [n_videos, 4] tokens del perfil del video
    # Train: una fila por clic antes del corte.
    train_user: np.ndarray  # [n_train]
    train_video: np.ndarray  # [n_train]
    train_hist: np.ndarray  # [n_train, history_len] videos clicados antes, el más reciente primero
    log_q: np.ndarray  # [n_videos] log-probabilidad de cada video en train (popularidad)
    # Evaluación.
    pool: np.ndarray  # video_idx de los candidatos
    eval_users: np.ndarray  # usuarios con al menos un video relevante en test
    eval_hist: np.ndarray  # [n_eval, history_len] su historial al momento del corte
    seen: list  # por usuario de eval: posiciones en `pool` ya vistas en train (no se recomiendan)
    relevant: list  # por usuario de eval: posiciones en `pool` clicadas en test

    # Features de cada torre: nombre -> matriz [n] o [n, k] de ids, con -1 como relleno.
    def user_features(self, users: np.ndarray, hist: np.ndarray) -> dict[str, np.ndarray]:
        return {"user_id": users, "user_profile": self.user_profile[users], "hist_video_id": hist}

    def item_features(self, videos: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "video_id": videos,
            "author_id": self.video_author[videos],
            "music_id": self.video_music[videos],
            "tag": self.video_tags[videos],
            "video_profile": self.video_profile[videos],
        }


def list_column(path: Path, column: str, width: int) -> np.ndarray:
    """Columna de listas de un parquet -> matriz [filas, width] rellenada con -1 (vectorizado:
    con millones de filas un bucle de Python tarda demasiado)."""
    col = pq.read_table(path, columns=[column]).column(column).combine_chunks()
    offsets = col.offsets.to_numpy()
    values = col.values.to_numpy(zero_copy_only=False).astype(np.int32)
    lengths = np.minimum(np.diff(offsets), width)
    rows = np.repeat(np.arange(len(lengths)), lengths)
    pos = np.arange(len(rows)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    out = np.full((len(lengths), width), -1, dtype=np.int32)
    out[rows, pos] = values[np.repeat(offsets[:-1], lengths) + pos]
    return out


def list_width(path: Path, column: str) -> int:
    """Largo de una columna de listas de largo fijo (el perfil)."""
    return len(pq.read_table(path, columns=[column]).slice(0, 1).column(column)[0])


def history(users: np.ndarray, videos: np.ndarray, length: int) -> np.ndarray:
    """Para filas ordenadas por (usuario, tiempo): los `length` videos anteriores del mismo
    usuario, el más reciente primero (-1 = no hay). Solo mira hacia atrás: no hay fuga."""
    hist = np.full((len(users), length), -1, dtype=np.int32)
    for k in range(1, length + 1):
        same = users[k:] == users[:-k]
        hist[k:, k - 1] = np.where(same, videos[:-k], -1)
    return hist


def load_data(
    data_dir: str | None = None, test_fraction: float = 0.1, history_len: int = 20, eval_min_train_clicks: int = 5
) -> Data:
    """Carga KuaiRand desde `data_dir` (por defecto, la variable DATA_DIR) y hace el split temporal.

    test_fraction: el último 10% del tiempo (por clics) va a test.
    history_len: cuántos videos clicados antes describen al usuario.
    eval_min_train_clicks: el pool de candidatos son videos con al menos estos clics en train.
    """
    root = Path(data_dir or os.environ.get("DATA_DIR", "/data/kuairand-pure"))
    meta = json.loads((root / "meta.json").read_text())
    inter = pd.read_parquet(root / "interactions.parquet")
    videos = pd.read_parquet(root / "videos.parquet", columns=["author_idx", "music_idx", "upload_ts"])

    # Split temporal global: el corte es el mismo instante para todos los usuarios, así el
    # modelo nunca ve el futuro de nadie (a diferencia de un split aleatorio o leave-one-out).
    cutoff = int(np.quantile(inter.ts, 1 - test_fraction))
    train = inter[inter.ts < cutoff].sort_values(["user_idx", "ts"], kind="stable")
    test = inter[inter.ts >= cutoff]

    tu, tv = train.user_idx.to_numpy(np.int32), train.video_idx.to_numpy(np.int32)
    hist = history(tu, tv, history_len)
    counts = np.bincount(tv, minlength=meta["n_videos"]).astype(np.float64)
    log_q = np.log((counts + 1) / (counts + 1).sum())

    # Pool de candidatos: lo que un sistema real indexaría el día del corte. Solo videos ya
    # publicados (lo que se sube después no puede recomendarse ese día) y con algo de
    # actividad en train (un retrieval sobre millones de videos con un clic no es medible).
    published = videos.upload_ts.to_numpy() < cutoff
    pool = np.flatnonzero(published & (counts >= eval_min_train_clicks))
    pos = np.full(meta["n_videos"], -1, dtype=np.int64)  # video_idx -> posición en el pool
    pos[pool] = np.arange(len(pool))
    n_test = len(test)
    test = test[pos[test.video_idx.to_numpy()] >= 0]

    # Usuarios de evaluación: historial = sus últimos clics antes del corte.
    seen = train.groupby("user_idx").video_idx.agg(set)
    last = np.r_[tu[1:] != tu[:-1], True]  # última fila de train de cada usuario
    hist_at_cutoff = dict(zip(tu[last], np.c_[tv[last], hist[last, :-1]]))
    eval_users, eval_hist, eval_seen, eval_rel = [], [], [], []
    for u, vids in test.groupby("user_idx").video_idx:
        s = seen.get(u, set())
        rel = set(vids.tolist()) - s  # solo lo nuevo: lo visto en train está enmascarado
        if rel:
            eval_users.append(u)
            eval_hist.append(hist_at_cutoff.get(u, np.full(history_len, -1)))
            s = pos[np.fromiter(s, np.int64, len(s))]
            eval_seen.append(s[s >= 0])
            eval_rel.append(pos[np.fromiter(rel, np.int64, len(rel))])

    log(
        f"datos: {len(inter):,} clics | {meta['n_users']:,} usuarios | {meta['n_videos']:,} videos | "
        f"{meta['n_authors']:,} autores | {meta['n_music']:,} temas musicales\n"
        f"split temporal: corte={pd.Timestamp(cutoff, unit='ms')} | train={len(train):,} | "
        f"test={n_test:,} | usuarios en eval={len(eval_users):,}\n"
        f"pool de evaluación: {len(pool):,} videos (publicados antes del corte y con >="
        f"{eval_min_train_clicks} clics en train) | cubre el {len(test) / n_test:.0%} "
        f"de los clics de test"
    )
    return Data(
        meta=meta,
        user_profile=list_column(root / "users.parquet", "profile", list_width(root / "users.parquet", "profile")),
        video_author=videos.author_idx.to_numpy(np.int32),
        video_music=videos.music_idx.to_numpy(np.int32),
        video_tags=list_column(root / "videos.parquet", "tags", meta["max_tags"]),
        video_profile=list_column(root / "videos.parquet", "profile", list_width(root / "videos.parquet", "profile")),
        train_user=tu,
        train_video=tv,
        train_hist=hist,
        log_q=log_q.astype(np.float32),
        pool=pool,
        eval_users=np.array(eval_users, dtype=np.int32),
        eval_hist=np.stack(eval_hist).astype(np.int32),
        seen=eval_seen,
        relevant=eval_rel,
    )
