"""Descarga KuaiRand y lo deja listo para `train.py`.

KuaiRand (Kuaishou, app de short video) es público bajo CC BY-SA 4.0:
https://kuairand.com/  ·  Gao et al., CIKM 2022.

Versiones:
- `pure` (47 MB): solo los 7.583 videos del pool de candidatos. Tablas chicas: para probar rápido.
- `1k` (1,1 GB): 1.000 usuarios y todos los videos que vieron (~4 M). Tablas grandes: la demo.

No se filtra el vocabulario: cada video, autor y tema musical que aparece en los features tiene
su fila en la tabla de embeddings, aunque casi no tenga interacciones. Así se ve el tamaño real
de las tablas que hay que shardear.

Salida en `--out` (por defecto `data/kuairand-<version>/`):

- `interactions.parquet`: clics (positivos), una fila por (usuario, video), ordenadas por tiempo.
  Columnas: user_idx, video_idx, ts (ms).
- `users.parquet`: user_idx, profile (lista de tokens categóricos del perfil del usuario).
- `videos.parquet`: video_idx, author_idx, music_idx, tags (lista), profile (lista de tokens),
  upload_ts (ms, día de publicación).
- `meta.json`: tamaño de cada vocabulario (= filas de cada tabla de embeddings).

Uso:
    python -m workshop.prepare_data --version 1k
    python -m workshop.prepare_data --version 1k --archive KuaiRand-1K.tar.gz   # sin descargar
"""

import argparse
import http.client
import json
import os
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ZENODO = "https://zenodo.org/records/10439422/files"
ARCHIVES = {"pure": "KuaiRand-Pure.tar.gz", "1k": "KuaiRand-1K.tar.gz"}

# Columnas categóricas del perfil. Cada valor de cada columna se vuelve un token de un
# vocabulario común ("profile"), así que el perfil completo es una bolsa multi-hot que
# vive en UNA sola tabla de embeddings en lugar de 26 tablas diminutas.
USER_PROFILE = [
    "user_active_degree",
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
] + [f"onehot_feat{i}" for i in range(18)]
VIDEO_PROFILE = ["video_type", "upload_type", "visible_status", "music_type"]
VIDEO_COLUMNS = ["video_id", "author_id", "music_id", "tag", "upload_dt", *VIDEO_PROFILE]


def download(url: str, dest: Path, connections: int = 64) -> Path:
    """Descarga por bloques en paralelo: Zenodo es lento por conexión (~25 KB/s), no en total.
    Bloques chicos para que una conexión lenta no retrase todo; cada bloque se reanuda desde
    donde se cortó si la conexión se cae."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
        size = int(r.headers["Content-Length"])
    # ~2 bloques por conexión: Zenodo limita las peticiones por minuto (HTTP 429).
    block = max(256 << 10, -(-size // (connections * 2)))
    blocks = [(s, min(s + block, size) - 1) for s in range(0, size, block)]
    print(f"Descargando {url} ({size / 1e6:,.0f} MB, {len(blocks)} bloques, {connections} conexiones)", flush=True)
    done = 0

    def fetch(fd: int, rng: tuple[int, int]) -> None:
        nonlocal done
        start, end = rng
        pos = start
        for attempt in range(30):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    while chunk := r.read(1 << 16):
                        os.pwrite(fd, chunk, pos)
                        pos += len(chunk)
            except (OSError, http.client.HTTPException) as e:
                wait = min(60, 2**attempt)
                if isinstance(e, urllib.error.HTTPError) and e.headers.get("Retry-After", "").isdigit():
                    wait = int(e.headers["Retry-After"])
                print(f"  bloque {start}: {e}; reintento en {wait}s", flush=True)
                time.sleep(wait)
            if pos == end + 1:
                done += 1
                if done % max(1, len(blocks) // 10) == 0:
                    print(f"  {done}/{len(blocks)} bloques", flush=True)
                return
        raise RuntimeError(f"No se pudo descargar el bloque {start}-{end}")

    with open(dest, "wb") as f:
        f.truncate(size)
        with ThreadPoolExecutor(connections) as pool:
            list(pool.map(lambda rng: fetch(f.fileno(), rng), blocks))
    return dest


def encode(series: pd.Series) -> tuple[np.ndarray, int]:
    """Valores arbitrarios (incluido NaN) -> índices contiguos 0..n-1."""
    codes, uniques = pd.factorize(series.astype(str), sort=True)
    return codes.astype(np.int32), len(uniques)


def profile_tokens(df: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, int]:
    """Una matriz [filas, columnas] de tokens: el valor de la columna c ocupa su propio rango."""
    out, offset = [], 0
    for c in columns:
        codes, n = encode(df[c])
        out.append(codes + offset)
        offset += n
    return np.stack(out, axis=1), offset


def read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    print(f"  leyendo {path.name}", flush=True)
    return pd.read_csv(path, usecols=columns, engine="pyarrow")


def build(raw: Path, out: Path) -> None:
    users = read_csv(next(raw.glob("user_features_*.csv")), ["user_id", *USER_PROFILE])
    videos = read_csv(next(raw.glob("video_features_basic_*.csv")), VIDEO_COLUMNS)
    logs = pd.concat(
        [
            read_csv(p, ["user_id", "video_id", "time_ms", "is_click"])
            for p in sorted(raw.glob("log_standard_*.csv"))
        ]
    )

    # Ids originales -> índices contiguos (filas de las tablas de embeddings).
    users = users.drop_duplicates("user_id").sort_values("user_id", ignore_index=True)
    videos = videos.drop_duplicates("video_id").sort_values("video_id", ignore_index=True)
    user_idx = pd.Series(np.arange(len(users), dtype=np.int32), index=users.user_id)
    video_idx = pd.Series(np.arange(len(videos), dtype=np.int32), index=videos.video_id)

    # Interacciones: solo clics, el primer clic de cada (usuario, video), en orden temporal.
    clicks = logs[logs.is_click == 1]
    clicks = clicks[clicks.user_id.isin(user_idx.index) & clicks.video_id.isin(video_idx.index)]
    clicks = clicks.sort_values("time_ms", kind="stable").drop_duplicates(["user_id", "video_id"])
    interactions = pd.DataFrame(
        {
            "user_idx": user_idx.loc[clicks.user_id].to_numpy(),
            "video_idx": video_idx.loc[clicks.video_id].to_numpy(),
            "ts": clicks.time_ms.to_numpy(np.int64),
        }
    )
    del logs, clicks

    user_profile, user_profile_vocab = profile_tokens(users, USER_PROFILE)
    video_profile, video_profile_vocab = profile_tokens(videos, VIDEO_PROFILE)
    author, n_authors = encode(videos.author_id)
    music, n_music = encode(videos.music_id)
    # Día de publicación (ms). Sin fecha -> 0: cuenta como publicado desde siempre.
    upload = pd.to_datetime(videos.upload_dt.astype(str), errors="coerce", format="mixed")
    upload_ts = ((upload - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)).fillna(0).to_numpy(np.int64)

    # tag: texto como "28" o "8,13" (o vacío) -> lista de índices.
    tag_lists = [
        [int(t) for t in s.split(",") if t.strip().isdigit()] if isinstance(s, str) else []
        for s in videos.tag.astype("string").fillna("").tolist()
    ]
    tag_vocab = {t: i for i, t in enumerate(sorted({t for ts in tag_lists for t in ts}))}
    tags = [np.array([tag_vocab[t] for t in ts], dtype=np.int32) for ts in tag_lists]

    out.mkdir(parents=True, exist_ok=True)
    interactions.to_parquet(out / "interactions.parquet", index=False)
    pd.DataFrame({"user_idx": np.arange(len(users), dtype=np.int32), "profile": list(user_profile)}).to_parquet(
        out / "users.parquet", index=False
    )
    pd.DataFrame(
        {
            "video_idx": np.arange(len(videos), dtype=np.int32),
            "author_idx": author,
            "music_idx": music,
            "tags": tags,
            "profile": list(video_profile),
            "upload_ts": upload_ts,
        }
    ).to_parquet(out / "videos.parquet", index=False)

    meta = {
        "source": "KuaiRand (CC BY-SA 4.0), https://kuairand.com/",
        "positive": "is_click == 1, primer clic por (usuario, video)",
        "n_interactions": len(interactions),
        "n_users": len(users),
        "n_videos": len(videos),
        "n_authors": n_authors,
        "n_music": n_music,
        "n_tags": max(len(tag_vocab), 1),
        "user_profile_vocab": user_profile_vocab,
        "video_profile_vocab": video_profile_vocab,
        "max_tags": max(1, max(len(t) for t in tags)),
        "ts_min": int(interactions.ts.min()),
        "ts_max": int(interactions.ts.max()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", choices=sorted(ARCHIVES), default="1k")
    parser.add_argument("--out", type=Path, help="por defecto data/kuairand-<version>")
    parser.add_argument("--archive", type=Path, help="el .tar.gz ya descargado")
    args = parser.parse_args(argv)
    out = args.out or Path(f"data/kuairand-{args.version}")

    with tempfile.TemporaryDirectory() as tmp:
        name = ARCHIVES[args.version]
        archive = args.archive or download(f"{ZENODO}/{name}", Path(tmp) / name)
        wanted = ("log_standard_", "user_features_", "video_features_basic_")
        with tarfile.open(archive) as tar:
            members = [
                m for m in tar.getmembers() if m.isfile() and Path(m.name).name.startswith(wanted)
            ]
            print(f"Extrayendo {[Path(m.name).name for m in members]}", flush=True)
            tar.extractall(tmp, members=members, filter="data")
        raw = next(Path(tmp).rglob("user_features_*.csv")).parent
        build(raw, out)


if __name__ == "__main__":
    main()
