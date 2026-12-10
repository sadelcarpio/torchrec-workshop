"""Lo que no es parte de la lección: repartir los datos en batches y medir recall@K.

Funciona igual con 1 GPU (`python train.py`) que con varias (`torchrun`): si hay un grupo de
procesos inicializado, cada GPU recibe su parte de los batches y la evaluación junta los
resultados de todas.
"""

import logging
import warnings
from typing import Callable, Iterator

import numpy as np
import torch
import torch.distributed as dist

from workshop.data import Data

Features = dict[str, np.ndarray]


def _world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def train_batches(data: Data, batch_size: int, epoch: int) -> Iterator[tuple[Features, Features]]:
    """Batches de clics de train en orden aleatorio: (features del usuario, features del video).

    La fila b de los dos diccionarios es un clic: el usuario (con su historial) y el video que
    clicó. Con varias GPUs, cada una recibe `batch_size` filas distintas de cada paso y todas
    dan el mismo número de pasos.
    """
    rank, world = _world()
    perm = np.random.default_rng(epoch).permutation(len(data.train_user))
    steps = len(perm) // (batch_size * world)
    for rows in perm[: steps * batch_size * world].reshape(steps, world, batch_size)[:, rank]:
        user = data.user_features(data.train_user[rows], data.train_hist[rows])
        yield user, data.item_features(data.train_video[rows])


def _split(n: int, rank: int, world: int, bs: int):
    """Reparte 0..n-1 entre GPUs en batches del mismo tamaño (el último se rellena)."""
    per_rank = -(-n // world)
    steps = -(-per_rank // bs)
    idx = np.arange(steps * bs * world).reshape(world, steps, bs)[rank]
    return idx, idx < n


@torch.no_grad()
def evaluate(
    data: Data,
    embed_users: Callable[[Features], torch.Tensor],
    embed_items: Callable[[Features], torch.Tensor],
    ks: tuple = (10, 50, 100),
    batch_size: int = 4096,
) -> str:
    """recall@K del modelo y de un baseline de popularidad sobre el pool de candidatos.

    embed_users / embed_items reciben las features de una torre y devuelven [B, d] en GPU.
    Con varias GPUs, todas las llaman el mismo número de veces con el mismo tamaño (el
    all-to-all de los embeddings repartidos lo necesita).
    """
    rank, world = _world()
    n_pool = len(data.pool)

    # Vectores de todo el pool: cada GPU calcula un bloque y luego se juntan.
    idx, valid = _split(n_pool, rank, world, batch_size)
    items = torch.cat([embed_items(data.item_features(data.pool[np.where(ok, r, 0)])) for r, ok in zip(idx, valid)])
    if world > 1:
        gathered = [torch.empty_like(items) for _ in range(world)]
        dist.all_gather(gathered, items)
        items = torch.cat(gathered)
    items = items[:n_pool].float()
    device = items.device
    popularity = torch.from_numpy(data.log_q[data.pool]).to(device)
    totals = torch.zeros(2, len(ks), device=device)  # [modelo/popularidad, k]

    idx, valid = _split(len(data.eval_users), rank, world, 256)
    for rows, ok in zip(idx, valid):
        rows = np.where(ok, rows, 0)
        u = embed_users(data.user_features(data.eval_users[rows], data.eval_hist[rows])).float()
        rows, u = rows[ok], u[torch.from_numpy(ok).to(device)]
        if len(rows) == 0:
            continue
        # Lo ya visto en train no se recomienda: puntaje -inf.
        seen = torch.from_numpy(np.concatenate([j * n_pool + data.seen[r] for j, r in enumerate(rows)])).to(device)
        n_rel = [len(data.relevant[r]) for r in rows]
        relevant = torch.full((len(rows), max(n_rel)), -1, dtype=torch.long, device=device)
        for j, r in enumerate(rows):
            relevant[j, : n_rel[j]] = torch.from_numpy(data.relevant[r])
        n_rel = torch.tensor(n_rel, dtype=torch.float, device=device)

        for j, scores in enumerate([u @ items.T, popularity.repeat(len(rows), 1)]):
            scores.view(-1)[seen] = float("-inf")
            top = scores.topk(max(ks), dim=1).indices
            hits = (top[:, :, None] == relevant[:, None, :]).any(-1).float()
            for kk, k in enumerate(ks):
                totals[j, kk] += (hits[:, :k].sum(1) / n_rel).sum()
    if world > 1:
        dist.all_reduce(totals)
    recall = (totals / len(data.eval_users)).tolist()
    fmt = lambda r: " ".join(f"recall@{k}={r[i]:.4f}" for i, k in enumerate(ks))  # noqa: E731
    return f"modelo {fmt(recall[0])} | popularidad {fmt(recall[1])}"


def quiet_library_warnings() -> None:
    """Avisos internos de torch/torchrec/fbgemm que no dependen del código del workshop."""
    for message in [
        "`broadcast_buffers` is deprecated",
        r"`torch\.distributed\.\w+` is deprecated",
        "HeuristicalStorageReservation",
        "TBE ",
    ]:
        warnings.filterwarnings("ignore", message=message)
    for name in ["torch.fx._symbolic_trace", "torchrec.distributed.planner"]:
        logging.getLogger(name).setLevel(logging.ERROR)
