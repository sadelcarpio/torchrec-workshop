"""Loop de entrenamiento y evaluación del workshop. No depende de TorchRec.

El `train.py` de cada participante implementa un `Recipe` (todo lo de TorchRec: features,
tablas, sharding, optimizadores) y llama a `run(recipe, TrainConfig(...))`.
Este módulo pone el resto: procesos distribuidos, datos, split, loop, logs y recall@K.
"""

import logging
import os
import time
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist

from workshop.data import Data, load_data
from workshop.dist import log


@dataclass
class TrainConfig:
    data_dir: str = os.environ.get("DATA_DIR", "/data/kuairand-1k")
    test_fraction: float = 0.1  # último 10% del tiempo (por clics) va a test
    history_len: int = 20  # últimos videos clicados que describen al usuario
    batch_size: int = 4096  # POR GPU
    epochs: int = 3
    ks: tuple = (10, 50, 100)
    eval_min_train_clicks: int = 5  # pool de candidatos: videos con al menos estos clics en train
    eval_users_per_batch: int = 256
    log_every: int = 100
    seed: int = 0


class Recipe:
    """Lo que implementa cada participante. Todos los métodos corren en todas las GPUs.

    Las llamadas a embed_users / embed_items son colectivas (all-to-all de los embeddings
    shardeados): el loop garantiza que todas las GPUs las hacen el mismo número de veces y
    con el mismo tamaño de batch.
    """

    def build(self, data: Data, cfg: TrainConfig, device: torch.device, world: int) -> None:
        """Arma el modelo, lo shardea y prepara los optimizadores."""
        raise NotImplementedError

    def make_batch(self, user: dict[str, np.ndarray], item: dict[str, np.ndarray]) -> Any:
        """Un batch de entrenamiento (CPU). `user` e `item` son las features de cada torre
        (ver Data.user_features / Data.item_features): fila b = el usuario y el video clicado."""
        raise NotImplementedError

    def train_step(self, batches: Iterator[Any]) -> torch.Tensor:
        """Un paso de entrenamiento; lanza StopIteration cuando `batches` se acaba."""
        raise NotImplementedError

    def end_epoch(self) -> None:
        """Se llama al terminar cada época, antes de evaluar. Opcional (p. ej. para soltar un
        TrainPipelineSparseDist antes de evaluar)."""

    def embed_users(self, user: dict[str, np.ndarray]) -> torch.Tensor:
        """[B, d] vectores de usuario (en GPU)."""
        raise NotImplementedError

    def embed_items(self, item: dict[str, np.ndarray]) -> torch.Tensor:
        """[B, d] vectores de video (en GPU)."""
        raise NotImplementedError


def train_batches(recipe: Recipe, data: Data, cfg: TrainConfig, epoch: int, rank: int, world: int):
    """Cada GPU recibe una porción distinta de cada batch global; todas dan el mismo número
    de pasos (si no, el all-to-all se queda esperando)."""
    bs = cfg.batch_size
    perm = np.random.default_rng(cfg.seed + epoch).permutation(len(data.train_user))
    steps = len(perm) // (bs * world)
    for rows in perm[: steps * bs * world].reshape(steps, world, bs)[:, rank]:
        user = data.user_features(data.train_user[rows], data.train_hist[rows])
        yield recipe.make_batch(user, data.item_features(data.train_video[rows]))


def split_for_rank(n: int, rank: int, world: int, bs: int):
    """Reparte 0..n-1 entre GPUs en batches del mismo tamaño (el último se rellena)."""
    per_rank = -(-n // world)
    steps = -(-per_rank // bs)
    idx = np.arange(steps * bs * world).reshape(world, steps, bs)[rank]
    return idx, idx < n  # índices (con relleno) y máscara de los válidos


@torch.no_grad()
def evaluate(recipe: Recipe, data: Data, cfg: TrainConfig, device, rank: int, world: int):
    """recall@K del modelo y de un baseline de popularidad, contra el pool de candidatos."""
    n_pool, ks = len(data.pool), cfg.ks

    # Vectores del pool: cada GPU calcula un bloque contiguo y luego se juntan.
    idx, valid = split_for_rank(n_pool, rank, world, cfg.batch_size)
    mine = torch.cat([recipe.embed_items(data.item_features(data.pool[np.where(ok, rows, 0)])) for rows, ok in zip(idx, valid)])
    gathered = [torch.empty_like(mine) for _ in range(world)]
    dist.all_gather(gathered, mine)
    items = torch.cat(gathered)[:n_pool]  # el relleno queda al final
    del mine, gathered
    popularity = torch.from_numpy(data.log_q[data.pool]).to(device)
    totals = torch.zeros(2, len(ks), device=device)  # [modelo/popularidad, k]

    ub = cfg.eval_users_per_batch
    idx, valid = split_for_rank(len(data.eval_users), rank, world, ub)
    for rows, ok in zip(idx, valid):
        rows = np.where(ok, rows, 0)
        u = recipe.embed_users(data.user_features(data.eval_users[rows], data.eval_hist[rows]))
        rows, u = rows[ok], u[torch.from_numpy(ok).to(device)]
        if len(rows) == 0:
            continue
        # Ya vistos en train: índices planos en la matriz [usuarios, pool].
        seen = torch.from_numpy(np.concatenate([j * n_pool + data.seen[r] for j, r in enumerate(rows)])).to(device)
        # Relevantes: matriz [usuarios, máx. relevantes] rellenada con -1.
        n_rel = [len(data.relevant[r]) for r in rows]
        relevant = torch.full((len(rows), max(n_rel)), -1, dtype=torch.long, device=device)
        for j, r in enumerate(rows):
            relevant[j, : n_rel[j]] = torch.from_numpy(data.relevant[r])
        n_rel = torch.tensor(n_rel, dtype=torch.float, device=device)

        for j, scores in enumerate([u.float() @ items.float().T, popularity.repeat(len(rows), 1)]):
            scores.view(-1)[seen] = float("-inf")
            top = scores.topk(max(ks), dim=1).indices
            hits = (top[:, :, None] == relevant[:, None, :]).any(-1).float()
            for kk, k in enumerate(ks):
                totals[j, kk] += (hits[:, :k].sum(1) / n_rel).sum()
    dist.all_reduce(totals)
    recall = (totals / len(data.eval_users)).tolist()
    fmt = lambda r: " ".join(f"recall@{k}={r[i]:.4f}" for i, k in enumerate(ks))  # noqa: E731
    return fmt(recall[0]), fmt(recall[1])


def quiet_library_warnings() -> None:
    """Avisos internos de torch/torchrec/fbgemm que no dependen del código del participante."""
    for message in ["`broadcast_buffers` is deprecated", r"`torch\.distributed\.\w+` is deprecated", "TBE "]:
        warnings.filterwarnings("ignore", message=message)
    logging.getLogger("torch.fx._symbolic_trace").setLevel(logging.ERROR)


def run(recipe: Recipe, cfg: TrainConfig) -> None:
    quiet_library_warnings()
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg.seed)
    log(f"{world} GPUs ({torch.cuda.get_device_name(device)}) | {asdict(cfg)}")

    data = load_data(cfg.data_dir, cfg.test_fraction, cfg.history_len, cfg.eval_min_train_clicks)
    recipe.build(data, cfg, device, world)

    start = time.time()
    for epoch in range(cfg.epochs):
        batches = train_batches(recipe, data, cfg, epoch, rank, world)
        step, window_loss, window_start = 0, 0.0, time.time()
        while True:
            try:
                loss = recipe.train_step(batches)
            except StopIteration:
                break
            step += 1
            window_loss += float(loss)
            if step % cfg.log_every == 0:
                ex_s = cfg.log_every * cfg.batch_size * world / (time.time() - window_start)
                log(f"epoch {epoch} step {step:4d} | loss {window_loss / cfg.log_every:.4f} | {ex_s:,.0f} ej/s")
                window_loss, window_start = 0.0, time.time()
        recipe.end_epoch()
        model, popularity = evaluate(recipe, data, cfg, device, rank, world)
        log(f"== epoch {epoch} ({time.time() - start:.0f}s) | modelo {model} | popularidad {popularity}")

    log(f"listo en {time.time() - start:.0f}s")
    dist.destroy_process_group()
