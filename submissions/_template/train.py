"""Two-tower de recuperación con TorchRec sobre KuaiRand (short video).

Se ejecuta con:  torchrun --standalone --nproc_per_node=2 train.py

Este archivo tiene todo lo específico de TorchRec, que es lo que se modifica:

1. Features -> KeyedJaggedTensor (qué ids entran al modelo y cómo se agrupan).
2. Tablas de embeddings (EmbeddingBagConfig) y el modelo two-tower.
3. Sharding: planner + DistributedModelParallel (DMP) reparten las tablas entre las GPUs.
4. Optimizadores: uno fusionado para los embeddings y otro normal para las MLPs.

El resto (datos, split temporal global, loop, logs, recall@K) lo pone el paquete `workshop`.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.optim import _apply_optimizer_in_backward
from torchrec import EmbeddingBagCollection, EmbeddingBagConfig, KeyedJaggedTensor, PoolingType
from torchrec.distributed import DistributedModelParallel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.planner import EmbeddingShardingPlanner, ParameterConstraints
from torchrec.distributed.planner.storage_reservations import FixedPercentageStorageReservation
from torchrec.distributed.planner.types import TopologyFactory, TrainerConfig
from torchrec.distributed.types import ShardingType
from torchrec.optim.optimizers import in_backward_optimizer_filter
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad

from workshop import Recipe, TrainConfig, print_plan, run

# Loop y datos (lo usa `workshop`). batch_size es POR GPU: batches grandes amortizan el all-to-all.
TRAIN = TrainConfig(batch_size=4096, epochs=3)

MODEL = {
    "embedding_dim": 64,
    "lr_sparse": 0.05,  # RowWiseAdagrad para los embeddings (ver sección 3)
    "lr_dense": 1e-3,  # Adam para las MLPs
    "temperature": 0.05,
}

# Plan de sharding: cómo se reparte cada tabla. Las tablas sin restricción las decide el planner.
# TABLE_WISE (tabla entera en una GPU), ROW_WISE (filas repartidas), COLUMN_WISE (columnas
# repartidas), DATA_PARALLEL (réplica en cada GPU).
SHARDING = {
    "t_video": ShardingType.ROW_WISE,  # ~4,4 M filas: la tabla más grande se reparte por filas
    "t_music": ShardingType.TABLE_WISE,  # ~2,6 M filas
    "t_author": ShardingType.TABLE_WISE,  # ~1,4 M filas
}

# --------------------------------------------------------------------------------------
# 1. Features -> KeyedJaggedTensor
# --------------------------------------------------------------------------------------

# El orden es fijo: la KeyedJaggedTensor siempre lleva todas las claves.
USER_FEATURES = ["user_id", "user_profile", "hist_video_id"]
ITEM_FEATURES = ["video_id", "author_id", "music_id", "tag", "video_profile"]
FEATURES = USER_FEATURES + ITEM_FEATURES


def make_kjt(features: dict[str, np.ndarray]) -> KeyedJaggedTensor:
    """features: nombre -> matriz [n] o [n, k] de ids, con -1 como relleno.

    La KJT guarda, clave por clave, cuántos ids tiene cada fila (lengths) y todos los ids
    seguidos (values). Una feature que no viene (p. ej. las del video al embeber solo usuarios)
    va con largo 0 y su embedding agregado sale en cero."""
    n = len(next(iter(features.values())))
    lengths, values = [], []
    for f in FEATURES:
        ids = features.get(f, np.full((n, 0), -1)).reshape(n, -1)
        lengths.append((ids >= 0).sum(1))
        values.append(ids[ids >= 0])
    return KeyedJaggedTensor(
        keys=FEATURES,
        lengths=torch.from_numpy(np.concatenate(lengths).astype(np.int32)),
        values=torch.from_numpy(np.concatenate(values).astype(np.int64)),
    )


# --------------------------------------------------------------------------------------
# 2. Tablas y modelo
# --------------------------------------------------------------------------------------


def tables(meta, dim) -> list[EmbeddingBagConfig]:
    t = lambda name, rows, feats, pooling=PoolingType.SUM: EmbeddingBagConfig(  # noqa: E731
        name=name, num_embeddings=rows, embedding_dim=dim, feature_names=feats, pooling=pooling
    )
    return [
        t("t_user", meta["n_users"], ["user_id"]),
        t("t_user_profile", meta["user_profile_vocab"], ["user_profile"], PoolingType.MEAN),
        # Una sola tabla de videos para dos features: el video candidato y el historial del
        # usuario comparten embeddings.
        t("t_video", meta["n_videos"], ["video_id", "hist_video_id"], PoolingType.MEAN),
        t("t_author", meta["n_authors"], ["author_id"]),
        t("t_music", meta["n_music"], ["music_id"]),
        t("t_tag", meta["n_tags"], ["tag"], PoolingType.MEAN),
        t("t_video_profile", meta["video_profile_vocab"], ["video_profile"], PoolingType.MEAN),
    ]


def mlp(n_in, dim):
    return nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, dim))


class TwoTower(nn.Module):
    def __init__(self, meta):
        super().__init__()
        dim = MODEL["embedding_dim"]
        # device="meta": no se reserva memoria aquí; DMP crea cada shard en su GPU.
        self.ebc = EmbeddingBagCollection(tables(meta, dim), device=torch.device("meta"))
        self.user_tower = mlp(dim * len(USER_FEATURES), dim)
        self.item_tower = mlp(dim * len(ITEM_FEATURES), dim)

    def embed(self, kjt: KeyedJaggedTensor):
        pooled = self.ebc(kjt).to_dict()  # feature -> [B, dim]
        u = self.user_tower(torch.cat([pooled[f] for f in USER_FEATURES], dim=1))
        i = self.item_tower(torch.cat([pooled[f] for f in ITEM_FEATURES], dim=1))
        return F.normalize(u, dim=1), F.normalize(i, dim=1)

    def forward(self, kjt, video):
        u, i = self.embed(kjt)
        # Fila b: su video es el positivo y los videos de las demás filas son los negativos.
        logits = u @ i.T / MODEL["temperature"]
        # Un mismo video repetido en el batch no cuenta como negativo de sí mismo.
        dup = video[:, None] == video[None, :]
        dup.fill_diagonal_(False)
        logits = logits.masked_fill(dup, float("-inf"))
        return F.cross_entropy(logits, torch.arange(len(u), device=u.device))


# --------------------------------------------------------------------------------------
# 3. Sharding y optimizadores
# --------------------------------------------------------------------------------------
#
# ¿Por qué dos optimizadores? Las tablas pesan ~2 GB y cada paso toca unas miles de filas.
# Un Adam normal sobre todo el modelo necesitaría un .grad denso de 2 GB (casi todo ceros) y
# 4 GB más de estado, sobre tablas que además están partidas entre GPUs. Por eso TorchRec no
# crea .grad para las tablas: fbgemm actualiza las filas usadas dentro del backward
# ("optimizador fusionado"); _apply_optimizer_in_backward solo elige la regla. RowWiseAdagrad
# guarda un número por fila (~34 MB) y da pasos más grandes a los ids poco vistos.
# Las MLPs son pequeñas y densas: Adam normal.


def shard(model: TwoTower, device, world: int) -> DistributedModelParallel:
    _apply_optimizer_in_backward(RowWiseAdagrad, model.ebc.parameters(), {"lr": MODEL["lr_sparse"]})
    constraints = {name: ParameterConstraints(sharding_types=[st.value]) for name, st in SHARDING.items()}
    sharder = EmbeddingBagCollectionSharder()
    # Topología: cuántas GPUs hay y cuánta memoria tiene cada una (el planner no se pasa de eso).
    hbm = torch.cuda.get_device_properties(device).total_memory
    topology = TopologyFactory.create_topology(TrainerConfig(world_size=world, hbm_cap_bytes=hbm))
    planner = EmbeddingShardingPlanner(
        topology=topology,
        constraints=constraints,
        storage_reservation=FixedPercentageStorageReservation(0.15),  # 15% de la GPU queda libre
    )
    # El rank 0 calcula el plan y lo difunde; DMP crea cada shard en su GPU, arma el
    # all-to-all de los embeddings y envuelve las MLPs en DDP.
    plan = planner.collective_plan(model, [sharder])
    return DistributedModelParallel(model, device=device, plan=plan, sharders=[sharder])


class TwoTowerRecipe(Recipe):
    def build(self, data, cfg, device, world):
        self.device = device
        self.model = shard(TwoTower(data.meta), device, world)
        print_plan(self.model, tables(data.meta, MODEL["embedding_dim"]))
        # Solo los parámetros que NO tienen optimizador fusionado, es decir, las MLPs.
        dense = [p for _, p in in_backward_optimizer_filter(self.model.named_parameters())]
        self.optimizer = torch.optim.Adam(dense, lr=MODEL["lr_dense"])

    def make_batch(self, user, item):
        video = torch.from_numpy(item["video_id"].astype(np.int64))
        return make_kjt(user | item), video

    def train_step(self, batches):
        kjt, video = (x.to(self.device, non_blocking=True) for x in next(batches))
        loss = self.model(kjt, video)
        self.optimizer.zero_grad()
        loss.backward()  # aquí mismo se actualizan las filas de embeddings usadas
        self.optimizer.step()  # y aquí las MLPs
        return loss.detach()

    @torch.no_grad()
    def embed_users(self, user):
        return self.model.module.embed(make_kjt(user).to(self.device))[0]  # .module: sin DDP

    @torch.no_grad()
    def embed_items(self, item):
        return self.model.module.embed(make_kjt(item).to(self.device))[1]


if __name__ == "__main__":
    run(TwoTowerRecipe(), TRAIN)
