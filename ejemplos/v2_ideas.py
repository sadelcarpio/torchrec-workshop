"""v2 + ideas: las ideas de v2 del README, ya implementadas. Compara con v2_sharding.py.

    DATA_DIR=data/kuairand-1k torchrun --nproc_per_node=2 ejemplos/v2_ideas.py

Lo nuevo respecto de v2 está marcado con "idea:". Cada idea se prende o apaga arriba.

v2 original:

Con KuaiRand-1K las tablas tienen 8,4 M de filas (~2 GB en fp32). En recsys de producción
son cientos de GB: no caben en una GPU. La salida es repartirlas ("sharding").

Un modelo de recsys tiene dos partes muy distintas:
- Embeddings: enormes, y cada paso solo usa unas pocas filas. Se reparten: cada GPU guarda
  una parte de las tablas (model parallel).
- MLPs: pequeñas, todos sus pesos se usan en cada paso. Se copian en cada GPU y se promedian
  los gradientes (data parallel, como DDP).
DistributedModelParallel (DMP) arma las dos cosas a la vez. Cuando una GPU necesita filas que
están en otra, DMP las pide con un all-to-all, sin que el modelo cambie.

Comparado con v1 cambia solo lo marcado con "v2:". Mira `diff ejemplos/v1_two_tower.py
ejemplos/v2_sharding.py`.
"""

# El runner de Modal lee estas dos líneas: cuántas GPUs pedir y qué dataset montar.
GPUS = 2
DATA = "1k"

import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.optim import _apply_optimizer_in_backward
from torchrec import EmbeddingBagCollection, EmbeddingBagConfig, KeyedJaggedTensor, PoolingType
from torchrec.distributed import DistributedModelParallel
from torchrec.distributed.planner import EmbeddingShardingPlanner, ParameterConstraints, Topology
from torchrec.distributed.sharding_plan import get_default_sharders
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad

from workshop import evaluate, load_data, log, print_plan, train_batches

# idea: los interruptores. Prueba una a la vez y compara el plan, los ej/s y recall@100 (v2: 0.029).
ROW_WISE_VIDEO = True  # idea 1: t_video repartida por filas entre las GPUs, en vez de entera en una
DATA_PARALLEL_USER = False  # idea 2: t_user (pequeña) copiada en cada GPU
ITEM_EXTRA = True  # idea 3: tags y perfil del video en la torre del video (dos tablas más)

# idea 4: un batch más grande da más negativos por clic en cada GPU.
BATCH_SIZE = 4096
EPOCHS = 3
DIM = 64  # tamaño de cada embedding y de los vectores finales
LR = 1e-3
TEMPERATURE = 0.05

# v2: un proceso por GPU (torchrun los lanza). Cada uno sabe su número (rank) y usa su GPU.
dist.init_process_group(backend="nccl")
device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
torch.cuda.set_device(device)
data = load_data()  # clics de KuaiRand, ya separados en train/test por tiempo

# --------------------------------------------------------------------------------------
# 1. Features -> KeyedJaggedTensor
# --------------------------------------------------------------------------------------
# train_batches() entrega, por cada batch, dos diccionarios de numpy:
#   user: {"user_id": [B], "hist_video_id": [B, 20], ...}
#   item: {"video_id": [B], "author_id": [B], "music_id": [B], ...}
# El historial tiene largo variable: cada usuario clicó un número distinto de videos (-1 = no
# hay). Rellenar con ceros desperdicia memoria y cómputo; la KJT guarda solo los ids reales.

FEATURES = ["user_id", "hist_video_id", "video_id", "author_id", "music_id"] + (["tag", "video_profile"] if ITEM_EXTRA else [])


def make_kjt(features: dict[str, np.ndarray]) -> KeyedJaggedTensor:
    """Ejemplo con 2 filas y 2 features:
        user_id        [[7], [3]]           -> lengths [1, 1]
        hist_video_id  [[5, 9, -1], [2, -1, -1]] -> lengths [2, 1]
    KJT: keys=["user_id", "hist_video_id"], lengths=[1, 1, 2, 1], values=[7, 3, 5, 9, 2]
    Una feature que no viene (p. ej. las del video, al calcular solo usuarios) va con largo 0.
    """
    n = len(next(iter(features.values())))
    lengths, values = [], []
    for name in FEATURES:
        ids = features.get(name, np.full((n, 0), -1)).reshape(n, -1)
        lengths.append((ids >= 0).sum(1))
        values.append(ids[ids >= 0])
    return KeyedJaggedTensor(
        keys=FEATURES,
        lengths=torch.from_numpy(np.concatenate(lengths)).int(),
        values=torch.from_numpy(np.concatenate(values)).long(),
    )


# --------------------------------------------------------------------------------------
# 2. Tablas de embeddings y modelo
# --------------------------------------------------------------------------------------
# Una tabla por tipo de id. num_embeddings = cuántos ids distintos hay (sale de los datos).
# Una tabla puede servir a varias features: el video candidato y los videos del historial
# usan la misma tabla de videos. Una EmbeddingBag "agrega" los ids de una fila en un solo
# vector: el historial (20 videos) se vuelve el promedio de sus embeddings (MEAN).

meta = data.meta  # tamaños de cada vocabulario
tables = [
    EmbeddingBagConfig(name="t_user", num_embeddings=meta["n_users"], embedding_dim=DIM, feature_names=["user_id"]),
    EmbeddingBagConfig(
        name="t_video",
        num_embeddings=meta["n_videos"],
        embedding_dim=DIM,
        feature_names=["video_id", "hist_video_id"],
        pooling=PoolingType.MEAN,
    ),
    EmbeddingBagConfig(name="t_author", num_embeddings=meta["n_authors"], embedding_dim=DIM, feature_names=["author_id"]),
    EmbeddingBagConfig(name="t_music", num_embeddings=meta["n_music"], embedding_dim=DIM, feature_names=["music_id"]),
]
if ITEM_EXTRA:  # idea 3: un video tiene varios tags y 4 tokens de perfil: MEAN los junta en un vector
    tables += [
        EmbeddingBagConfig(name="t_tag", num_embeddings=meta["n_tags"], embedding_dim=DIM, feature_names=["tag"], pooling=PoolingType.MEAN),
        EmbeddingBagConfig(
            name="t_video_profile",
            num_embeddings=meta["video_profile_vocab"],
            embedding_dim=DIM,
            feature_names=["video_profile"],
            pooling=PoolingType.MEAN,
        ),
    ]

rows = sum(t.num_embeddings for t in tables)
log(f"tablas: {rows:,} filas x {DIM} = {rows * DIM * 4 / 2**30:.2f} GB en fp32")

USER_FEATURES = ["user_id", "hist_video_id"]
ITEM_FEATURES = ["video_id", "author_id", "music_id"] + (["tag", "video_profile"] if ITEM_EXTRA else [])


class TwoTower(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.ebc = EmbeddingBagCollection(tables, device=device)
        self.user_mlp = nn.Sequential(nn.Linear(DIM * len(USER_FEATURES), 256), nn.ReLU(), nn.Linear(256, DIM))
        self.item_mlp = nn.Sequential(nn.Linear(DIM * len(ITEM_FEATURES), 256), nn.ReLU(), nn.Linear(256, DIM))

    def forward(self, kjt: KeyedJaggedTensor):
        emb = self.ebc(kjt).to_dict()  # {feature: [B, DIM]}: una consulta para todas las tablas
        u = self.user_mlp(torch.cat([emb[f] for f in USER_FEATURES], dim=1))
        i = self.item_mlp(torch.cat([emb[f] for f in ITEM_FEATURES], dim=1))
        return F.normalize(u, dim=1), F.normalize(i, dim=1)


LOG_Q = torch.from_numpy(data.log_q).to(device)  # log(frecuencia de cada video en train)


def in_batch_softmax(u, i, video):
    """Fila b: el video b es el positivo del usuario b; los videos de las demás filas del batch
    hacen de negativos. Es una clasificación entre B clases."""
    logits = u @ i.T / TEMPERATURE  # [B, B]: usuario b contra cada video del batch
    # Corrección logQ: un video popular aparece en muchos batches y casi siempre como negativo,
    # así que el modelo aprendería a hundirlo. Restar log(frecuencia) a su columna lo compensa.
    logits = logits - LOG_Q[video][None, :]
    return F.cross_entropy(logits, torch.arange(len(u), device=u.device))


# v2: el modelo se crea en el dispositivo "meta" (sin memoria): las tablas completas no caben
# (en producción) en una GPU. DMP decide dónde va cada tabla y crea solo su parte en cada GPU.
model = TwoTower(torch.device("meta"))

# v2: optimizador de los embeddings. Un Adam normal necesita un gradiente del tamaño de cada
# tabla (casi todo ceros: el batch usó pocas filas) y dos copias más de estado. TorchRec, en
# cambio, actualiza solo las filas usadas dentro del backward ("optimizador fusionado").
# RowWiseAdagrad guarda un número por fila en vez de copias de la tabla.
_apply_optimizer_in_backward(RowWiseAdagrad, model.ebc.parameters(), {"lr": 0.05})

# v2: reparte las tablas (el planner elige cómo, según tamaño y costo) y envuelve las MLPs en DDP.
# idea 1 y 2: restricciones para el planner. Sin restricciones, él elige solo.
constraints = {}
if ROW_WISE_VIDEO:
    constraints["t_video"] = ParameterConstraints(sharding_types=["row_wise"])
if DATA_PARALLEL_USER:
    constraints["t_user"] = ParameterConstraints(sharding_types=["data_parallel"])
planner = EmbeddingShardingPlanner(
    topology=Topology(world_size=dist.get_world_size(), compute_device="cuda"), constraints=constraints
)
plan = planner.collective_plan(model, get_default_sharders())
model = DistributedModelParallel(model, device=device, plan=plan)
print_plan(model, tables)
# v2: Adam solo para las MLPs; los embeddings ya se actualizan en el backward.
optimizer = torch.optim.Adam([p for name, p in model.named_parameters() if "ebc" not in name], lr=LR)

# --------------------------------------------------------------------------------------
# 3. Entrenamiento y evaluación
# --------------------------------------------------------------------------------------

for epoch in range(EPOCHS):
    start, losses = time.time(), []
    model.train()
    for user, item in train_batches(data, BATCH_SIZE, epoch):
        u, i = model(make_kjt(user | item).to(device))
        loss = in_batch_softmax(u, i, torch.from_numpy(item["video_id"]).long().to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    # v2: cada GPU procesó BATCH_SIZE filas por paso, así que el total se multiplica por el número de GPUs.
    examples = len(losses) * BATCH_SIZE * dist.get_world_size()
    log(f"epoch {epoch} | loss {np.mean(losses):.4f} | {examples / (time.time() - start):,.0f} ej/s")

    # recall@K: para cada usuario de test, ¿cuántos de los videos que clicó después del corte
    # quedan entre los K más cercanos a su vector?
    model.eval()
    log(
        "  "
        + evaluate(
            data,
            embed_users=lambda user: model(make_kjt(user).to(device))[0],
            embed_items=lambda item: model(make_kjt(item).to(device))[1],
        )
    )

dist.destroy_process_group()
