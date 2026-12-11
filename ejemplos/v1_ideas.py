"""v1 + ideas: las ideas de v1 del README, ya implementadas. Compara con v1_two_tower.py.

    DATA_DIR=data/kuairand-pure python ejemplos/v1_ideas.py

Lo nuevo respecto de v1 está marcado con "idea:". Cada idea se prende o apaga arriba.

v1 original:

Problema: dado un usuario (y los últimos videos que clicó), encontrar los videos que va a
clicar. Un two-tower lo resuelve con dos redes ("torres") que convierten usuario y video en
vectores; el puntaje es el producto punto. Los ids (usuario, video, autor, música) entran por
tablas de embeddings, que son la mayor parte de los parámetros.

De TorchRec usamos solo dos piezas:
- KeyedJaggedTensor (KJT): un batch de ids de varias features, cada fila con su propio largo.
- EmbeddingBagCollection (EBC): varias tablas de embeddings que se consultan de una vez.
Todo lo demás (loop, optimizador, pérdida) es PyTorch normal.
"""

# El runner de Modal lee estas dos líneas: cuántas GPUs pedir y qué dataset montar.
GPUS = 1
DATA = "pure"

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchrec import EmbeddingBagCollection, EmbeddingBagConfig, KeyedJaggedTensor, PoolingType

from workshop import evaluate, load_data, log, train_batches

# idea: los interruptores. Prueba una a la vez y compara recall@100 contra v1 (0.353).
USE_LOGQ = True  # idea 1: en False, mira cómo cambia recall@100 frente a popularidad
HIST_MUSIC = True  # idea 2: la música de los videos del historial, en la torre del usuario

# idea 3: hiperparámetros. Un batch más grande da más negativos por clic.
BATCH_SIZE = 4096
EPOCHS = 3
DIM = 64  # tamaño de cada embedding y de los vectores finales
LR = 1e-3
TEMPERATURE = 0.05

device = torch.device("cuda")
data = load_data()  # clics de KuaiRand, ya separados en train/test por tiempo

# --------------------------------------------------------------------------------------
# 1. Features -> KeyedJaggedTensor
# --------------------------------------------------------------------------------------
# train_batches() entrega, por cada batch, dos diccionarios de numpy:
#   user: {"user_id": [B], "hist_video_id": [B, 20], ...}
#   item: {"video_id": [B], "author_id": [B], "music_id": [B], ...}
# El historial tiene largo variable: cada usuario clicó un número distinto de videos (-1 = no
# hay). Rellenar con ceros desperdicia memoria y cómputo; la KJT guarda solo los ids reales.

FEATURES = ["user_id", "hist_video_id", "video_id", "author_id", "music_id"] + (["hist_music_id"] if HIST_MUSIC else [])


def add_hist_music(user: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """idea 2: para cada video del historial, su tema musical (-1 donde no hay video)."""
    if not HIST_MUSIC:
        return user
    hist = user["hist_video_id"]
    return user | {"hist_music_id": np.where(hist >= 0, data.video_music[np.maximum(hist, 0)], -1)}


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
    # idea 2: t_music sirve también a hist_music_id (tabla compartida, como t_video).
    EmbeddingBagConfig(
        name="t_music",
        num_embeddings=meta["n_music"],
        embedding_dim=DIM,
        feature_names=["music_id"] + (["hist_music_id"] if HIST_MUSIC else []),
        pooling=PoolingType.MEAN,
    ),
]

rows = sum(t.num_embeddings for t in tables)
log(f"tablas: {rows:,} filas x {DIM} = {rows * DIM * 4 / 2**30:.2f} GB en fp32")

USER_FEATURES = ["user_id", "hist_video_id"] + (["hist_music_id"] if HIST_MUSIC else [])
ITEM_FEATURES = ["video_id", "author_id", "music_id"]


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
    if USE_LOGQ:  # idea 1
        logits = logits - LOG_Q[video][None, :]
    return F.cross_entropy(logits, torch.arange(len(u), device=u.device))


model = TwoTower(device).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# --------------------------------------------------------------------------------------
# 3. Entrenamiento y evaluación
# --------------------------------------------------------------------------------------

for epoch in range(EPOCHS):
    start, losses = time.time(), []
    model.train()
    for user, item in train_batches(data, BATCH_SIZE, epoch):
        u, i = model(make_kjt(add_hist_music(user) | item).to(device))
        loss = in_batch_softmax(u, i, torch.from_numpy(item["video_id"]).long().to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    log(f"epoch {epoch} | loss {np.mean(losses):.4f} | {len(losses) * BATCH_SIZE / (time.time() - start):,.0f} ej/s")

    # recall@K: para cada usuario de test, ¿cuántos de los videos que clicó después del corte
    # quedan entre los K más cercanos a su vector?
    model.eval()
    log(
        "  "
        + evaluate(
            data,
            embed_users=lambda user: model(make_kjt(add_hist_music(user)).to(device))[0],
            embed_items=lambda item: model(make_kjt(item).to(device))[1],
        )
    )
