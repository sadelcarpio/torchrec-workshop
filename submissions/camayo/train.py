"""v0: factorización de matrices, el punto de partida. PyTorch puro, sin TorchRec.

    DATA_DIR=data/kuairand-pure python ejemplos/v0_mf.py

Repaso de sistemas de recomendación: cada usuario y cada video es una fila de una tabla
(nn.Embedding), y el puntaje de un par es el producto punto de sus dos filas. Entrenar es mover
esas filas para que los clics reales den puntaje alto. No usa features (autor, música,
historial): solo los ids. v1 parte de aquí y cambia cada fila por una red ("torre").

La pérdida es la misma de v1 (in-batch softmax con corrección logQ, explicada allí), para que
la comparación v0 -> v1 mida solo el modelo.
"""

# El runner de Modal lee estas dos líneas: cuántas GPUs pedir y qué dataset montar.
GPUS = 1
DATA = "pure"

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from workshop import evaluate, load_data, log, train_batches

BATCH_SIZE = 4096
EPOCHS = 3
DIM = 64
LR = 1e-2
TEMPERATURE = 0.05

device = torch.device("cuda")
data = load_data()


class MF(nn.Module):
    """Dos tablas: U (una fila por usuario) y V (una fila por video)."""

    def __init__(self, n_users: int, n_videos: int):
        super().__init__()
        self.users = nn.Embedding(n_users, DIM)
        self.videos = nn.Embedding(n_videos, DIM)
        nn.init.normal_(self.users.weight, std=0.1)
        nn.init.normal_(self.videos.weight, std=0.1)

    def user_vec(self, user_ids):
        return F.normalize(self.users(user_ids), dim=1)  # u: buscar la fila del usuario

    def video_vec(self, video_ids):
        return F.normalize(self.videos(video_ids), dim=1)  # v: buscar la fila del video


model = MF(data.meta["n_users"], data.meta["n_videos"]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
LOG_Q = torch.from_numpy(data.log_q).to(device)


def ids(features, name):
    return torch.from_numpy(features[name]).long().to(device)


for epoch in range(EPOCHS):
    start, losses = time.time(), []
    for user, item in train_batches(data, BATCH_SIZE, epoch):
        video = ids(item, "video_id")
        u, v = model.user_vec(ids(user, "user_id")), model.video_vec(video)
        logits = u @ v.T / TEMPERATURE - LOG_Q[video][None, :]  # puntaje = u · v (ver v1)
        loss = F.cross_entropy(logits, torch.arange(len(u), device=device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    log(f"epoch {epoch} | loss {np.mean(losses):.4f} | {len(losses) * BATCH_SIZE / (time.time() - start):,.0f} ej/s")
    log(
        "  "
        + evaluate(
            data,
            embed_users=lambda user: model.user_vec(ids(user, "user_id")),
            embed_items=lambda item: model.video_vec(ids(item, "video_id")),
        )
    )
