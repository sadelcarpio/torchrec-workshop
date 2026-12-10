# Workshop de TorchRec: un two-tower con millones de embeddings

Si ya sabes PyTorch, aquí vas a ver qué agrega [TorchRec](https://github.com/meta-pytorch/torchrec)
y cuándo hace falta. Son dos pasos sobre el mismo modelo:

| | Qué aprendes | Datos | GPUs |
|---|---|---|---|
| **v1** [`ejemplos/v1_two_tower.py`](ejemplos/v1_two_tower.py) | Las piezas básicas: `KeyedJaggedTensor` y `EmbeddingBagCollection`. El resto es PyTorch normal. | KuaiRand-Pure (48 mil ids) | 1 |
| **v2** [`ejemplos/v2_sharding.py`](ejemplos/v2_sharding.py) | Repartir las tablas entre GPUs con `DistributedModelParallel`. | KuaiRand-1K (8,4 M ids, 2 GB) | 2 |

Cada script se lee de arriba abajo. v2 es v1 más unas 15 líneas marcadas con `v2:`. Para verlas:
`diff ejemplos/v1_two_tower.py ejemplos/v2_sharding.py`.

## El problema

Una app de short video ([KuaiRand](https://kuairand.com/)): dado un usuario y los últimos 20
videos que clicó, encontrar los videos que va a clicar. Un **two-tower** tiene dos redes:
una convierte al usuario en un vector y otra convierte a cada video en un vector. El puntaje
es el producto punto, así que recomendar es buscar los vectores de video más cercanos.

Los ids (usuario, video, autor, música) entran por **tablas de embeddings**: una fila
entrenable por id. En recsys esas tablas son casi todo el modelo. En v2 son 8,4 M de filas
contra 115 mil pesos de las MLPs.

**Evaluación:** se corta el tiempo en un punto. Se entrena con los clics anteriores y se mide
**recall@K** con los posteriores: de los videos que el usuario clicó después del corte,
cuántos quedan entre los K más cercanos a su vector. Se compara con recomendar lo más
popular. Los videos candidatos son los ya publicados y con al menos 5 clics antes del corte
(en 1K, muchos clics de test son de videos que aún no existían).

## v1: las piezas básicas

- **`KeyedJaggedTensor` (KJT):** un batch de ids de varias features donde cada fila tiene su
  propio largo. Un usuario clicó 3 videos y otro 20, y la KJT guarda solo los ids reales,
  sin relleno: `keys`, `lengths` (cuántos ids por fila y feature) y `values` (los ids seguidos).
- **`EmbeddingBagCollection` (EBC):** varias tablas que se consultan de una vez con una KJT
  y devuelven un vector por feature y fila. Una tabla puede servir a varias features: el
  video candidato y el historial comparten la tabla de videos. Con `pooling=MEAN`, los 20
  videos del historial se vuelven su promedio.

Todo lo demás es PyTorch: `nn.Module`, `Adam` y el loop `forward → loss → backward → step`.
La pérdida es un softmax *in-batch*: para el usuario de la fila b, su video es el correcto
y los videos de las demás filas hacen de negativos. Lleva la corrección **logQ**: sin ella, el
modelo hunde a los videos populares porque casi siempre aparecen como negativos.

Salida en Modal (1 × A10G, Pure):

```
tablas: 48,580 filas x 64 = 0.01 GB en fp32
epoch 0 | loss 8.2489 | 457,647 ej/s
  modelo recall@10=0.0614 recall@50=0.1728 recall@100=0.2659 | popularidad recall@10=0.0464 recall@50=0.1343 recall@100=0.2094
epoch 2 | loss 7.3222 | 697,960 ej/s
  modelo recall@10=0.0819 recall@50=0.2378 recall@100=0.3530 | popularidad recall@10=0.0464 recall@50=0.1343 recall@100=0.2094
```

## v2: repartir las tablas (sharding)

Con 1K las tablas pesan 2 GB, y en producción pesan cientos de GB: no caben en una GPU. Un
modelo de recsys tiene dos partes que se reparten distinto:

| | Embeddings | MLPs |
|---|---|---|
| Tamaño | Enormes | Pequeñas |
| Qué usa cada paso | Unas pocas filas | Todos los pesos |
| Cómo se reparten | **Model parallel**: cada GPU guarda una parte de las tablas | **Data parallel**: cada GPU tiene una copia y se promedian los gradientes (DDP) |

`DistributedModelParallel(model)` (DMP) arma las dos cosas. Para las tablas, un *planner*
decide dónde va cada una según su tamaño y cuánto se usa:

- `table_wise`: la tabla entera en una GPU. Es lo que eligió aquí.
- `row_wise`: las filas repartidas entre GPUs, para una tabla que no cabe en una sola.
- `column_wise`: las columnas del embedding repartidas.
- `data_parallel`: una copia en cada GPU, para tablas pequeñas.

Cuando una GPU necesita filas que están en otra, DMP las pide con un *all-to-all*. El modelo
no cambia: sigue siendo `model(kjt)`.

v2 cambia una cosa más, el optimizador de los embeddings. Adam normal guarda un gradiente
del tamaño de la tabla, casi todo ceros, más dos copias de estado. TorchRec actualiza solo
las filas usadas, dentro del backward. Con `_apply_optimizer_in_backward` se elige la regla
(`RowWiseAdagrad`: un número por fila), y Adam queda solo para las MLPs.

Salida en Modal (2 × A10G, 1K, ~35 s en total):

```
tablas: 8,402,953 filas x 64 = 2.00 GB en fp32
plan de sharding:
  tabla                 filas  MB (fp32)  tipo          ranks
  t_user                1,000        0.2  table_wise    [1]
  t_video           4,371,868    1,067.4  table_wise    [0]
  t_author          1,407,475      343.6  table_wise    [0]
  t_music           2,622,610      640.3  table_wise    [1]
epoch 0 | loss 6.3895 | ...
  modelo recall@10=0.0044 recall@50=0.0140 recall@100=0.0236 | popularidad recall@10=0.0005 recall@50=0.0022 recall@100=0.0048
epoch 2 | loss 2.4718 | ...
  modelo recall@10=0.0049 recall@50=0.0162 recall@100=0.0289 | popularidad recall@10=0.0005 recall@50=0.0022 recall@100=0.0048
```

La pérdida cae de golpe entre épocas porque el modelo memoriza los clics que ya vio, y el
recall de test casi no acompaña.

## Cómo enviar tu entrenamiento

1. Haz **fork** de este repo.
2. Copia v1 o v2 a una carpeta con **tu usuario de GitHub exacto**:
   ```bash
   mkdir -p submissions/<tu-usuario>
   cp ejemplos/v1_two_tower.py submissions/<tu-usuario>/train.py   # o v2_sharding.py
   ```
   Las líneas `GPUS = ...` y `DATA = ...` del inicio le dicen al runner cuántas GPUs pedir
   (1 o 2) y qué datos montar (`"pure"` o `"1k"`).
3. Cambia lo que quieras, haz commit y push a tu fork y abre un **Pull Request** hacia `main`.
   El check `check-submission` valida que solo toques `submissions/<tu-usuario>/`.
4. Cuando el instructor haga merge, tu entrenamiento arranca solo. Míralo en **Actions** →
   **run-submission** → **train (&lt;tu-usuario&gt;)**.

Cada corrida tiene 10 minutos como máximo y no tiene internet. Para volver a enviar, abre
otro PR.

## Ideas

**v1**
- Quita la corrección logQ y compara contra popularidad.
- Agrega una feature: la música de los videos del historial (`hist_music_id`), que comparte
  `t_music`. Calcúlala con `data.video_music[hist]`, poniendo -1 donde `hist` es -1.
- Cambia `DIM`, `TEMPERATURE`, `BATCH_SIZE` o `EPOCHS`.

**v2**
- Fuerza `row_wise` en `t_video` y compara el plan y los ej/s:
  ```python
  from torchrec.distributed.planner import EmbeddingShardingPlanner, ParameterConstraints, Topology
  from torchrec.distributed.sharding_plan import get_default_sharders

  planner = EmbeddingShardingPlanner(
      topology=Topology(world_size=dist.get_world_size(), compute_device="cuda"),
      constraints={"t_video": ParameterConstraints(sharding_types=["row_wise"])},
  )
  plan = planner.collective_plan(model, get_default_sharders())
  model = DistributedModelParallel(model, device=device, plan=plan)
  ```
- Prueba `data_parallel` en `t_user`, que es una tabla pequeña.
- Sube `DIM` a 256 (las tablas pasan de 8 GB) y mira cómo cambia el plan.

## Probar en tu máquina (opcional, Linux + GPU NVIDIA)

```bash
uv sync --group train
uv run python -m workshop.prepare_data --version pure     # 47 MB; --version 1k baja 1,1 GB
DATA_DIR=data/kuairand-pure uv run python ejemplos/v1_two_tower.py
DATA_DIR=data/kuairand-1k uv run torchrun --nproc_per_node=1 ejemplos/v2_sharding.py
```

v2 también corre en 1 GPU, solo que no reparte nada. Con 1K necesitas ~4 GB de RAM para
preparar los datos y ~4 GB de memoria de GPU.

## Datos

KuaiRand (Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly
Exposed Videos*, CIKM 2022), licencia CC BY-SA 4.0.
