# Workshop de TorchRec: two-tower en 2 GPUs

Vas a entrenar un modelo de recuperación *two-tower* con [TorchRec](https://github.com/meta-pytorch/torchrec)
sobre datos reales de una app de short video, con las tablas de embeddings repartidas
(*shardeadas*) entre 2 GPUs. Tú escribes el `train.py`; el repo lo corre en la nube y tú miras
el log en vivo.

## Cómo enviar tu entrenamiento

1. Haz **fork** de este repo.
2. Crea tu carpeta con **tu usuario de GitHub exacto** y copia la plantilla:
   ```bash
   mkdir -p submissions/<tu-usuario>
   cp submissions/_template/train.py submissions/<tu-usuario>/train.py
   ```
3. Cambia lo que quieras (ideas abajo), haz commit y push a tu fork.
4. Abre un **Pull Request** hacia `main` de este repo. El check `check-submission` valida que
   solo toques `submissions/<tu-usuario>/` y que el archivo compile.
5. Cuando el instructor haga merge, tu entrenamiento arranca solo.
6. Ve a la pestaña **Actions** → workflow **run-submission** → job **train (&lt;tu-usuario&gt;)**.
   Ahí ves la salida en vivo (la primera línea tarda ~1 minuto en aparecer).

Para volver a enviar: cambia tu `train.py` en tu fork y abre otro PR.

## Qué se modifica y qué no

Tu `train.py` tiene **solo lo de TorchRec**, en una clase `Recipe`:

| En tu `train.py` | En `workshop/` (fijo, no se toca) |
|---|---|
| Qué features entran y cómo se arma la `KeyedJaggedTensor` (`make_kjt`) | Carga de datos y split temporal global |
| Tablas (`EmbeddingBagConfig`) y el modelo con su `EmbeddingBagCollection` | Procesos distribuidos (`torchrun`, NCCL) |
| Pérdida | Loop de épocas, logs de pérdida y ejemplos/s |
| Sharding: `SHARDING`, planner, `DistributedModelParallel` | Evaluación recall@K y baseline de popularidad |
| Optimizadores (fusionado para embeddings + Adam para las MLPs) y el paso de entrenamiento | |
| `TrainConfig(batch_size=..., epochs=...)` | |

`workshop` te pasa las features de cada torre como diccionarios `nombre -> matriz de ids` de
numpy (`user_id`, `user_profile`, `hist_video_id` / `video_id`, `author_id`, `music_id`,
`tag`, `video_profile`; -1 es relleno) y te pide cinco cosas: `build` (modelo shardeado y
optimizadores), `make_batch`, `train_step`, `embed_users` y `embed_items` (los vectores para
la evaluación).
Hay una sexta opcional, `end_epoch`, que se llama antes de evaluar cada época.

**Reglas:** el PR solo puede tocar tu carpeta; cada corrida tiene 10 minutos como máximo y no
tiene acceso a internet (los datos ya están montados en `/data/kuairand-1k`).

## Qué hace la plantilla

| Paso | Qué ver |
|---|---|
| Datos | [KuaiRand-1K](https://kuairand.com/) **completo, sin filtrar**: 4,4 M clics de 1.000 usuarios sobre 4,4 M videos, de 1,4 M autores y 2,6 M temas musicales. Un positivo es un clic. Cada id tiene su fila en las tablas aunque casi no tenga clics, como en producción. |
| Split | **Temporal global**: un único corte de tiempo para todos. Train = clics antes del corte, test = clics después (último 10 %). El modelo nunca ve el futuro. |
| Features | Torre de usuario: `user_id`, perfil (bolsa de 26 categorías), historial de los últimos 20 videos clicados. Torre de video: `video_id`, `author_id`, `music_id`, `tag` (multi-valor), perfil del video. |
| Embeddings | 7 tablas (~2 GB en fp32) en una `EmbeddingBagCollection`. `t_video` (4,4 M filas) la comparten el candidato y el historial del usuario. Las features de largo variable viajan como `KeyedJaggedTensor`. |
| Sharding | `DistributedModelParallel` + planner. El dict `SHARDING` fija cómo se reparte cada tabla; al arrancar se imprime el plan con el tamaño de cada una. |
| Entrenamiento | Softmax con negativos *in-batch*, con un loop simple (forward, backward, step). Embeddings con RowWiseAdagrad fusionado: fbgemm actualiza solo las filas usadas dentro del backward, sin `.grad` denso de 2 GB. MLPs con Adam. El porqué está comentado en la sección 3 de la plantilla. |
| Evaluación | **recall@K** (10, 50, 100) sobre un **pool de candidatos**: videos publicados antes del corte y con ≥5 clics en train (~170 mil), sin recomendar lo ya visto. Se compara con un baseline de popularidad. |

### Por qué un pool de candidatos

En short video casi todo es contenido nuevo: el 41 % de los clics de test son videos publicados
*después* del corte y el 64 % son videos sin ningún clic en train. Contra los 4,1 M de videos,
recall@100 no pasa de ~0,5 % y no dice mucho. Un sistema real recupera de un índice de
contenido "activo"; eso hace el pool, que cubre el 18 % de los clics de test (se imprime al
arrancar). Las tablas igual tienen todo el vocabulario.

Salida real en Modal (2 × A10G; ~40 s desde `modal run` hasta el final, 20 s de entrenamiento
y evaluación):

```
2 GPUs (NVIDIA A10) | {... 'batch_size': 4096, 'epochs': 3, ...}
split temporal: corte=2022-05-05 17:26:36.674000 | train=3,948,925 | test=438,770 | usuarios en eval=962
pool de evaluación: 169,797 videos (publicados antes del corte y con >=5 clics en train) | cubre el 18% de los clics de test

plan de sharding:
  tabla                 filas  MB (fp32)  tipo          ranks
  t_user                1,000        0.2  table_wise    [0]
  t_user_profile          836        0.2  table_wise    [1]
  t_video           4,371,868    1,067.4  row_wise      [0, 1]
  t_author          1,407,475      343.6  table_wise    [1]
  t_music           2,622,610      640.3  table_wise    [0]
  t_tag                    58        0.0  table_wise    [0]
  t_video_profile          44        0.0  table_wise    [1]

epoch 0 step  100 | loss 7.5412 | 450,795 ej/s
epoch 0 step  200 | loss 6.3669 | 649,546 ej/s
...
== epoch 0 (7s) | modelo recall@10=0.0026 recall@50=0.0087 recall@100=0.0159 | popularidad recall@10=0.0005 recall@50=0.0022 recall@100=0.0048
...
== epoch 2 (20s) | modelo recall@10=0.0035 recall@50=0.0129 recall@100=0.0228 | popularidad recall@10=0.0005 recall@50=0.0022 recall@100=0.0048
listo en 20s
```

El modelo recupera ~5 veces más que el baseline de popularidad. `t_video` quedó repartida por
filas entre las dos GPUs y las demás tablas grandes, una en cada una.

## Ideas para modificar

- **Sharding:** cambia `SHARDING` (`ROW_WISE`, `TABLE_WISE`, `COLUMN_WISE`, `DATA_PARALLEL`) y
  compara el plan y los ejemplos/s. ¿Qué pasa si `t_video` va `TABLE_WISE` a una sola GPU?
- **Batch:** en recsys se entrenan batches de miles. Prueba 1024 vs 8192 por GPU: más negativos
  in-batch y menos all-to-all por ejemplo.
- **Modelo:** `embedding_dim`, la MLP de cada torre, `temperature`, `history_len`.
- **Épocas:** mira la pérdida al empezar cada época: cae de golpe porque el modelo ya vio esos
  clics (memoriza). Sube `epochs` y mira si el recall de test acompaña.
- **Throughput:** cambia el loop por `TrainPipelineSparseDist`, que copia a GPU y hace el
  all-to-all del batch siguiente mientras calcula el actual. Hay que convertir el batch en una
  clase `Pipelineable`, envolver la pérdida con `torch.fx.wrap` y llamar `pipeline.detach()`
  en `end_epoch`. Compara los ejemplos/s.
- **Optimizador sparse:** cambia `RowWiseAdagrad` por otro de `torchrec.optim` (p. ej. `Adam`)
  y mira la memoria de GPU y el recall.
- **Pérdida:** los videos populares aparecen más como negativos in-batch y el modelo aprende a
  castigarlos. Agrega la corrección logQ (`logits - log_q[video]`, con `data.log_q` guardado en
  `build`) y mira qué le pasa al recall frente a popularidad.
- **Features:** agrega el autor de los videos del historial (`hist_author_id`) compartiendo
  `t_author`. Guarda `data` en `build` y, en `make_batch` y `embed_users`, agrega a `user`
  `np.where(hist >= 0, data.video_author[hist], -1)` con `hist = user["hist_video_id"]`. Con tanto contenido nuevo, las features que no son el id del video pesan.
- **Pool:** pasa `eval_min_train_clicks` a `TrainConfig` y mira cómo cambian la cobertura y
  el recall.

## Probar en tu máquina (opcional, Linux + GPU NVIDIA)

```bash
uv sync --group train
uv run python -m workshop.prepare_data --version 1k   # 1,1 GB; --version pure (47 MB) es más rápido
DATA_DIR=data/kuairand-1k uv run torchrun --standalone --nproc_per_node=1 submissions/<tu-usuario>/train.py
```

Con una sola GPU no hay all-to-all real, pero sirve para encontrar errores antes de enviar. Con
1K necesitas ~4 GB de RAM para preparar los datos y ~4 GB de memoria de GPU.

## Datos

KuaiRand (Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly
Exposed Videos*, CIKM 2022), licencia CC BY-SA 4.0.
