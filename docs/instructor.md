# Guía del instructor

Cómo se arma y se opera la infraestructura. El contexto y las decisiones están en
[`specs/torchrec-workshop-spec.md`](../specs/torchrec-workshop-spec.md).

## Piezas

| Archivo | Qué hace |
|---|---|
| `runner.py` | App de Modal: imagen con torch 2.14.1 + fbgemm-gpu 1.9.0 + torchrec 1.9.2 (cu130), función `train` (lee `GPUS` y `DATA` del script como texto: 1 GPU → `python`, 2 → `torchrun`), `prepare_data` y `smoke`. |
| `workshop/` | Parte fija: `data.py` (carga, split temporal, pool de evaluación y las features de cada torre), `harness.py` (`train_batches`, que reparte por GPU si hay varias, y `evaluate`, el recall@K), `plan.py` (`print_plan`, la tabla del plan de sharding; lo único que importa TorchRec), `prepare_data.py` (descarga KuaiRand `1k` o `pure` en bloques paralelos y genera los parquet). Viaja en la imagen; los PRs no pueden tocarlo. |
| `ejemplos/v1_two_tower.py` | Lección 1: KJT + EBC + loop de PyTorch, 1 GPU, Pure. |
| `ejemplos/v2_sharding.py` | Lección 2: lo mismo con DMP (model parallel en tablas, DDP en MLPs), 2 GPUs, 1K. Los participantes copian uno de los dos a `submissions/<usuario>/train.py`. |
| `.github/workflows/check-submission.yml` | En cada PR: solo toca `submissions/<autor>/`, hay `train.py`, compila, tamaños. No ejecuta código ni tiene secrets. |
| `.github/workflows/run-submission.yml` | En push a `main`: detecta entregas cambiadas y lanza un job por usuario en Modal. |
| `scripts/` | La lógica de los dos workflows, en bash, para poder probarla localmente. |

## Preparación (días antes)

1. **Cuenta y cuota de Modal.** Verifica cuántas GPUs simultáneas permite el plan: 10 usuarios ×
   2 GPUs = 20. Si no alcanza, pide el aumento con anticipación (es el mayor riesgo).
2. **Límite de gasto** en el workspace de Modal (Settings → Usage/Billing). Con A10G el peor caso
   de la spec ronda los $40.
3. **Token de Modal** para CI: `modal token new` (o uno de servicio en el dashboard) y en el repo
   de GitHub, Settings → Secrets and variables → Actions:
   - Secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`.
   - Variables (opcionales): `WORKSHOP_GPU` = `L4`, `A10G`, `A100` o `H100` (por defecto
     `A10G`). Las GPUs y los datos los declara cada script (`GPUS`, `DATA`).
4. **Datos en el Volume** (una vez). La demo usa KuaiRand-1K **sin filtrar**: cada video,
   autor y tema musical tiene su fila en las tablas, aunque casi no tenga clics, para que el
   sharding se vea a escala real. `pure` queda para pruebas rápidas.
   ```bash
   uv sync
   uv run modal run runner.py::prepare_data --version 1k
   uv run modal run runner.py::prepare_data --version pure   # opcional
   ```
   Zenodo da ~25 KB/s por conexión, así que la descarga va en 64 conexiones en paralelo. Si aun así
   tarda, prepara local y sube el resultado:
   ```bash
   uv run python -m workshop.prepare_data --version 1k --archive KuaiRand-1K.tar.gz
   uv run modal volume put torchrec-workshop-data data/kuairand-1k /kuairand-1k
   ```
5. **Smoke test** (construye la imagen y la deja en caché, prueba NCCL entre las 2 GPUs con la red
   bloqueada y lista los datos):
   ```bash
   uv run modal run runner.py::smoke
   ```
6. **Corrida completa** de los dos ejemplos:
   ```bash
   uv run modal run runner.py --user ensayo --script ejemplos/v1_two_tower.py   # 1 GPU, Pure
   uv run modal run runner.py --user ensayo --script ejemplos/v2_sharding.py    # 2 GPUs, 1K
   ```
7. **Protección de `main`** (Settings → Branches): exigir PR y el check `check-submission`. Así
   nadie empuja directo y ningún PR cambia `runner.py`, los workflows ni la carpeta de otro.
8. **Actions para forks** (Settings → Actions → General): "Require approval for first-time
   contributors" está bien; el check no tiene secrets, así que aprobarlo es seguro.
9. **Ensayo de punta a punta** con 2-3 cuentas de prueba: fork → PR → merge → log en Actions.
   Mide la latencia merge → primera línea del log.

## Durante el workshop

- Pide que envíen al inicio: la primera corrida es la que más tarda en mostrar salida.
- Revisa el diff de cada PR por encima antes del merge (el check ya asegura que solo toca su
  carpeta). El merge es la aprobación: lo que entra a `main` se ejecuta con tu token de Modal.
- Varios merges seguidos generan un workflow por merge, cada uno con su job por usuario.
- Para re-ejecutar una entrega sin PR: Actions → run-submission → *Run workflow* → usuario.
- Si un participante vuelve a enviar mientras su corrida sigue, la nueva espera en cola
  (`concurrency` por usuario); si envía una tercera, reemplaza a la pendiente.

## Límites de seguridad

- El código ajeno nunca corre en `pull_request`: solo tras el merge, en `push` a `main`.
- Los nombres de carpeta se validan con `^[A-Za-z0-9-]+$` y se pasan por `env:`, nunca con
  `${{ }}` dentro de `run:`.
- Cada corrida: `timeout-minutes: 15` en el job, `timeout=600` en la función de Modal,
  `block_network=True` (sin internet) y el Volume montado en solo lectura.
- El token de Modal da acceso a todo el workspace: usa un workspace exclusivo para el workshop
  y revoca el token al terminar.

## Verificado en Modal (2026-12-10)

- `block_network=True` con 2 GPUs: NCCL y el all-to-all de TorchRec funcionan. `--standalone`
  **no** sirve sin red (busca el host `modal` por DNS y se cuelga); `runner.py` usa
  `--master_addr=127.0.0.1` y `NCCL_SOCKET_IFNAME=lo`.
- v1 en 1 × A10G (Pure): recall@100 ≈ 0,35 frente a 0,21 de popularidad.
- v2 en 2 × A10G (1K): ~35 s de punta a punta con la imagen en caché, recall@100 ≈ 0,029
  frente a 0,0048 de popularidad. El planner por defecto deja todo `table_wise` repartido
  entre las dos GPUs.
- T4 (sm_75): v1 (1 GPU) funciona, a la mitad de velocidad que A10G. v2 (2 GPUs) falla con
  `no kernel image is available` en `permute_2D_lengths_kernel` de fbgemm: las ruedas cu130 de
  fbgemm-gpu no traen ese kernel para sm_75, y el input dist de DMP lo usa. Usar A10G o L4.

## Pendiente de verificar

- La cuota real de GPUs concurrentes del plan (20 para 10 personas a la vez).
- La facturación de 2 GPUs por contenedor en el dashboard.
