# Workshop de TorchRec: ejecución de código de participantes en 2 GPUs

Documento de contexto y decisiones para implementar con Claude Code.

## Objetivo

Dar un workshop de TorchRec en el que los participantes envíen su código de entrenamiento y este corra en **al menos 2 GPUs por participante**, para que puedan observar el entrenamiento durante una demo de ~20 minutos.

- Participantes totales: ~50. Activos al mismo tiempo: ~10.
- Se alquilan GPUs solo por el tiempo de la demo.
- Ejecución estimada: 10 usuarios × 2 GPUs = 20 GPUs simultáneas.

## Decisiones (y qué falta confirmar)

| Tema | Decisión | Estado |
|---|---|---|
| Plataforma de cómputo | **Modal** (contenedores por envío, facturación por segundo, logs en streaming) | Recomendación, por confirmar |
| Mecanismo de envío | PR a un repo plantilla → merge → GitHub Action con `on: push` a `main` | Propuesto |
| Cola de merge (merge queue) | **No usar** | Decidido |
| GPU para la demo | A10G/L4 (2 por job) para desarrollo; H100 solo si se quiere lucir | Por confirmar |
| Aprobación | El merge manual del instructor es la puerta de aprobación | Propuesto |

### Por qué Modal y no RunPod

- Modal da la capa "enviar función y ver logs" casi gratis. RunPod renta máquinas (Pods con SSH/Jupyter) y habría que construir esa capa.
- RunPod es más barato por GPU-hora, pero los Pods se facturan desde que arrancan, no solo mientras corre el entrenamiento. Con pre-aprovisionamiento la diferencia real es de ~$10-20 para esta demo.
- RunPod sigue siendo válida si se quiere dar a cada participante un Pod con SSH/Jupyter. Para serverless, RunPod no conviene (H100 flex ~$4.55/h, más caro que Modal).

### Por qué no usar merge queue

- Las entregas viven en directorios separados (`submissions/<usuario>/`), así que no hay conflictos que una cola evite.
- La cola serializa por defecto: con ~3 min por job y 10 usuarios, el último esperaría ~30 min.
- El evento `on: push` sigue disparándose tras cada merge, pero cualquier check requerido necesitaría también `on: merge_group`.
- Hasta donde sé, merge queue requiere repo de organización; verificarlo.
- Alternativa para el cuello de botella del merge manual: auto-merge con una etiqueta (`approved`), o sin puerta de aprobación en un workshop cerrado, con límites de tiempo y gasto por ejecución.

## Flujo

1. Los participantes hacen fork del repo plantilla, agregan `submissions/<su-usuario-github>/train.py` y abren un PR.
2. El instructor revisa por encima y hace merge.
3. Un workflow en `push` a `main` detecta los directorios de `submissions/` modificados y lanza cada uno en Modal.
4. La salida estándar aparece en el log de Actions, y cada participante ve su propia corrida en la pestaña Actions.

Cada merge a `main` es un evento `push` distinto y genera su propia ejecución del workflow, así que cada participante tiene su propio log. Los logs solo se mezclan si un único push contiene varias entregas (por ejemplo, al hacer merge de una rama con muchas). En ese caso se puede dividir en un job que emita la lista validada de usuarios y un job con matriz que ejecute uno por usuario.

## Seguridad (importante)

- **No ejecutar entregas en `pull_request` ni `pull_request_target`.** Los forks no deben recibir el token de Modal. Ejecutar solo en `push` a `main`, después del merge del instructor.
- Los nombres de directorio son controlados por el atacante: nunca interpolarlos con `${{ }}` dentro de `run:`. Pasarlos por `env:` y validarlos con una regex estricta (`^[A-Za-z0-9-]+$`).
- Limitar cada corrida: `timeout-minutes` en el job y `timeout=` en la función de Modal. Evaluar bloquear la red saliente de la función (creo que Modal lo soporta, **verificar**).
- Si es posible, fijar un límite de gasto en el workspace de Modal.

## Workflow propuesto (punto de partida)

```yaml
name: run-submission
on:
  push:
    branches: [main]
    paths: ['submissions/**']
jobs:
  train:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }
      - run: pip install modal
      - name: Run changed submissions
        env:
          BEFORE: ${{ github.event.before }}
          MODAL_TOKEN_ID: ${{ secrets.MODAL_TOKEN_ID }}
          MODAL_TOKEN_SECRET: ${{ secrets.MODAL_TOKEN_SECRET }}
        run: |
          for u in $(git diff --name-only "$BEFORE" HEAD -- submissions | cut -d/ -f2 | sort -u); do
            [[ "$u" =~ ^[A-Za-z0-9-]+$ ]] || continue
            modal run runner.py --user "$u" --script "submissions/$u/train.py" 2>&1 | sed "s/^/[$u] /" &
          done
          wait
```

Notas: `github.event.before` puede ser todo ceros en el primer push o en un force-push; manejar ese caso. Revisar también que el `wait` propague fallos si se quiere que el job falle cuando falla una entrega.

## `runner.py` (app de Modal)

- Imagen preconstruida con `torch`, `fbgemm-gpu` y `torchrec` en versiones compatibles entre sí (para que nadie depure instalaciones en vivo ni se reconstruya la imagen por entrega).
- `local_entrypoint` que lee el texto del script indicado y lo pasa a una función remota.
- Función con `gpu="A10G:2"` (o la GPU elegida), `timeout=` corto, que escribe el script a disco y ejecuta `torchrun --nproc_per_node=2`.
- `DistributedModelParallel` de TorchRec solo necesita un único nodo con NCCL, así que no hace falta multinodo.

## `train.py` de ejemplo (para la plantilla)

- Debe terminar en ~2 minutos, determinista, con datos sintéticos o pequeños incluidos en la imagen.
- Pocas tablas de embeddings pequeñas pero shardeadas, para mostrar el planner de sharding, el all-to-all y el pipeline.
- Tamaño de batch: **no** aplicar la regla "batch ≤ 32". En recsys industrial se usan batches de miles a decenas de miles, porque amortizan el costo del all-to-all de los embeddings shardeados y los datos suelen verse una sola vez, lo que debilita el argumento de generalización de los mínimos agudos (esto último es razonamiento propio, no una cita). Elegir el batch para que se aprecie bien el comportamiento del sharding.
- Opcional: logging a W&B o TensorBoard con el nombre de corrida igual al usuario, para comparar curvas de pérdida en pantalla.

## Costos estimados (verificar precios antes de reservar)

Cifras de octubre de 2026 de trackers de terceros, no de las páginas oficiales. Conviene revisarlas de nuevo.

- Modal: H100 ≈ $3.95/h, A10 ≈ $1.10/h, L4 ≈ $0.80/h. Se asume que 2 GPUs facturan 2× (no confirmado).
- Caso base (10 usuarios, 2 GPUs, 20 min simultáneos, 6.7 GPU-h): L4 ≈ $5, A10 ≈ $7, H100 ≈ $26.
- Caso realista (10 usuarios × 3 jobs × 3 min): ≈ $2.4 (L4), $3.3 (A10), $12 (H100).
- Peor caso (50 usuarios envían, 20 min cada uno, 33 GPU-h): ≈ $27 (L4), $37 (A10), $132 (H100).
- RunPod Pods, 10 usuarios: H100 PCIe $2.89/h (≈ $19 solo demo, ≈ $35 con 15 min de pre-aprovisionamiento); A100 PCIe $1.39/h (≈ $9 y ≈ $17).
- Sumar unos pocos dólares para pruebas previas. Depurar en L4/A10 y hacer solo el ensayo final en la GPU de la demo.

## Riesgos y verificaciones pendientes

1. **Cuota de concurrencia de GPUs en Modal.** 10 usuarios activos necesitan ~20 GPUs a la vez. Revisar el límite del plan o solicitar aumento con anticipación, porque puede tardar días. Es el mayor riesgo para la ventana de 20 minutos.
2. Latencia merge → primera salida: estimada en 30-90 s (cola del runner + arranque del contenedor). No medida. Pedir a los participantes que envíen al inicio de la sesión.
3. Confirmar si el repo será de organización (necesario si se quisiera merge queue).
4. Confirmar si Modal permite bloquear red saliente por función y cómo se configura.
5. Confirmar que 2 GPUs en un contenedor de Modal facturan linealmente.
6. Si se opta por RunPod: capacidad de 20 H100 en una región al mismo tiempo no está garantizada; A100 PCIe es más fácil de conseguir y alcanza para la demo de sharding. Usar Secure Cloud y no detener Pods a mitad de la demo.

## Tareas para Claude Code

1. Crear la estructura del repo: `submissions/.gitkeep`, `runner.py`, `.github/workflows/run-submission.yml`, `submissions/_template/train.py`, `README.md` para participantes (cómo hacer fork, agregar su carpeta, abrir PR, dónde ver el log).
2. Implementar `runner.py` con la imagen de Modal fijada a versiones compatibles de torch/fbgemm-gpu/torchrec, y la función de 2 GPUs con `torchrun`.
3. Escribir el `train.py` de ejemplo (≈2 min, 2 GPUs, tablas shardeadas, datos sintéticos).
4. Implementar y endurecer el workflow (validación de nombres, manejo de `before` nulo, timeouts, propagación de errores).
5. Documentar la configuración de secrets (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) y el límite de gasto.
6. Probar el flujo completo con 2-3 entregas de prueba en una GPU barata antes del ensayo final.