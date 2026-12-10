"""App de Modal del workshop: corre el `train.py` de un participante.

    modal run --name train-<usuario> runner.py --user <usuario> --script submissions/<usuario>/train.py   # una entrega
    modal run runner.py::prepare_data --version 1k   # una vez: descarga KuaiRand al Volume
    modal run runner.py::smoke           # chequeo: 2 GPUs visibles, NCCL y torchrec importan

El script declara arriba cuántas GPUs usa y qué datos lee (se leen como texto, sin ejecutarlo):
    GPUS = 1      # 1 -> `python train.py`; 2 -> `torchrun --nproc_per_node=2 train.py`
    DATA = "pure" # "pure" o "1k"

Variables de entorno (en la máquina que llama a `modal run`, no en el contenedor):
    WORKSHOP_GPU       tipo de GPU (por defecto A10G). Ej.: L4, A10G, A100, H100.
    WORKSHOP_TIMEOUT   segundos máximos por corrida (por defecto 600).
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import modal

GPU = os.environ.get("WORKSHOP_GPU", "A10G")
TIMEOUT = int(os.environ.get("WORKSHOP_TIMEOUT", "600"))
MAX_SCRIPT_BYTES = 200_000
DATA_DIR = "/data"
GPUS_LINE = re.compile(r"^GPUS\s*=\s*([12])\s*(#.*)?$", re.MULTILINE)
DATA_LINE = re.compile(r"""^DATA\s*=\s*["'](pure|1k)["']\s*(#.*)?$""", re.MULTILINE)

# Versiones compatibles entre sí: fbgemm-gpu 1.9 se compila contra torch 2.14 (tabla
# _fbgemm_torch_compat_table de fbgemm_gpu) y torchrec 1.9.2 usa fbgemm-gpu 1.9. Las tres
# ruedas salen del índice cu130 de PyTorch. Si se cambia una, cambiar las tres.
TORCH = "torch==2.14.1"
FBGEMM = "fbgemm-gpu==1.9.0"
TORCHREC = "torchrec==1.9.2"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        TORCH,
        FBGEMM,
        TORCHREC,
        "numpy==2.5.5",
        "pandas==3.1.2",
        "pyarrow==26.0.1",
        index_url="https://download.pytorch.org/whl/cu130",
        extra_index_url="https://pypi.org/simple",
        extra_options="--index-strategy unsafe-best-match",
    )
    # PYTHONPATH: los procesos de torchrun también tienen que encontrar el paquete `workshop`.
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/root"})
    .add_local_python_source("workshop")
)

app = modal.App("torchrec-workshop", image=image)
data_volume = modal.Volume.from_name("torchrec-workshop-data", create_if_missing=True)


# Sin red (block_network) no hay DNS: con --standalone los procesos buscan al coordinador por el
# nombre del host ("modal") y se quedan reintentando. Se fija 127.0.0.1 y NCCL usa loopback.
def torchrun(gpus: int) -> list[str]:
    return ["torchrun", "--nnodes=1", f"--nproc_per_node={gpus}", "--master_addr=127.0.0.1", "--master_port=29500"]

LOOPBACK_ENV = {"NCCL_SOCKET_IFNAME": "lo", "GLOO_SOCKET_IFNAME": "lo"}


@app.function(
    gpu=f"{GPU}:2",  # se ajusta por corrida con with_options según GPUS del script
    cpu=8,
    memory=32 * 1024,
    timeout=TIMEOUT,
    # Los participantes solo leen los datos: nadie puede romperlos para los demás.
    volumes={DATA_DIR: data_volume.read_only()},
    # Sin red saliente: el código del participante no puede exfiltrar nada ni descargar.
    # torchrun/NCCL entre las GPUs del contenedor usan loopback y memoria compartida.
    block_network=True,
    retries=0,
)
def train(script: str, user: str, gpus: int, data: str) -> None:
    workdir = Path("/tmp/run")
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "train.py").write_text(script)
    names = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    print(f"[runner] usuario={user} gpus={gpus} ({names.stdout.strip().replace(chr(10), ', ')}) datos={data}", flush=True)
    env = {**os.environ, **LOOPBACK_ENV, "DATA_DIR": f"{DATA_DIR}/kuairand-{data}"}
    cmd = ["python", "train.py"] if gpus == 1 else [*torchrun(gpus), "train.py"]
    result = subprocess.run(cmd, cwd=workdir, env=env, stdout=sys.stdout, stderr=sys.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"train.py terminó con código {result.returncode}")


@app.function(volumes={DATA_DIR: data_volume}, cpu=4, memory=32 * 1024, timeout=3600)
def prepare_data(version: str = "1k") -> None:
    """Descarga KuaiRand desde Zenodo y escribe /data/kuairand-<version> en el Volume."""
    from workshop.prepare_data import main as prepare

    prepare(["--version", version, "--out", f"{DATA_DIR}/kuairand-{version}"])
    data_volume.commit()


@app.function(gpu=f"{GPU}:2", volumes={DATA_DIR: data_volume.read_only()}, block_network=True, timeout=300)
def smoke() -> None:
    """Corre una suma all-reduce entre las GPUs y lista los datos."""
    script = (
        "import os, torch, torch.distributed as dist, torchrec, fbgemm_gpu, workshop\n"
        "dist.init_process_group('nccl'); r = dist.get_rank()\n"
        "torch.cuda.set_device(int(os.environ['LOCAL_RANK']))\n"
        "x = torch.ones(1, device='cuda') * (r + 1); dist.all_reduce(x)\n"
        "print(f'rank {r}: {torch.cuda.get_device_name()} all_reduce={x.item()} "
        "torch={torch.__version__} fbgemm={fbgemm_gpu.__version__}', flush=True)\n"
        "dist.destroy_process_group()\n"
    )
    Path("/tmp/smoke.py").write_text(script)
    subprocess.run([*torchrun(2), "/tmp/smoke.py"], env={**os.environ, **LOOPBACK_ENV}, check=True)
    subprocess.run(["ls", "-la", f"{DATA_DIR}/kuairand-pure", f"{DATA_DIR}/kuairand-1k"], check=True)


@app.local_entrypoint()
def main(user: str, script: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9-]+", user):
        raise SystemExit(f"usuario inválido: {user!r}")
    path = Path(script)
    if path.stat().st_size > MAX_SCRIPT_BYTES:
        raise SystemExit(f"{script} pesa más de {MAX_SCRIPT_BYTES} bytes")
    text = path.read_text()
    gpus, data = GPUS_LINE.search(text), DATA_LINE.search(text)
    if not gpus or not data:
        raise SystemExit(f'{script} tiene que declarar GPUS = 1 o 2 y DATA = "pure" o "1k" (ver ejemplos/)')
    n = int(gpus.group(1))
    app.set_tags({"user": user})  # para filtrar: modal billing report --tag-names user
    train.with_options(gpu=f"{GPU}:{n}").remote(text, user, n, data.group(1))
