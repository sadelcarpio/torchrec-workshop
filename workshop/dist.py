import torch.distributed as dist


def log(*args) -> None:
    """print() solo desde el rank 0, para que el log no salga repetido por cada GPU."""
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, flush=True)
