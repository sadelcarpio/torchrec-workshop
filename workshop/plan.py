"""Muestra el plan de sharding que eligieron el planner y DMP."""

from torchrec import EmbeddingBagConfig
from torchrec.distributed import DistributedModelParallel

from workshop.dist import log


def print_plan(model: DistributedModelParallel, tables: list[EmbeddingBagConfig]) -> None:
    """Una fila por tabla: tamaño, tipo de sharding y en qué GPUs quedó."""
    sizes = {t.name: (t.num_embeddings, t.embedding_dim) for t in tables}
    log("\nplan de sharding:")
    log(f"  {'tabla':<16}{'filas':>11}{'MB (fp32)':>11}  {'tipo':<14}ranks")
    for params in model.plan.plan.values():
        for name, ps in params.items():
            rows, dim = sizes.get(name, (0, 0))
            log(f"  {name:<16}{rows:>11,}{rows * dim * 4 / 2**20:>11,.1f}  {ps.sharding_type:<14}{ps.ranks}")
    log("")
