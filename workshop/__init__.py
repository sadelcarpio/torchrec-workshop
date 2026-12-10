"""Lo que no es parte de la lección: datos, batches y evaluación. No se modifica en los PRs."""

from workshop.data import Data, load_data
from workshop.dist import log
from workshop.harness import evaluate, quiet_library_warnings, train_batches
from workshop.plan import print_plan

quiet_library_warnings()

__all__ = ["Data", "evaluate", "load_data", "log", "print_plan", "train_batches"]
