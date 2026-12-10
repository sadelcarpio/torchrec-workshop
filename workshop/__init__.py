"""Infraestructura fija del workshop (datos, split, loop, evaluación). No se modifica en los PRs."""

from workshop.data import Data
from workshop.dist import log
from workshop.harness import Recipe, TrainConfig, run
from workshop.plan import print_plan

__all__ = ["Data", "Recipe", "TrainConfig", "log", "print_plan", "run"]
