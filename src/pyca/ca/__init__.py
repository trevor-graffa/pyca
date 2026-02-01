"""Cellular automata engine."""

from .ca2d import CA2D
from .rule2d import (
    Rule,
    SumRule,
    SymCountRule,
    FullRule,
    GenerationsRule,
    TransitionType,
    make_generations_rule,
    make_generations_sum_rule,
    GENERATIONS_RULES,
    GENERATIONS_SUM_RULES,
)

__all__ = [
    "CA2D",
    "Rule",
    "SumRule",
    "SymCountRule",
    "FullRule",
    "GenerationsRule",
    "TransitionType",
    "make_generations_rule",
    "make_generations_sum_rule",
    "GENERATIONS_RULES",
    "GENERATIONS_SUM_RULES",
]
