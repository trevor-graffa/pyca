"""2D cellular automata engine."""

import logging
import numpy as np
from numpy.random import rand

from .rule2d import Rule, SumRule, SymCountRule, TransitionType
from pyca.simulation import Simulation

logger = logging.getLogger(__name__)


class CA2D(Simulation):
    """2D Cellular Automaton."""

    def __init__(self, width, height, density, rule):
        """
        Create a 2D cellular automaton.

        Args:
            width: Grid width
            height: Grid height
            density: Initial density of live cells
            rule: Rule object (SumRule or SymCountRule)
        """
        self.rule = rule
        self.density = density
        self._array = self._new_array(height, width)

        # Bind the rule's pre-selected iterate function directly
        # This skips two levels of indirection: rule.iterate -> rule._iterate_fn
        iterate_fn = rule._iterate_fn
        arr = self._array
        rowconv = self.rowconv
        colconv = self.colconv
        self._iterate = lambda: iterate_fn(arr, rowconv, colconv)

        logger.info(f"CA2D: {width}x{height}, {rule.__class__.__name__}, "
                    f"states={rule.num_states}, transition={rule.transition.name}")

    @property
    def array(self):
        return self._array

    @property
    def height(self):
        return self._array.shape[0]

    @property
    def width(self):
        return self._array.shape[1]

    def step(self):
        """Advance CA by one step."""
        self._iterate()

    def _new_array(self, rows, columns):
        """Create initial random state."""
        num_states = self.rule.num_states
        transition = self.rule.transition
        if transition in (TransitionType.DELTA, TransitionType.AGING):
            buf = (rand(rows, columns) * num_states).astype(np.uint8)
        else:
            buf = (rand(rows, columns) <= self.density).astype(np.uint8)
        self.rowconv = np.zeros(buf.shape, dtype=np.uint32)
        self.colconv = self.rowconv.copy()
        return buf
