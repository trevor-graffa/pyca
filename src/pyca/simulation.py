"""Base class for all simulations."""

from abc import ABC, abstractmethod


class Simulation(ABC):
    """Base class for simulations (CAs, agent-based models, etc.)."""

    @property
    @abstractmethod
    def array(self):
        """The simulation's current state as an array."""
        pass

    @abstractmethod
    def step(self):
        """Advance the simulation by one step."""
        pass
