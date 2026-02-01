"""Window classes for GUI visualization."""


class SimulationWindow:
    """Wrapper that provides animation interface for a simulation."""

    def __init__(self, sim):
        self._sim = sim

    @property
    def sim(self):
        return self._sim

    @property
    def array(self):
        return self._sim.array

    @property
    def num_states(self):
        """Number of states in the CA (for colormap)."""
        return self._sim.rule.num_states

    def step(self):
        self._sim.step()

    def on_mouse_press(self, x, y):
        print(f"You pressed at {x}, {y} on {self}")

    def on_keypress(self, key):
        print(f"You pressed key {key} on {self}")
