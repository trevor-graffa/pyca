"""Experiment mode for exploring cellular automata rules."""

import ast
from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.random import rand, randint
from scipy.stats import norm


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run."""
    width: int = 100
    height: int = 100
    density: float = 0.2
    display_width: int = 400
    display_height: int = 400
    columns: int = 1
    rows: int = 1
    num_states: int = 2
    random_rules: bool = False
    extra: Optional[str] = None
    backend: str = "opengl"
    palette: str = "default"
    blur: float = 0
    rule_editor: bool = False
    transition: "TransitionType" = None
    symmetry: str = "sum"  # "sum" or "symcount"
    radius: int = 1

    def __post_init__(self):
        from pyca.ca import TransitionType
        if self.transition is None:
            self.transition = TransitionType.DIRECT


def _create_rule(config: ExperimentConfig):
    """Create the appropriate rule type based on config."""
    from pyca.ca import SumRule, SymCountRule, FullRule, GenerationsRule

    if config.symmetry == "sum":
        return SumRule(
            num_states=config.num_states,
            transition=config.transition,
            radius=config.radius
        )
    elif config.symmetry == "symcount":
        return SymCountRule(
            num_states=config.num_states,
            transition=config.transition
        )
    elif config.symmetry == "generations":
        return GenerationsRule(
            num_states=config.num_states,
            transition=config.transition
        )
    else:  # "full"
        return FullRule(
            num_states=config.num_states,
            transition=config.transition
        )


def _init_gol_rule(rule):
    """Initialize rule data with GOL behavior (B3/S23)."""
    from pyca.ca import Rule

    for idx, counts in enumerate(rule.counts):
        center = counts[-1]

        if rule.symtype == Rule.SUM:
            neighbor_sum = counts[0]
        else:
            neighbor_sum = sum(i * counts[i] for i in range(rule.num_states))

        if center == 0:
            rule.rule_data[idx] = 1 if neighbor_sum == 3 else 0
        elif center == 1:
            rule.rule_data[idx] = 1 if neighbor_sum in (2, 3) else 0
        else:
            rule.rule_data[idx] = center


def run_experiment(config: ExperimentConfig):
    """Run a CA experiment with the given configuration."""
    from pyca.ca import CA2D, TransitionType
    from pyca.gui import backend as backend_module

    COLS = config.columns
    ROWS = config.rows
    is_opengl = config.backend in ("opengl", "gl")
    SPLIT = (ROWS > 1 or COLS > 1) and is_opengl

    be = _get_backend(config.backend, config.palette, config.blur)

    wins = []
    extra = config.extra
    num_states = config.num_states
    rule_data_from_extra = None

    if extra is not None and not config.random_rules:
        num_states, rule_type, rule_data_from_extra = ast.literal_eval(extra)
        print(num_states, rule_type, rule_data_from_extra)

    # Create a template rule for the controller
    template_rule = _create_rule(config)
    controller = ExperimentController(num_states, template_rule, config)

    for row in range(ROWS):
        wins.append([])
        for col in range(COLS):
            rule = _create_rule(config)

            if config.random_rules:
                if config.transition in (TransitionType.AGING, TransitionType.DELTA):
                    max_state = num_states - 1
                    for idx, count in enumerate(rule.counts):
                        center = count[-1]
                        if center == 0 or center == max_state:
                            rule.rule_data[idx] = randint(2)
                        else:
                            rule.rule_data[idx] = randint(3)
                else:
                    pvec = controller.get_pvec()
                    rule.rule_data[:] = controller.sample(pvec)
            else:
                if extra is None:
                    _init_gol_rule(rule)
                else:
                    rule.rule_data[:] = rule_data_from_extra

            rule.sync()  # Expand rule_data to internal lookup
            ca = CA2D(config.width, config.height, config.density, rule)
            win = controller.add_window(ca)

    images = []
    for row in range(ROWS):
        for col in range(COLS):
            win = controller.windows[row * COLS + col]
            if not SPLIT:
                img = be.create_shared_image(win, config.display_width, config.display_height)
                images.append(img)
            else:
                wins[row].append(win)

    if SPLIT:
        img = be.create_multi_shared_image(wins, config.display_width, config.display_height)
        images.append(img)

    if config.rule_editor:
        first_win = controller.windows[0] if controller.windows else None
        controller.setup_rule_editor(first_win.rule.rule_data, be)
        controller.rule_editor.wait_ready()

    for img in images:
        img.animate()

    be.show()


def _get_backend(backend_name: str, palette: str = "default", blur: float = 0):
    """Create and configure a visualization backend."""
    backend_name = backend_name.lower()
    be = None

    if backend_name in ("opengl", "gl"):
        from pyca.gui.backend import OpenGL

        if OpenGL is None:
            print("OpenGL not available. Install with: pip install PyOpenGL PyOpenGL-accelerate")
            print("Falling back to matplotlib...")
            backend_name = "mpl"
        else:
            be = OpenGL()
            print("Using OpenGL backend (Space=pause, Q/ESC=quit)")

    if backend_name == "qt":
        import matplotlib
        matplotlib.use("QtAgg")
        from pyca.gui.backend import Matplotlib
        be = Matplotlib()
        print("Using Matplotlib/Qt backend (close window to quit)")

    if backend_name in ("matplotlib", "mpl"):
        from pyca.gui.backend import Matplotlib
        be = Matplotlib()
        print("Using Matplotlib backend (close window to quit)")

    be.set_palette(palette)
    be.set_blur(blur)
    return be


class ExperimentController:
    """Manages shared state for a group of interactive CA windows."""

    def __init__(self, num_states, template_rule, config: ExperimentConfig):
        self.template_rule = template_rule
        self.config = config
        self.windows = []
        self.decay = 0.98
        self.undecay = 1
        self.a = np.array([[25.0] * len(template_rule)] * num_states)
        self.b = np.array([[25.0] * len(template_rule)] * num_states)
        self.rule_editor = None
        self._shared_rule_data = None
        self._should_quit = False

        if config.extra:
            try:
                val = ast.literal_eval(config.extra)
                if isinstance(val, list):
                    for i in range(len(val) // 3):
                        self.a[val[3 * i]] *= val[3 * i + 1]
                        self.b[val[3 * i]] *= val[3 * i + 2]
            except (ValueError, SyntaxError, IndexError):
                pass

    def add_window(self, ca):
        win = InteractiveCA(self, ca)
        self.windows.append(win)
        return win

    def setup_rule_editor(self, rule_data, backend):
        from pyca.ca import CA2D
        from pyca.gui import RuleEditorProcess

        self._backend = backend

        def on_refill():
            for win in self.windows:
                shape = win.array.shape
                win.array[:] = randint(self.config.num_states, size=shape)

        def on_spawn(new_rule_data):
            rule = _create_rule(self.config)
            rule.rule_data[:] = new_rule_data
            rule.sync()
            ca = CA2D(self.config.width, self.config.height, self.config.density, rule)
            win = self.add_window(ca)
            img = self._backend.create_shared_image(
                win, self.config.display_width, self.config.display_height
            )
            img.animate()

        self.rule_editor = RuleEditorProcess(
            self.template_rule, rule_data, self.config.num_states,
            on_refill=on_refill, on_spawn=on_spawn,
            transition=self.config.transition,
            palette=self.config.palette
        )
        self._shared_rule_data = self.rule_editor.rule_data

    def get_pdvec(self):
        mu = self.a / (self.a + self.b)
        var = self.a * self.b / ((self.a + self.b) ** 2 * (self.a + self.b + 1))
        vsum = sum(np.sqrt(var))
        pvec = [None] * self.config.num_states
        for i in range(self.config.num_states):
            mu_other = sum(np.delete(mu, i, 0))
            pvec[i] = norm.cdf((mu[i] - mu_other) / vsum)
        pvecnorm = sum(pvec)
        pvec = pvec / pvecnorm
        return pvec

    def get_pvec(self, pdvec=None):
        if pdvec is None:
            pvec = self.get_pdvec()
        else:
            pvec = pdvec
        for i in range(1, self.config.num_states - 1):
            pvec[i] = pvec[i] + pvec[i - 1]
        pvec[-1] = 1
        return pvec

    def sample(self, pvec):
        choice = np.zeros(pvec.shape[1], dtype=np.int8) - 1
        rvec = rand(pvec.shape[1])
        for i in range(self.config.num_states):
            compare = ((choice >= 0) + (rvec > pvec[i])).astype(np.int8)
            choice = choice * compare + (1 - compare) * i
        return choice


class InteractiveCA:
    """Interactive CA window with mouse handling."""

    def __init__(self, controller, ca):
        from pyca.gui import SimulationWindow
        self._sim_window = SimulationWindow(ca)
        self.controller = controller
        self.ca = ca
        self._frame_count = 0

    @property
    def rule(self):
        return self.ca.rule

    @property
    def array(self):
        return self._sim_window.array

    @property
    def num_states(self):
        return self._sim_window.num_states

    def step(self):
        self._sim_window.step()
        self._frame_count += 1
        ctrl = self.controller
        if ctrl.rule_editor:
            if ctrl.rule_editor.is_open():
                should_quit = ctrl.rule_editor.poll_commands()
                if should_quit:
                    ctrl._should_quit = True
                    ctrl.rule_editor.close()
                    return

                # Sync rule changes from shared memory to CA's rule
                if ctrl._shared_rule_data is not None:
                    self.rule.rule_data[:] = ctrl._shared_rule_data
                    self.rule.sync()

                # Update usage heat map
                if self._frame_count % 3 == 0:
                    from pyca.gui import count_usage
                    usage = count_usage(self.ca.colconv, self.rule)
                    ctrl.rule_editor.update_usage(usage)
            elif not ctrl._should_quit:
                ctrl._should_quit = True
                ctrl.rule_editor.close()

    def on_mouse_press(self, x, y):
        ctrl = self.controller

        for win in ctrl.windows:
            shape = self.array.shape
            win.array[:] = randint(ctrl.config.num_states, size=shape)

        if not ctrl.config.random_rules:
            return

        for win in ctrl.windows:
            if win != self:
                for i, val in enumerate(win.rule.rule_data):
                    ctrl.b[val][i] += 1
            else:
                for i, val in enumerate(win.rule.rule_data):
                    ctrl.a[val][i] += 1

        pdvec = ctrl.get_pdvec()

        def normalize(pvec):
            return pvec / sum(pvec)

        pow_val = 0.5
        for win in ctrl.windows:
            if win == self:
                print("Selected rule:")
                print(str((ctrl.config.num_states, win.rule.symtype, win.rule.rule_data.tolist())))
            else:
                win.rule.rule_data[:] = ctrl.sample(ctrl.get_pvec(normalize(np.power(pdvec, pow_val))))
                pow_val += 0.25

        ctrl.a *= ctrl.decay
        ctrl.b *= ctrl.decay
        ctrl.decay = ctrl.decay**ctrl.undecay

    def handle_mouse_press(self, x, y):
        self.on_mouse_press(x, y)
