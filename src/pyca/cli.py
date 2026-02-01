"""PyCA command-line interface."""

from enum import Enum
from typing import Optional
import typer

app = typer.Typer(
    help="Python Cellular Automata - simulate and visualize 2D cellular automata",
)


class BackendChoice(str, Enum):
    opengl = "opengl"
    gl = "gl"
    matplotlib = "matplotlib"
    mpl = "mpl"
    qt = "qt"


class TransitionChoice(str, Enum):
    direct = "direct"
    delta = "delta"
    aging = "aging"


class SymmetryChoice(str, Enum):
    sum = "sum"
    symcount = "symcount"
    full = "full"
    generations = "generations"


@app.command()
def gol(
    size: Optional[int] = typer.Option(None, "-s", "--size", help="Grid size (square shortcut)"),
    width: int = typer.Option(200, "-w", "--width", help="Grid width"),
    height: int = typer.Option(200, "-h", "--height", help="Grid height"),
    density: float = typer.Option(0.3, "-d", "--density", help="Initial density"),
    backend: BackendChoice = typer.Option(BackendChoice.opengl, "-b", "--backend", help="Visualization backend"),
    scale: int = typer.Option(4, "-S", "--scale", help="Pixels per cell"),
    palette: str = typer.Option("default", "-p", "--palette", help="Color palette"),
    num_states: int = typer.Option(2, "-n", "--num-states", help="Number of states (GOL uses first 2)"),
    symmetry: SymmetryChoice = typer.Option(SymmetryChoice.sum, "--sym", "--symmetry", help="Rule type (sum, symcount, full)"),
    radius: int = typer.Option(1, "--radius", help="Neighborhood radius (1=3x3, 2=5x5, 3=7x7). Only for sum rules."),
    rule_editor: bool = typer.Option(False, "-e", "--rule-editor", help="Open rule editor"),
):
    """Run Conway's Game of Life (B3/S23 rule, extra states available for editing)."""
    from pyca.experiment import ExperimentConfig, run_experiment
    from pyca.ca import TransitionType

    grid_width = size if size else width
    grid_height = size if size else height

    config = ExperimentConfig(
        width=grid_width,
        height=grid_height,
        display_width=grid_width * scale,
        display_height=grid_height * scale,
        density=density,
        backend=backend.value,
        palette=palette,
        num_states=num_states,
        random_rules=False,
        transition=TransitionType.DIRECT,
        rule_editor=rule_editor,
        symmetry=symmetry.value,
        radius=radius,
    )
    run_experiment(config)


@app.command()
def run(
    size: Optional[int] = typer.Option(None, "-s", "--size", help="Grid size (square shortcut)"),
    width: int = typer.Option(100, "-w", "--width", help="Grid width"),
    height: int = typer.Option(100, "-h", "--height", help="Grid height"),
    density: float = typer.Option(0.2, "-d", "--density", help="Initial density"),
    backend: BackendChoice = typer.Option(BackendChoice.opengl, "-b", "--backend", help="Visualization backend"),
    scale: int = typer.Option(4, "-S", "--scale", help="Pixels per cell"),
    palette: str = typer.Option("default", "-p", "--palette", help="Color palette"),
    blur: float = typer.Option(0, "--blur", help="Blur sigma (0=off)"),
    columns: int = typer.Option(1, "-C", "--columns", help="Columns of CAs"),
    rows: int = typer.Option(1, "-R", "--rows", help="Rows of CAs"),
    num_states: int = typer.Option(2, "-n", "--num-states", help="Number of states"),
    random_rules: bool = typer.Option(False, "-r", "--random-rules", help="Use random rules"),
    transition: TransitionChoice = typer.Option(TransitionChoice.direct, "-t", "--transition", help="Transition type"),
    symmetry: SymmetryChoice = typer.Option(SymmetryChoice.sum, "--sym", "--symmetry", help="Rule type (sum, symcount, full)"),
    radius: int = typer.Option(1, "--radius", help="Neighborhood radius (1=3x3, 2=5x5, 3=7x7). Only for sum rules."),
    extra: Optional[str] = typer.Option(None, "-x", "--extra", help="Rule specification"),
    rule_editor: bool = typer.Option(False, "-e", "--rule-editor", help="Open rule editor"),
):
    """Explore CA rules interactively."""
    from pyca.experiment import ExperimentConfig, run_experiment
    from pyca.ca import TransitionType

    grid_width = size if size else width
    grid_height = size if size else height

    config = ExperimentConfig(
        width=grid_width,
        height=grid_height,
        display_width=grid_width * scale,
        display_height=grid_height * scale,
        density=density,
        backend=backend.value,
        palette=palette,
        blur=blur,
        columns=columns,
        rows=rows,
        num_states=num_states,
        random_rules=random_rules,
        transition=TransitionType[transition.value.upper()],
        symmetry=symmetry.value,
        radius=radius,
        extra=extra,
        rule_editor=rule_editor,
    )
    run_experiment(config)


@app.command()
def gen(
    rule_name: Optional[str] = typer.Argument(None, help="Rule name (omit to list all rules)"),
    size: Optional[int] = typer.Option(None, "-s", "--size", help="Grid size (square shortcut)"),
    width: int = typer.Option(200, "-w", "--width", help="Grid width"),
    height: int = typer.Option(200, "-h", "--height", help="Grid height"),
    density: float = typer.Option(0.3, "-d", "--density", help="Initial density"),
    backend: BackendChoice = typer.Option(BackendChoice.opengl, "-b", "--backend", help="Visualization backend"),
    scale: int = typer.Option(4, "-S", "--scale", help="Pixels per cell"),
    palette: str = typer.Option("fire", "-p", "--palette", help="Color palette"),
    rule_editor: bool = typer.Option(False, "-e", "--rule-editor", help="Open rule editor"),
):
    """Run a Generations rule (multi-state with decay).

    Examples:
        pyca gen                # List all available rules
        pyca gen brain          # Brian's Brain
        pyca gen starwars       # Star Wars
        pyca gen transers -p fire
    """
    from pyca.ca import GENERATIONS_RULES, make_generations_rule, TransitionType
    from pyca.experiment import ExperimentConfig, run_experiment

    def list_rules():
        """Print all available rules grouped by state count."""
        from collections import defaultdict
        by_states = defaultdict(list)
        for name, (birth, survival, states) in GENERATIONS_RULES.items():
            by_states[states].append((name, birth, survival))

        print("Available Generations rules:\n")
        for states in sorted(by_states.keys()):
            print(f"  {states}-state:")
            for name, birth, survival in sorted(by_states[states]):
                b_str = ",".join(map(str, birth)) if birth else "-"
                s_str = ",".join(map(str, survival)) if survival else "-"
                print(f"    {name:20} B{b_str}/S{s_str}")
            print()

    if rule_name is None:
        list_rules()
        raise typer.Exit(0)

    rule_name = rule_name.lower()
    if rule_name not in GENERATIONS_RULES:
        print(f"Unknown rule: {rule_name}\n")
        list_rules()
        raise typer.Exit(1)

    birth, survival, num_states = GENERATIONS_RULES[rule_name]
    _, rule_data = make_generations_rule(birth, survival, num_states=num_states)

    grid_width = size if size else width
    grid_height = size if size else height

    # Pass rule via extra in format: (num_states, rule_type, rule_data)
    extra = repr((num_states, "GENERATIONS", rule_data))

    config = ExperimentConfig(
        width=grid_width,
        height=grid_height,
        display_width=grid_width * scale,
        display_height=grid_height * scale,
        density=density,
        backend=backend.value,
        palette=palette,
        num_states=num_states,
        random_rules=False,
        transition=TransitionType.DIRECT,
        symmetry="generations",
        extra=extra,
        rule_editor=rule_editor,
    )
    run_experiment(config)


def cli():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    cli()
