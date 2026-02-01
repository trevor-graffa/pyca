"""Matplotlib-based visualization backend for cellular automata."""

import logging
import platform

from .sharedimage import SharedImage
from .backend import Backend
from pyca.visualization import get_matplotlib_colormap, blur_and_normalize

logger = logging.getLogger(__name__)


class MatplotlibSharedImage(SharedImage):
    """Matplotlib-based shared image implementation."""

    @property
    def array(self):
        return self.win.array

    def setup(self):
        dpi = 80
        self._fig = self.backend.mpl.pyplot.figure(
            dpi=dpi, figsize=(self.display_width / dpi, self.display_height / dpi)
        )
        self.backend.mpl.pyplot.axis("off")
        self.backend.mpl.pyplot.subplots_adjust(
            left=0.0, right=1.0, top=1.0, bottom=0.0
        )

        self._num_states = getattr(self.win, "num_states", 5)
        self._blur = getattr(self.backend, "_blur", 0)
        palette = getattr(self.backend, "_palette", "default")
        cmap = get_matplotlib_colormap(self._num_states, palette=palette)

        display_arr = self._get_display_array()
        self._image = self.backend.mpl.pyplot.imshow(
            display_arr, cmap=cmap, aspect="auto", vmin=0, vmax=self._num_states - 1
        )

    def _get_display_array(self):
        """Get array for display, with optional blur."""
        if self._blur > 0:
            return blur_and_normalize(self.array, self._blur, self._num_states)
        return self.array

    def draw(self):
        self._image.set_array(self._get_display_array())

    def refresh(self):
        self._image.set_array(self._get_display_array())

    def animate(self):
        # Ensure image exists
        if not hasattr(self, "_image"):
            self.draw()

        def update_frame(*args):
            self.win.step()
            self.refresh()
            self.frame_counter.new_frame()
            return (self._image,)

        self._animation = self.backend.mpl.animation.FuncAnimation(
            self._fig, update_frame, interval=20, blit=True
        )

        def on_press(event):
            logger.info(
                f"Mouse pressed: button={event.button} x={event.xdata} y={event.ydata}"
            )

        self._fig.canvas.mpl_connect("button_press_event", on_press)
        logger.info(
            f"Using matplotlib backend: {self.backend.mpl.pyplot.get_backend()}"
        )


class Matplotlib(Backend):
    """Matplotlib visualization backend."""

    def setup(self):
        import matplotlib

        # Check if backend was already set (e.g., for rule editor compatibility)
        current_backend = matplotlib.get_backend()
        if current_backend and current_backend != "agg":
            logger.debug(f"Using pre-configured matplotlib backend: {current_backend}")
        else:
            # Try backends in order of preference
            if platform.system() == "Darwin":
                backends_to_try = ["macosx", "TkAgg", "Agg"]
            else:
                backends_to_try = ["TkAgg", "QtAgg", "Agg"]

            for backend_name in backends_to_try:
                try:
                    matplotlib.use(backend_name)
                    import matplotlib.pyplot as plt

                    plt.figure()
                    plt.close()
                    logger.debug(f"Using matplotlib backend: {backend_name}")
                    break
                except ImportError:
                    continue

        self.mpl = matplotlib
        # Import submodules to ensure they're available
        import matplotlib.colors
        import matplotlib.pyplot
        import matplotlib.animation

    def create_shared_image(self, win, width=None, height=None):
        if width is None:
            width = win.shape[1]
        if height is None:
            height = win.shape[0]
        return MatplotlibSharedImage(self, width, height, win)

    def show(self):
        self.mpl.pyplot.show()
