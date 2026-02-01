"""Shared image classes for visualization backends."""

from abc import ABC, abstractmethod
from .framecounter import FrameCounter


class AnimatedImage(ABC):
    """Base class for animated visualization images."""

    def __init__(self, backend, display_width, display_height):
        self._backend = backend
        self._display_width = display_width
        self._display_height = display_height
        self._frame_counter = FrameCounter(lambda fps: print(f"FPS: {fps:.1f}"))
        self.setup()

    @property
    def backend(self):
        return self._backend

    @property
    def display_width(self):
        return self._display_width

    @property
    def display_height(self):
        return self._display_height

    @property
    def frame_counter(self):
        return self._frame_counter

    @abstractmethod
    def setup(self):
        """Initialize the image. Called at end of __init__."""
        pass

    @abstractmethod
    def draw(self):
        """Draw the image."""
        pass

    @abstractmethod
    def refresh(self):
        """Refresh the display with updated data."""
        pass

    @abstractmethod
    def animate(self):
        """Start animating the image."""
        pass

    def handle_mouse_press(self, x, y):
        """Handle mouse press at display coordinates (x, y). Override in subclasses."""
        pass


class SharedImage(AnimatedImage):
    """Animated image for a single CA."""

    def __init__(self, backend, display_width, display_height, win):
        self._win = win
        super().__init__(backend, display_width, display_height)

    @property
    def win(self):
        return self._win

    def handle_mouse_press(self, x, y):
        """Convert display coords to CA coords and forward to window."""
        if not hasattr(self._win, "on_mouse_press"):
            return
        arr = self._win.array
        ca_x = int(x * arr.shape[1] / self.display_width)
        ca_y = int(y * arr.shape[0] / self.display_height)
        print(f"Mouse pressed at CA coords ({ca_x}, {ca_y})")
        self._win.on_mouse_press(ca_x, ca_y)


class MultiSharedImage(AnimatedImage):
    """Animated image for a grid of CAs."""

    def __init__(self, backend, display_width, display_height, wins):
        self._wins = wins
        super().__init__(backend, display_width, display_height)

    @property
    def wins(self):
        return self._wins

    def handle_mouse_press(self, x, y):
        """Determine which CA was clicked and forward the event."""
        nrows = len(self._wins)
        ncols = len(self._wins[0]) if nrows > 0 else 0
        if nrows == 0 or ncols == 0:
            return

        cell_w = self.display_width / ncols
        cell_h = self.display_height / nrows
        col = min(int(x / cell_w), ncols - 1)
        row = min(int(y / cell_h), nrows - 1)

        win = self._wins[row][col]
        if not hasattr(win, "on_mouse_press"):
            return

        local_x = x - col * cell_w
        local_y = y - row * cell_h
        arr = win.array
        ca_x = int(local_x * arr.shape[1] / cell_w)
        ca_y = int(local_y * arr.shape[0] / cell_h)
        print(f"Mouse pressed on grid[{row}][{col}] at CA coords ({ca_x}, {ca_y})")
        win.on_mouse_press(ca_x, ca_y)
