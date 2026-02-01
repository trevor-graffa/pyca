"""Base class for visualization backends."""

from abc import ABC, abstractmethod


class Backend(ABC):
    """Abstract base class for visualization backends."""

    def __init__(self):
        self.view = None
        self._palette = "default"
        self._blur = 0
        self.setup()

    def set_palette(self, palette):
        """Set the color palette for visualization."""
        self._palette = palette

    def set_blur(self, blur_sigma):
        """Set blur sigma for display (0=off)."""
        self._blur = blur_sigma

    @abstractmethod
    def setup(self):
        """Initialize the backend."""
        pass

    @abstractmethod
    def create_shared_image(self, win, width=None, height=None):
        """Create a shared image for a single CA."""
        pass

    def create_multi_shared_image(self, wins, width=None, height=None):
        """Create a shared image for multiple CAs. Optional."""
        raise NotImplementedError("Multi-CA display not supported by this backend")

    @abstractmethod
    def show(self):
        """Display the visualization window."""
        pass
