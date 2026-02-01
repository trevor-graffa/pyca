"""Shared colormap definitions for all visualization backends."""

import numpy as np

__all__ = [
    "create_colormap",
    "get_matplotlib_colormap",
    "DEFAULT_COLORS",
    "PALETTES",
    "create_gradient",
    "blur_and_normalize",
]


def blur_and_normalize(arr, sigma, num_states):
    """Apply Gaussian blur and normalize to full range.

    Args:
        arr: 2D numpy array of cell states
        sigma: Gaussian blur sigma (0 = no blur)
        num_states: Number of states for normalization

    Returns:
        Blurred and normalized array (float, 0 to num_states-1)
    """
    from scipy.ndimage import gaussian_filter

    if sigma <= 0:
        return arr.astype(np.float32)

    # Apply Gaussian blur
    blurred = gaussian_filter(arr.astype(np.float32), sigma=sigma, mode='wrap')

    # Normalize to 0 to num_states-1 range
    min_val = blurred.min()
    max_val = blurred.max()

    if max_val > min_val:
        normalized = (blurred - min_val) / (max_val - min_val) * (num_states - 1)
    else:
        normalized = blurred

    return normalized

# Standard colors shared across all backends
DEFAULT_COLORS = [
    (0.0, 0.0, 0.0),  # 0: Black (dead)
    (1.0, 1.0, 1.0),  # 1: White (alive)
    (1.0, 0.0, 0.0),  # 2: Red
    (0.0, 1.0, 0.0),  # 3: Green
    (0.0, 0.0, 1.0),  # 4: Blue
]

# Gradient palette definitions: (start_color, end_color)
PALETTES = {
    "default": None,  # Use DEFAULT_COLORS
    "heat": ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),  # Black to Red
    "fire": ((0.0, 0.0, 0.0), (1.0, 0.5, 0.0)),  # Black to Orange
    "cool": ((0.0, 0.0, 0.0), (0.0, 0.5, 1.0)),  # Black to Blue
    "green": ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),  # Black to Green
    "purple": ((0.0, 0.0, 0.0), (0.8, 0.0, 1.0)),  # Black to Purple
    "gray": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),  # Black to White
}


def create_gradient(num_colors, start_color, end_color):
    """Create a gradient colormap from start to end color.

    Args:
        num_colors: Number of colors in gradient
        start_color: RGB tuple (0-1) for first color
        end_color: RGB tuple (0-1) for last color

    Returns:
        List of RGB tuples
    """
    colors = []
    for i in range(num_colors):
        t = i / max(num_colors - 1, 1)
        r = start_color[0] + t * (end_color[0] - start_color[0])
        g = start_color[1] + t * (end_color[1] - start_color[1])
        b = start_color[2] + t * (end_color[2] - start_color[2])
        colors.append((r, g, b))
    return colors


def create_colormap(num_colors=256, seed=None, palette="default"):
    """Create a colormap array for mapping cell states to RGB colors.

    Args:
        num_colors: Total number of colors (default 256)
        seed: Random seed for reproducible random colors beyond the first 5
        palette: Palette name ("default", "heat", "fire", "cool", "green", "purple", "gray")

    Returns:
        numpy array of shape (num_colors, 3) with float32 RGB values 0-1
    """
    cmap = np.zeros((num_colors, 3), dtype=np.float32)

    if palette != "default" and palette in PALETTES:
        start, end = PALETTES[palette]
        colors = create_gradient(num_colors, start, end)
        for i, color in enumerate(colors):
            cmap[i] = color
    else:
        rng = np.random.default_rng(seed)

        # Set standard colors
        for i, color in enumerate(DEFAULT_COLORS):
            if i < num_colors:
                cmap[i] = color

        # Random colors for remaining states
        for i in range(len(DEFAULT_COLORS), num_colors):
            cmap[i] = rng.random(3)

    return cmap


def get_matplotlib_colormap(num_colors=None, palette="default"):
    """Get a matplotlib ListedColormap.

    Args:
        num_colors: Number of colors to include. If None, uses 5.
        palette: Palette name ("default", "heat", "fire", "cool", "green", "purple", "gray")

    Returns:
        matplotlib.colors.ListedColormap
    """
    import matplotlib.colors as mcolors

    if num_colors is None:
        num_colors = len(DEFAULT_COLORS)

    if palette != "default" and palette in PALETTES:
        start, end = PALETTES[palette]
        colors = create_gradient(num_colors, start, end)
    else:
        colors = DEFAULT_COLORS[:num_colors]

    return mcolors.ListedColormap(colors)
