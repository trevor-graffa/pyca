"""PyOpenGL-based visualization backend for cellular automata.

Uses GLUT for window management and OpenGL for GPU-accelerated rendering.

Requires PyOpenGL: pip install PyOpenGL PyOpenGL-accelerate
"""

from .sharedimage import SharedImage, MultiSharedImage
from .backend import Backend
from pyca.visualization import create_colormap, blur_and_normalize
import numpy as np

# Check if PyOpenGL is available and import at module level
_glut_initialized = False

try:
    from OpenGL import GLUT
    from OpenGL.GL import (
        glGenTextures,
        glBindTexture,
        glTexParameteri,
        glTexImage2D,
        glTexSubImage2D,
        glClear,
        glLoadIdentity,
        glEnable,
        glBegin,
        glEnd,
        glTexCoord2f,
        glVertex2f,
        glViewport,
        glClearColor,
        glMatrixMode,
        glOrtho,
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_TEXTURE_MAG_FILTER,
        GL_NEAREST,
        GL_RGB,
        GL_UNSIGNED_BYTE,
        GL_COLOR_BUFFER_BIT,
        GL_QUADS,
        GL_PROJECTION,
        GL_MODELVIEW,
    )

    HAS_OPENGL = True
except ImportError:
    HAS_OPENGL = False


# --- Helper Functions ---


def apply_colormap(arr, colormap, rgb_buffer):
    """Convert cell states to RGB using colormap.

    Supports both integer arrays (direct lookup) and float arrays (interpolated).
    """
    if arr.dtype in (np.float32, np.float64):
        # Float array - interpolate between colors
        num_colors = len(colormap)
        # Clamp to valid range
        arr_clamped = np.clip(arr, 0, num_colors - 1)
        # Get lower and upper indices
        lower = np.floor(arr_clamped).astype(np.int32)
        upper = np.minimum(lower + 1, num_colors - 1)
        # Interpolation factor
        frac = (arr_clamped - lower)[:, :, np.newaxis]
        # Interpolate
        rgb_buffer[:] = ((colormap[lower] * (1 - frac) + colormap[upper] * frac) * 255).astype(np.uint8)
    else:
        # Integer array - direct lookup
        rgb_buffer[:] = (colormap[arr] * 255).astype(np.uint8)


def create_texture(width, height, rgb_buffer):
    """Create and configure an OpenGL texture."""
    tex_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    glTexImage2D(
        GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb_buffer
    )
    return tex_id


def update_texture(tex_id, width, height, rgb_buffer):
    """Update an existing texture with new data."""
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexSubImage2D(
        GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, rgb_buffer
    )


def draw_textured_quad(tex_id, x0=-1, y0=-1, x1=1, y1=1):
    """Draw a textured quad at the specified coordinates."""
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glBegin(GL_QUADS)
    glTexCoord2f(0, 1)
    glVertex2f(x0, y0)
    glTexCoord2f(1, 1)
    glVertex2f(x1, y0)
    glTexCoord2f(1, 0)
    glVertex2f(x1, y1)
    glTexCoord2f(0, 0)
    glVertex2f(x0, y1)
    glEnd()


# --- Image Classes ---


class OpenGLSharedImage(SharedImage):
    """Single CA visualization using PyOpenGL."""

    def setup(self):
        """Initialize OpenGL context and texture."""
        palette = getattr(self.backend, "_palette", "default")
        self._num_states = getattr(self.win, "num_states", 256)
        self._blur = getattr(self.backend, "_blur", 0)
        self._colormap = create_colormap(num_colors=self._num_states, palette=palette)
        self._running = False
        self._texture_id = None
        self._rgb_buffer = None

    def _get_display_array(self):
        """Get array for display, with optional blur."""
        arr = self._win.array
        if self._blur > 0:
            return blur_and_normalize(arr, self._blur, self._num_states)
        return arr

    def _init_texture(self):
        """Create OpenGL texture (must be called after GL context exists)."""
        arr = self._win.array
        height, width = arr.shape

        # Create RGB buffer for texture
        self._rgb_buffer = np.zeros((height, width, 3), dtype=np.uint8)
        display_arr = self._get_display_array()
        apply_colormap(display_arr, self._colormap, self._rgb_buffer)

        # Create texture
        self._texture_id = create_texture(width, height, self._rgb_buffer)

    def _update_texture(self):
        """Update texture with current CA state."""
        arr = self._win.array
        height, width = arr.shape
        display_arr = self._get_display_array()
        apply_colormap(display_arr, self._colormap, self._rgb_buffer)
        update_texture(self._texture_id, width, height, self._rgb_buffer)

    def draw(self):
        """Draw the textured quad."""
        glClear(GL_COLOR_BUFFER_BIT)
        glLoadIdentity()
        glEnable(GL_TEXTURE_2D)
        draw_textured_quad(self._texture_id)

    def refresh(self):
        """Refresh the display with current CA state."""
        self._update_texture()
        self.draw()

    def animate(self):
        """Start the animation loop."""
        self._running = True
        self.frame_counter.start()

    def stop(self):
        """Stop the animation."""
        self._running = False


class OpenGLMultiSharedImage(MultiSharedImage):
    """Grid of multiple CA visualizations using PyOpenGL."""

    def setup(self):
        """Initialize OpenGL textures for all CAs."""
        palette = getattr(self.backend, "_palette", "default")
        self._blur = getattr(self.backend, "_blur", 0)
        # Get num_states from first window
        self._num_states = 256
        if self._wins and self._wins[0]:
            self._num_states = getattr(self._wins[0][0], "num_states", 256)
        self._colormap = create_colormap(num_colors=self._num_states, palette=palette)
        self._running = False
        self._texture_ids = []
        self._rgb_buffers = []

    def _get_display_array(self, arr):
        """Get array for display, with optional blur."""
        if self._blur > 0:
            return blur_and_normalize(arr, self._blur, self._num_states)
        return arr

    def _init_textures(self):
        """Create OpenGL textures for all CAs."""
        self._texture_ids = []
        self._rgb_buffers = []

        for row in self._wins:
            tex_row = []
            buf_row = []
            for win in row:
                arr = win.array
                height, width = arr.shape

                # Create RGB buffer
                rgb_buffer = np.zeros((height, width, 3), dtype=np.uint8)
                display_arr = self._get_display_array(arr)
                apply_colormap(display_arr, self._colormap, rgb_buffer)
                buf_row.append(rgb_buffer)

                # Create texture
                tex_id = create_texture(width, height, rgb_buffer)
                tex_row.append(tex_id)

            self._texture_ids.append(tex_row)
            self._rgb_buffers.append(buf_row)

    def _update_textures(self):
        """Update all textures with current CA states."""
        for r, row in enumerate(self._wins):
            for c, win in enumerate(row):
                arr = win.array
                height, width = arr.shape
                rgb_buffer = self._rgb_buffers[r][c]

                display_arr = self._get_display_array(arr)
                apply_colormap(display_arr, self._colormap, rgb_buffer)
                update_texture(self._texture_ids[r][c], width, height, rgb_buffer)

    def draw(self):
        """Draw all CA textures in a grid."""
        glClear(GL_COLOR_BUFFER_BIT)
        glLoadIdentity()
        glEnable(GL_TEXTURE_2D)

        nrows = len(self._wins)
        ncols = len(self._wins[0]) if nrows > 0 else 0

        cell_width = 2.0 / ncols
        cell_height = 2.0 / nrows

        for r, row in enumerate(self._wins):
            for c, win in enumerate(row):
                x0 = -1.0 + c * cell_width
                x1 = x0 + cell_width
                y0 = 1.0 - (r + 1) * cell_height
                y1 = y0 + cell_height

                draw_textured_quad(self._texture_ids[r][c], x0, y0, x1, y1)

    def refresh(self):
        """Refresh the display with current CA states."""
        self._update_textures()
        self.draw()

    def animate(self):
        """Start the animation loop."""
        self._running = True
        self.frame_counter.start()

    def stop(self):
        """Stop the animation."""
        self._running = False


# --- Backend Class ---


class OpenGL(Backend):
    """PyOpenGL-based visualization backend using GLUT."""

    def setup(self):
        """Import OpenGL modules."""
        if not HAS_OPENGL:
            raise ImportError(
                "PyOpenGL is required for the OpenGL backend. "
                "Install with: pip install PyOpenGL PyOpenGL-accelerate"
            )
        self._images = []
        self._window = None

    def create_shared_image(self, win, width=None, height=None):
        """Create a shared image for a single CA."""
        if width is None:
            width = win.array.shape[1]
        if height is None:
            height = win.array.shape[0]

        img = OpenGLSharedImage(self, width, height, win)
        self._images.append(img)
        return img

    def create_multi_shared_image(self, wins, width=None, height=None):
        """Create a shared image for multiple CAs in a grid."""
        if width is None:
            width = 800
        if height is None:
            height = 800

        img = OpenGLMultiSharedImage(self, width, height, wins)
        self._images.append(img)
        return img

    def show(self):
        """Display the window and start the main loop."""
        if not self._images:
            raise RuntimeError("No images to display")

        img = self._images[0]
        width = img.display_width
        height = img.display_height

        # Initialize GLUT (only once)
        global _glut_initialized
        if not _glut_initialized:
            GLUT.glutInit()
            _glut_initialized = True
        GLUT.glutInitDisplayMode(GLUT.GLUT_DOUBLE | GLUT.GLUT_RGB)
        GLUT.glutInitWindowSize(width, height)
        self._window = GLUT.glutCreateWindow(b"PyCA - Cellular Automata")
        self._should_quit = False

        # Set up OpenGL
        glClearColor(0.0, 0.0, 0.0, 1.0)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(-1, 1, -1, 1, -1, 1)
        glMatrixMode(GL_MODELVIEW)

        # Initialize textures for all images
        for img in self._images:
            if hasattr(img, "_init_texture"):
                img._init_texture()
            elif hasattr(img, "_init_textures"):
                img._init_textures()

        # Set up callbacks
        def display():
            if self._should_quit:
                return
            for img in self._images:
                img.draw()
            GLUT.glutSwapBuffers()

        def idle():
            if self._should_quit:
                # Clean up rule editors before exit
                for img in self._images:
                    if hasattr(img, "_win") and hasattr(img._win, 'controller'):
                        ctrl = img._win.controller
                        if ctrl.rule_editor:
                            ctrl.rule_editor.close()

                GLUT.glutHideWindow()
                GLUT.glutIdleFunc(None)
                GLUT.glutDisplayFunc(lambda: None)

                # Exit - cleanup already done above
                import os
                os._exit(0)

            for img in self._images:
                if hasattr(img, "_running") and img._running:
                    # Step the CA forward
                    if hasattr(img, "_win"):
                        img._win.step()
                        # Check if controller wants to quit (e.g., rule editor closed)
                        if hasattr(img._win, 'controller') and getattr(img._win.controller, '_should_quit', False):
                            self._should_quit = True
                    elif hasattr(img, "_wins"):
                        for row in img._wins:
                            for win in row:
                                win.step()
                                if hasattr(win, 'controller') and getattr(win.controller, '_should_quit', False):
                                    self._should_quit = True

                    # Update texture and redraw
                    if hasattr(img, "_update_texture"):
                        img._update_texture()
                    elif hasattr(img, "_update_textures"):
                        img._update_textures()

                    img.frame_counter.new_frame()

            GLUT.glutPostRedisplay()

        def keyboard(key, x, y):
            if key == b"q" or key == b"\x1b":  # 'q' or ESC
                for img in self._images:
                    if hasattr(img, "stop"):
                        img.stop()
                    # Clean up rule editor if present
                    if hasattr(img, "_win") and hasattr(img._win, 'controller'):
                        ctrl = img._win.controller
                        if ctrl.rule_editor:
                            ctrl.rule_editor.close()
                self._should_quit = True
            elif key == b" ":  # Space to pause/resume
                for img in self._images:
                    if hasattr(img, "_running"):
                        img._running = not img._running

        def mouse(button, state, x, y):
            if state == GLUT.GLUT_DOWN:
                for img in self._images:
                    img.handle_mouse_press(x, y)

        def reshape(w, h):
            glViewport(0, 0, w, h)

        GLUT.glutDisplayFunc(display)
        GLUT.glutKeyboardFunc(keyboard)
        GLUT.glutMouseFunc(mouse)
        GLUT.glutReshapeFunc(reshape)

        print("Controls: Space=pause/resume, Q/ESC=quit")

        GLUT.glutIdleFunc(idle)
        GLUT.glutMainLoop()
