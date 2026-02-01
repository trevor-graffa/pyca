"""Tkinter-based rule editor with usage heat map."""

import tkinter as tk
from tkinter import ttk
import numpy as np

from pyca.ca.rule2d import TransitionType


def _colormap_to_hex(colormap):
    """Convert a numpy colormap (Nx3 floats 0-1) to list of hex strings."""
    return [f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
            for r, g, b in colormap]


class RuleEditor:
    """Editor window for viewing and modifying CA rule values with usage heat map."""

    def __init__(self, rule, rule_data, num_states, on_rule_change=None, on_refill=None, on_spawn=None, transition=TransitionType.DIRECT, palette="default"):
        """
        Initialize the rule editor.

        Args:
            rule: Rule object with counts and gen_lookup
            rule_data: The symmetric rule data array to edit
            num_states: Number of cell states
            on_rule_change: Callback when rule is modified (receives index, new_value)
            on_refill: Callback when refill button is pressed
            on_spawn: Callback to spawn a new CA window (receives rule_data)
            transition: TransitionType enum value
            palette: Color palette name
        """
        self.rule = rule
        self.rule_data = rule_data
        self.num_states = num_states
        self.on_rule_change = on_rule_change
        self.on_refill = on_refill
        self.on_spawn = on_spawn
        self.transition = transition

        # Get colors from the visualization palette
        from pyca.visualization import create_colormap
        colormap = create_colormap(num_colors=num_states, palette=palette)
        self.state_colors = _colormap_to_hex(colormap)

        # In delta mode, rule values depend on center state:
        # - min state (0): 0=stay, 1=inc (2 values)
        # - max state (n-1): 0=dec, 1=stay (2 values)
        # - middle states: 0=dec, 1=stay, 2=inc (3 values)

        # Usage tracking with exponential moving average
        self.usage_ema = np.zeros(len(rule), dtype=np.float64)
        self.decay = 0.7  # EMA decay factor (lower = faster fade)

        # Track recently clicked cells to prevent usage updates from overwriting
        import time
        self._click_times = {}  # idx -> timestamp
        self._click_protection_ms = 200  # Protect clicked cells for 200ms
        self._time = time

        # Group cells by center state (last element of count tuple)
        self.groups = self._group_by_center_state()
        self.num_cells = len(rule)

        # Cell size in pixels
        self.cell_size = 36

        # Create window - use Toplevel if there's already a Tk instance
        try:
            existing_root = tk._default_root
        except AttributeError:
            existing_root = None

        if existing_root:
            self.root = tk.Toplevel(existing_root)
        else:
            self.root = tk.Toplevel()

        # Hide immediately to prevent flash while building UI
        self.root.withdraw()

        self.root.title(f"Rule Editor ({self.num_cells} cells)")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Build UI
        self._create_widgets()
        self._draw_grid()

        # Position window to the right side of the screen
        self.root.update_idletasks()
        screen_width = self.root.winfo_screenwidth()
        win_width = self.root.winfo_width()
        self.root.geometry(f"+{screen_width - win_width - 50}+50")

        # Now show the window in its final position
        self.root.deiconify()
        self.root.update()

        self._closed = False

    def _get_neighbor_sum(self, count):
        """Get neighbor sum from a count tuple."""
        from pyca.ca import Rule, GenerationsRule
        if self.rule.symtype == Rule.SUM:
            return count[0]  # SUM: (neighbor_sum, center)
        elif self.rule.symtype == GenerationsRule.GENERATIONS:
            return count[0]  # GENERATIONS: (live_count, center)
        else:
            # SYMCOUNT: weighted sum of state counts
            return sum(i * count[i] for i in range(self.num_states))

    def _group_by_center_state(self):
        """Group rule indices by their center state (input color), sorted by neighbor aliveness."""
        groups = {i: [] for i in range(self.num_states)}
        for idx, count in enumerate(self.rule.counts):
            center_state = count[-1]  # Last element is center state
            groups[center_state].append(idx)

        # Sort each group by neighbor sum
        def neighbor_sum_key(idx):
            count = self.rule.counts[idx]
            return self._get_neighbor_sum(count)

        for state in groups:
            groups[state].sort(key=neighbor_sum_key)

        return groups

    def _get_rule_value_count(self, idx):
        """Get the number of valid rule values for a cell based on its center state."""
        if self.transition == TransitionType.DIRECT:
            return self.num_states

        center_state = self.rule.counts[idx][-1]
        max_state = self.num_states - 1

        # Both DELTA and AGING have same value counts:
        # Min/max state: 2 values, Middle states: 3 values
        if center_state == 0 or center_state == max_state:
            return 2
        else:
            return 3

    def _get_delta_label(self, idx, value):
        """Get label for a delta rule value based on center state."""
        center_state = self.rule.counts[idx][-1]
        max_state = self.num_states - 1

        if center_state == 0:
            # At min: 0=stay, 1=inc
            return "stay" if value == 0 else "inc"
        elif center_state == max_state:
            # At max: 0=dec, 1=stay
            return "dec" if value == 0 else "stay"
        else:
            # Middle: 0=dec, 1=stay, 2=inc
            return ["dec", "stay", "inc"][value]

    def _get_aging_label(self, idx, value):
        """Get label for an aging rule value based on center state."""
        center_state = self.rule.counts[idx][-1]
        max_state = self.num_states - 1

        if center_state == 0:
            # At min: 0=stay, 1=inc
            return "stay" if value == 0 else "age"
        elif center_state == max_state:
            # At max: 0=die, 1=stay
            return "die" if value == 0 else "stay"
        else:
            # Middle: 0=die, 1=stay, 2=inc
            return ["die", "stay", "age"][value]

    def _create_widgets(self):
        """Create the UI components."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Info label
        if self.transition == TransitionType.AGING:
            info_text = f"States: {self.num_states} | Cells: {self.num_cells} | AGING: min(0=stay,1=age) mid(0=die,1=stay,2=age) max(0=die,1=stay)"
        elif self.transition == TransitionType.DELTA:
            info_text = f"States: {self.num_states} | Cells: {self.num_cells} | DELTA: min(0=stay,1=inc) mid(0=dec,1=stay,2=inc) max(0=dec,1=stay)"
        else:
            info_text = f"States: {self.num_states} | Cells: {self.num_cells} | Click to cycle output"
        self.info_label = ttk.Label(main_frame, text=info_text)
        self.info_label.pack(pady=(0, 5))

        # Scrollable canvas frame
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        # Calculate canvas size based on grouped layout
        self._calculate_layout()

        # Create canvas with scrollbar
        self.canvas = tk.Canvas(
            canvas_frame,
            width=min(self.canvas_width, 800),
            height=min(self.canvas_height, 600),
            bg="#2a2a2a",
            highlightthickness=1,
            highlightbackground="gray",
        )

        # Scrollbars
        v_scroll = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        h_scroll = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)

        # Grid layout for canvas and scrollbars
        self.canvas.grid(row=0, column=0, sticky="nsew")
        v_scroll.grid(row=0, column=1, sticky="ns")
        h_scroll.grid(row=1, column=0, sticky="ew")
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)

        self.canvas.bind("<Button-1>", self._on_click)

        # Button frame
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=(10, 0), fill=tk.X)

        # Refill button
        self.refill_btn = ttk.Button(btn_frame, text="Refill CA", command=self._refill)
        self.refill_btn.pack(side=tk.LEFT, padx=(0, 5))

        # Spawn CA button
        self.spawn_btn = ttk.Button(btn_frame, text="Spawn CA", command=self._spawn_ca)
        self.spawn_btn.pack(side=tk.LEFT, padx=(0, 5))

        # Copy button
        self.copy_btn = ttk.Button(btn_frame, text="Copy Rule", command=self._copy_rule)
        self.copy_btn.pack(side=tk.LEFT, padx=(0, 5))

        # Reset usage button
        self.reset_btn = ttk.Button(
            btn_frame, text="Reset Heat Map", command=self._reset_usage
        )
        self.reset_btn.pack(side=tk.LEFT)

        # Status label
        self.status_label = ttk.Label(main_frame, text="")
        self.status_label.pack(pady=(5, 0))

        # CLI command frame
        cli_frame = ttk.LabelFrame(main_frame, text="CLI Command", padding=5)
        cli_frame.pack(pady=(10, 0), fill=tk.X)

        self.cli_entry = ttk.Entry(cli_frame, width=60)
        self.cli_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self._update_cli_command()

        copy_cli_btn = ttk.Button(cli_frame, text="Copy", command=self._copy_cli)
        copy_cli_btn.pack(side=tk.LEFT)

        # Store cell rectangles and positions for efficient updates
        self.cell_rects = {}
        self.cell_texts = {}
        self.idx_to_pos = {}  # Map index to (x, y) position

    def _calculate_layout(self):
        """Calculate layout dimensions for grouped display."""
        # Header height for group labels
        self.header_height = 30
        self.group_padding = 10

        # Calculate columns per group (aim for roughly square groups)
        max_group_size = max(len(indices) for indices in self.groups.values())
        self.cols_per_group = int(np.ceil(np.sqrt(max_group_size)))

        # Calculate total dimensions
        total_height = 0
        max_width = 0

        for state in range(self.num_states):
            indices = self.groups[state]
            if not indices:
                continue
            rows = int(np.ceil(len(indices) / self.cols_per_group))
            group_height = self.header_height + rows * self.cell_size + self.group_padding
            total_height += group_height
            max_width = max(max_width, self.cols_per_group * self.cell_size + 60)  # +60 for color swatch

        self.canvas_width = max_width
        self.canvas_height = total_height

    def _get_state_color(self, state):
        """Get color for a state."""
        if state < len(self.state_colors):
            return self.state_colors[state]
        # Generate a color for higher states
        np.random.seed(state)
        r, g, b = np.random.randint(64, 256, 3)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _draw_grid(self):
        """Draw the grid grouped by center state."""
        self.canvas.delete("all")
        self.cell_rects.clear()
        self.cell_texts.clear()
        self.idx_to_pos.clear()

        y_offset = 0
        swatch_size = 20
        swatch_margin = 10

        for state in range(self.num_states):
            indices = self.groups[state]
            if not indices:
                continue

            # Draw group header with color swatch
            state_color = self._get_state_color(state)

            # Color swatch
            self.canvas.create_rectangle(
                swatch_margin, y_offset + 5,
                swatch_margin + swatch_size, y_offset + 5 + swatch_size,
                fill=state_color, outline="white", width=2
            )

            # Group label
            self.canvas.create_text(
                swatch_margin + swatch_size + 10, y_offset + 15,
                text=f"Input state {state} ({len(indices)} rules)",
                fill="white", anchor="w", font=("TkDefaultFont", 10, "bold")
            )

            y_offset += self.header_height
            x_start = swatch_margin

            # Draw cells for this group
            for i, idx in enumerate(indices):
                row = i // self.cols_per_group
                col = i % self.cols_per_group

                x1 = x_start + col * self.cell_size
                y1 = y_offset + row * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

                self.idx_to_pos[idx] = (x1, y1)

                # Get colors
                fill_color, text_color = self._get_cell_colors(idx)

                # Draw main rectangle
                rect_id = self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill=fill_color, outline="#555555"
                )
                self.cell_rects[idx] = rect_id

                # Draw output state value
                value = self.rule_data[idx]
                output_color = self._get_state_color(value)

                # Draw output as colored text or use contrasting text
                text_id = self.canvas.create_text(
                    (x1 + x2) // 2 + 2, (y1 + y2) // 2 - 2,
                    text=str(value),
                    fill=text_color,
                    font=("TkDefaultFont", 11, "bold"),
                )
                self.cell_texts[idx] = text_id

            rows = int(np.ceil(len(indices) / self.cols_per_group))
            y_offset += rows * self.cell_size + self.group_padding

        # Update scroll region
        self.canvas.configure(scrollregion=(0, 0, self.canvas_width, self.canvas_height))

    def _get_cell_colors(self, idx):
        """Get fill and text colors for a cell based on usage."""
        usage = self.usage_ema[idx]

        # Never used = dark gray
        if usage < 1e-9:
            return "#404040", "#888888"

        # Normalize usage to 0-1 range using log scale for better distinction
        max_usage = max(self.usage_ema.max(), 1e-6)
        min_nonzero = self.usage_ema[self.usage_ema > 1e-9].min() if (self.usage_ema > 1e-9).any() else 1e-6

        if max_usage > min_nonzero:
            log_min = np.log1p(min_nonzero)
            log_max = np.log1p(max_usage)
            log_usage = np.log1p(usage)
            intensity = (log_usage - log_min) / (log_max - log_min)
        else:
            intensity = 1.0

        intensity = max(0.0, min(1.0, intensity))

        # Heat map: low usage = blue, high usage = red/orange
        r = int(255 * intensity)
        g = int(80 * intensity)
        b = int(255 * (1 - intensity))

        fill_color = f"#{r:02x}{g:02x}{b:02x}"

        # Text color: white on dark backgrounds
        brightness = 0.299 * r + 0.587 * g + 0.114 * b
        text_color = "white" if brightness < 160 else "black"

        return fill_color, text_color

    def _update_cell(self, idx):
        """Update a single cell's appearance."""
        if idx not in self.cell_rects:
            return
        fill_color, text_color = self._get_cell_colors(idx)
        value = self.rule_data[idx]

        self.canvas.itemconfig(self.cell_rects[idx], fill=fill_color)
        self.canvas.itemconfig(self.cell_texts[idx], text=str(value), fill=text_color)

    def _on_click(self, event):
        """Handle click on a cell to cycle its state."""
        # Convert canvas coordinates accounting for scroll
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)

        # Find which cell was clicked
        clicked_idx = None
        for idx, (x1, y1) in self.idx_to_pos.items():
            x2 = x1 + self.cell_size
            y2 = y1 + self.cell_size
            if x1 <= canvas_x <= x2 and y1 <= canvas_y <= y2:
                clicked_idx = idx
                break

        if clicked_idx is not None:
            now = self._time.time()

            # Debounce: ignore clicks within 150ms of last click on same cell
            if clicked_idx in self._click_times:
                elapsed = now - self._click_times[clicked_idx]
                if elapsed < 0.15:
                    return  # Ignore rapid/double click

            # Record click time for debouncing and usage protection
            self._click_times[clicked_idx] = now

            # Cycle to next valid value for this cell
            old_val = self.rule_data[clicked_idx]
            max_val = self._get_rule_value_count(clicked_idx)
            new_val = (old_val + 1) % max_val
            self.rule_data[clicked_idx] = new_val

            self._update_cell(clicked_idx)

            # Notify callback
            if self.on_rule_change:
                self.on_rule_change(clicked_idx, new_val)

            # Update CLI command
            self._update_cli_command()

            # Show info about this rule
            count = self.rule.counts[clicked_idx]
            from pyca.ca import Rule, GenerationsRule
            if self.rule.symtype == Rule.SUM:
                neighbors = f"sum={count[0]}"
            elif self.rule.symtype == GenerationsRule.GENERATIONS:
                neighbors = f"live={count[0]}"
            else:
                neighbors = ", ".join(f"{count[i]}×{i}" for i in range(self.num_states) if count[i] > 0)
            if self.transition == TransitionType.AGING:
                action = self._get_aging_label(clicked_idx, new_val)
                self.status_label.config(
                    text=f"Cell {clicked_idx}: [{neighbors}] center={count[-1]} → {action}"
                )
            elif self.transition == TransitionType.DELTA:
                action = self._get_delta_label(clicked_idx, new_val)
                self.status_label.config(
                    text=f"Cell {clicked_idx}: [{neighbors}] center={count[-1]} → {action}"
                )
            else:
                self.status_label.config(
                    text=f"Cell {clicked_idx}: [{neighbors}] center={count[-1]} → {new_val}"
                )

    def _refill(self):
        """Refill the CA with random state."""
        if self.on_refill:
            self.on_refill()
        self.status_label.config(text="CA refilled with random state")

    def _spawn_ca(self):
        """Spawn a new CA window with the current rule."""
        if self.on_spawn:
            self.on_spawn(self.rule_data.copy())
        self._update_cli_command()
        self.status_label.config(text="Spawned new CA window")

    def _update_cli_command(self):
        """Update the CLI command entry with current rule."""
        from pyca.ca import Rule, GenerationsRule
        if self.rule.symtype == Rule.SUM:
            symtype_name = "SUM"
            sym_flag = " --sym sum"
        elif self.rule.symtype == GenerationsRule.GENERATIONS:
            symtype_name = "GENERATIONS"
            sym_flag = " --sym generations"
        else:
            symtype_name = "SYMCOUNT"
            sym_flag = " --sym symcount"
        rule_tuple = (self.num_states, symtype_name, self.rule_data.tolist())
        flags = ""
        if self.transition != TransitionType.DIRECT:
            flags += f" -t {self.transition.name.lower()}"
        flags += sym_flag
        cmd = f'pyca run -n {self.num_states}{flags} -x "{rule_tuple}"'
        self.cli_entry.delete(0, tk.END)
        self.cli_entry.insert(0, cmd)

    def _copy_cli(self):
        """Copy CLI command to clipboard."""
        cmd = self.cli_entry.get()
        self.root.clipboard_clear()
        self.root.clipboard_append(cmd)
        self.status_label.config(text="CLI command copied!")

    def _copy_rule(self):
        """Copy the rule to clipboard as a Python tuple string."""
        rule_tuple = (self.num_states, "SYMCOUNT", self.rule_data.tolist())
        rule_str = str(rule_tuple)

        self.root.clipboard_clear()
        self.root.clipboard_append(rule_str)

        self.status_label.config(text="Rule copied to clipboard!")

    def _reset_usage(self):
        """Reset the usage heat map."""
        self.usage_ema[:] = 0
        for idx in range(self.num_cells):
            self._update_cell(idx)
        self.status_label.config(text="Heat map reset")

    def update_usage(self, usage_counts):
        """
        Update usage heat map with new frame data.

        Args:
            usage_counts: Array of counts for each rule index (length = len(rule))
        """
        if self._closed:
            return

        # Apply exponential moving average
        self.usage_ema = self.decay * self.usage_ema + (1 - self.decay) * usage_counts

        # Update all cells, skipping recently clicked ones
        now = self._time.time()
        protection_sec = self._click_protection_ms / 1000.0
        for idx in range(self.num_cells):
            # Skip cells that were recently clicked to avoid race conditions
            if idx in self._click_times:
                if now - self._click_times[idx] < protection_sec:
                    continue
                else:
                    # Protection expired, remove from tracking
                    del self._click_times[idx]
            self._update_cell(idx)

    def update(self):
        """Process pending tkinter events. Call from main loop."""
        if self._closed:
            return
        try:
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self._closed = True

    def is_open(self):
        """Check if the window is still open."""
        return not self._closed

    def _on_close(self):
        """Handle window close."""
        self._closed = True
        self.root.destroy()


def count_usage(colconv, rule):
    """
    Count usage of each rule index in the current frame.

    Args:
        colconv: The colconv array from CA2D after convolution
        rule: Rule object with gen_lookup or _expand_indices

    Returns:
        Array of counts for each rule index
    """
    flat = colconv.ravel()
    if rule.gen_lookup is not None:
        # SymCountRule: map full indices to reduced indices
        indices = rule.gen_lookup[flat]
    elif hasattr(rule, '_use_separable') and rule._use_separable:
        # SumRule with separable convolution: map config indices to rule_data indices
        indices = rule._expand_indices[flat]
    else:
        # FullRule or SumRule with 2D convolution: colconv already contains rule indices
        indices = flat
    counts = np.bincount(indices, minlength=len(rule))
    return counts
