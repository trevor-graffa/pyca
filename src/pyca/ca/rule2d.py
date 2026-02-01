"""2D cellular automata rules."""

from enum import Enum, auto
import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import convolve1d


class TransitionType(Enum):
    """How rule output values are interpreted for state transitions."""

    DIRECT = auto()  # Value is the new state
    DELTA = auto()   # Value is change direction (dec/stay/inc)
    AGING = auto()   # Value is action (die/stay/age)


def apply_transition(current_state, rule_value, num_states, transition):
    """Apply state transition based on transition type."""
    if transition == TransitionType.DIRECT:
        return rule_value

    max_state = num_states - 1

    if transition == TransitionType.DELTA:
        new_state = current_state.astype(np.int16)
        at_min = (current_state == 0)
        new_state = np.where(at_min & (rule_value == 1), new_state + 1, new_state)
        at_max = (current_state == max_state)
        new_state = np.where(at_max & (rule_value == 0), new_state - 1, new_state)
        at_middle = ~at_min & ~at_max
        new_state = np.where(at_middle & (rule_value == 0), new_state - 1, new_state)
        new_state = np.where(at_middle & (rule_value == 2), new_state + 1, new_state)
        return new_state.astype(np.uint8)

    elif transition == TransitionType.AGING:
        new_state = current_state.copy()
        at_min = (current_state == 0)
        new_state = np.where(at_min & (rule_value == 1), 1, new_state)
        at_max = (current_state == max_state)
        new_state = np.where(at_max & (rule_value == 0), 0, new_state)
        at_middle = ~at_min & ~at_max
        new_state = np.where(at_middle & (rule_value == 0), 0, new_state)
        new_state = np.where(at_middle & (rule_value == 2), current_state + 1, new_state)
        return new_state

    return rule_value


class Rule:
    """Base class for CA rules."""

    # For backwards compatibility / identification
    SUM = "SUM"
    SYMCOUNT = "SYMCOUNT"

    def __init__(self, num_states=2, transition=TransitionType.DIRECT, radius=1):
        self.num_states = num_states
        self.transition = transition
        self.radius = radius
        self._init_rule()

    def _init_rule(self):
        """Initialize rule data. Override in subclasses."""
        raise NotImplementedError

    def __len__(self):
        return len(self.rule_data)

    @property
    def counts(self):
        """List of tuples describing each rule entry."""
        raise NotImplementedError

    @property
    def symtype(self):
        """Return symmetry type string for compatibility."""
        raise NotImplementedError

    def sync(self):
        """Call after modifying rule_data to update internal state. Override if needed."""
        pass

    def iterate(self, buf, rowconv, colconv):
        """Apply rule to buffer. Override in subclasses."""
        raise NotImplementedError


class SumRule(Rule):
    """Totalistic rule based on sum of neighbor values.

    Rule data is indexed by: center_state * (max_sum + 1) + neighbor_sum
    """

    @property
    def symtype(self):
        return Rule.SUM

    def _init_rule(self):
        size = 2 * self.radius + 1
        self.num_neighbors = size * size - 1
        self.max_sum = self.num_neighbors * (self.num_states - 1)

        # Rule data: one entry per (center_state, neighbor_sum) pair
        length = (self.max_sum + 1) * self.num_states
        self.rule_data = np.zeros(length, dtype=np.uint8)

        # Convolution filter: 1 for neighbors, (max_sum+1) for center
        self.sum_filter = np.ones((size, size), dtype=np.uint16)
        self.sum_filter[self.radius, self.radius] = self.max_sum + 1

        # Build counts for display/iteration
        self._counts = []
        for center in range(self.num_states):
            for neighbor_sum in range(self.max_sum + 1):
                self._counts.append((neighbor_sum, center))

        # For radius=1, we can use fast separable convolution
        if self.radius == 1:
            self._use_separable = True
            self._rowfilt = np.array([1, self.num_states, self.num_states**2], dtype=np.int32)
            self._colfilt = np.array([1, self.num_states**3, self.num_states**6], dtype=np.int32)
            self._expanded = np.zeros(self.num_states**9, dtype=np.uint8)
            # Pre-compute the index mapping (vectorized)
            indices = np.arange(self.num_states**9, dtype=np.uint32)
            # Extract each cell position using modular arithmetic
            cells = np.zeros((self.num_states**9, 9), dtype=np.uint8)
            temp = indices.copy()
            for pos in range(9):
                cells[:, pos] = temp % self.num_states
                temp //= self.num_states
            # Center is position 4, neighbors are 0-3 and 5-8
            centers = cells[:, 4]
            neighbor_sums = cells[:, :4].sum(axis=1) + cells[:, 5:].sum(axis=1)
            # Pre-compute mapping from config index to rule_data index
            self._expand_indices = centers * (self.max_sum + 1) + neighbor_sums
            # Pre-bind iterate method to avoid conditionals per frame
            if self.transition == TransitionType.DIRECT:
                self._iterate_fn = self._iterate_sep_direct
            else:
                self._iterate_fn = self._iterate_sep_transition
        else:
            self._use_separable = False
            self._iterate_fn = self._iterate_2d

    @property
    def counts(self):
        return self._counts

    @property
    def gen_lookup(self):
        """SumRule doesn't use gen_lookup."""
        return None

    def sync(self):
        """Call after modifying rule_data to update internal state."""
        if self._use_separable:
            self._expanded[:] = self.rule_data[self._expand_indices]

    def iterate(self, buf, rowconv, colconv):
        """Apply rule using pre-selected implementation."""
        self._iterate_fn(buf, rowconv, colconv)

    def _iterate_sep_direct(self, buf, rowconv, colconv):
        """Separable convolution, direct transition (fastest path)."""
        convolve1d(buf, self._rowfilt, axis=0, output=rowconv, mode="wrap")
        convolve1d(rowconv, self._colfilt, axis=1, output=colconv, mode="wrap")
        buf[:] = self._expanded[colconv]

    def _iterate_sep_transition(self, buf, rowconv, colconv):
        """Separable convolution with transition function."""
        convolve1d(buf, self._rowfilt, axis=0, output=rowconv, mode="wrap")
        convolve1d(rowconv, self._colfilt, axis=1, output=colconv, mode="wrap")
        rule_value = self._expanded[colconv]
        buf[:] = apply_transition(buf, rule_value, self.num_states, self.transition)

    def _iterate_2d(self, buf, rowconv, colconv):
        """2D convolution for larger radius."""
        colconv[:] = convolve2d(buf, self.sum_filter, mode="same", boundary="wrap")
        rule_value = self.rule_data[colconv]
        if self.transition == TransitionType.DIRECT:
            buf[:] = rule_value
        else:
            buf[:] = apply_transition(buf, rule_value, self.num_states, self.transition)


class FullRule(Rule):
    """Full 3x3 lookup table - no symmetry reduction.

    Every possible 3x3 configuration has its own output value.
    Most expressive but largest rule space (num_states^9 entries).
    """

    FULL = "FULL"

    @property
    def symtype(self):
        return FullRule.FULL

    def _init_rule(self):
        if self.radius != 1:
            raise ValueError("FullRule only supports radius=1 (3x3 neighborhood)")

        self.num_neighbors = 8
        self.rule_data = np.zeros(self.num_states**9, dtype=np.uint8)

        # Filters for separable convolution
        self._rowfilt = np.array([1, self.num_states, self.num_states**2], dtype=np.int32)
        self._colfilt = np.array([1, self.num_states**3, self.num_states**6], dtype=np.int32)

        # Build counts (each configuration is its own class)
        self._counts = []
        for i in range(self.num_states**9):
            num = i
            config = []
            for pos in range(9):
                config.append(num % self.num_states)
                num //= self.num_states
            self._counts.append(tuple(config))

        # Pre-bind iterate method
        if self.transition == TransitionType.DIRECT:
            self._iterate_fn = self._iterate_direct
        else:
            self._iterate_fn = self._iterate_transition

    @property
    def counts(self):
        return self._counts

    @property
    def gen_lookup(self):
        """Identity mapping - each index maps to itself."""
        return None

    def iterate(self, buf, rowconv, colconv):
        """Apply rule using pre-selected implementation."""
        self._iterate_fn(buf, rowconv, colconv)

    def _iterate_direct(self, buf, rowconv, colconv):
        """Direct transition (fastest)."""
        convolve1d(buf, self._rowfilt, axis=0, output=rowconv, mode="wrap")
        convolve1d(rowconv, self._colfilt, axis=1, output=colconv, mode="wrap")
        buf[:] = self.rule_data[colconv]

    def _iterate_transition(self, buf, rowconv, colconv):
        """With transition function."""
        convolve1d(buf, self._rowfilt, axis=0, output=rowconv, mode="wrap")
        convolve1d(rowconv, self._colfilt, axis=1, output=colconv, mode="wrap")
        rule_value = self.rule_data[colconv]
        buf[:] = apply_transition(buf, rule_value, self.num_states, self.transition)


class SymCountRule(Rule):
    """Rule based on count of each state in 3x3 neighborhood.

    More expressive than SumRule - distinguishes between different
    combinations of neighbor states with the same sum.
    Less expressive than FullRule but much smaller rule space.
    """

    @property
    def symtype(self):
        return Rule.SYMCOUNT

    def _init_rule(self):
        if self.radius != 1:
            raise ValueError("SymCountRule only supports radius=1 (3x3 neighborhood)")

        self.num_neighbors = 8

        # Build equivalence classes
        self._counts = []
        self._lut = {}
        self.gen_lookup = np.zeros(self.num_states**9, dtype=np.uint32)

        for i in range(self.num_states**9):
            num = i
            count = [0] * (self.num_states + 1)
            for pos in range(9):
                cstate = num % self.num_states
                if pos != 4:  # Not center
                    count[cstate] += 1
                else:
                    count[self.num_states] = cstate  # Center state
                num //= self.num_states

            count = tuple(count)
            if count not in self._lut:
                k = len(self._counts)
                self._lut[count] = k
                self.gen_lookup[i] = k
                self._counts.append(count)
            else:
                self.gen_lookup[i] = self._lut[count]

        self.rule_data = np.zeros(len(self._counts), dtype=np.uint8)

        # Filters for separable convolution
        self._rowfilt = np.array([1, self.num_states, self.num_states**2], dtype=np.int32)
        self._colfilt = np.array([1, self.num_states**3, self.num_states**6], dtype=np.int32)

        # Expanded lookup table
        self._expanded = np.zeros(self.num_states**9, dtype=np.uint8)

        # Pre-bind iterate method
        if self.transition == TransitionType.DIRECT:
            self._iterate_fn = self._iterate_direct
        else:
            self._iterate_fn = self._iterate_transition

    @property
    def counts(self):
        return self._counts

    def sync(self):
        """Call after modifying rule_data to update internal state."""
        self._expanded[:] = self.rule_data[self.gen_lookup]

    def iterate(self, buf, rowconv, colconv):
        """Apply rule using pre-selected implementation."""
        self._iterate_fn(buf, rowconv, colconv)

    def _iterate_direct(self, buf, rowconv, colconv):
        """Direct transition (fastest)."""
        convolve1d(buf, self._rowfilt, axis=0, output=rowconv, mode="wrap")
        convolve1d(rowconv, self._colfilt, axis=1, output=colconv, mode="wrap")
        buf[:] = self._expanded[colconv]

    def _iterate_transition(self, buf, rowconv, colconv):
        """With transition function."""
        convolve1d(buf, self._rowfilt, axis=0, output=rowconv, mode="wrap")
        convolve1d(rowconv, self._colfilt, axis=1, output=colconv, mode="wrap")
        rule_value = self._expanded[colconv]
        buf[:] = apply_transition(buf, rule_value, self.num_states, self.transition)


class GenerationsRule(Rule):
    """True Generations rule - only state-1 neighbors count.

    Fast implementation that masks the grid before convolution.
    Rule data is indexed by: center_state * 9 + live_neighbor_count

    In Generations rules:
    - State 0 = dead/ready
    - State 1 = alive/firing
    - States 2+ = dying/refractory (decay back to 0)
    """

    GENERATIONS = "GENERATIONS"

    @property
    def symtype(self):
        return GenerationsRule.GENERATIONS

    def _init_rule(self):
        if self.radius != 1:
            raise ValueError("GenerationsRule only supports radius=1 (3x3 neighborhood)")

        self.num_neighbors = 8
        # Rule data: 9 possible live neighbor counts × num_states centers
        self.rule_data = np.zeros(9 * self.num_states, dtype=np.uint8)

        # Build counts for display: (live_neighbor_count, center_state)
        self._counts = []
        for center in range(self.num_states):
            for live_count in range(9):
                self._counts.append((live_count, center))

        # Neighbor sum filter (excludes center)
        self._neighbor_filter = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)

        # Pre-allocate mask buffer (will be resized on first iterate)
        self._mask = None

        # Bind iterate function for CA2D compatibility
        self._iterate_fn = self._iterate_impl

    @property
    def counts(self):
        return self._counts

    @property
    def gen_lookup(self):
        return None

    def sync(self):
        """No expansion needed - direct lookup."""
        pass

    def iterate(self, buf, rowconv, colconv):
        """Apply rule using pre-selected implementation."""
        self._iterate_fn(buf, rowconv, colconv)

    def _iterate_impl(self, buf, rowconv, colconv):
        """Apply Generations rule - mask to count only state-1 neighbors."""
        # Create/resize mask buffer if needed
        if self._mask is None or self._mask.shape != buf.shape:
            self._mask = np.zeros(buf.shape, dtype=np.uint8)

        # Mask: 1 where buf==1, 0 elsewhere (only count "alive" neighbors)
        np.equal(buf, 1, out=self._mask)

        # Count live neighbors (0-8), store in rowconv for efficiency
        rowconv[:] = convolve2d(self._mask, self._neighbor_filter, mode='same', boundary='wrap')

        # Look up new state: index = center * 9 + live_count
        # Store indices in colconv for heat map usage
        colconv[:] = buf * 9 + rowconv
        buf[:] = self.rule_data[colconv]


def make_generations_rule(birth, survival, num_states=3):
    """
    Create a Generations rule (like Brian's Brain).

    In Generations rules:
    - State 0 = dead/ready
    - State 1 = alive/firing
    - States 2+ = dying/refractory (decay back to 0)

    Only state-1 neighbors count for birth/survival conditions.

    Args:
        birth: Set/list of neighbor counts that cause birth (e.g., {2} for Brian's Brain)
        survival: Set/list of neighbor counts that cause survival (e.g., {2,3} for GOL-like)
        num_states: Number of states (default 3)

    Returns:
        Tuple of (rule, rule_data_list) ready to use or pass via -x
    """
    birth = set(birth)
    survival = set(survival)

    rule = GenerationsRule(num_states=num_states, transition=TransitionType.DIRECT)

    for idx, counts in enumerate(rule.counts):
        # counts = (live_neighbor_count, center_state)
        live_count = counts[0]
        center = counts[1]

        if center == 0:
            # Dead cell - check birth condition
            rule.rule_data[idx] = 1 if live_count in birth else 0
        elif center == 1:
            # Alive cell - check survival condition
            rule.rule_data[idx] = 1 if live_count in survival else 2
        else:
            # Dying cell (state 2+) - progress through dying states then back to dead
            # 2 → 3 → ... → (n-1) → 0
            if center == num_states - 1:
                rule.rule_data[idx] = 0  # Last dying state returns to dead
            else:
                rule.rule_data[idx] = center + 1  # Progress to next dying state

    rule.sync()
    return rule, rule.rule_data.tolist()


def make_generations_sum_rule(birth, survival, num_states=3):
    """
    Create a Generations-style rule using SumRule (faster, smaller rule_data).

    Unlike true Generations rules, this uses weighted neighbor sums:
    - neighbor_sum = sum of all neighbor values (0 to 8*(num_states-1))
    - Dying cells (state 2+) DO contribute to the sum

    This creates different dynamics than true Generations but is much faster
    and can produce interesting patterns.

    Args:
        birth: Set/list of neighbor sums that cause birth (center=0 → 1)
        survival: Set/list of neighbor sums that cause survival (center=1 stays 1)
        num_states: Number of states (default 3)

    Returns:
        Tuple of (rule, rule_data_list) ready to use or pass via -x
    """
    birth = set(birth)
    survival = set(survival)

    rule = SumRule(num_states=num_states, transition=TransitionType.DIRECT)

    for idx, counts in enumerate(rule.counts):
        # counts = (neighbor_sum, center)
        neighbor_sum = counts[0]
        center = counts[1]

        if center == 0:
            # Dead cell - check birth condition
            rule.rule_data[idx] = 1 if neighbor_sum in birth else 0
        elif center == 1:
            # Alive cell - check survival condition
            rule.rule_data[idx] = 1 if neighbor_sum in survival else 2
        else:
            # Dying cell (state 2+) - progress through dying states
            if center == num_states - 1:
                rule.rule_data[idx] = 0
            else:
                rule.rule_data[idx] = center + 1

    rule.sync()
    return rule, rule.rule_data.tolist()


# Pre-defined Generations rules: (birth, survival, num_states)
# From Wolfram Demonstrations: {{survival}, {birth}, states}
GENERATIONS_RULES = {
    # 3-state rules
    "brain": ([2], [], 3),                          # Brian's Brain
    "brain6": ([2, 4, 6], [6], 3),                  # Brain 6
    "frogs": ([3, 4], [1, 2], 3),                   # Frogs
    "lines": ([4, 5, 8], [0, 1, 2, 3, 4, 5], 3),    # Lines
    "crossedon": ([3, 5, 6, 7, 8], [3, 4, 5, 6, 7], 3),  # Crossed On

    # 4-state rules
    "starwars": ([2], [3, 4, 5], 4),                # Star Wars
    "caterpillars": ([3, 7, 8], [1, 2, 4, 5, 6, 7], 4),  # Caterpillars
    "orthogo": ([2], [3], 4),                       # OrthoGo
    "sedimental": ([2, 5, 6, 7, 8], [4, 5, 6, 7, 8], 4),  # SediMental

    # 5-state rules
    "transers": ([2, 6], [3, 4, 5], 5),             # Transers
    "banners": ([3, 4, 5, 7], [2, 3, 6, 7], 5),     # Banners
    "glissergy": ([2, 4, 5, 6, 7, 8], [3, 5, 6, 7, 8], 5),  # Glissergy
    "spirals": ([2, 3, 4], [2], 5),                 # Spirals
    "wanderers": ([3, 4, 6, 7, 8], [3, 4, 5], 5),   # Wanderers

    # 6-state rules
    "transers2": ([2, 6], [0, 3, 4, 5], 6),         # Transers II
    "sticks": ([2], [3, 4, 5, 6], 6),               # Sticks
    "worms": ([2, 5], [3, 4, 6, 7], 6),             # Worms
    "frozenspirals": ([2, 3], [3, 5, 6], 6),        # Frozen Spirals
    "livingontheedge": ([3], [3, 4, 5], 6),         # Living on the Edge
    "prairieonfire": ([3, 4], [3, 4, 5], 6),        # Prairie on Fire
    "softfreeze": ([3, 8], [1, 3, 4, 5, 8], 6),     # Soft Freeze
    "rake": ([2, 6, 7, 8], [3, 4, 6, 7], 6),        # Rake
    "snake": ([2, 5], [0, 3, 4, 6, 7], 6),          # Snake

    # 8-state rules
    "belzhab": ([2, 3], [2, 3], 8),                 # BelZhab
    "cooties": ([2], [2, 3], 8),                    # Cooties
    "lava": ([4, 5, 6, 7, 8], [1, 2, 3, 4, 5], 8),  # Lava
    "meteorguns": ([3], [0, 1, 2, 4, 5, 6, 7, 8], 8),  # Meteor Guns
    "swirl": ([3, 4], [2, 3], 8),                   # Swirl
    "rainzha": ([2, 3], [2], 8),                    # RainZha
}

# Pre-defined rules for SumRule variant (weighted sums, different dynamics)
GENERATIONS_SUM_RULES = {
    "brain": ([2], []),                    # B2/S - like Brian's Brain
    "gol3": ([3], [2, 3]),                 # GOL with decay state
    "coral": ([3], [4, 5, 6, 7, 8]),       # Coral-like growth
    "maze": ([3], [1, 2, 3, 4, 5]),        # Maze patterns
    "flash": ([2], [0]),                   # Flashing patterns
}


