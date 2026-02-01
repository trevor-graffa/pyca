"""IPC wrapper for running the rule editor in a separate process."""

import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
from enum import Enum, auto


class Command(Enum):
    """Commands sent from rule editor to main process."""
    READY = auto()
    REFILL = auto()
    SPAWN = auto()
    CLOSE = auto()


def _rule_editor_main(
    shm_rule_name: str,
    shm_usage_name: str,
    rule_length: int,
    num_states: int,
    transition_name: str,
    symtype: str,
    radius: int,
    cmd_conn,
    usage_conn,
    palette: str,
):
    """Main function for the rule editor subprocess."""
    import tkinter as tk
    from pyca.ca import SumRule, SymCountRule, FullRule, GenerationsRule, TransitionType

    # Recreate rule object in subprocess
    transition = TransitionType[transition_name]
    if symtype == "SUM":
        rule = SumRule(num_states=num_states, transition=transition, radius=radius)
    elif symtype == "SYMCOUNT":
        rule = SymCountRule(num_states=num_states, transition=transition)
    elif symtype == "GENERATIONS":
        rule = GenerationsRule(num_states=num_states, transition=transition)
    else:  # FULL
        rule = FullRule(num_states=num_states, transition=transition)

    # Attach to shared memory (track=False - main process manages lifecycle)
    shm_rule = shared_memory.SharedMemory(name=shm_rule_name, track=False)
    shm_usage = shared_memory.SharedMemory(name=shm_usage_name, track=False)

    rule_data = np.ndarray((rule_length,), dtype=np.int8, buffer=shm_rule.buf)
    usage_data = np.ndarray((rule_length,), dtype=np.float64, buffer=shm_usage.buf)

    # Create tkinter root (hidden)
    root = tk.Tk()
    root.attributes('-alpha', 0)
    root.withdraw()

    from pyca.gui.rule_editor import RuleEditor

    def on_rule_change(idx, new_value):
        pass  # Changes visible via shared memory

    def on_refill():
        cmd_conn.send((Command.REFILL, None))

    def on_spawn(new_rule_data):
        cmd_conn.send((Command.SPAWN, new_rule_data.tolist()))

    editor = RuleEditor(
        rule, rule_data, num_states, on_rule_change, on_refill, on_spawn,
        transition=transition, palette=palette
    )

    def check_usage():
        try:
            latest = None
            while usage_conn.poll():
                latest = usage_conn.recv()
            if latest is not None:
                editor.update_usage(np.array(latest))
        except Exception:
            pass
        if editor.is_open():
            root.after(50, check_usage)

    def on_close():
        cmd_conn.send((Command.CLOSE, None))
        editor._on_close()
        root.quit()

    editor.root.protocol("WM_DELETE_WINDOW", on_close)
    cmd_conn.send((Command.READY, None))
    root.after(50, check_usage)

    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        shm_rule.close()
        shm_usage.close()
        cmd_conn.close()
        usage_conn.close()


class RuleEditorProcess:
    """Manages the rule editor subprocess with IPC."""

    def __init__(self, rule, rule_data, num_states, on_refill=None, on_spawn=None, transition=None, palette="default"):
        """
        Start the rule editor in a subprocess.

        Args:
            rule: Rule object (SumRule, SymCountRule, or FullRule)
            rule_data: The rule data array (will be copied to shared memory)
            num_states: Number of cell states
            on_refill: Callback when refill is requested
            on_spawn: Callback when spawn is requested
            transition: TransitionType enum value
            palette: Color palette name
        """
        self._symtype = rule.symtype
        self._radius = getattr(rule, 'radius', 1)
        import atexit
        from pyca.ca import TransitionType

        if transition is None:
            transition = TransitionType.DIRECT

        self.num_states = num_states
        self.rule_length = len(rule_data)
        self.on_refill = on_refill
        self.on_spawn = on_spawn
        self._closed = False
        self._atexit_registered = False
        self._shm_rule_name = None
        self._shm_usage_name = None

        # Create shared memory for rule_data
        self._shm_rule = shared_memory.SharedMemory(
            create=True, size=rule_data.nbytes, track=False
        )
        self._shm_rule_name = self._shm_rule.name
        self._rule_data = np.ndarray(
            rule_data.shape, dtype=rule_data.dtype, buffer=self._shm_rule.buf
        )
        self._rule_data[:] = rule_data

        # Create shared memory for usage data
        usage_size = self.rule_length * np.float64().nbytes
        self._shm_usage = shared_memory.SharedMemory(create=True, size=usage_size, track=False)
        self._shm_usage_name = self._shm_usage.name
        self._usage_data = np.ndarray(
            (self.rule_length,), dtype=np.float64, buffer=self._shm_usage.buf
        )
        self._usage_data[:] = 0

        # Create pipes for IPC
        self._cmd_recv, self._cmd_send = mp.Pipe(duplex=False)
        self._usage_recv, self._usage_send = mp.Pipe(duplex=False)

        # Start subprocess
        self._process = mp.Process(
            target=_rule_editor_main,
            args=(
                self._shm_rule.name,
                self._shm_usage.name,
                self.rule_length,
                num_states,
                transition.name,
                self._symtype,
                self._radius,
                self._cmd_send,
                self._usage_recv,
                palette,
            ),
        )
        self._process.start()

        self._cmd_send.close()
        self._usage_recv.close()

        self._atexit_registered = True
        atexit.register(self._atexit_cleanup)

    @property
    def rule_data(self):
        return self._rule_data

    def wait_ready(self, timeout=5.0):
        if self._cmd_recv.poll(timeout):
            cmd, _ = self._cmd_recv.recv()
            return cmd == Command.READY
        return False

    def _atexit_cleanup(self):
        self.close()

    def update_usage(self, usage_counts):
        if self._closed:
            return
        try:
            self._usage_send.send(usage_counts.tolist())
        except Exception:
            pass

    def poll_commands(self):
        if self._closed:
            return True

        try:
            while self._cmd_recv.poll():
                cmd, data = self._cmd_recv.recv()

                if cmd == Command.REFILL:
                    if self.on_refill:
                        self.on_refill()

                elif cmd == Command.SPAWN:
                    if self.on_spawn:
                        self.on_spawn(np.array(data, dtype=np.int8))

                elif cmd == Command.CLOSE:
                    self._closed = True
                    return True

        except Exception:
            pass

        return False

    def is_open(self):
        if self._closed:
            return False
        if not self._process.is_alive():
            self._closed = True
            return False
        return True

    def close(self):
        if self._closed:
            return

        self._closed = True

        if self._atexit_registered:
            import atexit
            try:
                atexit.unregister(self._atexit_cleanup)
            except Exception:
                pass
            self._atexit_registered = False

        try:
            self._cmd_recv.close()
        except Exception:
            pass
        try:
            self._usage_send.close()
        except Exception:
            pass

        try:
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=1)
        except Exception:
            pass

        if self._shm_rule_name:
            try:
                self._shm_rule.close()
                self._shm_rule.unlink()
            except Exception:
                pass

        if self._shm_usage_name:
            try:
                self._shm_usage.close()
                self._shm_usage.unlink()
            except Exception:
                pass
