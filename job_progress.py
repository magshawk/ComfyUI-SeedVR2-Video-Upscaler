"""Job-wide progress for the built-in ComfyUI node bar and server console."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from threading import Lock, get_ident
from time import monotonic


def estimate_frames(meta, fps, header):
    # Estimates affect display only. Never use them for verification or decoding.
    duration = 0
    for field in ('duration', 'container_duration'):
        try:
            duration = round(Fraction(str(meta.get(field))) * fps)
        except (ValueError, ZeroDivisionError):
            continue
        if duration > 0:
            break
    if duration > 0 and abs(duration - header) > max(2, header / 100):
        return duration, True
    return header or max(duration, 0), not header


def clock(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f'{minutes // 60:02}:{minutes % 60:02}:{seconds:02}'


# ComfyUI copies a shared hook into each new ProgressBar. Install a forwarding
# dispatcher only during inference. Other threads and node IDs pass through.
_scope = ContextVar('seedvr2_stage', default=None)
_lock = Lock()
_users = 0
_dispatch = None


def _dispatcher(original):
    def dispatch(value, total, *args, **kwargs):
        stage = _scope.get()
        node = kwargs.get('node_id', args[2] if len(args) > 2 else None)
        if stage and stage[0] == get_ident() and (node is None or str(node) == stage[1]):
            value, total = stage[2](value / total if total else 0), 1000
        return original(value, total, *args, **kwargs)
    return dispatch


@contextmanager
def mapped_progress(utils, node_id, translate):
    global _users, _dispatch
    with _lock:
        current = getattr(utils, 'PROGRESS_BAR_HOOK', None)
        if _users == 0 and callable(current):
            _dispatch = _dispatcher(current)
            _dispatch.original = current
            utils.set_progress_bar_global_hook(_dispatch)
        enabled = _dispatch is not None and utils.PROGRESS_BAR_HOOK is _dispatch
        if enabled:
            _users += 1
    if not enabled:
        yield
        return
    token = _scope.set((get_ident(), str(node_id), translate))
    try:
        yield
    finally:
        _scope.reset(token)
        with _lock:
            _users -= 1
            if not _users:
                if utils.PROGRESS_BAR_HOOK is _dispatch:
                    utils.set_progress_bar_global_hook(_dispatch.original)
                _dispatch = None


class JobProgress:
    def __init__(self, emit, now=monotonic):
        self.emit = emit
        self.now = now
        self.value = -1
        self.samples = deque(maxlen=8)
        self.cached = 0
        self.done = 0
        self.bounds = (0, 0)
        self.mark(0, 'Analyzing source')

    def advance(self, value):
        self.value = max(self.value, min(1000, int(value)))
        return self.value

    def mark(self, value, label=None):
        if label:
            print(f'SeedVR2 | {label}', flush=True)
        if value > self.value:
            self.emit(self.advance(value))

    def plan(self, meta, fps, header, size, stride, test):
        total, estimated = estimate_frames(meta, fps, header)
        self.total = total
        self.estimated = estimated
        self.size, self.stride, self.test = size, stride, test
        self.mark(20, 'Checking segments')

    def begin(self, index, length, cached):
        self.index, self.length = index, length
        self.reused = cached
        self.started = self.now()
        if not self.test and self.done + length > self.total:
            self.total = 0
        self.bounds = (self.value, self.value)
        if self.test:
            self.bounds = (20, 950)
        elif self.total:
            self.bounds = (self.value, 20 + 930 * (self.done + length) / self.total)

    def span(self, fraction):
        start, end = self.bounds
        return start + (end - start) * max(0, min(1, fraction))

    def stage(self, start, end):
        self.mark(self.span(start))
        self.range = start, end

    def translate(self, fraction):
        start, end = self.range
        return self.advance(self.span(start + (end - start) * max(0, min(1, fraction))))

    def finish_batch(self):
        elapsed = self.now() - self.started
        self.done += self.length
        self.cached += int(self.reused)
        if not self.reused and elapsed > 0:
            self.samples.append(elapsed)
        self.mark(self.span(1))
        count = None
        if self.test:
            count = 1
        elif self.total:
            count = 1 + max(0, (self.total - self.size + self.stride - 1) // self.stride)
        prefix = '~' if self.estimated and not self.test else ''
        status = f'{self.value / 10:.1f}%' if count else f'{self.done} frames'
        line = f'SeedVR2 | {status} | Batch {self.index}/{prefix + str(count) if count else "?"}'
        if self.cached:
            line += f' | {self.cached} reused'
        if self.samples and not self.test:
            mean = sum(self.samples) / len(self.samples)
            line += f' | {self.stride / mean:.2f} fps'
            if count and self.index < count:
                line += f' | Upscale ETA ~{clock((count - self.index) * mean)}'
        print(line, flush=True)
