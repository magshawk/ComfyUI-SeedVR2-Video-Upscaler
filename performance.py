"""Per-run console diagnostics. No changes to workflow inputs or cache keys."""
from collections import Counter
from time import perf_counter


class Performance:
    def __init__(self, cuda=None, device=None, clock=perf_counter):
        self.clock = clock
        self.started = clock()
        self.cuda = cuda
        self.device = device
        self.frames = self.batches = self.reused = self.replays = 0
        self.seconds = 0.0
        self.totals = Counter()
        self.peak = None
        self.merge_seconds = None

    def _sync(self):
        if self.cuda is not None:
            self.cuda.synchronize(self.device)

    def begin(self, read_started):
        self.batch_start = read_started
        self.times = {}
        self._sync()
        if self.cuda is not None:
            # PyTorch peak counters are shared across this process on the device.
            self.cuda.reset_peak_memory_stats(self.device)
        self.last = self.clock()
        self.times['read+prepare'] = self.last - read_started

    def stage(self, name, gpu=False):
        if gpu:
            self._sync()
        now = self.clock()
        self.times[name] = now - self.last
        self.last = now

    @staticmethod
    def memory(value):
        return 'n/a' if value is None else f'{value / 2**30:.2f} GiB'

    @staticmethod
    def breakdown(values):
        return ' | '.join(f'{k} {v:.2f}s' for k, v in values.items())

    def finish(self, index, frames, replay):
        self.stage('finish', gpu=True)
        elapsed = self.last - self.batch_start
        peak = None
        if self.cuda is not None:
            peak = self.cuda.max_memory_allocated(self.device)
            self.peak = max(self.peak or 0, peak)
        if replay:
            self.replays += 1
            result = 'overlap replay'
        else:
            self.frames += frames
            self.seconds += elapsed
            self.batches += 1
            self.totals.update(self.times)
            result = f'{frames} output frames, {frames / max(elapsed, 1e-9):.3f} fps'
        print(f'SeedVR2 | Batch {index} timing | {elapsed:.2f}s | {result} | '
              f'peak allocated {self.memory(peak)}\n  {self.breakdown(self.times)}', flush=True)

    def report(self):
        wall = self.clock() - self.started
        print(f'SeedVR2 | Performance | node {wall:.2f}s | {self.batches} new batches | '
              f'{self.reused} reused parts | {self.replays} overlap replays | '
              f'peak allocated {self.memory(self.peak)}', flush=True)
        if self.batches:
            print(f'  New batches | {self.frames} output frames | '
                  f'{self.seconds / self.batches:.2f}s/batch | '
                  f'{self.frames / max(self.seconds, 1e-9):.3f} fps\n'
                  f'  Stage totals | {self.breakdown(self.totals)}', flush=True)
        if self.merge_seconds is not None:
            print(f'  Merge and verification | {self.merge_seconds:.2f}s', flush=True)
