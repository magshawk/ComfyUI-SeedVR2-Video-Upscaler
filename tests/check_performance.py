"""Test timing and resume accounting without requiring ComfyUI or a GPU."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from performance import Performance
from parts import run, check


def counters():
    cuda = Mock()
    cuda.max_memory_allocated.side_effect = [6 * 2**30, 4 * 2**30]
    clock = iter([0, 2, 5, 6, 8, 10, 11])
    perf = Performance(cuda, 'cuda:1', lambda: next(clock))
    perf.begin(1)
    perf.stage('sampling', gpu=True)
    perf.finish(1, 20, False)
    perf.begin(7)
    perf.finish(2, 20, True)
    output = StringIO()
    with redirect_stdout(output):
        perf.report()
    assert '5.00s/batch | 4.000 fps' in output.getvalue()
    assert '6.00 GiB' in output.getvalue()
    assert perf.totals['sampling'] == 3
    assert cuda.reset_peak_memory_stats.call_count == 2
    cuda.synchronize.assert_called_with('cuda:1')
    assert cuda.synchronize.call_count == 5


def integration(root):
    source = root / 'input.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                    'testsrc2=size=96x64:rate=25', '-frames:v', '19', str(source)], check=True)
    for limit, expected in [(1, (4, 1, 0, 0)), (0, (15, 3, 1, 1)), (0, (0, 0, 4, 0))]:
        perf = Performance()
        def process(seq, target):
            perf.stage('sampling', gpu=True)
            return seq.copy()
        result = run(source, root, {}, 9, process, limit=limit, perf=perf, temporal_overlap=5)
        check(result, 4 if limit else 19)
        perf.report()
        assert (perf.frames, perf.batches, perf.reused, perf.replays) == expected
        assert (perf.merge_seconds is None) == bool(limit)
        assert perf.peak is None
        if perf.batches:
            assert 'video encode' in perf.totals
            assert abs(sum(perf.totals.values()) - perf.seconds) < 1e-6


def large_windows(root):
    source = root / 'large.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                    'testsrc2=size=96x64:rate=24', '-frames:v', '144', str(source)], check=True)
    for size, last in [(81, 69), (97, 53), (129, 21)]:
        perf = Performance()
        seen = []

        def process(seq, target):
            seen.append(len(seq))
            return seq.copy()

        result = run(source, root, {}, size, process, perf=perf, temporal_overlap=5,
                     save_disk_space=True)
        check(result, 144)
        assert seen == [size, last]
        assert (perf.frames, perf.batches, perf.reused) == (144, 2, 0)


counters()
with TemporaryDirectory() as tmp:
    integration(Path(tmp))
    large_windows(Path(tmp))
print('OK timing, peak memory, overlap, short batch, resume, cache and merge')
