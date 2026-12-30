"""Exercise node progress with a simulated ComfyUI hook and real FFmpeg."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess as sp
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from job_progress import JobProgress, mapped_progress, estimate_frames
from parts import run, check


class Hooks:
    def __init__(self, fn):
        self.PROGRESS_BAR_HOOK = fn

    def set_progress_bar_global_hook(self, fn):
        self.PROGRESS_BAR_HOOK = fn


def mapping():
    events = []
    def original(value, total, preview=None, prompt_id=None, node_id=None):
        events.append((value, total, preview, prompt_id, node_id))
    utils = Hooks(original)
    job = JobProgress(lambda n: original(n, 1000))
    job.plan({}, 25, 100, 9, 8, False)
    job.begin(1, 9, False)
    job.stage(.25, .70)
    try:
        with mapped_progress(utils, '13', job.translate):
            bar = utils.PROGRESS_BAR_HOOK
            bar(1, 1, b'preview', node_id='13')
            assert events[-1] == (78, 1000, b'preview', None, '13')
            bar(0, 1, None)
            assert events[-1][0] == 78
            bar(1, 3, None, 'prompt', '14')
            assert events[-1] == (1, 3, None, 'prompt', '14')
            with ThreadPoolExecutor(1) as pool:
                pool.submit(bar, 2, 7, None).result()
            assert events[-1][:2] == (2, 7)
            raise InterruptedError()
    except InterruptedError:
        pass
    assert utils.PROGRESS_BAR_HOOK is original
    bar(1, 4)
    assert events[-1][:2] == (1, 4)
    with mapped_progress(utils, '13', job.translate):
        utils.set_progress_bar_global_hook(print)
    assert utils.PROGRESS_BAR_HOOK is print


def estimates():
    assert estimate_frames({'duration': '61.64'}, 25, 240) == (1541, True)
    assert estimate_frames({'container_duration': '2.4'}, 25, 0) == (60, True)
    assert estimate_frames({}, 25, 0) == (0, True)
    times = iter([0, 1, 1, 11])
    values = []
    job = JobProgress(values.append, lambda: next(times))
    job.plan({}, 25, 41, 9, 8, False)
    with redirect_stdout(StringIO()) as log:
        job.begin(1, 9, True)
        job.finish_batch()
        job.begin(2, 8, False)
        job.finish_batch()
    assert 'Batch 2/5 | 1 reused | 0.80 fps | Upscale ETA ~00:00:30' in log.getvalue()
    job = JobProgress(values.append)
    job.plan({}, 25, 0, 9, 4, False)
    job.begin(1, 4, False)
    job.finish_batch()
    assert job.value == 20


def integration(root):
    src = root / 'source.mkv'
    sp.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=25',
            '-frames:v', '21', str(src)], check=True)
    for compact in (True, False):
        for test in (True, False):
            values = []
            job = JobProgress(values.append)
            def process(seq, target):
                for start, end in ((.05, .25), (.25, .70), (.70, .92)):
                    job.stage(start, end)
                    values.extend(job.translate(f) for f in (0, .5, 1, 0))
                return seq.copy()
            master = run(src, root, {}, 9, process, limit=int(test), job=job,
                         temporal_overlap=5, delete_parts=True, save_disk_space=compact)
            check(master, 4 if test else 21)
            assert job.index == (1 if test else 4)
            assert job.cached == (0 if test else 1)
            assert values == sorted(values) and values[0] == 0 and max(values) < 1000
            assert 950 in values
            if not test:
                assert 980 in values and 990 in values
            job.mark(1000)
            assert values[-1] == 1000


mapping()
estimates()
with TemporaryDirectory() as tmp:
    integration(Path(tmp))
print('OK monotonic job progress, nested hooks, interrupt, isolation, ETA, merge and verification')
