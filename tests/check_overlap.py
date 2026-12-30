"""CPU-only integration checks for temporal blending and recovery."""
import subprocess as sp
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parts import run, check, probe, blend_overlap, effective_overlap


def ffmpeg(*args):
    return sp.check_output(['ffmpeg', '-v', 'error', *map(str, args)])


def samples(path):
    return ffmpeg('-i', path, '-map', '0:a:0', '-f', 'f32le', '-')


def frames(path):
    raw = ffmpeg('-i', path, '-vsync', '0', '-pix_fmt', 'gbrp16le', '-f', 'rawvideo', '-')
    return np.frombuffer(raw, '<u2').reshape(-1, 3, 32, 48).transpose(0, 2, 3, 1)[:, :, :, [2, 0, 1]]


assert [effective_overlap(n, 0) for n in (5, 9, 17, 33)] == [1, 5, 5, 9]
assert [effective_overlap(n, 9) for n in (5, 9, 13, 17)] == [1, 5, 5, 9]
for dtype in (np.uint8, np.uint16):
    maximum = np.iinfo(dtype).max
    for overlap in (5, 9):
        a = np.zeros((overlap, 65, 2, 3), dtype)
        b = np.full_like(a, maximum)
        blend_overlap(a, b, lambda: None)
        np.testing.assert_array_equal(b[:, -1, 0, 0], np.linspace(0, maximum, overlap).round())


def exercise(root, count, size, overlap, blend=True, compact=False, resume=False):
    src = root / f'{count}.mp4'
    if not src.exists():
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=48x32:rate=25',
               '-f', 'lavfi', '-i', f'sine=duration={count/25}',
               '-frames:v', count, '-c:v', 'libx264', '-c:a', 'aac', src)
    rgb = ffmpeg('-i', src, '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-')
    original = np.frombuffer(rgb, np.uint8).reshape(count, 32, 48, 3)
    step = size - overlap
    calls = []
    first_offset = 0

    def scale(batch, target):
        assert len(batch) <= size and len(batch) % 4 == 1
        offset = first_offset + len(calls) * step
        calls.append(offset)
        expected = original[np.minimum(offset + np.arange(len(batch)), count-1)]
        np.testing.assert_array_equal(batch, expected)
        if compact:
            return batch.copy()
        # Add a window-specific texture shift to expose incorrect blends or gaps.
        return batch.astype(np.uint16) * 200 + (offset // step) * 400

    def execute(**kwargs):
        return run(src, root, {}, size, scale, temporal_overlap=overlap,
                   temporal_blend=blend, save_disk_space=compact, **kwargs)

    if resume:
        first = execute(limit=1)
        assert calls == [0] and first.name.startswith('part_')
        calls.clear()
    out = execute()
    windows = 1 + max(0, (count - size + step - 1) // step)
    assert calls == [i * step for i in range(windows)]
    check(out, count)
    assert probe(out)[1]
    if not compact:
        assert samples(src) == samples(out)
        expected = original.astype(np.uint16) * 200
        for i in range(count):
            if blend:
                offset = sum(np.clip((i-start)/(overlap-1), 0, 1) * 400 for start in calls[1:])
            else:
                offset = sum(400 for start in calls[1:] if i >= start+overlap)
            expected[i] += int(offset)
        np.testing.assert_array_equal(frames(out), expected)
    if resume:
        last = calls[-1]
        calls.clear()
        assert execute() == out and calls == []
        sorted(out.parent.glob('part_*.mkv'))[-1].unlink()
        first_offset = last - step
        execute(delete_parts=True)
        assert calls == [last-step, last]
        np.testing.assert_array_equal(frames(out), expected)
        assert not list(out.parent.glob('part_*.mkv'))
        calls.clear()
        assert execute() == out and not calls
    return out.parent


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    a = exercise(root, 19, 9, 5, resume=True)
    b = exercise(root, 19, 9, 5, blend=False)
    assert a != b
    exercise(root, 25, 17, 9)
    exercise(root, 18, 17, 9, compact=True)
    exercise(root, 8, 9, 5)
    exercise(root, 9, 9, 5)
    print('OK frame alignment, blending, audio, partial windows, resume, cleanup and cache isolation')
