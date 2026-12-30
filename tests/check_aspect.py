"""Run without ComfyUI or a GPU. FFmpeg encodes and probes real test clips."""
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parts import check, preview_file, probe, run, video_geometry


for w, h, sar, scale, expected in [
    (960, 540, '3:4', 2, (1920, 1440)),
    (960, 540, '3:4', 1, (960, 720)),
    (720, 576, '16:15', 2, (1536, 1152)),
    (720, 576, '64:45', 2, (2048, 1152)),
    (1440, 1080, '4:3', 1.5, (2880, 1620)),
    (720, 480, '8:9', 2, (1440, 1080)),
    (1080, 1920, '1:1', 2, (2160, 3840)),
]:
    for angle in (0, 90, -90, 180, 270):
        meta = dict(width=w, height=h, sample_aspect_ratio=sar, side_data_list=[dict(rotation=angle)])
        dimensions, _, target = video_geometry(meta, scale)
        assert dimensions == ((h, w) if angle % 180 else (w, h))
        assert target == (expected[::-1] if angle % 180 else expected)
for unknown in (None, 'N/A', '0:1', '0:0', '1:0', '-1:1', ''):
    assert video_geometry(dict(width=320, height=240, sample_aspect_ratio=unknown), 2)[2] == (640, 480)


def ffmpeg(*args):
    sp.run(['ffmpeg', '-v', 'error', '-nostdin', *map(str, args)], check=True)


def exercise(root, sar, rotate, compact, expected):
    src = root / 'input.mp4'
    ffmpeg('-f', 'lavfi', '-i', 'testsrc2=size=96x54:rate=25:duration=0.4',
           '-f', 'lavfi', '-i', 'sine=duration=0.4', '-vf', f'setsar={sar}', src)
    if rotate:
        oriented = root / 'rotated.mp4'
        if b'-display_rotation' in sp.check_output(['ffmpeg', '-hide_banner', '-h', 'full']):
            ffmpeg('-display_rotation:v:0', 90, '-i', src, '-c', 'copy', oriented)
        else:
            ffmpeg('-i', src, '-c', 'copy', '-metadata:s:v:0', 'rotate=90', oriented)
        src = oriented
    seen = []

    def stand_in(batch, target):
        assert batch.shape[1:3] == ((96, 54) if rotate else (54, 96))
        assert target == expected
        seen.append(target)
        return np.zeros((len(batch), target[1], target[0], 3), dtype=np.uint8 if compact else np.uint16)

    args = (src, root, {'scale': 2}, 9, stand_in)
    out = run(*args, save_disk_space=compact)
    assert len(seen) == 2
    check(out, 10)
    for path in (out, preview_file(out), *out.parent.glob('part_*')):
        meta, sound = probe(path)
        assert (meta['width'], meta['height']) == expected
        assert meta['sample_aspect_ratio'] == '1:1'
        if path == out:
            assert sound
    assert run(*args, save_disk_space=compact) == out and len(seen) == 2
    conf = json.loads((out.parent / 'job.json').read_text())
    conf.pop('square_pixels', None)
    legacy = hashlib.sha256(json.dumps(conf, sort_keys=True).encode() + src.read_bytes())
    assert out.parent.name.endswith(legacy.hexdigest()[:16]) == (sar == '1/1')


for case in [('3/4', False, False, (192, 144)), ('3/4', True, True, (144, 192)),
             ('4/3', False, True, (256, 108)), ('1/1', False, False, (192, 108))]:
    with TemporaryDirectory() as tmp:
        exercise(Path(tmp), *case)
print('OK pixel aspect, rotation, square pixels, audio, cache compatibility and isolation')
