import sys
import subprocess as sp
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parts import run, check, probe

with TemporaryDirectory() as tmp:
    for n,rate,sound in [(26,'24000/1001',True),(17,'25',False),(2,'30',False),(18,'24',True)]:
     src=Path(tmp)/Path(f'test{n}.mp4')
     sp.run(['ffmpeg','-v','error','-y','-f','lavfi','-i',f'testsrc2=size=96x64:rate={rate}']+(['-f','lavfi','-i','sine=duration=1'] if sound else [])+['-frames:v',str(n),str(src)],check=True)
     seen=[]
     def fn(x, target):
        seen.append(len(x))
        return x.repeat(2,1).repeat(2,2)
     args=[src,Path(tmp)/'jobs',{},9,fn]
     first=run(*args,limit=1)
     out=run(*args)
     check(out,n)
     assert probe(out)[1]==sound and probe(out)[0]['width']==192
     assert len(seen)==max(1,(n-1+7)//8),seen
     assert all(i%4==1 and i<=9 for i in seen)
     assert Fraction(probe(out)[0]['avg_frame_rate'])==Fraction(rate)
     print('OK',n,seen,probe(out)[0]['avg_frame_rate'])

from parts import output_rate

assert output_rate({'avg_frame_rate': '24000/1001', 'r_frame_rate': '24/1'}) == (Fraction(24000,1001), False)
assert output_rate({'avg_frame_rate': '0/0', 'r_frame_rate': '25/1'}) == (25, True)
assert output_rate({'avg_frame_rate': '30/1', 'r_frame_rate': 'N/A'}) == (30, True)
assert output_rate({'avg_frame_rate': '24/1', 'r_frame_rate': '1000/1'}) == (24, True)
try:
    output_rate({'avg_frame_rate': '0/0', 'r_frame_rate': '0/0'})
except ValueError:
    pass
else:
    raise AssertionError('Missing timing information must be rejected')

with TemporaryDirectory() as tmp:
    src = Path(tmp) / 'variable (1).mp4'
    sp.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=30:duration=2',
            '-f', 'lavfi', '-i', 'sine=duration=2', '-vf', "select='gte(n,30)+not(mod(n,2))'",
            '-fps_mode', 'vfr', '-bf', '0', '-c:v', 'libx264', '-c:a', 'aac', str(src)], check=True)
    meta, _ = probe(src)
    rate, normalize = output_rate(meta)
    assert normalize and Fraction(meta['r_frame_rate']) != Fraction(meta['avg_frame_rate'])
    seen = []
    args = [src, Path(tmp)/'jobs', {}, 9, fn]
    first = run(*args, limit=1)
    assert first.name == 'part_000001.mkv'
    out = run(*args)
    video, sound = probe(out, True)
    assert sound and Fraction(video['avg_frame_rate']) == rate
    duration = float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(out)]))
    assert abs(duration - 2) <= 1 / float(rate)
    assert len(seen) == (int(video['nb_read_packets']) - 1 + 7) // 8
    print('OK variable frame rate', rate, duration)

# Cleanup is opt-in, excludes previews and unrelated files, and must never run
# on a failed validation. A later export can use the verified file directly.
from unittest.mock import patch

with TemporaryDirectory() as tmp:
    src = Path(tmp) / 'input.mp4'
    sp.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
            'testsrc2=size=96x64:rate=12:duration=1', '-f', 'lavfi', '-i',
            'sine=duration=1', '-c:v', 'libx264', '-c:a', 'aac', str(src)], check=True)
    seen = []
    args = [src, Path(tmp) / 'jobs', {}, 9, fn]
    preview = run(*args, limit=1, delete_parts=True)
    assert preview.is_file() and preview.name == 'part_000001.mkv'
    master = run(*args)
    original = master.read_bytes()
    segments = sorted(master.parent.glob('part_*.mkv'))
    assert len(segments) == 2
    unrelated = master.with_name('part_999999.mkv')
    unrelated.write_bytes(b'keep')
    real_run = sp.run

    def fail_validation(command, **kwargs):
        if '-xerror' in command:
            raise sp.CalledProcessError(1, command)
        return real_run(command, **kwargs)

    with patch('parts.sp.run', side_effect=fail_validation):
        try:
            run(*args, delete_parts=True)
        except sp.CalledProcessError as exc:
            assert '-xerror' in exc.cmd
        else:
            raise AssertionError('Expected a decode verification failure')
    assert master.read_bytes() == original and all(p.exists() for p in segments)
    assert run(*args, delete_parts=True) == master
    assert not any(p.exists() for p in segments)
    assert unrelated.read_bytes() == b'keep' and src.is_file()
    check(master, 12)
    assert probe(master)[1]
    assert run(*args) == master and len(seen) == 2
    master.unlink()
    assert run(*args) == master and len(seen) == 4
    print('OK cleanup, verification failure, re-export and missing master')

# Compare every color sample across multiple lossless segments, including the tail.
import numpy as np
from parts import preview_file

with TemporaryDirectory() as tmp:
    src = Path(tmp) / 'clip.mp4'
    sp.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
            'testsrc2=size=96x64:rate=24000/1001:duration=1', '-f', 'lavfi', '-i',
            'sine=duration=1', '-c:v', 'libx264', '-c:a', 'aac', str(src)], check=True)
    frames = []
    def pattern(batch, target):
        # The first four low bits would disappear in an 8-bit pipeline.
        result = np.random.default_rng(7).integers(0, 65536, batch.shape, dtype=np.uint16)
        frames.extend(result[1 if frames else 0:])
        return result

    args = [src, Path(tmp)/'jobs', {}, 9]
    master = run(*args, pattern)
    assert master.name == 'final.mkv'
    stream, sound = probe(master)
    assert sound and stream['codec_name'] == 'ffv1' and stream['pix_fmt'] == 'gbrp16le'
    raw = sp.check_output(['ffmpeg','-v','error','-i',str(master),'-vsync','0',
                           '-f','rawvideo','-pix_fmt','gbrp16le','pipe:1'])
    decoded = np.frombuffer(raw, '<u2').reshape(-1,3,64,96).transpose(0,2,3,1)
    assert decoded.shape[0] == 24
    np.testing.assert_array_equal(decoded[:,:,:,[2,0,1]], frames[:24])
    pts = sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                           'packet=pts_time','-of','csv=p=0',str(master)], text=True)
    np.testing.assert_allclose([float(t) for t in pts.splitlines()], np.arange(24)*1001/24000, atol=0.00051)
    def audio_samples(file):
        return sp.check_output(['ffmpeg','-v','error','-i',str(file),'-map','0:a:0','-f','f32le','pipe:1'])
    assert audio_samples(src) == audio_samples(master)
    preview = preview_file(master)
    assert preview != master and probe(preview)[0]['codec_name'] == 'h264'
    print('OK exact 16-bit RGB, audio, fractional timestamps and browser preview')
    mp4 = run(*args, fn, save_disk_space=True)
    small = run(*args, fn, save_disk_space=True, mp4_crf=20, delete_parts=True)
    assert len({master.parent, mp4.parent, small.parent}) == 3
    for path in [mp4, small]:
        assert path.name == 'final.mp4' and preview_file(path) == path
        assert probe(path)[0]['codec_name'] == 'h264' and probe(path)[1]
        check(path, 24)
    assert not list(small.parent.glob('part_*.mp4'))
    assert list(mp4.parent.glob('part_*.mp4'))
    print('OK MP4 CRF 15/20 and separate caches')

# A stale container count must not strand a completed job on resume.
from unittest.mock import patch
from parts import verify_frame_total

with TemporaryDirectory() as tmp:
    src = Path(tmp) / 'stale.mp4'
    sp.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=25',
            '-frames:v', '37', str(src)], check=True)
    def stale(path, count=False):
        meta, audio = probe(path, count)
        if path == src:
            meta['nb_frames'] = '24'
        return meta, audio

    with patch('parts.probe', stale):
        for compact in (False, True):
            seen = []
            args = [src, Path(tmp)/'jobs', {}, 17, fn]
            out = run(*args, save_disk_space=compact)
            check(out, 37)
            assert len(seen) == 3
            out.unlink()
            run(*args, save_disk_space=compact)
            check(out, 37)
            assert len(seen) == 3
    try:
        verify_frame_total(src, 33, 24, tmp)
    except ValueError as exc:
        assert 'ffprobe counted 37' in str(exc)
    else:
        raise AssertionError('An unconfirmed count must block the merge')
    print('OK stale metadata, resume and mismatched decode')
