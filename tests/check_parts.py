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
     def fn(x):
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
    assert first.name == 'part_000001.mp4'
    out = run(*args)
    video, sound = probe(out)
    assert sound and Fraction(video['avg_frame_rate']) == rate
    assert abs(float(video['duration']) - 2) <= 1 / float(rate)
    assert len(seen) == (int(video['nb_frames']) - 1 + 7) // 8
    print('OK variable frame rate', rate, video['duration'])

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
    assert preview.is_file() and preview.name == 'part_000001.mp4'
    master = run(*args)
    original = master.read_bytes()
    segments = sorted(master.parent.glob('part_*.mp4'))
    assert len(segments) == 2
    unrelated = master.with_name('part_999999.mp4')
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
