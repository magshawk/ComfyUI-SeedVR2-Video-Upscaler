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
