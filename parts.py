import json, hashlib, subprocess as sp, shutil, re
from pathlib import Path
from fractions import Fraction
import numpy as np

def probe(path,count=False):
    args=['ffprobe','-v','error','-show_streams','-of','json']
    if count: args+=['-count_packets']
    streams=json.loads(sp.check_output(args+[str(path)]))['streams']
    return next(s for s in streams if s['codec_type']=='video'),any(s['codec_type']=='audio' for s in streams)

def check(path,num):
    stream,_=probe(path,True)
    if int(stream['nb_read_packets'])!=num:
        raise ValueError(f'Unexpected frame count in {path}. Expected {num} frames.')

def encode(path,images,fps):
    num,h,w,c=images.shape
    if c!=3 or images.dtype!=np.uint8 or not num: raise ValueError('Expected a nonempty batch of 8-bit RGB frames.')
    tmp=path.with_suffix('.partial.mp4')
    args=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
          '-framerate',str(fps),'-i','pipe:0','-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2',
          '-c:v','libx264','-pix_fmt','yuv420p','-threads','3','-preset','fast','-crf','15',
          '-bf','0','-video_track_timescale',str(fps.numerator*100),str(tmp)]
    with sp.Popen(args,stdin=sp.PIPE) as p:
        for frame in images: p.stdin.write(frame.tobytes())
        p.stdin.close()
        if p.wait(): raise RuntimeError('FFmpeg could not save the video segment. Check free disk space and libx264 support.')
    check(tmp,num)
    tmp.replace(path)

def merge(folder,source,files,num,audio,fps,verify_decode=False):
    tick=fps.denominator*100
    listing=folder/'parts.txt'
    listing.write_text(''.join(f"file '{f.name}'\n" for f in files))
    tmp=folder/'final.partial.mp4'
    args=['ffmpeg','-v','error','-nostdin','-y','-f','concat','-safe','1','-i',str(listing),
          '-i',str(source),'-map','0:v:0','-map','1:a:0?','-c:v','copy','-c:a','aac','-b:a','192k',
          '-bsf:v',f'setts=pts=N*{tick}:dts=N*{tick}:duration={tick}',
          '-video_track_timescale',str(fps.numerator*100),'-movflags','+faststart',str(tmp)]
    sp.run(args,check=True)
    check(tmp,num)
    if audio and not probe(tmp)[1]: raise RuntimeError('The merged video is missing its audio track.')
    if verify_decode:
        # Decode the candidate to a null sink before replacing a good master.
        sp.run(['ffmpeg', '-v', 'error', '-nostdin', '-xerror', '-i', str(tmp),
                '-map', '0:v:0', '-map', '0:a:0?', '-f', 'null', '-'], check=True)
    tmp.replace(folder/'final.mp4')


def master_info(path, frames):
    stat = path.stat()
    return dict(frames=frames, size=stat.st_size, modified_ns=stat.st_mtime_ns)


def reusable_master(folder, audio):
    """A verified master survives segment cleanup and can feed another export."""
    marker = folder / 'cleaned.json'
    path = folder / 'final.mp4'
    if not marker.is_file() or not path.is_file() or path.is_symlink():
        return None
    try:
        info = json.loads(marker.read_text())
        if info != master_info(path, info['frames']):
            return None
        check(path, info['frames'])
        if audio and not probe(path)[1]:
            return None
    except (OSError, ValueError, TypeError, KeyError, StopIteration, sp.CalledProcessError):
        return None
    return path


def remove_segments(folder, files, frames):
    # Only unlink the exact segments used in this merge. Never use a glob.
    tmp = folder / 'cleaned.partial.json'
    tmp.write_text(json.dumps(master_info(folder / 'final.mp4', frames)))
    tmp.replace(folder / 'cleaned.json')
    for path in files:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            print(f'SeedVR2: could not delete {path}: {error}', flush=True)


def output_rate(meta):
    """Use the average playback rate. A different base rate alone cannot prove VFR."""
    def read_rate(key):
        try:
            rate = Fraction(str(meta.get(key)))
        except (ValueError, ZeroDivisionError):
            return None
        return rate if 0 < rate <= 240 else None

    avg = read_rate('avg_frame_rate')
    base = read_rate('r_frame_rate')
    if avg is None and base is None:
        raise ValueError('No usable frame rate in the video metadata (expected up to 240 fps).')
    rate = avg or base
    # Bound the MP4 track timescale while keeping rates such as 24000/1001 exact.
    fps = rate.limit_denominator(10000)
    if not fps:
        raise ValueError('Video frame rate is too low to encode.')
    return fps, avg is None or base is None or abs(base / avg - 1) > Fraction(1, 1000)


def run(source,root,settings,size,process,stop=lambda:None,progress=lambda a,b:None,limit=0,delete_parts=False):
    if not all(shutil.which(x) for x in ('ffmpeg','ffprobe')):
        raise RuntimeError('Install ffmpeg and ffprobe on the computer running ComfyUI.')
    source=Path(source).resolve(strict=True)
    meta,audio=probe(source)
    if meta.get('color_transfer') in ('smpte2084','arib-std-b67'):
        raise ValueError('Convert HDR footage to SDR before upscaling.')
    fps, normalize = output_rate(meta)
    w,h=meta['width'],meta['height']
    for side in meta.get('side_data_list',[]):
        if abs(side.get('rotation',0))%180==90: w,h=h,w
    conf=dict(version=1,file=source.name,frames=size,settings=settings,fps=str(fps))
    if normalize:
        conf['timing'] = 'cfr-v1'
        print(f"SeedVR2: normalizing timestamps to {float(fps):.6g} fps "
              f"(avg={meta.get('avg_frame_rate')}, base={meta.get('r_frame_rate')})", flush=True)
    key=hashlib.sha256(json.dumps(conf,sort_keys=True).encode())
    with source.open('rb') as f:
        while buf:=f.read(4194304):
            stop();key.update(buf)
    folder=Path(root)/(re.sub('[^a-zA-Z0-9_-]','_',source.stem)[:52]+'_'+key.hexdigest()[:16])
    folder.mkdir(parents=True,exist_ok=True)
    if not limit and not (folder / 'part_000001.mp4').exists():
        master = reusable_master(folder, audio)
        if master is not None:
            print(f'SeedVR2: reusing verified master {master}', flush=True)
            return master
    (folder/'job.json').write_text(json.dumps(conf,indent=2))
    # Resampling can duplicate or drop frames. Only the decoder knows the final count.
    count = str(meta.get('nb_frames', ''))
    total = int(count) if count.isdecimal() and not normalize else 0
    done=0
    files=[]
    previous=None
    frame_bytes=w*h*3
    args=['ffmpeg','-v','error','-nostdin','-threads','2','-i',str(source),'-map','0:v:0',
          '-vsync','0']
    if normalize:
        args += ['-vf', f'setpts=PTS-STARTPTS,fps=fps={fps}:round=near']
    args += ['-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    print(f'SeedVR2 → {folder}',flush=True)
    if limit: args[-1:-1]=['-frames:v',str(size)]
    with sp.Popen(args,stdout=sp.PIPE) as reader:
        try:
            while True:
                stop()
                want=size if previous is None else size-1
                raw=reader.stdout.read(frame_bytes*want)
                if not raw: break
                if len(raw)%frame_bytes: raise ValueError('FFmpeg returned an incomplete video frame.')
                batch=np.frombuffer(raw,np.uint8).reshape(-1,h,w,3)
                n=len(batch)
                part=folder/f'part_{len(files)+1:06}.mp4'
                if part.exists():
                    check(part,n)
                else:
                    skip=int(previous is not None)
                    seq=np.concatenate(([previous] if skip else [])+[batch])
                    pad=(1-len(seq))%4
                    if pad: seq=np.concatenate([seq,np.repeat(seq[-1:],pad,axis=0)])
                    print(f'{part.name} • {n} new frames',flush=True)
                    out=process(seq)
                    if len(out)!=len(seq): raise ValueError(f'SeedVR2 returned {len(out)} frames. Expected {len(seq)}.')
                    stop()
                    encode(part,out[skip:skip+n],fps)
                    del out,seq
                previous=batch[-1:].copy()
                del raw,batch
                files.append(part)
                done+=n
                progress(done,total)
                if limit and len(files)>=limit and n==want and (not total or done<total):
                    return part
            if reader.wait(): raise RuntimeError('FFmpeg could not decode the entire video.')
        finally:
            if reader.poll() is None:
                reader.terminate()
                reader.stdout.close()
    if not done or (total and total!=done):
        raise ValueError(f'Decoded {done} frames. Expected {total}. Saved segments are in {folder}.')
    stop()
    cleanup = delete_parts and not limit
    merge(folder, source, files, done, audio, fps, verify_decode=cleanup)
    if cleanup:
        stop()
        remove_segments(folder, files, done)
    else:
        (folder / 'cleaned.json').unlink(missing_ok=True)
    return folder/'final.mp4'
