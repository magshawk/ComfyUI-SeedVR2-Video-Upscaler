import json, hashlib, subprocess as sp, shutil, re
from pathlib import Path
from fractions import Fraction
import numpy as np

# Restrict every input individually, including nested protocols and concat.
# Raw RGB is supplied by the node via stdin. All other inputs are local files.
FILE_INPUT = ('-protocol_whitelist', 'file', '-i')
PIPE_INPUT = ('-protocol_whitelist', 'pipe', '-i', 'pipe:0')


def probe(path,count=False):
    args=['ffprobe','-v','error','-show_streams','-of','json']
    if count: args+=['-count_packets']
    if not count:
        args += ['-show_entries', 'format=duration']
    info = json.loads(sp.check_output(args + [*FILE_INPUT, str(path)]))
    streams = info['streams']
    video = next(s for s in streams if s['codec_type'] == 'video')
    video['container_duration'] = info.get('format', {}).get('duration')
    return video, any(s['codec_type'] == 'audio' for s in streams)

def verify_frame_total(source, done, expected, folder):
    """Container nb_frames can be stale, e.g. after concatenation."""
    if not done:
        raise ValueError(f'No frames decoded from {source}. Saved segments are in {folder}.')
    if not expected or expected == done:
        return
    print(f'SeedVR2: header reports {expected} frames, decoded {done}. '
          'Verifying the source with ffprobe before merging.', flush=True)
    result = sp.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                     '-count_frames', '-show_entries', 'stream=nb_read_frames',
                     '-of', 'csv=p=0', *FILE_INPUT, str(source)], capture_output=True, text=True)
    counted = result.stdout.strip()
    if result.returncode or result.stderr.strip() or counted != str(done):
        raise ValueError(f'Decoded {done} frames, header reports {expected}, '
                         f'ffprobe counted {counted or "unknown"}. '
                         f'Saved segments are in {folder}. {result.stderr.strip()}')


def check(path,num):
    stream,_=probe(path,True)
    if int(stream['nb_read_packets'])!=num:
        raise ValueError(f'Unexpected frame count in {path}. Expected {num} frames.')

def encode(path, images, fps, crf=15):
    num, h, w, c = images.shape
    lossless = path.suffix == '.mkv'
    if c != 3 or not num or images.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected a nonempty batch of RGB frames.')
    tmp = path.with_suffix('.partial' + path.suffix)
    pixel_format = 'gbrp16le' if lossless else 'rgb24'
    args = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pixel_format,
            '-s', f'{w}x{h}', '-framerate', str(fps), *PIPE_INPUT, '-threads', '3']
    if lossless:
        args += ['-vf', 'setsar=1', '-c:v', 'ffv1', '-level', '3', '-slicecrc', '1', '-pix_fmt', pixel_format]
    else:
        args += ['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1', '-c:v', 'libx264',
                 '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', str(crf),
                 '-bf', '0', '-video_track_timescale', str(fps.numerator * 100)]
    with sp.Popen(args + [str(tmp)], stdin=sp.PIPE) as proc:
        for frame in images:
            if lossless:
                # Write native G, B, R planes, avoiding any RGB-to-YUV conversion.
                for channel in (1, 2, 0):
                    plane = frame[:, :, channel].astype('<u2', copy=False)
                    if frame.dtype == np.uint8:
                        plane = plane * 257
                    proc.stdin.write(plane.tobytes())
            else:
                if frame.dtype != np.uint8:
                    raise ValueError('MP4 expects 8-bit RGB.')
                proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('FFmpeg could not save the segment. Check disk space and codecs.')
    check(tmp, num)
    tmp.replace(path)


def finish_video(args, num, job, start, end, stop):
    if job is None:
        sp.run(args, check=True)
        return
    command = [args[0], '-progress', 'pipe:1', '-nostats', *args[1:]]
    with sp.Popen(command, stdout=sp.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                if line.startswith('frame='):
                    stop()
                    job.mark(start + (end-start) * min(1, int(line[6:]) / num))
            if proc.wait():
                raise sp.CalledProcessError(proc.returncode, command)
        finally:
            if proc.poll() is None:
                proc.terminate()


def merge(folder,source,files,num,audio,fps,verify_decode=False,job=None,stop=lambda:None):
    ext = files[0].suffix
    listing=folder/'parts.txt'
    listing.write_text(''.join(f"file '{f.name}'\n" for f in files))
    tmp = folder / ('final.partial' + ext)
    args=['ffmpeg','-v','error','-nostdin','-y','-f','concat','-safe','1',*FILE_INPUT, str(listing),
          *FILE_INPUT, str(source),'-map','0:v:0','-map','1:a:0?','-c:v','copy']
    if ext == '.mkv':
        # Matroska timestamps have millisecond precision. Round absolute positions
        # instead of accumulating rounding errors from individual segment lengths.
        tick = f'1000*{fps.denominator}/{fps.numerator}'
        pts = f'round(N*{tick})'
        args += ['-bsf:v', f'setts=pts={pts}:dts={pts}:duration=round((N+1)*{tick})-{pts}',
                 '-c:a', 'pcm_f32le']
    else:
        tick = fps.denominator * 100
        args += ['-bsf:v', f'setts=pts=N*{tick}:dts=N*{tick}:duration={tick}',
                 '-video_track_timescale', str(fps.numerator*100), '-movflags', '+faststart']
        if audio:
            codec = sp.check_output(['ffprobe','-v','error','-select_streams','a:0',
                '-show_entries','stream=codec_name','-of','csv=p=0', *FILE_INPUT, str(source)], text=True).strip()
            args += ['-c:a','copy'] if codec == 'aac' else ['-c:a','aac','-b:a','192k']
    args.append(str(tmp))
    finish_video(args, num, job, 950, 980, stop)
    if job:
        job.mark(980, 'Verifying output')
    check(tmp,num)
    if audio and not probe(tmp)[1]: raise RuntimeError('The merged video is missing its audio track.')
    if verify_decode:
        # Decode the candidate to a null sink before replacing a good master.
        finish_video(['ffmpeg', '-v', 'error', '-nostdin', '-xerror', *FILE_INPUT, str(tmp),
                '-map', '0:v:0', '-map', '0:a:0?', '-f', 'null', '-'], num, job, 980, 990, stop)
    tmp.replace(folder / ('final' + ext))


def master_info(path, frames):
    stat = path.stat()
    return dict(frames=frames, size=stat.st_size, modified_ns=stat.st_mtime_ns)


def reusable_master(folder, audio, path):
    """A verified master survives segment cleanup and can feed another export."""
    marker = folder / 'cleaned.json'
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


def remove_segments(folder, files, frames, master):
    # Only unlink the exact segments used in this merge. Never use a glob.
    tmp = folder / 'cleaned.partial.json'
    tmp.write_text(json.dumps(master_info(master, frames)))
    tmp.replace(folder / 'cleaned.json')
    for path in files:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            print(f'SeedVR2: could not delete {path}: {error}', flush=True)


def video_geometry(meta, scale):
    """Return the raw FFmpeg dimensions, oriented SAR and square-pixel target."""
    w, h = meta['width'], meta['height']
    try:
        sar = Fraction(str(meta.get('sample_aspect_ratio')).replace(':', '/'))
        if sar <= 0:
            sar = Fraction(1)
    except (ValueError, ZeroDivisionError):
        sar = Fraction(1)

    # FFmpeg applies display rotation while decoding. A quarter turn also
    # exchanges the physical width and height of each pixel.
    for side in meta.get('side_data_list', []):
        if abs(side.get('rotation', 0)) % 180 == 90:
            w, h = h, w
            sar = 1 / sar
            break

    if sar == 1:
        # Keep the original rounding and job IDs for square-pixel footage.
        target = round(w * scale), round(h * scale)
    else:
        factor = Fraction(str(scale))
        target = (round(w * factor * max(1, sar)),
                  round(h * factor * max(1, 1 / sar)))
    return (w, h), sar, target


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


def effective_overlap(size, requested):
    """Keep at least four new frames and align windows on SeedVR2's four-frame grid."""
    if size < 5 or size % 4 != 1 or requested not in (0, 1, 5, 9):
        raise ValueError('Use a 4n+1 batch size of at least 5 and overlap 0 (auto), 1, 5 or 9.')
    # At most one shared endpoint across three windows. Its weight is exactly 1.
    cap = 9 if size >= 17 else 5 if size >= 9 else 1
    return min(requested or (9 if size >= 33 else 5), cap)


def blend_overlap(previous, current, stop):
    """Crossfade matching frames in place, with exact endpoints and integer rounding."""
    count = len(previous)
    if previous.shape != current[:count].shape or previous.dtype != current.dtype:
        raise ValueError('SeedVR2 changed frame dimensions or precision between batches.')
    current[0] = previous[0]
    # Work in strips so even a 4K RGB16 join needs little temporary RAM.
    steps = count - 1
    for i in range(1, steps):
        stop()
        for y in range(0, current.shape[1], 64):
            dst = current[i, y:y+64]
            mixed = previous[i, y:y+64].astype(np.uint32) * (steps - i)
            mixed += dst.astype(np.uint32) * i
            dst[:] = (mixed + steps // 2) // steps


def run(source,root,settings,size,process,stop=lambda:None,progress=lambda a,b:None,limit=0,delete_parts=False,
        save_disk_space=False,mp4_crf=15,temporal_overlap=1,temporal_blend=True,job=None,perf=None):
    overlap = effective_overlap(size, temporal_overlap)
    blend = overlap > 1 and temporal_blend
    if not all(shutil.which(x) for x in ('ffmpeg','ffprobe')):
        raise RuntimeError('Install ffmpeg and ffprobe on the computer running ComfyUI.')
    if str(source).startswith(('\\\\', '//')):
        raise ValueError('Use a local video file rather than a network share.')
    source=Path(source).resolve(strict=True)
    if not source.is_file() or source.drive.startswith('\\\\'):
        raise ValueError('Select a regular local video file.')
    meta,audio=probe(source)
    if meta.get('color_transfer') in ('smpte2084','arib-std-b67'):
        raise ValueError('Convert HDR footage to SDR before upscaling.')
    fps, normalize = output_rate(meta)
    (w, h), sar, target = video_geometry(meta, settings.get('scale', 1))
    conf=dict(version=1,file=source.name,frames=size,settings=settings,fps=str(fps))
    if sar != 1:
        conf['square_pixels'] = dict(version=1, sar=str(sar), target=target)
        print(f'SeedVR2: {w}x{h}, SAR {sar} -> {target[0]}x{target[1]} square pixels', flush=True)
    if overlap > 1:
        conf.update(temporal_overlap=overlap, temporal_blend=bool(blend))
    print(f'SeedVR2: overlap={overlap}, blend={blend}, stride={size-overlap}', flush=True)
    ext = '.mp4' if save_disk_space else '.mkv'
    if not save_disk_space:
        conf['intermediate'] = 'ffv1-gbrp16le-v1'
    elif mp4_crf != 15:
        conf['intermediate'] = f'h264-crf{mp4_crf}'
    # CRF 15 deliberately keeps the original job ID for existing MP4 segments.
    if normalize:
        conf['timing'] = 'cfr-v1'
        print(f"SeedVR2: normalizing timestamps to {float(fps):.6g} fps "
              f"(avg={meta.get('avg_frame_rate')}, base={meta.get('r_frame_rate')})", flush=True)
    key=hashlib.sha256(json.dumps(conf,sort_keys=True).encode())
    file_bytes = max(1, source.stat().st_size)
    with source.open('rb') as f:
        while buf:=f.read(4194304):
            stop()
            key.update(buf)
            if job:
                job.mark(19 * f.tell() / file_bytes)
    folder=Path(root)/(re.sub('[^a-zA-Z0-9_-]','_',source.stem)[:52]+'_'+key.hexdigest()[:16])
    folder.mkdir(parents=True,exist_ok=True)
    master_path = folder / ('final' + ext)
    if not limit and not (folder / ('part_000001' + ext)).exists():
        master = reusable_master(folder, audio, master_path)
        if master is not None:
            print(f'SeedVR2: reusing verified master {master}', flush=True)
            return master
    (folder/'job.json').write_text(json.dumps(conf,indent=2))
    # Resampling can duplicate or drop frames. Only the decoder knows the final count.
    count = str(meta.get('nb_frames', ''))
    total = int(count) if count.isdecimal() and not normalize else 0
    if job:
        job.plan(meta, fps, total, size, size - overlap, bool(limit))
    done=0
    files=[]
    previous=None
    tail=None
    frame_bytes=w*h*3
    args=['ffmpeg','-v','error','-nostdin','-xerror','-threads','2',*FILE_INPUT, str(source),'-map','0:v:0',
          '-vsync','0']
    if normalize:
        args += ['-vf', f'setpts=PTS-STARTPTS,fps=fps={fps}:round=near']
    args += ['-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    print(f'SeedVR2 → {folder}',flush=True)
    if limit: args[-1:-1]=['-frames:v',str(size + int(blend))]
    with sp.Popen(args,stdout=sp.PIPE) as reader:
        try:
            while True:
                stop()
                skip = 0 if previous is None else overlap
                want = size - skip
                if perf:
                    read_started = perf.clock()
                raw = reader.stdout.read(frame_bytes * want)
                if not raw:
                    break
                if len(raw) % frame_bytes:
                    raise ValueError('FFmpeg returned an incomplete video frame.')
                batch = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
                n = len(batch)
                seq = np.concatenate([previous, batch]) if skip else batch.copy()
                del raw, batch, previous
                # Look ahead without consuming a frame. The final window owns its entire
                # remaining tail, even when it is exactly full or metadata is stale.
                hold = overlap if blend and n == want and reader.stdout.peek(1) else 0
                start = 0 if blend else skip
                end = len(seq) - hold
                index = len(files) + 1
                part = folder / f'part_{index:06}{ext}'
                exists = part.exists()
                if job:
                    job.begin(index, end - start, exists)
                if exists:
                    if perf:
                        perf.reused += 1
                    check(part, end - start)
                # On resume only the last complete window before a gap needs replay.
                # Its outgoing tail is independent of its incoming blend, even when
                # the two touch: the last crossfade sample is entirely current.
                need_tail = hold and (not limit or index < limit)
                replay = need_tail and not (folder / f'part_{index+1:06}{ext}').exists()
                if not exists or replay:
                    pad = (1 - len(seq)) % 4
                    if pad:
                        seq = np.concatenate([seq, np.repeat(seq[-1:], pad, axis=0)])
                    action = 'rebuilding overlap' if exists else f'{n} new frames'
                    print(f'{part.name} • {action}', flush=True)
                    if perf:
                        perf.begin(read_started)
                    out = process(seq, target)
                    if len(out) != len(seq):
                        raise ValueError(f'SeedVR2 returned {len(out)} frames. Expected {len(seq)}.')
                    stop()
                    if not exists:
                        if blend and skip:
                            if tail is None:
                                raise RuntimeError('Missing overlap context. Retry with the same settings.')
                            blend_overlap(tail, out, stop)
                        if perf:
                            perf.stage('blend+checks')
                        encode(part, out[start:end], fps, mp4_crf)
                        if perf:
                            perf.stage('video encode')
                    tail = None
                    if need_tail:
                        tail = out[end:end+hold].copy()
                    if perf:
                        perf.finish(index, end - start, exists)
                    del out
                else:
                    tail = None
                previous = seq[-overlap:].copy()
                del seq
                files.append(part)
                done += end - start
                if job:
                    job.finish_batch()
                progress(done, total if done <= total else 0)
                if limit and len(files) >= limit and (hold or (
                        not blend and n == want and (not total or done < total))):
                    return part
            if reader.wait(): raise RuntimeError('FFmpeg could not decode the entire video.')
        finally:
            if reader.poll() is None:
                reader.terminate()
                reader.stdout.close()
    stop()
    if job:
        job.mark(950, "Checking frame count")
    verify_frame_total(source, done, total, folder)
    stop()
    cleanup = delete_parts and not limit
    if job:
        job.mark(950, "Merging segments and audio")
    if perf:
        merge_start = perf.clock()
    merge(folder, source, files, done, audio, fps, verify_decode=cleanup, job=job, stop=stop)
    if perf:
        perf.merge_seconds = perf.clock() - merge_start
    if cleanup:
        stop()
        if job:
            job.mark(990, "Cleaning up verified segments")
        remove_segments(folder, files, done, master_path)
    else:
        (folder / 'cleaned.json').unlink(missing_ok=True)
    return master_path


def preview_file(master):
    """Return an inexpensive browser preview. Never feed this to the VIDEO socket."""
    if master.suffix == '.mp4':
        return master
    preview = master.with_suffix('.preview.mp4')
    if preview.is_file() and preview.stat().st_mtime_ns >= master.stat().st_mtime_ns:
        return preview
    tmp = preview.with_suffix('.partial.mp4')
    try:
        sp.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-threads', '2', *FILE_INPUT, str(master),
                '-map', '0:v:0', '-map', '0:a:0?', '-vf',
                "scale=w='min(960,iw)':h='min(540,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
                '-c:v', 'libx264', '-threads', '3', '-preset', 'veryfast', '-crf', '24',
                '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
                str(tmp)], check=True)
        tmp.replace(preview)
        return preview
    except (OSError, sp.CalledProcessError) as error:
        print(f'SeedVR2: preview unavailable ({error}). Master saved at {master}', flush=True)
        return None
