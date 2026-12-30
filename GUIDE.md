# Usage and troubleshooting

Follow the [installation instructions](README.md#install), restart ComfyUI and import [the workflow](SeedVR2_Video_Upscaler.json).

## Native progress

Watch **Current node** while the upscaler is running. ComfyUI calculates the workflow total separately. No new widgets or frontend extensions are required.

- 0–2% reads and hashes the source.
- 2–95% tracks completed frames and estimates the current batch's progress through preprocessing, VAE encoding, sampling, decoding and saving. A single-part test uses its own range.
- 95–98% checks the frame count and merges segments with audio.
- 98–100% verifies the result, optionally removes segments and prepares the VIDEO output. A connected Save Video node has its own progress.

These ranges describe work stages, not wall-clock time. The server console shows completed batches, approximate throughput and an ETA for upscaling from the last eight newly processed batches. Reused segments and overlap reconstruction are excluded from timing. A tilde marks estimates. If the frame count is missing or inconsistent, the node estimates it from duration and frame rate when possible. Without a usable total, the console reports completed frames and the bar waits for the merge stage.

The Python integration temporarily routes ComfyUI progress callbacks during SeedVR2 operations. Other threads and explicitly different node IDs pass through unchanged. Test with a fresh job name and a clip spanning several batches. Run `python tests/check_progress.py` for CPU tests with simulated hooks and FFmpeg.

## Preview a segment

Connect **Load Video (No Asset) by magshawk**, Load Diffusion Model and Load VAE directly to **SeedVR2 Video Upscaler by magshawk**. Select a clip, enable `test_one_part` and click **Run**. The server console shows progress and the output path. Look for the test result on Save Video when connected directly, or on the upscaler when used alone.

To finish the video, disable `test_one_part` and click **Run** again. The first segment is reused. A clip that fits in one batch may already have a complete master.

## Original video included in a download

The built-in Load Video can report the original as a preview. Some versions of Assets include that preview in a grouped download. Replace Load Video with **Load Video (No Asset) by magshawk** and connect its VIDEO output to the upscaler. Select the same source and run again. Keep Save Video directly connected to the upscaler.

The new loader returns only a VIDEO value. It works for both test segments and full runs. Uploaded files remain in the input directory and may still appear in the input library. This change applies to new jobs. Previous job history stays unchanged.

## Export and preview

The `video` output points to the full-resolution master. With **save_disk_space** off, the FFV1 master and all segments use MKV. In standalone mode ComfyUI receives a separate H.264 preview up to 960 × 540 for display. The preview may look softer than the actual file. If it fails to encode, the master remains available.

For a ProRes export, leave **save_disk_space** off and select MOV with ProRes in **Save Video**. Keep the MKV master for further editing or re-export. For less disk use, switch **save_disk_space** on. This creates H.264 video before export, so later conversion to ProRes cannot recover discarded information. Changing the intermediate format or active CRF starts a separate job. In FFV1 mode the CRF control is ignored.

The output is file-backed. You can use it without loading the whole clip into memory. The upscaler also runs as a standalone output node. Existing workflows can keep the output unconnected.

- **Save Video** is the simplest way to name a file. Set `filename_prefix` to a name or relative path without an extension. The example uses `video/SeedVR2`. Available formats and codecs depend on your ComfyUI build. ComfyUI 0.49.2 includes MP4, MKV, WebM and MOV. Changing codec can take extra time and introduce another lossy encode.
- **Other nodes** can take the same VIDEO output. If a node expects IMAGE batches, Get Video Components can decode the entire video into RAM. Avoid that route for long clips on memory-constrained systems.
- **Assets** and inline previews depend on your ComfyUI version and settings. When the built-in Save Video takes the upscaler’s VIDEO output directly, only Save Video reports a video for that connection. The master remains on disk even if export fails. If you insert an intermediate processing node, the upscaler reports its own preview as well. A folder scan may still list masters and segments separately. Use the console path if the preview is unavailable.

## Automatic cleanup

Leave `delete_parts_after_merge` off to retain all segments. Turning it on adds a full decode check and removes only the segments used in the verified merge. A failed merge or validation keeps the segments. Tests never trigger cleanup. The original input, master, job metadata and unrelated files are preserved.

After cleanup, `cleaned.json` identifies the verified master so you can change export settings without repeating SeedVR2 inference. Keep it alongside `final.mkv` or `final.mp4`. If the master is missing or changed, the next full run may upscale again. Use a new `job_name` to deliberately start fresh. Manual merging requires retained segments.

## Tune memory use

The example uses 3B INT8, 9 frames, 2× scaling and 256-pixel VAE tiles. If you run out of memory, try 5 frames, then reduce the scale to 1.5× or 1.25×. For VAE memory errors, try 128-pixel tiles. Smaller tiles can leave visible seams. If memory permits, try 13 or 17 frames to improve consistency across frames.

## Temporal overlap

The model sees some of the same source frames in consecutive windows. With blending on, the node gradually changes the weight from the earlier result to the later result for each shared frame. With blending off, the earlier result wins and duplicate frames in the later window are discarded. Both modes trim model padding and keep one output frame per input frame after any frame rate normalization.

| Frames per part | Auto overlap | Largest allowed overlap |
| --- | --- | --- |
| 5 | 1 | 1 |
| 9 or 13 | 5 | 5 |
| 17 to 29 | 5 | 9 |
| 33 to 129 | 9 | 9 |

**1** selects the original single-frame context. **auto** adapts to batch size only. Larger requests are capped to the maximum in the table. The console prints the actual overlap, blending state and stride (new frames per full window). With 17 frames and overlap 5, each subsequent full window advances 12 frames. With overlap 9 it advances 8. Smaller strides require more model calls.

Blending happens on the CPU before segment encoding. It holds the outgoing overlap in system memory, up to about 237 MiB for five 3840 × 2160 RGB16 frames. The model never receives more than the selected batch size. If texture appears soft, try context only or reduce the overlap.

For a visual comparison, run a short clip spanning several windows with `test_one_part` off. Compare overlap 1, then 5 with blending, keeping all other settings fixed. Look at fine textures and movement across joins. A single test segment only checks that the batch fits. When blending a longer clip, that first segment contains just the stride because the remaining frames need the next batch. The last segment includes all remaining frames.

The job folder depends on the effective settings. Blending reprocesses the last complete window before a missing segment to regenerate its overlap. Already saved segments remain unchanged. A fully cached job needs no model calls. For a pre-1.1.0 job, set overlap to 1.

The node uses SeedVR2 preprocessing and conditioning, a tiled VAE, one Euler step with the simple scheduler, CFG 1, a fixed seed and no color correction. ComfyUI may keep weights and allocated GPU memory between batches.

## Pixel aspect ratio

The node reads the sample aspect ratio (SAR) from the first video stream. A missing, invalid or zero ratio is treated as 1:1. When FFmpeg rotates a video by 90 or 270 degrees, the node exchanges width and height and inverts SAR.

For narrow pixels the node expands height. For wide pixels it expands width. It combines this correction and the selected scale in one Lanczos resize before SeedVR2. No additional video file is written. The resize interpolates pixels and is not mathematically lossless. Even at 1× the stored dimensions can change to preserve the intended display shape.

| Stored size | SAR | Output at 2× |
| --- | --- | --- |
| 320 × 240 | 1:1 | 640 × 480 |
| 960 × 540 | 3:4 | 1920 × 1440 |
| 720 × 576 | 16:15 | 1536 × 1152 |
| 720 × 576 | 64:45 | 2048 × 1152 |

These examples assume no rotation. Dimensions are rounded to whole pixels. H.264 may add one row or column for even dimensions. Larger corrected frames can require more VRAM, RAM and disk space. Lower `frames_per_part` or `scale` if needed.

The console prints the corrected dimensions for non-square pixels. Old segments with uncorrected geometry stay in their original folders. Reopen the source and rerun to generate corrected segments. If the file lacks reliable SAR metadata, the node cannot infer the intended shape from its content.

## Frame timing

The output uses a constant frame rate. If the reported base and average rates differ by more than 0.1%, or only one is usable, FFmpeg converts timestamps while decoding. The node prefers the average rate and falls back to the base rate. This can repeat or drop frames to preserve playback timing. No intermediate video is required.

The console shows the selected rate. A question mark in the progress count means the final frame count is unknown until decoding finishes. If the decoded frame count differs from the header, ffprobe recounts the source frames before merging. A failed check preserves the segments. Check audio sync on the full output if the source has irregular timestamps.

## Recover a job

Use the same source file, filename, models and settings after restarting ComfyUI. The node reads the source from the beginning and skips upscaling for completed segments with the expected frame count. It replaces incomplete partial files. Move any damaged segment out of the job folder before retrying.

Change `job_name` after replacing model weights under the same filename or to start a separate job. Avoid concurrent runs in the same folder.

## Merge manually

If only the merge failed, rerun the job first. You can also run the following command from the job folder once all segments and `parts.txt` are present. Replace the source path with your original video. For FFV1 segments use MKV with PCM audio.

```bash
ffmpeg -n -f concat -safe 1 -protocol_whitelist file -i parts.txt -protocol_whitelist file -i "/path/to/original.mp4" -map 0:v:0 -map '1:a:0?' -c:v copy -c:a pcm_f32le manual.mkv
```

For H.264 segments use MP4.

```bash
ffmpeg -n -f concat -safe 1 -protocol_whitelist file -i parts.txt -protocol_whitelist file -i "/path/to/original.mp4" -map 0:v:0 -map '1:a:0?' -c:v copy -c:a aac -b:a 192k manual.mp4
```

The node pads odd output dimensions by one pixel for H.264 encoding. See [format limits](README.md#limits) before processing a long clip. If a job fails, keep the traceback from the ComfyUI console for troubleshooting.

## Benchmarking

Start ComfyUI with `--verbose DEBUG` to print per-stage timing and peak allocated
memory. Normal logging keeps progress and ETA without extra profiling or GPU
synchronization. Debug logging can also increase output from other nodes.


Run the same short clip (about 5 seconds at 30 fps) with **test_one_part off**.
Use a new **job_name** for every run, including repeats. Keep the model,
scale, output settings and source fixed. Set **temporal_overlap** explicitly
to **5**, with blending on. Auto can change the overlap as batch size changes.

| Run | frames_per_part | tile_size |
| --- | ---: | ---: |
| A | 25 | 256 |
| B | 25 | 384 |
| C | 33 | 384 |
| D | 49 | 384 |
| E | 33 | 512 |

Warm up once before comparing runs. Stop increasing memory demand if you run
out of VRAM. Compare the final **Performance** blocks and inspect the output
for changes in texture or visible seams. These are test cases, not speed claims.

- **Node** time includes setup, any cache checks, merging and preview preparation.
  A downstream Save Video node runs separately.
- **New batches** counts output frames once, excluding padding, cached parts
  and overlap replays. FPS is total new output frames divided by the time
  spent on new batches. A fully cached run has no new-batch FPS.
- Stage timings measure elapsed seconds. Read time includes waiting for FFmpeg
  and preparing input. FFmpeg may decode ahead. Sampling includes model loading.
- On CUDA, synchronization at stage boundaries can add overhead. Peak allocated
  memory is the PyTorch allocator peak on ComfyUI's selected device, including
  resident tensors. It excludes unused reserved memory and other processes.
  Debug profiling resets the process-wide peak counters on that device for each
  computed batch, which may affect other profilers. Other backends show n/a.

### Larger batches and higher resolutions

Keep **tiled_vae** on for low-memory operation. Turning it off requests standard
ComfyUI VAE encoding and decoding. The node still batches and blends video.
ComfyUI may retry with tiling on low memory. Record any "retrying with tiled VAE"
warnings. If a job fails, enable tiling or reduce frames per part.

For comparison with [the measured runs](README.md#benchmarks), keep the
same 144-frame source, 1.20× scale, overlap 5, blending on and MP4 CRF 15.
Disable tiled VAE. Increase frames per part gradually from G3 (65) to L (81)
and M (97). Use a fresh job name each time. Each of L and M has one full
batch and one shorter batch. Compare first-batch output fps as well as total
time. For sustained throughput use a longer clip with several full batches.

For a higher-resolution check, try the same source at 2× (1920 × 1440).
Start with 9 frames per part, 256-pixel tiles and **test_one_part** on.
Check memory and image quality before trying larger batches or disabling tiling.
For a complete run use a new job name and turn **test_one_part** off.
Inspect motion and texture across joins and check audio sync.
