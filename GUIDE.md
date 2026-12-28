# Usage and troubleshooting

Follow the [installation instructions](README.md#install), restart ComfyUI and import [the workflow](SeedVR2_Video_Upscaler.json).

## Preview a segment

Connect Load Video, Load Diffusion Model and Load VAE directly to **SeedVR2 Video Upscaler by magshawk**. Select a clip, enable `test_one_part` and click **Run**. The server console shows progress and the output path. Look for the video preview on the node, or open the saved MP4 directly. Save Video also exports the test result if connected.

To finish the video, disable `test_one_part` and click **Run** again. The first segment is reused. A clip that fits in one batch may already have a final MP4.

## Export and preview

The `video` output points to the saved file. You can use it without loading the whole clip into memory. The upscaler also runs as a standalone output node. Existing workflows can keep the output unconnected.

- **Save Video** is the simplest way to name a file. Set `filename_prefix` to a name or relative path without an extension. The example uses `video/SeedVR2`. Available formats and codecs depend on your ComfyUI build. ComfyUI 0.49.2 includes MP4, MKV, WebM and MOV. Changing codec can take extra time and introduce another lossy encode. Exporting to ProRes cannot recover detail lost in the H.264 master.
- **Other nodes** can take the same VIDEO output. If a node expects IMAGE batches, Get Video Components can decode the entire video into RAM. Avoid that route for long clips on memory-constrained systems.
- **Assets** and inline previews depend on your ComfyUI version and settings. The upscaler reports the file using ComfyUI’s video preview format. The master and a separate export may both appear. An output folder scan may also find individual segments. Use the console path if the preview is unavailable.

## Automatic cleanup

Leave `delete_parts_after_merge` off to retain all segments. Turning it on adds a full decode check and removes only the segments used in the verified merge. A failed merge or validation keeps the segments. Tests never trigger cleanup. The original input, master, job metadata and unrelated files are preserved.

After cleanup, `cleaned.json` identifies the verified master so you can change export settings without repeating SeedVR2 inference. Keep it alongside `final.mp4`. If the master is missing or changed, the next full run may upscale again. Use a new `job_name` to deliberately start fresh. Manual merging requires retained segments.

## Tune memory use

The example uses 3B INT8, 9 frames, 2× scaling and 256-pixel VAE tiles. If you run out of memory, try 5 frames, then reduce the scale to 1.5× or 1.25×. For VAE memory errors, try 128-pixel tiles. Smaller tiles can leave visible seams. If memory permits, try 13 or 17 frames to improve consistency across frames.

Each batch after the first includes the previous final frame as context. The node removes that duplicate before saving and trims padding from the last batch. Brightness and detail can still vary at boundaries.

The node uses SeedVR2 preprocessing and conditioning, a tiled VAE, one Euler step with the simple scheduler, CFG 1, a fixed seed and no color correction. ComfyUI may keep weights and allocated GPU memory between batches.

## Frame timing

The output uses a constant frame rate. If the reported base and average rates differ by more than 0.1%, or only one is usable, FFmpeg converts timestamps while decoding. The node prefers the average rate and falls back to the base rate. This can repeat or drop frames to preserve playback timing. No intermediate video is required.

The console shows the selected rate. A question mark in the progress count means the final frame count is unknown until decoding finishes. Check audio sync on the full output if the source has irregular timestamps.

## Recover a job

Use the same source file, filename, models and settings after restarting ComfyUI. The node reads the source from the beginning and skips upscaling for completed segments with the expected frame count. It replaces incomplete partial files. Move any damaged segment out of the job folder before retrying.

Change `job_name` after replacing model weights under the same filename or to start a separate job. Avoid concurrent runs in the same folder.

## Merge manually

If only the merge failed, rerun the job first. You can also run the following command from the job folder once all segments and `parts.txt` are present. Replace the source path with your original video.

```bash
ffmpeg -n -f concat -safe 1 -i parts.txt -i "/path/to/original.mp4" -map 0:v:0 -map '1:a:0?' -c:v copy -c:a aac -b:a 192k manual.mp4
```

The node pads odd output dimensions by one pixel for H.264 encoding. See [format limits](README.md#limits) before processing a long clip. If a job fails, keep the traceback from the ComfyUI console for troubleshooting.
