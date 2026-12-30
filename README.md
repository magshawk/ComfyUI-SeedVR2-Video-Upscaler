# SeedVR2 Video Upscaler for ComfyUI

**An unofficial community node and example workflow by [magshawk](https://github.com/magshawk).** This project is independent of the [SeedVR2 team](https://github.com/ByteDance-Seed/SeedVR) and ComfyUI.

Upscale videos on GPUs with limited VRAM. The node decodes a few frames at a time, runs SeedVR2 on that batch, and saves each finished segment to disk. FFmpeg joins the segments into a master file and adds the first audio track from the source. You can resume after an interruption.

[Example workflow](SeedVR2_Video_Upscaler.json) · [Model downloads](#model-downloads) · [Benchmarks](#benchmarks) · [Troubleshooting](GUIDE.md)

![Load Video (No Asset), the 3B INT8 model and VAE connected to the SeedVR2 upscaler and Save Video](docs/workflow.png)

*The example workflow uses 2× scaling, 9 frames per batch and a 5-frame overlap with blending enabled.*

## How it saves memory

Loading and resizing every frame of a long video at once can exhaust system RAM. Processing too many frames together can also exhaust VRAM. This node limits the number of frames in each batch and uses tiled VAE encoding and decoding by default. Longer videos take more time and disk space, while the batch size stays fixed.

The model and a single batch still need to fit. At **2×**, a 1280 × 720 clip becomes 2560 × 1440, with four times as many pixels per frame. Start with the 3B model and test one segment before processing a long clip.

## Install

Use ComfyUI with native SeedVR2 support. The node uses ComfyUI’s PyTorch and NumPy environment. Install Git, FFmpeg and ffprobe on the computer running ComfyUI. FFmpeg needs the `ffv1` and `libx264` encoders and `setts` bitstream filter.

On Ubuntu or Debian with ComfyUI in your home directory, run

```bash
sudo apt install git ffmpeg
cd ~/ComfyUI/custom_nodes
git clone https://github.com/magshawk/ComfyUI-SeedVR2-Video-Upscaler.git ComfyUI-SeedVR2-Video-Upscaler-magshawk
```

On other systems, run the same `git clone` command from your ComfyUI `custom_nodes` directory. Make sure ComfyUI can find both `ffmpeg` and `ffprobe` on PATH. The destination folder includes the author name for ComfyUI’s source badge.

## Model downloads

Download **one diffusion model and the VAE**. Save the files in the folders below inside your ComfyUI directory. If you use subfolders, select your files in the two loader nodes.

| Direct download | Save in | Purpose |
| --- | --- | --- |
| [SeedVR2 3B INT8](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) | `models/diffusion_models/` | Default for limited VRAM |
| [SeedVR2 7B INT8](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_int8_convrot.safetensors) | `models/diffusion_models/` | Optional larger model for GPUs with more memory |
| [SeedVR2 EMA VAE FP16](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors) | `models/vae/` | Required for either model |

The files are hosted by [Comfy-Org on Hugging Face](https://huggingface.co/Comfy-Org/SeedVR2). Model weights are downloaded separately.

## First run

1. Restart ComfyUI and drag [SeedVR2_Video_Upscaler.json](SeedVR2_Video_Upscaler.json) from the cloned folder onto the canvas.
2. In **Load Video (No Asset) by magshawk**, replace `example.mp4` with your own SDR video. Check the selections in **Load Diffusion Model** and **Load VAE**. If you downloaded 7B, select it in place of 3B.
3. In **Save Video**, set `filename_prefix` (for example `video/MyClip`) and choose a format and codec. Leave both on `auto` for MP4. The video carries its own timing and audio.
4. In **SeedVR2 Video Upscaler by magshawk**, enable `test_one_part` and click **Run**. Check the server console for the output path and inspect the first silent preview.
5. Turn off `test_one_part` and click **Run** again. The node keeps the first segment and assembles the finished video automatically. When blending, it runs the first window again to rebuild the overlap.

## Quality and disk space

Leave **save_disk_space** off for editing or ProRes delivery. FFV1 preserves the 16-bit RGB samples produced from the model output through segment storage and merging. Turn it on for high-quality H.264 when space is limited. The switch controls the parts and the master independently of your **Save Video** export.

| Mode | Segments and master | First audio track |
| --- | --- | --- |
| Off (default) | FFV1, 16-bit RGB, MKV | Decoded 32-bit float PCM |
| On | H.264, 8-bit 4:2:0, MP4 | Copy AAC when available, otherwise encode AAC at 192 kb/s |

**Upgrading from an MP4-only release?** To resume old parts, turn on `save_disk_space` and keep `mp4_crf` at 15. Lossless jobs use separate folders.

## Settings

| Control | Default | What to change |
| --- | --- | --- |
| `scale` | 2.00 | Scales both axes after accounting for pixel shape. Try 1.50 or 1.25 if a frame is too large. |
| `frames_per_part` | 9 | Try 5 first if you run out of VRAM. Larger batches can improve consistency. Valid sizes are 5, 9, 13 and so on up to 129. Try larger sizes gradually. |
| `tile_size` | 256 | Choose 128–1024 pixels. Smaller tiles can reduce memory use but may leave seams. Ignored when tiling is off. |
| `tiled_vae` | On | Turn off to try standard VAE encoding and decoding. This can be faster if the video fits in memory. |
| `test_one_part` | Off | Enable to check the first batch before a full run. |
| `job_name` | v1 | Change to start a separate job with the same source and settings. |
| `delete_parts_after_merge` | Off | Remove the job’s silent segments after verifying the merged master. Test runs always keep segments. |
| `save_disk_space` | Off | Switch to smaller, lossy MP4 intermediates. |
| `mp4_crf` | 15 | MP4 mode only. Use 15 for quality or up to 20 for smaller files. |
| `temporal_overlap` | 1 | Choose 1 for legacy behavior, 5 or 9 for more context, or auto for a batch-size preset. The example uses 5. |
| `temporal_blend` | On | Blend matching frames across overlapping batches. Has no effect at 1. Turn off to use overlap as context only. |

## Smoother transitions

If texture changes at regular intervals, try **17 frames per part, overlap 5, blending on** if 17 frames already fit on your GPU. For smaller GPUs the example uses 9 frames and overlap 5. Each subsequent batch then advances by 4 frames. More overlap costs processing time and system RAM. The batch size remains the upper limit on frames sent to the model.

Compare a short clip with `test_one_part` **off**. A single segment cannot show a transition. See [temporal overlap](GUIDE.md#temporal-overlap) for the automatic presets, memory tradeoffs and resume behavior.

## Benchmarks

On an RTX 3060 (12 GB VRAM, 32 GB system RAM), the fastest run took **4 min 55 s**
for 144 frames. At the same 33 frames per part, turning off VAE tiling reduced
time from 7 min 54 s with 512-pixel tiles to 5 min 29 s. The PyTorch allocation
peak rose from 1.70 to 3.79 GiB. Try a short clip before choosing settings for
a longer job. Larger output dimensions can change the memory requirements substantially.

All runs used SeedVR2 3B INT8, the FP16 VAE and the same 960 × 540 source
with a 3:4 pixel aspect ratio. At 1.20× the output was 1152 × 864 with square
pixels. Overlap was 5 frames with blending on. Each run used fresh H.264
segments at CRF 15. The example workflow uses more conservative settings.

| Run | Frames per part | VAE tile (px) | Node time (min:sec) | Output fps | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 25 | 256 | 10:27 | 0.230 | 1.34 |
| B | 25 | 384 | 9:22 | 0.256 | 1.34 |
| C | 33 | 384 | 8:45 | 0.274 | 1.70 |
| D | 49 | 384 | 8:27 | 0.284 | 2.42 |
| E | 33 | 512 | 7:54 | 0.304 | 1.70 |
| F | 49 | 512 | 7:37 | 0.316 | 2.42 |
| G | 33 | Off | 5:29 | 0.438 | 3.79 |
| G2 | 49 | Off | 5:17 | 0.455 | 3.79 |
| G3 | 65 | Off | 5:06 | 0.472 | 3.79 |
| H | 33 | 512 | 7:53 | 0.305 | 1.70 |
| J | 33 | 768 | 7:49 | 0.307 | 2.74 |
| K | 33 | 1024 | 6:40 | 0.360 | 3.78 |
| L | 81 | Off | 4:55 | 0.489 | 3.87 |
| M | 97 | Off | 4:56 | 0.488 | 4.60 |

For this clip, 81 frames per part matched the speed of 97 within half a second
while using 0.73 GiB less peak allocated memory. Both runs processed two batches.
No 2× timing was measured. For higher resolutions start with the example settings.

Each row represents one run. H repeated E with an experimental temporal setting
that the [SeedVR2 VAE ignores](https://github.com/Comfy-Org/ComfyUI/blob/b1236404b5548be324833da7504bf4152eface82/comfy/ldm/seedvr/vae.py#L1482-L1500).
Node time includes merging and verification and excludes the downstream Save Video
node. Output fps covers newly processed batches. Peak allocation measures PyTorch
tensors on the selected GPU. Total VRAM use can be higher.
[How to benchmark your own clips](GUIDE.md#benchmarking)

## Output and recovery

The upscaler works on its own or with any node that accepts a **VIDEO** input. The example connects it to ComfyUI’s built-in **Save Video**. There is no need to split the video into frames or enter a frame rate.

- **Master:** `output/SeedVR2/<source>_<id>/final.mkv` (or `final.mp4` in disk-saving mode) feeds the VIDEO output. In standalone lossless mode the node creates a separate `final.preview.mp4` for browser playback. A test on a longer clip returns the first silent segment instead.
- **Optional export:** Save Video writes a second file, such as `output/video/SeedVR2_00001_.mp4`. ComfyUI adds the counter and extension. When connected directly, Save Video alone reports the video to Assets. The upscaler keeps the master on disk and skips its own browser preview. Remove Save Video if you only need the master.
- **Segments:** The job folder keeps `part_000001.mkv` (or `part_000001.mp4`) and subsequent parts by default. With cleanup enabled the node checks the master’s frame count, audio presence and decodability before deleting the merged segments. Cleanup happens **before** downstream export. The master remains available if that export fails.

Reserve space for the parts, master, preview and optional export. The parts and master coexist during the merge even with automatic cleanup enabled. See [export choices and previews](GUIDE.md#export-and-preview) for details.

To resume, run again with the same file, filename, models and settings. The node reads the source from the beginning and skips upscaling completed segments with the expected frame count. Blending replays one window before each gap to regenerate shared frames. Changing scale, batch size, tile size, effective overlap or active blending starts a separate job. See the [recovery guide](GUIDE.md#recover-a-job) for damaged segments and manual merging.

## Limits

- Use local video files. Direct URLs and UNC paths are unsupported. The protocol restrictions apply to this node’s FFmpeg and FFprobe inputs. They do not sandbox access to the filesystem.

- Use SDR footage with aligned audio and video start times. Output has a constant frame rate. [Frame timing](GUIDE.md#frame-timing) explains how the node handles conflicting metadata.
- Lossless refers to intermediate storage. The source is decoded to 8-bit RGB for model input, and the model output is clipped to [0, 1] and quantized to 16-bit RGB in FFV1 mode. The final export may reduce precision or use lossy compression. Subtitles and extra tracks are omitted.
- Overlapping batches may still show changes in detail or brightness. Blending may soften fine detail.
- This project is experimental. Automated tests exercise the FFmpeg pipeline with a stand-in scaler. GPU memory requirements vary with hardware, model and resolution.

## Update

From the cloned repository directory, run `git pull --ff-only` and restart ComfyUI. Import the updated example workflow to use its new defaults. Saved workflows retain their own settings.

To test the media pipeline without a GPU, run `python tests/check_parts.py` with NumPy and FFmpeg available.

Run `python tests/check_assets.py` to check preview routing with simulated ComfyUI nodes.

## Changes in 1.3.0

- Keep VAE tiling enabled by default or disable it for faster processing when memory permits.
- Choose up to 129 frames per part and up to 1024 pixels per VAE tile.
- Compare [RTX 3060 benchmarks](#benchmarks) and enable detailed timings through debug logging.
- Restrict FFmpeg and FFprobe input protocols to files and raw frames supplied through stdin.

## Changes in 1.2.0

- Follow **Current node** for progress across all batches, merging and verification. The workflow total tracks nodes separately.
- The server console reports completed batches, reused segments, processing speed and an estimated time remaining for upscaling. See [native progress](GUIDE.md#native-progress) for details.
- Existing workflows and saved segments remain compatible. No extra widgets or setup are required.

## Changes in 1.1.2

- Resolved a Comfy CLI validation warning without changing video processing.

## Changes in 1.1.1

- Non-square pixels are corrected automatically in the existing resize step. For example, a 960 × 540 video with a 3:4 pixel aspect ratio now produces a 1920 × 1440 image at 2×, preserving its 4:3 display shape.
- Corrected jobs start in a separate folder. Square-pixel jobs keep their original cache. See [pixel aspect ratio](GUIDE.md#pixel-aspect-ratio) for memory use and rotation.
- Run `python tests/check_aspect.py` to check sample geometry, rotation, audio and recovery without a GPU.

## Changes in 1.1.0

- Added adjustable temporal overlap, automatic sizing and optional blending for FFV1 and MP4.
- Square-pixel jobs retain their original cache when overlap is 1. Select 1 to resume an older job from the new example.
- Run `python tests/check_overlap.py` for CPU-only transition and recovery tests.

## Changes in 1.0.1

- The example uses **Load Video (No Asset) by magshawk** to keep the original clip out of grouped job downloads. In an existing workflow, replace only the built-in Load Video and reconnect the same source to the upscaler.
- Avoid duplicate video downloads when the built-in Save Video node is connected directly.
- Verify unexpected frame counts with ffprobe so stale metadata does not block a completed merge. Existing job folders remain compatible.

## License and credits

The original code and documentation in this project are licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). The example workflow is provided under the MIT license, with the original Comfy Org notice preserved in [Third-party notices](THIRD_PARTY_NOTICES.md). Model files and external dependencies are distributed separately under their own terms.
