# SeedVR2 Video Upscaler for ComfyUI

Upscale long videos in small batches and resume after an interruption. The node reads one batch at a time, saves each completed part as a playable MP4, then joins the parts without encoding the video a second time.

[Usage and troubleshooting](GUIDE.md) · [Example workflow](SeedVR2_Video_Upscaler.json)

**Experimental.** The FFmpeg pipeline has been tested with synthetic clips and a stand-in scaler. The ComfyUI integration and GPU memory requirements still need verification.

## Install

Use a ComfyUI build with native SeedVR2 support. Install FFmpeg and ffprobe on the machine running ComfyUI. FFmpeg needs libx264 and the setts bitstream filter. The node uses NumPy and PyTorch from ComfyUI.

```bash
sudo apt install git ffmpeg
cd ~/ComfyUI/custom_nodes
git clone https://github.com/magshawk/ComfyUI-SeedVR2-Video-Upscaler.git
```

Keep only one copy of the node in custom_nodes. If you installed the ZIP earlier, move that directory outside custom_nodes first. Restart ComfyUI after installation.

The example uses [SeedVR2 weights](https://huggingface.co/Comfy-Org/SeedVR2) in these locations.

- `models/diffusion_models/seedvr2/seedvr2_3b_nvfp4.safetensors`
- `models/vae/seedvr2/seedvr2_ema_vae_fp16.safetensors`

## First run

1. Import `SeedVR2_Video_Upscaler.json`, choose your own video in **Load Video**, and select the installed model and VAE.
2. Enable `test_one_part` and click **Run**. Check the server console for the output path.
3. Inspect the first MP4, then turn off `test_one_part` and run again. Completed parts are reused.

| Setting | Default | When to change it |
| --- | --- | --- |
| scale | 1.5 | Try 1.25 if you run out of memory. |
| frames_per_part | 9 | Choose 5, 9, 13, 17 or another multiple of four plus one, up to 65. |
| tile_size | 256 | Try 128 to reduce VAE memory use. Smaller tiles may leave seams. |
| job_name | v1 | Change this to start fresh, especially after replacing weights under the same filename. |

## Output and recovery

Each job gets a directory under `output/SeedVR2/<source>_<id>/`. The silent files `part_000001.mp4` and onward remain alongside `final.mp4`, `job.json` and the merge list `parts.txt`. Allow disk space for both the parts and the final video.

After an interruption, run with the same input file, filename, models and settings. The node reads the source from the beginning and skips inference for existing parts with the expected frame count. Move a damaged part out of the directory before retrying. Avoid concurrent runs of the same job.

## Limits

- Use SDR clips with square pixels and aligned audio and video start times. If FFmpeg reports conflicting frame rates, the node resamples frames during decoding. See [frame timing](GUIDE.md#frame-timing).
- The output is 8-bit H.264 4:2:0 at CRF 15. The first audio track is encoded to AAC at 192 kb/s. Subtitles and additional tracks are omitted.
- Each batch after the first uses one previous frame for context. The duplicate is discarded. Detail and brightness can still vary at boundaries.

## Update

```bash
git -C ~/ComfyUI/custom_nodes/ComfyUI-SeedVR2-Video-Upscaler pull --ff-only
```

Restart ComfyUI to load changes. Run `python tests/check_parts.py` with NumPy and FFmpeg available to check the media pipeline without a GPU.
