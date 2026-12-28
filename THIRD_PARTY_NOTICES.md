# Third-party notices

## Comfy Org workflow template

The [example workflow](SeedVR2_Video_Upscaler.json) was adapted from Comfy Org’s [SeedVR2 video upscaling template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/utility_seedvr2_3b_int8_upscale_video.json). The adapted graph connects the loaders to a custom batch processor and includes new instructions and defaults. The original [MIT license](https://github.com/Comfy-Org/workflow_templates/blob/main/LICENSE) is reproduced below.

```text
MIT License

Copyright (c) 2023-present Comfy Org

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## External dependencies and model weights

The following projects are installed or downloaded separately. Their respective licenses apply to those components.

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) provides the host application and native SeedVR2 nodes. See its [license](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE).
- [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) and the [Comfy-Org model files](https://huggingface.co/Comfy-Org/SeedVR2) are provided under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). This repository contains download links only.
- [FFmpeg and ffprobe](https://ffmpeg.org/) run as external programs. See [FFmpeg licensing](https://ffmpeg.org/legal.html) for build-specific terms.
- [NumPy](https://numpy.org/) and [PyTorch](https://pytorch.org/) come from the user's ComfyUI environment.

This community project is independent of the upstream projects. Their names identify the software and models used by the node.
