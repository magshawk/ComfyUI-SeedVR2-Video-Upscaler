from pathlib import Path
import os
import torch
import folder_paths
import comfy.utils
import comfy.model_management as mm
import nodes
from comfy_api.latest import InputImpl, io, ui
from .performance import Performance
from .parts import run, preview_file
from .job_progress import JobProgress, mapped_progress
import numpy as np

def call(name,**kwargs):
    cls=nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None: raise RuntimeError(f'Required ComfyUI node is missing: {name}')
    if hasattr(cls,'execute'):
        val=cls.execute(**kwargs)
    else:
        val=getattr(cls(),cls.FUNCTION)(**kwargs)
    return getattr(val,'result',val)

def upscale(seq,model,vae,target,tile,save_disk_space,job,node_id,perf,
            tiled_vae=True, vae_temporal_size=16):
    def stage(label, start, end, fn, *args, **kwargs):
        job.stage(start, end)
        with mapped_progress(comfy.utils, node_id, job.translate):
            value = fn(*args, **kwargs)
        perf.stage(label, gpu=True)
        return value

    data=torch.from_numpy(seq).float().div_(255)
    resized=comfy.utils.common_upscale(data.movedim(-1,1),target[0],target[1],'lanczos','disabled').movedim(1,-1)
    del data
    perf.stage("resize")
    params = dict(vae=vae)
    encoder, decoder = 'VAEEncode', 'VAEDecode'
    if tiled_vae:
        encoder, decoder = 'VAEEncodeTiled', 'VAEDecodeTiled'
        params.update(tile_size=tile, overlap=tile//4,
                      temporal_size=vae_temporal_size, temporal_overlap=4)
    pixels=stage("preprocess", 0,0.05,call,'SeedVR2Preprocess',resized_images=resized)[0]
    latent=stage("VAE encode", 0.05,0.25,call,encoder,pixels=pixels,**params)[0]
    del pixels
    pos,neg=stage("conditioning", 0.25,0.26,call,'SeedVR2Conditioning',model=model,vae_conditioning=latent)[:2]
    samples=stage("sampling", 0.26,0.70,nodes.common_ksampler,model,959948902156062,1,1.0,'euler','simple',pos,neg,latent,denoise=1.0)[0]
    del latent,pos,neg
    decoded=stage("VAE decode", 0.70,0.92,call,decoder,samples=samples,**params)[0]
    result=stage("postprocess", 0.92,0.96,call,'SeedVR2PostProcessing',images=decoded,original_resized_images=resized,color_correction_method='none')[0]
    if tuple(result.shape[1:3]) != target[::-1]:
        raise ValueError(f'SeedVR2 returned {tuple(result.shape[1:3])} (H, W), expected {target[::-1]}.')
    # Quantize directly from the model. Process a frame at a time to avoid
    # allocating another full float32 batch. Never scale half precision by 65535.
    dtype = np.uint8 if save_disk_space else np.uint16
    pixels = np.empty(tuple(result.shape), dtype=dtype)
    for index, frame in enumerate(result.detach()):
        values = frame.to(device='cpu', dtype=torch.float32)
        pixels[index] = values.clamp(0, 1).mul_(np.iinfo(dtype).max).round_().numpy()
    perf.stage("frame conversion", gpu=True)
    return pixels

def has_save_video(prompt, unique_id):
    """Only delegate the preview to a direct built-in Save Video consumer."""
    if unique_id is None or not isinstance(prompt, dict):
        return False
    for node in prompt.values():
        if not isinstance(node, dict) or node.get('class_type') != 'SaveVideo':
            continue
        link = node.get('inputs', {}).get('video')
        if (isinstance(link, (list, tuple)) and len(link) == 2
                and str(link[0]) == str(unique_id) and link[1] == 0):
            return True
    return False


class SeedVideoParts:
    DESCRIPTION = (
        "Unofficial ComfyUI node by magshawk. Upscale video in small batches "
        "to reduce peak memory use, resume saved segments and output lossless FFV1 or smaller H.264 files.\n\n"
        "[3B INT8 (default)](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) · "
        "[7B INT8](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_int8_convrot.safetensors) · "
        "[Required VAE](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors)"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'video':('VIDEO',),'model':('MODEL',),'vae':('VAE',),
          'scale':('FLOAT',{'default':2.0,'min':1.0,'max':4.0,'step':0.05}),
          'frames_per_part':('INT',{'default':9,'min':5,'max':65,'step':4}),
          'tile_size':('INT',{'default':256,'min':128,'max':1024,'step':64,
              'tooltip':'Spatial VAE tile size. Larger tiles may need more VRAM. Ignored when tiled_vae is off.'}),
          'test_one_part':('BOOLEAN',{'default':False}),
          'job_name':('STRING',{'default':'v1'})},
          'optional':{'delete_parts_after_merge':('BOOLEAN',{'default':False,
              'tooltip':'Delete only the merged segments after verifying the master. The master is kept even if a downstream export fails.'}),
             'save_disk_space':('BOOLEAN',{'default':False,
                 'tooltip':'Off: lossless 16-bit RGB FFV1 in MKV. On: smaller 8-bit H.264 MP4 segments and master.'}),
             'mp4_crf':('INT',{'default':15,'min':15,'max':20,'step':1,
                 'tooltip':'Only used with save_disk_space. 15 gives higher quality. 20 makes smaller files.'}),
             'temporal_overlap':(['1','5','9','auto'],{'default':'1',
                 'tooltip':'1 keeps the original behavior. Auto uses 1, 5 or 9 frames based on batch size. Smaller batches cap the overlap.'}),
             'temporal_blend':('BOOLEAN',{'default':True,
                 'tooltip':'Crossfade matching frames on the CPU when overlap exceeds 1. Disable for context only.'}),
             'tiled_vae':('BOOLEAN',{'default':True,
                 'tooltip':'Off uses standard ComfyUI VAE encoding and decoding. This may require much more VRAM. ComfyUI may retry with tiling on low memory.'}),
             'vae_temporal_size':('INT',{'default':16,'min':8,'max':64,'step':4,'advanced':True,
                 'tooltip':'Frames per temporal VAE tile. Ignored when tiled_vae is off. Does not change the overlap between video parts.'})},
          'hidden':{'prompt':'PROMPT','unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('VIDEO',)
    RETURN_NAMES=('video',)
    OUTPUT_NODE=True
    FUNCTION='save'
    CATEGORY='video/SeedVR2'
    @classmethod
    def IS_CHANGED(cls,**kwargs): return float('nan')

    def save(self,video,model,vae,scale,frames_per_part,tile_size,test_one_part,job_name,prompt=None,unique_id=None,delete_parts_after_merge=False,
             save_disk_space=False,mp4_crf=15,temporal_overlap='1',temporal_blend=True,
             tiled_vae=True,vae_temporal_size=16):
        if frames_per_part%4!=1: raise ValueError('Choose a batch size of 5, 9, 13, 17, or another multiple of four plus one.')
        device = mm.get_torch_device()
        cuda = torch.cuda if device.type == "cuda" and torch.cuda.is_available() else None
        perf = Performance(cuda, device)
        path=video.get_stream_source()
        if not isinstance(path,(str,os.PathLike)): raise ValueError('Connect Load Video directly to this node.')
        settings=dict(scale=scale,tile=tile_size,name=job_name)
        # Preserve existing job IDs for default tiled runs. Standard VAE
        # ignores both tile controls, including for resume and cache lookup.
        if tiled_vae:
            if vae_temporal_size != 16:
                settings['vae_temporal_size'] = vae_temporal_size
            print(f'SeedVR2 | VAE tiled | tile={tile_size} | temporal={vae_temporal_size}', flush=True)
        else:
            del settings['tile']
            settings['tiled_vae'] = False
            print('SeedVR2 | VAE standard | watch for ComfyUI tiled retry warnings', flush=True)
        if prompt and str(unique_id) in prompt:
            inputs=prompt[str(unique_id)]['inputs']
            for key in ('model','vae'):
                ref=prompt[str(inputs[key][0])]
                settings[key]=ref['inputs']
        bar=comfy.utils.ProgressBar(1000)
        job = JobProgress(bar.update_absolute)
        output=run(path,Path(folder_paths.get_output_directory())/'SeedVR2',settings,frames_per_part,
                   lambda seq,target:upscale(seq,model,vae,target,tile_size,save_disk_space,job,unique_id,perf,
                                             tiled_vae,vae_temporal_size),
                   mm.throw_exception_if_processing_interrupted,limit=1 if test_one_part else 0,job=job,perf=perf,
                   delete_parts=delete_parts_after_merge,save_disk_space=save_disk_space,mp4_crf=mp4_crf,
                   temporal_overlap=0 if temporal_overlap == 'auto' else int(temporal_overlap),
                   temporal_blend=temporal_blend)
        # Save Video publishes its own asset. Keep the file-backed VIDEO in both modes.
        job.mark(990, "Preparing video output")
        display = None if has_save_video(prompt, unique_id) else preview_file(output)
        print(f'SeedVR2 complete: {output}',flush=True)
        relative = output.relative_to(Path(folder_paths.get_output_directory()) / 'SeedVR2')
        subfolder = (Path('SeedVR2') / relative.parent).as_posix()
        preview = {}
        if display is not None:
            saved = ui.SavedResult(display.name, subfolder, io.FolderType.output)
            preview = ui.PreviewVideo([saved]).as_dict()
        preview['text'] = [str(output)]
        video_result = InputImpl.VideoFromFile(str(output))
        job.mark(1000)
        perf.report()
        return {'ui': preview, 'result': (video_result,)}

class MagshawkVideoInput:
    """Load a video without adding the input file to the job's UI outputs."""
    CATEGORY = 'video/SeedVR2'
    DESCRIPTION = ('Select or upload a video without including the original in grouped '
                   'job downloads. Use the built-in Load Video for its input preview.')
    RETURN_TYPES = ('VIDEO',)
    FUNCTION = 'load'

    @classmethod
    def INPUT_TYPES(cls):
        root = Path(folder_paths.get_input_directory())
        names = [entry.name for entry in root.iterdir() if entry.is_file()]
        videos = sorted(folder_paths.filter_files_content_types(names, ['video']))
        return {'required': {'file': (videos, {'video_upload': True})}}

    @staticmethod
    def path(file):
        root = Path(folder_paths.get_input_directory()).resolve()
        source = (root / file).resolve()
        if source.parent != root or not source.is_file():
            raise ValueError('Select a video from the ComfyUI input directory.')
        return source

    @classmethod
    def IS_CHANGED(cls, file):
        return cls.path(file).stat().st_mtime_ns

    def load(self, file):
        return (InputImpl.VideoFromFile(str(self.path(file))),)


NODE_CLASS_MAPPINGS = {
    'SeedVideoParts': SeedVideoParts,
    'MagshawkVideoInput': MagshawkVideoInput,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'SeedVideoParts': 'SeedVR2 Video Upscaler by magshawk',
    'MagshawkVideoInput': 'Load Video (No Asset) by magshawk',
}
