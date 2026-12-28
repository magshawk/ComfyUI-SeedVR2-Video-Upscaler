from pathlib import Path
import os
import torch
import folder_paths
import comfy.utils
import comfy.model_management as mm
import nodes
from comfy_api.latest import InputImpl, io, ui
from .parts import run

def call(name,**kwargs):
    cls=nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None: raise RuntimeError(f'Required ComfyUI node is missing: {name}')
    if hasattr(cls,'execute'):
        val=cls.execute(**kwargs)
    else:
        val=getattr(cls(),cls.FUNCTION)(**kwargs)
    return getattr(val,'result',val)

def upscale(seq,model,vae,scale,tile):
    data=torch.from_numpy(seq).float().div_(255)
    h,w=data.shape[1:3]
    resized=comfy.utils.common_upscale(data.movedim(-1,1),round(w*scale),round(h*scale),'lanczos','disabled').movedim(1,-1)
    del data
    params=dict(vae=vae,tile_size=tile,overlap=tile//4,temporal_size=16,temporal_overlap=4)
    pixels=call('SeedVR2Preprocess',resized_images=resized)[0]
    latent=call('VAEEncodeTiled',pixels=pixels,**params)[0]
    del pixels
    pos,neg=call('SeedVR2Conditioning',model=model,vae_conditioning=latent)[:2]
    samples=nodes.common_ksampler(model,959948902156062,1,1.0,'euler','simple',pos,neg,latent,denoise=1.0)[0]
    del latent,pos,neg
    decoded=call('VAEDecodeTiled',samples=samples,**params)[0]
    result=call('SeedVR2PostProcessing',images=decoded,original_resized_images=resized,color_correction_method='none')[0]
    return result.detach().cpu().mul(255).round_().clamp_(0,255).byte().numpy()

class SeedVideoParts:
    DESCRIPTION = (
        "Unofficial ComfyUI node by magshawk. Upscale video in small batches "
        "to reduce peak memory use, resume saved segments and merge to MP4.\n\n"
        "[3B INT8 (default)](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) · "
        "[7B INT8](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_int8_convrot.safetensors) · "
        "[Required VAE](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors)"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'video':('VIDEO',),'model':('MODEL',),'vae':('VAE',),
          'scale':('FLOAT',{'default':2.0,'min':1.0,'max':4.0,'step':0.05}),
          'frames_per_part':('INT',{'default':9,'min':5,'max':65,'step':4}),
          'tile_size':('INT',{'default':256,'min':128,'max':512,'step':64}),
          'test_one_part':('BOOLEAN',{'default':False}),
          'job_name':('STRING',{'default':'v1'})},
          'optional':{'delete_parts_after_merge':('BOOLEAN',{'default':False,
              'tooltip':'Delete only the merged segments after verifying final.mp4. The master is kept even if a downstream export fails.'})},
          'hidden':{'prompt':'PROMPT','unique_id':'UNIQUE_ID'}}
    RETURN_TYPES=('VIDEO',)
    RETURN_NAMES=('video',)
    OUTPUT_NODE=True
    FUNCTION='save'
    CATEGORY='video/SeedVR2'
    @classmethod
    def IS_CHANGED(cls,**kwargs): return float('nan')

    def save(self,video,model,vae,scale,frames_per_part,tile_size,test_one_part,job_name,prompt=None,unique_id=None,delete_parts_after_merge=False):
        if frames_per_part%4!=1: raise ValueError('Choose a batch size of 5, 9, 13, 17, or another multiple of four plus one.')
        path=video.get_stream_source()
        if not isinstance(path,(str,os.PathLike)): raise ValueError('Connect Load Video directly to this node.')
        settings=dict(scale=scale,tile=tile_size,name=job_name)
        if prompt and str(unique_id) in prompt:
            inputs=prompt[str(unique_id)]['inputs']
            for key in ('model','vae'):
                ref=prompt[str(inputs[key][0])]
                settings[key]=ref['inputs']
        bar=comfy.utils.ProgressBar(1000)
        def progress(done,total):
            if total: bar.update_absolute(min(999,int(1000*done/total)),1000)
            print(f'SeedVR2: {done}/{total or "?"}',flush=True)
        output=run(path,Path(folder_paths.get_output_directory())/'SeedVR2',settings,frames_per_part,
                   lambda seq:upscale(seq,model,vae,scale,tile_size),
                   mm.throw_exception_if_processing_interrupted,progress,1 if test_one_part else 0,
                   delete_parts=delete_parts_after_merge)
        bar.update_absolute(1000,1000)
        print(f'SeedVR2 complete: {output}',flush=True)
        relative = output.relative_to(Path(folder_paths.get_output_directory()) / 'SeedVR2')
        subfolder = (Path('SeedVR2') / relative.parent).as_posix()
        saved = ui.SavedResult(output.name, subfolder, io.FolderType.output)
        preview = ui.PreviewVideo([saved]).as_dict()
        preview['text'] = [str(output)]
        return {'ui': preview, 'result': (InputImpl.VideoFromFile(str(output)),)}

NODE_CLASS_MAPPINGS={'SeedVideoParts':SeedVideoParts}
NODE_DISPLAY_NAME_MAPPINGS={'SeedVideoParts':'SeedVR2 Video Upscaler by magshawk'}
