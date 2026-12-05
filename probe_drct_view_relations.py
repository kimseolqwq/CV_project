"""Cache aligned cosine similarities at groups 6 and 12 for verified four-view training crops."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from pilot_drct_head import save_record
from region_pilot import digest, load_model


def relations(features):
    # Rows and columns refer to the aligned LR grid. Channels remain in model coordinates.
    center=features[0,16:-16,16:-16,:]
    unit=center/np.maximum(np.linalg.norm(center,axis=-1,keepdims=True),1e-12)
    return {'horizontal':np.sum(unit[:,:-1]*unit[:,1:],axis=-1),
            'vertical':np.sum(unit[:-1]*unit[1:],axis=-1)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('stream','predictions','checkpoint','directory','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.output.exists():
        p.error('result exists')
    ref=json.loads((a.predictions/'manifest.json').read_text())
    meta=json.loads((a.stream/'stream.json').read_text())
    if meta['patch']!=64 or meta['batch']!=1 or ref['teacher_sha256']!=digest(a.checkpoint):
        raise ValueError('incompatible training geometry or teacher')
    for name,h in ref['stream_sha256'].items():
        if digest(a.stream/name)!=h:
            raise ValueError(name)
    output_arrays={}
    for name,h in ref['target_sha256'].items():
        path=a.predictions/f'{name}.npy'
        if digest(path)!=h:
            raise ValueError(path)
        output_arrays[name]=np.load(path,mmap_mode='r')
    a.directory.mkdir(parents=True,exist_ok=True)
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    model=load_model(DRCTLarge(),a.checkpoint)
    mask=ms.Tensor(shifted_mask(64,64))
    batches=np.load(a.stream/'lr.npy',mmap_mode='r')
    record={'prediction_manifest_sha256':digest(a.predictions/'manifest.json'),
            'teacher_sha256':ref['teacher_sha256'],'implementation_sha256':digest(Path(__file__)),
            'group_depths':[6,12],'center_lr':32,'rows':{}}
    activations={}
    def capture(depth):
        def hook(_name,_inputs,out):
            activations[depth]=out.asnumpy()
        return hook
    handles=[model.layers[d-1].register_forward_hook(capture(d)) for d in record['group_depths']]
    try:
        for step in range(ref['steps']):
            dest=a.directory/f'batch-{step:04d}.npz'
            low=batches[step].astype(np.float32)/255
            sums={};single={};total=np.zeros_like(output_arrays['four'][step]);align_peak=0.
            for axes in ((),(2,3),(3,),(2,)):
                spatial=tuple(i-1 for i in axes)  # BCHW -> BHWC
                view=ms.Tensor(np.ascontiguousarray(np.flip(low,axis=axes)))
                sr=np.flip(model(view,mask).asnumpy(),axis=axes)
                if not axes:
                    single_peak=float(np.max(abs(sr-output_arrays['single'][step])))
                total+=sr
                for d,feat in activations.items():
                    aligned=relations(np.flip(feat,axis=spatial))
                    from_view=relations(feat)
                    for direction,values in aligned.items():
                        key=f'g{d}_{direction}'
                        alt=np.flip(from_view[direction],axis=tuple(i-1 for i in spatial))
                        align_peak=max(align_peak,float(np.max(abs(values-alt))))
                        if not axes:
                            single[key]=values
                            sums[key]=values.copy()
                        else:
                            sums[key]+=values
            four={key:vals/4 for key,vals in sums.items()}
            four_peak=float(np.max(abs(total/4-output_arrays['four'][step])))
            if not np.isfinite([single_peak,four_peak,align_peak]).all() or max(single_peak,four_peak,align_peak)>1e-5:
                raise ValueError(f'prediction or relation alignment mismatch: {step}')
            rms={key:float(np.mean((four[key]-val)**2)**.5) for key,val in single.items()}
            if not all(np.isfinite(x) for x in rms.values()):
                raise ValueError('nonfinite target')
            combined={f'{arm}_{k}':v for arm,targets in (('single',single),('four',four)) for k,v in targets.items()}
            temp=dest.with_suffix('.tmp')
            with temp.open('wb') as f:
                np.savez_compressed(f,**combined)
            temp.replace(dest)
            record['rows'][str(step)]={'sha256':digest(dest),'rmse_four_vs_single':rms,
                                       'output_peak_single':single_peak,'output_peak_four':four_peak,
                                       'direction_alignment_peak':align_peak}
    finally:
        for h in handles:h.remove()
    save_record(a.output,record)


if __name__=='__main__':
    main()
