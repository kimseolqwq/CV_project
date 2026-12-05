"""Post-hoc control: halve the HR-only kernel update and compare with equally weighted HAT distillation."""
import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct_float
from drct_polyphase_tail import install_polyphase_tail
from fit_hat_phase_student import read, pair
from evaluate_set14 import metrics
from region_pilot import digest, load_model
from pilot_drct_head import save_record


def main(project):
    runs=project/'runs';cache=runs/'hat-phase-student'
    results=project/'CV_project/results'
    parent=results/'drct_hat_phase_student.json'
    spec=read(parent)['spec']
    original=runs/'drct-fold-projections/upsample-interior.npz'
    hr=cache/'hr.npz'
    if digest(original)!=spec['kernels']['zero'] or digest(hr)!=spec['kernels']['hr']:
        raise ValueError('kernel mismatch')
    mix=cache/'hr-half.npz'
    with np.load(original) as a,np.load(hr) as b:
        np.savez(mix,**{k:(.5*a[k]+.5*b[k]).astype(np.float32) for k in a})
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    ckpt=runs/'drct-fold-projections/teacher-folded.ckpt'
    if digest(ckpt)!=spec['folded_sha256']:
        raise ValueError(ckpt)
    model=install_polyphase_tail(load_model(DRCTLarge(fold_projections=True),ckpt),mix)
    rec={'parent_sha256':digest(parent),'kernel_sha256':digest(mix),'rows':{}}
    for split in ('valid','bsd'):
        rows={}
        for key in spec[split]:
            low,ref=pair(project,key,split=='bsd')
            y=predict_drct_float(model,low)
            if split=='valid':
                y=y[64:-64,64:-64]
            im=Image.fromarray(np.rint(np.clip(y,0,1)*255).astype(np.uint8))
            rows[str(key)]=list(map(float,metrics(ref,im)))
            im.save(cache/f'{split}-{key}-hr_half.png')
        rec['rows'][split]=rows
    save_record(results/'drct_hat_shrink_control.json',rec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    main(parser.parse_args().project)
