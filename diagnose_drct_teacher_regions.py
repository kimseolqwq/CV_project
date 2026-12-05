"""Measure train-only headroom for locally weighting the four-view target against true HR."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_normalized_y import image, Y
from region_pilot import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','cache','pair_result','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.output.exists():
        p.error('use a new output')
    paired=json.loads(a.pair_result.read_text())
    if digest(a.cache/'protocol.json')!=paired['spec']['protocol_sha256'] or digest(a.cache/'targets.json')!=paired['spec']['teacher_index_sha256']:
        raise ValueError('different inputs')
    meta=json.loads((a.cache/'protocol.json').read_text())
    journal=json.loads((a.cache/'targets.json').read_text())
    hr_path=a.project/'runs/drct-full64/stream/hr.npy'
    if digest(hr_path)!=meta['stream_sha256']['hr.npy']:
        raise ValueError(hr_path)
    hr=np.load(hr_path,mmap_mode='r')
    rng=np.random.default_rng(1130)
    rec={'paired_sha256':digest(a.pair_result),'train':meta['train'],'seed':1130,'shuffles':64,
         'description':'training-only HR oracle for target design; 8x8 LR = 32x32 HR, 16 regions per crop','rows':{}}
    for key in meta['train']:
        path=a.cache/(key+'.npz')
        if digest(path)!=journal[key]:
            raise ValueError(path)
        with np.load(path) as z:
            one,four=z['single_rgb'],z['four_rgb']
        gt=hr[meta['steps'][key],0,:,64:-64,64:-64].astype(np.float64)/255
        ref=image(gt)
        def errors(rgb):
            v=(rgb-gt).transpose(1,2,0)@Y.astype(np.float64)
            return np.mean(v.reshape(4,32,4,32)**2,axis=(1,3))
        better=errors(four)<errors(one)
        def score(mask):
            choose=np.repeat(np.repeat(mask,32,axis=0),32,axis=1)
            return np.asarray(metrics(ref,image(np.where(choose[None],four,one))))
        shuffled=np.array([score(rng.permutation(better.ravel()).reshape(4,4)) for _ in range(64)])
        rec['rows'][key]={'four_better_regions':int(better.sum()),'single':list(map(float,metrics(ref,image(one)))),
                          'four':list(map(float,metrics(ref,image(four)))),'hr_oracle':score(better).tolist(),
                          'shuffled_mean':shuffled.mean(0).tolist()}
    save_record(a.output,rec)


if __name__=='__main__':
    main()
