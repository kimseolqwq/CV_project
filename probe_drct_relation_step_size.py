"""Test a fixed 16x increase along each completed parameter displacement on training images."""
import argparse
from pathlib import Path
import json

import mindspore as ms
import numpy as np

from drct_l import shifted_mask
from fit_drct_relation_pair import cases_from_cache, load_base, measure
from pilot_drct_head import save_record
from probe_drct_normalized_y import Y
from region_pilot import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','cache','paired','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.output.exists():
        p.error('result exists')
    paired=json.loads(a.paired.read_text())
    spec=paired['spec']
    files={'protocol_sha256':'protocol.json','teacher_index_sha256':'targets.json',
           'prefix_index_sha256':'prefix/index.json'}
    for field,path in files.items():
        if digest(a.cache/path)!=spec[field]:
            raise ValueError(path)
    meta=json.loads((a.cache/'protocol.json').read_text())
    keys=meta['train']
    steps={k:meta['steps'][k] for k in keys}
    refs=json.loads((a.cache/'targets.json').read_text())
    prefix=a.cache/'prefix'
    pidx=json.loads((prefix/'index.json').read_text())['rows']
    for k in keys:
        if digest(prefix/(k+'.npz'))!=pidx[k]:
            raise ValueError(k)
    path=a.project/'runs/drct-full64/stream/hr.npy'
    if digest(path)!=meta['stream_sha256']['hr.npy']:
        raise ValueError(path)
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    cases=cases_from_cache(a,{'steps':steps},prefix,np.load(path,mmap_mode='r'),refs)
    model,params,profile=load_base(a.project)
    if profile['folded_sha256']!=spec['folded_sha256']:
        raise ValueError('different baseline')
    init={k:p.asnumpy().copy() for k,p in params.items()}
    mask=ms.Tensor(shifted_mask(64,64))
    ycoef=ms.Tensor(Y.reshape(1,3,1,1))
    rec={'paired_sha256':digest(a.paired),'implementation_sha256':digest(Path(__file__)),
         'multiplier':16,'train':keys,'rows':{},'displacements':{}}
    for arm in ('output','relation'):
        end=a.cache/(arm+'-endpoint.npz')
        if digest(end)!=paired['arms'][arm]['sha256']:
            raise ValueError(end)
        with np.load(end) as weights:
            relative={}
            for k,param in params.items():
                delta=weights[k]-init[k]
                relative[k]=float(np.linalg.norm(delta)/max(np.linalg.norm(init[k]),1e-12))
                param.set_data(ms.Tensor(init[k]+16*delta))
        rec['displacements'][arm]=relative
        rec['rows'][arm]=measure(model,mask,ycoef,keys,cases)
        print('completed',arm,flush=True)
    save_record(a.output,rec)


if __name__=='__main__':
    main()
