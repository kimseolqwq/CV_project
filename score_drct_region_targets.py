"""Measure how much the frozen training endpoints moved toward each common teacher target."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import shifted_mask
from evaluate_set14 import metrics
from fit_drct_relation_pair import load_base, reconstruct
from pilot_drct_head import save_record
from probe_drct_normalized_y import image, Y
from region_pilot import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','cache','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    protocol=json.loads((a.cache/'protocol.json').read_text())
    training=json.loads((a.cache/'training.json').read_text())
    old=a.project/'runs/drct-relation-pair'
    paired_path=a.project/'CV_project/results/drct_relation_pair_cpu.json'
    if digest(paired_path)!=protocol['pair_sha256']:
        raise ValueError('incompatible fixed control')
    paired=json.loads(paired_path.read_text())
    source=json.loads((old/'protocol.json').read_text())
    for field,path in (('prefix_index_sha256','prefix/index.json'),('teacher_index_sha256','targets.json'),('protocol_sha256','protocol.json')):
        if digest(old/path)!=paired['spec'][field]:
            raise ValueError(path)
    target_hash=json.loads((old/'targets.json').read_text())
    prefix_hash=json.loads((old/'prefix/index.json').read_text())['rows']
    hfile=a.project/'runs/drct-full64/stream/hr.npy'
    if digest(hfile)!=source['stream_sha256']['hr.npy']:
        raise ValueError('different HR stream')
    high=np.load(hfile,mmap_mode='r')
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=2)
    model,params,_=load_base(a.project)
    mask=ms.Tensor(shifted_mask(64,64))
    arms=('fixed','selected','shuffled')
    rec={'protocol_sha256':digest(a.cache/'protocol.json'),'training_sha256':digest(a.cache/'training.json'),
         'target_sse_reduction':{},'rows':{}}
    for arm in arms:
        path=old/'output-endpoint.npz' if arm=='fixed' else a.cache/(arm+'.npz')
        sha=protocol['fixed_endpoint_sha256'] if arm=='fixed' else training['arms'][arm]['sha256']
        if digest(path)!=sha:
            raise ValueError(path)
        with np.load(path) as weights:
            for k,param in params.items():
                param.set_data(ms.Tensor(weights[k]))
        num=np.zeros(3);den=np.zeros(3);rows={}
        for k in protocol['train']:
            feat=old/'prefix'/(k+'.npz');tgt=old/(k+'.npz')
            if digest(feat)!=prefix_hash[k] or digest(tgt)!=target_hash[k]:
                raise ValueError(k)
            with np.load(feat) as z:
                rgb,_=reconstruct(model,ms.Tensor(z['h']),ms.Tensor(z['shallow']),mask)
            pred=rgb.asnumpy()[0]
            ref=image(high[source['steps'][k],0,:,64:-64,64:-64].astype(np.float32)/255)
            rows[k]=list(map(float,metrics(ref,image(pred))))
            with np.load(tgt) as z:
                one,four=[z[v+'_rgb'].transpose(1,2,0)@Y.astype(np.float64) for v in ('single','four')]
            py=pred.transpose(1,2,0)@Y.astype(np.float64)
            for j,label in enumerate(arms):
                mixed=four
                if label!='fixed':
                    cells=np.array(training['regions'][k][label],bool).reshape(4,4)
                    mixed=np.where(np.repeat(np.repeat(cells,32,0),32,1),four,one)
                num[j]+=np.sum((py-mixed)**2)
                den[j]+=np.sum((one-mixed)**2)
        rec['rows'][arm]=rows
        rec['target_sse_reduction'][arm]=dict(zip(arms,(1-num/den).tolist()))
        print('diagnosed',arm,flush=True)
    save_record(a.output,rec)


if __name__=='__main__':
    main()
