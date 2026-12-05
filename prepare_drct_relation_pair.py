"""Build a resumable source-disjoint teacher cache for the registered 64x64 pilot."""
import argparse
import fcntl
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from pilot_drct_head import save_record
from probe_drct_normalized_y import source_ids
from probe_drct_view_relations import relations
from region_pilot import digest, load_model

DEPTHS = (6, 12)
DIRECTIONS = ('horizontal', 'vertical')


def build_targets(model, low, mask, acts):
    four = {}
    result = {}
    for axes in ((), (2, 3), (3,), (2,)):
        view = ms.Tensor(np.ascontiguousarray(np.flip(low, axis=axes)))
        sr = np.flip(model(view, mask).asnumpy(), axis=axes)
        arrays = {'rgb': sr[0, :, 64:-64, 64:-64]}
        for depth in DEPTHS:
            aligned = np.flip(acts[depth], axis=tuple(ax-1 for ax in axes))
            for direction, val in relations(aligned).items():
                arrays[f'g{depth}_{direction}'] = val
        for k, val in arrays.items():
            if not axes:
                result['single_'+k] = val.copy()
                four[k] = val.copy()
            else:
                four[k] += val
    result.update({'four_'+k: val/4 for k, val in four.items()})
    if not all(np.isfinite(val).all() for val in result.values()):
        raise ValueError('nonfinite teacher target')
    return result


def run(a):
    stream = a.project/'runs/drct-full64/stream'
    smoke = stream.parent/'smoke-cache'
    smoke_ref = json.loads((smoke/'manifest.json').read_text())
    verified = json.loads((a.project/'CV_project/results/drct_view_relations_smoke_cpu.json').read_text())
    if digest(smoke/'manifest.json') != verified['prediction_manifest_sha256']:
        raise ValueError('different seed targets')
    ckpt = a.project/'runs/drct-distill-kit/teacher.ckpt'
    if digest(ckpt) != smoke_ref['teacher_sha256']:
        raise ValueError('different teacher')
    for name, sha in smoke_ref['stream_sha256'].items():
        if digest(stream/name) != sha:
            raise ValueError(name)
    seed_rgb = {}
    for name in ('single','four'):
        path = smoke/(name+'.npy')
        if digest(path) != smoke_ref['target_sha256'][name]:
            raise ValueError(path)
        seed_rgb[name] = np.load(path,mmap_mode='r')
    lr = np.load(stream/'lr.npy',mmap_mode='r')
    meta = json.loads((stream/'stream.json').read_text())
    ids = source_ids(meta,a.project/'data/DIV2K/DIV2K_train_LR_bicubic/X4',lr)
    first = {}
    for step,key in enumerate(ids):
        first.setdefault(key,step)
    keys = list(first)[:28]
    if len(keys)!=28 or meta['patch']!=64 or meta['batch']!=1:
        raise ValueError('invalid training split')
    protocol = {'train':keys[:16],'hold':keys[16:], 'steps':{k:first[k] for k in keys},
                'stream_sha256':smoke_ref['stream_sha256'],'teacher_sha256':smoke_ref['teacher_sha256'],
                'seed_relation_sha256':digest(a.project/'CV_project/results/drct_view_relations_smoke_cpu.json'),
                'target_code_sha256':digest(Path(__file__)), 'relation_code_sha256':digest(Path(__file__).with_name('probe_drct_view_relations.py'))}
    path = a.cache/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise ValueError('incompatible teacher cache')
    save_record(path,protocol)
    journal = a.cache/'targets.json'
    rows = json.loads(journal.read_text()) if journal.exists() else {}
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    mask = ms.Tensor(shifted_mask(64,64))
    model = None
    acts = {}
    def capture(depth):
        def hook(_name,_inputs,out):
            acts[depth] = out.asnumpy()
        return hook
    handles = []
    try:
        for key in keys:
            dest = a.cache/(key+'.npz')
            if dest.exists() and rows.get(key)==digest(dest):
                continue
            step = first[key]
            if str(step) in verified['rows']:
                seed = a.project/'runs/drct-relation-targets-smoke'/f'batch-{step:04d}.npz'
                if digest(seed)!=verified['rows'][str(step)]['sha256']:
                    raise ValueError(seed)
                with np.load(seed) as z:
                    arrays = dict(z)
                arrays.update({arm+'_rgb':arr[step,0,:,64:-64,64:-64] for arm,arr in seed_rgb.items()})
            else:
                if model is None:
                    model = load_model(DRCTLarge(),ckpt)
                    handles = [model.layers[d-1].register_forward_hook(capture(d)) for d in DEPTHS]
                arrays = build_targets(model,lr[step].astype(np.float32)/255,mask,acts)
            tmp = dest.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f,**arrays)
            tmp.replace(dest)
            rows[key] = digest(dest)
            save_record(journal,rows)
            print('teacher',len(rows),key,flush=True)
    finally:
        for h in handles:
            h.remove()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('cache',type=Path)
    a=parser.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    with (a.cache/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
