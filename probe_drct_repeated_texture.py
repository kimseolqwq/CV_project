"""Borrow zero-mean subpixel detail from a matching LR neighborhood in the same image."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from evaluate_set14 import metrics
from fit_drct_latent_phase import pixels
from pilot_drct_head import save_record
from probe_drct_hr_residual import LUMA, phases, unphase
from probe_drct_normalized_y import image
from region_pilot import digest


def correction(low, base):
    """Match LR neighborhoods, retaining high-frequency luminance within each 4x4 cell."""
    height, width = low.shape[:2]
    lr = low.astype(np.float64) @ LUMA
    energy = uniform_filter(lr**2, 5) - uniform_filter(lr, 5)**2
    rows, cols = np.indices(lr.shape)
    valid = (rows >= 2) & (rows < height-2) & (cols >= 2) & (cols < width-2)
    best = np.full(lr.shape, np.inf)
    target_y, target_x = rows.copy(), cols.copy()
    for radius in (4, 8, 12):
        for dy, dx in ((0,-radius),(0,radius),(-radius,0),(radius,0),
                       (-radius,-radius),(-radius,radius),(radius,-radius),(radius,radius)):
            neighbor = np.roll(lr, (-dy,-dx), axis=(0,1))
            mse = uniform_filter((lr-neighbor)**2, 5)
            choose = valid & np.roll(valid,(-dy,-dx),axis=(0,1)) & (mse < best)
            # The explicit coordinate test excludes candidates that wrapped around the image.
            choose &= (rows+dy >= 2) & (rows+dy < height-2) & (cols+dx >= 2) & (cols+dx < width-2)
            best[choose] = mse[choose]
            target_y[choose], target_x[choose] = rows[choose]+dy, cols[choose]+dx
    matched = valid & (best <= 4) & (energy >= 16)
    detail = phases(base.transpose(1,2,0) @ LUMA)
    detail -= detail.mean(axis=-1,keepdims=True)
    delta = (detail[target_y,target_x]-detail) * matched[...,None]
    return unphase(delta), matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data','context','prior','output'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    if a.output.exists():
        parser.error('result exists')
    ref=json.loads(a.prior.read_text())
    journal=a.context/'predictions.json'
    if digest(journal)!=ref['predictions_index_sha256']:
        raise ValueError('incompatible input manifest')
    index=json.loads(journal.read_text())
    split_ids={s:ref[s] for s in ('train','hold','validation')}
    ids=sum(split_ids.values(),[])
    if len(set(ids))!=len(ids) or set(index)!={f'{i:04d}' for i in ids}:
        raise ValueError('source split mismatch')
    cases={}
    dot=norm=0.
    for n in ids:
        key=f'{n:04d}'
        entry=index[key]
        base_path=a.context/f'{key}.npy'
        if digest(base_path)!=entry['prediction_sha256']:
            raise ValueError(base_path)
        base=np.load(base_path,mmap_mode='r')
        lr,hr=[pixels(a.data,key,kind,entry['crop']) for kind in ('lr','hr')]
        delta,mask=correction(lr,base)
        center=(slice(64,-64),slice(64,-64))
        gt=hr[center].copy()
        base=base[:,64:-64,64:-64]
        delta=delta[center].copy()
        if n in split_ids['train']:
            error=((gt.astype(np.float64)/255-base.transpose(1,2,0))@LUMA)[4:-4,4:-4]
            feature=delta[4:-4,4:-4].astype(np.float64)
            scale=max(np.mean(error**2),1/255**2)
            dot+=np.mean(feature*error)/scale
            norm+=np.mean(feature**2)/scale
        cases[n]=(base,gt,delta,float(mask[16:-16,16:-16].mean()))
    alpha=float(np.clip(dot/norm,0,.5)) if norm>0 else 0.
    out={'index_sha256':digest(journal),'prior_sha256':digest(a.prior),
         'implementation_sha256':digest(Path(__file__)),'splits':split_ids,'coefficient':alpha,
         'unconstrained_coefficient':float(dot/norm) if norm else None,
         'gate':{'min_mean_psnr_gain':.01,'strict_majority':True,'min_mean_ssim_gain':0.},'rows':{}}
    for split,ref_rows in (('train','fit_rows'),('hold','hold_rows'),('validation','valid_rows')):
        rows={}
        for n in split_ids[split]:
            key=f'{n:04d}'
            base,gt,delta,coverage=cases[n]
            row={'coverage':coverage}
            for name,weight in (('zero',0.),('half',.5),('learned',alpha)):
                row[name]=list(map(float,metrics(Image.fromarray(gt),image(base+np.float32(weight)*delta))))
            np.testing.assert_allclose(row['zero'],ref[ref_rows][key]['base'],rtol=0,atol=1e-12)
            rows[key]=row
        out['rows'][split]=rows
    save_record(a.output,out)


if __name__=='__main__':
    main()
