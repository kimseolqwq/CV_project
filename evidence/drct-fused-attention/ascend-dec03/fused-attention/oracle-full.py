"""Evaluate two compute budgets using exact full-view outputs and an oracle rectangle."""
from pathlib import Path
import json
import sys

import mindspore as ms
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path.cwd()))
from probe_drct_fused_attention import FusedWindowAttention, IDS, infer, prepare_masks
from drct_l import DRCTLarge, reflect_pad_rgb
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import luminance, metrics
from region_pilot import digest, load_model
from train_div2k import load_pair


def geometry(h, w, ph, pw, fraction):
    shapes = [(rh, rw) for rh in range(48, h + 1, 16) for rw in range(48, w + 1, 16)
              if rh * rw <= ph * pw * fraction]
    return max(shapes, key=lambda s: ((s[0]-32)*(s[1]-32), -abs(np.log((s[1]/s[0])/(w/h)))))


def analyse(reference, s, d, low, padded):
    h, w = low.shape[:2]
    ph, pw = padded
    truth, single_y, dual_y = [luminance(Image.fromarray(x)) for x in (reference, s, d)]
    first_sse, second_sse = (truth-single_y)**2, (truth-dual_y)**2
    diff = np.zeros_like(first_sse)
    diff[4:-4,4:-4] = (first_sse-second_sse)[4:-4,4:-4]
    integral = np.pad(diff.cumsum(axis=0).cumsum(axis=1), ((1,0),(1,0)))
    base_error = first_sse[4:-4,4:-4].sum()
    base = metrics(Image.fromarray(reference), Image.fromarray(s))
    variants = {}
    for fraction in (0.125, 0.25):
        rh, rw = geometry(h,w,ph,pw,fraction)
        choices = [(y,x) for y in range(0,h-rh+1,16) for x in range(0,w-rw+1,16)]
        ranges = [(4*(h-y-rh+16),4*(w-x-rw+16),4*(h-y-16),4*(w-x-16)) for y,x in choices]
        gains = [integral[b,r]-integral[t,r]-integral[b,l]+integral[t,l] for t,l,b,r in ranges]
        central = min(range(len(choices)), key=lambda i: (2*choices[i][0]+rh-h)**2+(2*choices[i][1]+rw-w)**2)
        variant = {'crop_lr': [rh,rw], 'real_area': rh*rw/(ph*pw), 'center': {}, 'oracle': {}}
        for label, index in (('center',central),('oracle',int(np.argmax(gains)))):
            t,l,b,r = ranges[index]
            rendered = s.copy()
            rendered[t:b,l:r] = d[t:b,l:r]
            delta = np.array(metrics(Image.fromarray(reference), Image.fromarray(rendered))) - base
            np.testing.assert_allclose(delta[0],10*np.log10(base_error/(base_error-gains[index])),atol=1e-9,rtol=0)
            variant[label] = {'rotated_lr_origin': choices[index], 'psnr_ssim_gain': delta.tolist()}
        variants[str(fraction)] = variant
    return variants


ms.set_context(device_target='Ascend',mode=ms.PYNATIVE_MODE)
root = Path('prior')
folded = root/'teacher-folded.ckpt'
kernel = root/'kit/upsample-interior.npz'
model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded), kernel)
for layer in model.layers:
    for block in layer.blocks:
        block.attn = FusedWindowAttention(block.attn)
model.set_train(False)
main_run = Path('fused-attention/whole-images.json')
known = json.loads(main_run.read_text())
assert known['weights'][folded.name] == digest(folded)
assert known['weights'][kernel.name] == digest(kernel)
assert known['code_sha256'] == digest(Path('probe_drct_fused_attention.py'))
rows = {}
for key in IDS:
    val = Path('experiment/val')
    low,high = load_pair(val/f'DIV2K_valid_LR_bicubic/X4/{key}x4.png',val/f'DIV2K_valid_HR/{key}.png')
    padded = reflect_pad_rgb(low).shape[:2]
    masks = prepare_masks(padded)
    outputs = [infer(model, low, masks, fused=True, dual=dual) for dual in (False, True)]
    for label, pred in zip(('fused_single','fused_dual'),outputs):
        np.testing.assert_allclose(metrics(Image.fromarray(high),Image.fromarray(pred)),known['rows'][key]['scores'][label],atol=5e-6,rtol=0)
    rows[key] = analyse(high,*outputs,low,padded)
    print(key, rows[key], flush=True)
means = {fraction:{arm:np.mean([r[fraction][arm]['psnr_ssim_gain'] for r in rows.values()],axis=0).tolist()
                   for arm in ('center','oracle')} for fraction in ('0.125','0.25')}
path=Path('fused-attention/oracle-full.json')
path.write_text(json.dumps({'paired_run_sha256':digest(main_run),'halo_lr':16,'rows':rows,'means':means},indent=2))
print('ORACLE_COMPLETE',digest(path),means,flush=True)
