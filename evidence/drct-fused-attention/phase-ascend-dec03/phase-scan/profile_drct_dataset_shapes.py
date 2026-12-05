"""Count DRCT MACs at the padded shapes used by the three complete x4 benchmarks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


TAIL_MAC = 64*256*9 + 4*64*256*9 + 16*64*3*9
POLYPHASE_MAC = 64*48*25


def count(height, width, original_per_pixel, folded_per_pixel):
    h, w = ((s+15)//16*16 for s in (height,width))
    area = h*w
    original_tail = area*TAIL_MAC
    # The four strip convolutions each include their own corners.
    candidate_tail = 8*(h+w)*TAIL_MAC + (h-4)*(w-4)*POLYPHASE_MAC
    folded = area*folded_per_pixel
    return {'padded_hw':[h,w], 'original_mac':area*original_per_pixel, 'folded_mac':folded,
            'polyphase_mac':folded-original_tail+min(candidate_tail,original_tail),
            'use_polyphase':candidate_tail<original_tail}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','manifest','fold_profile','tail_profile','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.output.exists():
        p.error('result exists')
    fold=json.loads(a.fold_profile.read_text())
    tail=json.loads(a.tail_profile.read_text())
    if fold['mac_lr_hw']!=[64,64] or fold['folded_sha256']!=tail['checkpoint_sha256']:
        raise ValueError('incompatible executed-layer references')
    per_pixel=[]
    for key in ('original_profile','folded_profile'):
        quotient,remainder=divmod(fold[key]['total_mac'],64**2)
        if remainder:
            raise ValueError(key)
        per_pixel.append(quotient)
    if count(64,64,*per_pixel)['polyphase_mac']!=tail['profile_64']['total_mac']:
        raise ValueError('64x64 MACs do not reproduce the executed profile')
    files={r['path']:r for r in json.loads(a.manifest.read_text())['files']}
    result={'definition':'one MAC per convolution, linear, QK or AV multiply-accumulate; excludes other operators and memory movement',
            'basis_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.manifest,a.fold_profile,a.tail_profile)},
            'datasets':{}}
    for dataset,number in (('Set14',14),('BSD100',100),('Urban100',100)):
        rows={}
        root=a.data/dataset/'image_SRF_4'
        for i in range(1,number+1):
            path=root/f'img_{i:03d}_SRF_4_LR.png'
            hsh=hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as im:
                w,h=im.size
            if dataset!='Set14':
                ref=files[path.relative_to(a.data).as_posix()]
                if ref['sha256']!=hsh or ref['dimensions']!=[w,h]:
                    raise ValueError(path)
            rows[path.name]={'lr_hw':[h,w],'sha256':hsh,**count(h,w,*per_pixel)}
        totals={arm:sum(r[arm+'_mac'] for r in rows.values()) for arm in ('original','folded','polyphase')}
        savings=np.array([1-r['polyphase_mac']/r['original_mac'] for r in rows.values()])
        result['datasets'][dataset]={'rows':rows,'mac_totals':totals,
                                     'reduction_vs_original_total':1-totals['polyphase']/totals['original'],
                                     'per_image_reduction_range':[float(savings.min()),float(savings.max())],
                                     'images_using_new_tail':sum(r['use_polyphase'] for r in rows.values())}
    tmp=a.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(a.output)


if __name__=='__main__':
    main()
