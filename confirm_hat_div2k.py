"""Confirm the locked single HAT-L and 50:50 mixture on the existing 16 DIV2K validation crops."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from probe_hat_complement import load_hat, score, hashlib


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main(project):
    results=project/'CV_project/results'
    previous=json.loads((results/'drct_context_residual128_cpu.json').read_text())
    cache=project/'runs/drct-hr-context128'
    idx=cache/'predictions.json'
    if sha(idx.read_bytes())!=previous['predictions_index_sha256']:
        raise ValueError('invalid DRCT cache')
    index=json.loads(idx.read_text())
    torch.set_num_threads(3)
    model,meta=load_hat(project/'references')
    rows={}
    output=project/'runs/hat-complement/validation'
    output.mkdir(parents=True,exist_ok=True)
    journal=output/'scores.json'
    spec={'hat':meta,'source_sha256':sha(Path(__file__).read_bytes()),'drct_index_sha256':sha(idx.read_bytes()),'ids':previous['validation']}
    if journal.exists():
        old=json.loads(journal.read_text())
        if old['spec']!=spec:
            raise ValueError('cache protocol changed')
        rows=old['rows']
    for n in spec['ids']:
        k=f'{n:04d}';entry=index[k];crop=entry['crop'];y,x=crop['lr_yx'];side=crop['lr_side']
        arrays=[]
        for name,scale,path in [('lr',1,f'DIV2K_valid_LR_bicubic/X4/{k}x4.png'),('hr',4,f'DIV2K_valid_HR/{k}.png')]:
            with Image.open(project/'data/DIV2K'/path) as im:
                a=np.array(im.crop((scale*x,scale*y,scale*(x+side),scale*(y+side))).convert('RGB'))
            if sha(a)!=crop[name+'_sha256']:
                raise ValueError(k)
            arrays.append(a)
        path=cache/(k+'.npy')
        if sha(path.read_bytes())!=entry['prediction_sha256']:
            raise ValueError(path)
        dest=output/(k+'.npy')
        if k in rows and dest.exists() and sha(dest.read_bytes())==rows[k]['sha256']:
            continue
        with torch.inference_mode():
            rgb=model(torch.from_numpy(arrays[0].transpose(2,0,1).copy()[None].astype('float32')/255))[0,:,64:-64,64:-64].numpy().copy()
        base=np.load(path)[:,64:-64,64:-64]
        gt=Image.fromarray(arrays[1][64:-64,64:-64])
        row={arm:score(gt,v) for arm,v in [('folded_drct',base),('hat',rgb),('mean',(base+rgb)/2)]}
        np.testing.assert_allclose(row['folded_drct'],previous['valid_rows'][k]['base'],atol=1e-12,rtol=0)
        np.save(dest,rgb);rows[k]={**row,'sha256':sha(dest.read_bytes())}
        tmp=journal.with_suffix('.tmp');tmp.write_text(json.dumps({'spec':spec,'rows':rows},indent=2));tmp.replace(journal)
        print(k,flush=True)
    (results/'drct_hat_div2k_valid_cpu.json').write_bytes(journal.read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path)
    main(p.parse_args().project)
