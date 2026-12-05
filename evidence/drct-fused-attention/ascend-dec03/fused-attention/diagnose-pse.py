import numpy as np
import mindspore as ms
from mindspore import ops
from drct_l import DRCTLarge, shifted_mask, WINDOW
from region_pilot import load_model
ms.set_context(device_target='Ascend',mode=ms.PYNATIVE_MODE)
model=load_model(DRCTLarge(fold_projections=True),'prior/teacher-folded.ckpt')
mask=shifted_mask(32,32)
mask_flags=(mask[:,None]<0)
rng=np.random.default_rng(1203)
for block in model.layers[0].blocks:
 a=block.attn; d=a.proj.in_channels//a.heads; n=WINDOW**2; h=a.heads
 tokens=ms.Tensor(rng.standard_normal((4,n,d*h)).astype(np.float32))
 ref=a(tokens,model.indices,ms.Tensor(mask)).asnumpy()
 packed=a.qkv(tokens).reshape(4,n,3,h,d).transpose(2,0,3,1,4).astype(ms.float16)
 if d%16: packed=ops.pad(packed,(0,(-d)%16))
 q,k,v=ops.unbind(packed,dim=0)
 bias=ops.gather(a.relative_position_bias_table,model.indices,0).transpose(2,0,1).expand_dims(0)
 qs,ks,vs=packed.asnumpy().astype(np.float32)
 logits=(qs @ ks.swapaxes(-1,-2))*a.scale + bias.asnumpy()+ mask[:,None]
 probability=np.exp(logits-logits.max(axis=-1,keepdims=True)); probability/=probability.sum(axis=-1,keepdims=True)
 exact=(probability @ vs)[...,:d]
 def project(x): return a.proj(x.astype(ms.float32).swapaxes(1,2).reshape(4,n,h*d)).asnumpy()
 def error(out): return [round(float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-7)),6) for x,y in zip(out,ref)]
 print('NUMPY',d,error(project(ms.Tensor(exact))),flush=True)
 setups=[('uncompensated',bias,ms.Tensor(mask_flags),0),('compensated',bias/a.scale,ms.Tensor(mask_flags),0),('compensated_additive',(bias+ms.Tensor(mask[:,None]))/a.scale,None,0),('query_scaled',bias,ms.Tensor(mask_flags),0)]
 for name,pse,flags,mode in setups:
  try:
   out=ops.flash_attention_score((q.astype(ms.float32)*a.scale).astype(ms.float16) if name=="query_scaled" else q,k,v,h,real_shift=pse.astype(ms.float16),attn_mask=flags,scalar_value=1.0 if name=="query_scaled" else a.scale,input_layout='BNSD',sparse_mode=mode)[...,:d]
   print('MASK',d,name,error(project(out)),flush=True)
  except Exception as e: print('FAILED',d,name,str(e)[:240],flush=True)
