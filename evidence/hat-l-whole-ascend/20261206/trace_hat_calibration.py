from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
import mindspore as ms
from hat_l_mindspore import HATLarge, prepare_hat_geometry

run = Path(__file__).resolve().parent
arch = run / 'hat_reference_arch.py'
assert sha256(arch.read_bytes()).hexdigest() == '81d8cecf491975246c9ebb20480898c656f59de020f38b05daa68741e426117f'
code = arch.read_text().replace('from basicsr.utils.registry import ARCH_REGISTRY', '').replace('@ARCH_REGISTRY.register()', '').replace('from basicsr.archs.arch_util import to_2tuple, trunc_normal_', 'from torch.nn.modules.utils import _pair as to_2tuple\nfrom torch.nn.init import trunc_normal_')
namespace = {'__name__': 'hat_reference'}
exec(compile(code, str(arch), 'exec'), namespace)
torch.set_num_threads(3)
ms.set_context(device_target='Ascend', mode=ms.PYNATIVE_MODE, ascend_config={'precision_mode': 'must_keep_origin_dtype', 'conv_allow_hf32': False, 'matmul_allow_hf32': False})
with np.load(run / 'kit/hat-l-ema.npz', allow_pickle=False) as weights:
    reference = namespace['HAT'](upscale=4, in_chans=3, img_size=64, window_size=16, compress_ratio=3,
                                 squeeze_factor=30, conv_scale=0.01, overlap_ratio=0.5, img_range=1.,
                                 depths=[6]*12, embed_dim=180, num_heads=[6]*12, mlp_ratio=2, upsampler='pixelshuffle', resi_connection='1conv')
    reference.load_state_dict({key: torch.from_numpy(weights[key]) for key in weights.files}, strict=True)
    model = HATLarge(weights)
reference.eval()
model.set_train(False)
x = np.load(run / 'kit/calibration-lr.npy')[:32,:32].transpose(2,0,1)[None].copy().astype(np.float32)/255
pt = reference.layers[0].residual_group.blocks[0]
asc = model.groups[0].blocks[0]
pairs = [('shallow', reference.conv_first, model.conv_first), ('patchnorm', reference.patch_embed.norm, model.patch_norm),
         ('norm1', pt.norm1, asc.norm1), ('cab_conv1', pt.conv_block.cab[0], asc.spatial[0]),
         ('cab_act', pt.conv_block.cab[1], asc.spatial[1]), ('qkv', pt.attn.qkv, asc.qkv),
         ('proj', pt.attn.proj, asc.proj), ('block0', pt, asc),
         ('overlap', reference.layers[0].residual_group.overlap_attn, model.groups[0].overlap_attn)]
pairs += [(f'group{i}', p, a) for i,(p,a) in enumerate(zip(reference.layers,model.groups))]
expected = {}
def save(name):
    def hook(_, inp, out):
        expected[name] = out.detach().numpy().copy()
    return hook

def compare(name):
    def hook(_, inp, out):
        a = out.asnumpy().reshape(expected[name].shape)
        report(name, a, expected[name])
    return hook

def report(name, a, p):
    diff = a-p
    print('TRACE_HAT', name, float(np.abs(diff).max()), float(np.sqrt(np.mean(diff**2))), float(np.std(p)), flush=True)

handles = [p.register_forward_hook(save(n)) for n,p,_ in pairs]
with torch.inference_mode():
    ref = reference(torch.from_numpy(x)).numpy()
asc_handles = [a.register_forward_hook(compare(n)) for n,_,a in pairs]
out = model(ms.Tensor(x),*prepare_hat_geometry(32,32)).asnumpy()
report('output',out,ref)
