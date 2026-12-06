import numpy as np
import mindspore as ms
from mindspore import nn, ops
from numpy.lib.stride_tricks import sliding_window_view

ms.set_context(device_target='Ascend', mode=ms.PYNATIVE_MODE, ascend_config={'precision_mode': 'must_keep_origin_dtype', 'conv_allow_hf32': False, 'matmul_allow_hf32': False})
rng = np.random.default_rng(1206)
def sample(shape, scale=1):
    return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)
def report(name, actual, expected):
    error = actual.asnumpy() - expected
    print(name, 'max', np.max(np.abs(error)), 'rmse', np.sqrt(np.mean(np.square(error))), 'ref_std', expected.std(), flush=True)
for cin, cout in [(3, 180), (180, 180), (180, 60), (60, 180), (64, 256)]:
    x = sample((1, cin, 24, 24), 0.3)
    w = sample((cout, cin, 3, 3), (cin*9)**-0.5)
    b = sample((cout,), 0.05)
    window = sliding_window_view(np.pad(x, ((0,0),(0,0),(1,1),(1,1))), (3,3), axis=(2,3))
    flat = window.transpose(0,2,3,1,4,5).reshape(-1, cin*9)
    expect = (flat @ w.reshape(cout,-1).T + b).reshape(1,24,24,cout).transpose(0,3,1,2)
    model = nn.Conv2d(cin,cout,3,pad_mode='pad',padding=1,has_bias=True,weight_init=ms.Tensor(w),bias_init=ms.Tensor(b))
    report(f'conv {cin}-{cout}', model(ms.Tensor(x)), expect)
x = sample((8,256,180)); w = sample((540,180), 180**-0.5); b = sample((540,), 0.05)
report('dense', nn.Dense(180,540,weight_init=ms.Tensor(w),bias_init=ms.Tensor(b))(ms.Tensor(x)), x @ w.T + b)
q = sample((4,6,256,30), 30**-0.5); k = sample((4,6,576,30))
report('bmm', ops.matmul(ms.Tensor(q), ms.Tensor(k.swapaxes(-1,-2).copy())), q @ k.swapaxes(-1,-2))
report('norm', nn.LayerNorm((180,), epsilon=1e-5)(ms.Tensor(x)), (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5))
