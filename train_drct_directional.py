"""Train matched single-pass DRCT endpoints with whole-image or locally selected teacher supervision."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import shifted_mask
from evaluate_set14 import metrics
from fit_drct_relation_pair import load_base
from prepare_drct_directional import archive, configure, development, SEED, VALID, Y
from profile_drct_dataset_shapes import count
from select_drct_large_teacher import digest, dump


ARMS = ("hr","distill","aligned","shuffled")
REGIONS = {"full":slice(None),"center":slice(64,-64)}


def data_file(cache, rows, name):
    file = cache/(name+".npz")
    if digest(file)!=rows[name]["sha256"]:
        raise ValueError(f"Feature checksum mismatch: {name}")
    return file


def head_state(model):
    conv = model.conv_before_upsample[0]
    return {k:getattr(conv,k).asnumpy().copy() for k in ("weight","bias")}


def install(model, state):
    conv = model.conv_before_upsample[0]
    for k in ("weight","bias"):
        getattr(conv,k).set_data(ms.Tensor(state[k]))


def training_data(project,cache,rows):
    pack = archive(project)
    output = {k:[] for k in ("feature","zero","hr","teacher","aligned","shuffled","scale")}
    masks = {}
    for i,k in enumerate(pack["ids"].tolist()):
        with np.load(data_file(cache,rows,"train-"+k)) as z:
            zero = z["zero"].transpose(1,2,0) @ Y
            output["feature"].append(z["features"])
        truth = (pack["hr_center"][i] @ Y)/255
        teacher = pack["teacher_y"][i].astype(float)
        inner = ((truth-zero)*(teacher-zero)).reshape(16,8,16,8).sum((1,3))
        selected = inner>0
        scrambled = np.random.default_rng(SEED+i).permutation(selected.ravel()).reshape(16,16)
        masks[k] = {"selected":np.packbits(selected).tobytes().hex(),
                    "shuffled":np.packbits(scrambled).tobytes().hex(),"count":int(selected.sum()),
                    "different":int(np.count_nonzero(selected!=scrambled))}
        for name,grid in (("aligned",selected),("shuffled",scrambled)):
            output[name].append(grid.repeat(8,0).repeat(8,1)[None])
        for name,value in (("zero",zero),("hr",truth),("teacher",teacher)):
            output[name].append(value[None])
        output["scale"].append(max(float(np.mean((truth-zero)**2)),1/255**2))
    return {k:np.asarray(v,dtype=np.float32) for k,v in output.items()},masks


class TrainingHead(nn.Cell):
    def __init__(self, state, model):
        super().__init__()
        self.conv = nn.Conv2d(180,64,3,pad_mode="valid",has_bias=True,
                              weight_init=ms.Tensor(state["weight"]),bias_init=ms.Tensor(state["bias"]))
        self.act = nn.LeakyReLU(alpha=.01)
        poly = model.upsample.interior[0]
        kernel = poly.weight.asnumpy().reshape(3,16,64,5,5)
        self.kernel = ms.Tensor(np.einsum("c,cpihw->pihw",Y,kernel).astype(np.float32))
        bias = Y @ poly.bias.asnumpy().reshape(3,16) + Y @ model.mean.asnumpy().reshape(3)
        self.bias = ms.Tensor(bias.astype(np.float32).reshape(1,16,1,1))

    def construct(self, features):
        decoded = ops.conv2d(self.act(self.conv(features)),self.kernel)+self.bias
        return ops.pixel_shuffle(decoded,4)


def train(project,cache,model,device,record,rows):
    data,masks = training_data(project,cache,rows)
    state = head_state(model)
    rng = np.random.default_rng(SEED)
    order = np.concatenate([rng.permutation(len(data["hr"])).reshape(-1,4) for _ in range(4)])
    record.update(order=order.tolist(),masks=masks)
    heads = cache/"endpoints.json"
    for arm in ARMS:
        dest = cache/f"{arm}-head.npz"
        if arm in record["arms"] and dest.exists() and digest(dest)==record["arms"][arm]["sha256"]:
            continue
        net = TrainingHead(state,model)
        opt = nn.Adam(net.trainable_params(),learning_rate=2e-6,eps=1e-8)
        mask = {"hr":np.zeros_like(data["aligned"]),"distill":np.ones_like(data["aligned"]),
                "aligned":data["aligned"],"shuffled":data["shuffled"]}[arm]
        def loss_fn(f,hr,teacher,enable,scale):
            y = net(f)
            w = enable*.5
            mixed = (1-w)*(y-hr).square()+w*(y-teacher).square()
            return (mixed.mean((1,2,3))/scale).mean()
        grad = ms.value_and_grad(loss_fn,None,opt.parameters)
        steps = []
        before = []
        for i in range(0,64,4):
            batch = slice(i,i+4)
            pred = net(ms.Tensor(data["feature"][batch])).asnumpy()
            before.append(float(np.max(np.abs(pred-data["zero"][batch]))))
        if max(before)>1e-5:
            raise ValueError(f"Cached central luminance differs by {max(before)}")
        for batch in order:
            args = [ms.Tensor(v[batch]) for v in (data["feature"],data["hr"],data["teacher"],mask,data["scale"])]
            loss,g = grad(*args)
            opt(g)
            value = float(loss.asnumpy())
            if not np.isfinite(value):
                raise ValueError(arm)
            steps.append(value)
        end = {k:getattr(net.conv,k).asnumpy().copy() for k in state}
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez(out,**end)
        tmp.replace(dest)
        train_gains=[]
        for i in range(0,64,4):
            sl = slice(i,i+4)
            pred = net(ms.Tensor(data["feature"][sl])).asnumpy()
            ref = data["hr"][sl]
            e = np.mean((pred-ref)**2,axis=(1,2,3))
            base = np.mean((data["zero"][sl]-ref)**2,axis=(1,2,3))
            train_gains.extend((10*np.log10(base/e)).tolist())
        record["arms"][arm] = {"sha256":digest(dest),"loss":steps,"zero_max_y_error":max(before),
                              "train_float_psnr_deltas":train_gains,
                              "delta_l2":float(np.sqrt(sum(np.square(end[k].astype(float)-state[k]).sum() for k in state)))}
        dump(heads,record)
        print("trained",arm,flush=True)


def evaluate(project,cache,model,record,rows):
    initial = head_state(model)
    out = {k:{} for k in VALID}
    parity = {}
    for arm in ("zero",*ARMS):
        if arm=="zero":
            state=initial
        else:
            path=cache/f"{arm}-head.npz"
            if digest(path)!=record["arms"][arm]["sha256"]:
                raise ValueError(path)
            with np.load(path) as z:
                state=dict(z)
        install(model,state)
        for k in VALID:
            lr,gt = development(project,k)
            with np.load(data_file(cache,rows,"valid-"+k)) as z:
                pred = (model.upsample(model.conv_before_upsample(ms.Tensor(z["features"][None])))+model.mean).asnumpy()[0]
                if arm=="zero":
                    np.testing.assert_allclose(pred,z["zero"],atol=1e-6,rtol=0)
            if k==VALID[0]:
                direct = model(ms.Tensor(lr.transpose(2,0,1)[None].astype(np.float32)/255),
                               ms.Tensor(shifted_mask(96,96))).asnumpy()[0]
                parity[arm]=float(np.abs(direct-pred).max())
                if parity[arm]>1e-6:
                    raise ValueError(f"Direct deployment parity: {arm}")
            if not np.isfinite(pred).all():
                raise ValueError((k,arm))
            rgb = Image.fromarray(np.rint(255*np.clip(pred.transpose(1,2,0),0,1)).astype(np.uint8))
            file = cache/f"{k}-{arm}.png"
            rgb.save(file)
            row = {}
            for region,sl in REGIONS.items():
                row[region]=list(map(float,metrics(Image.fromarray(gt[sl,sl]),Image.fromarray(np.asarray(rgb)[sl,sl]))))
            out[k][arm]={**row,"png_sha256":digest(file)}
        print("evaluated",arm,flush=True)
    fold=json.loads((project/"CV_project/results/drct_projection_fold_cpu.json").read_text())
    per=[fold[n]["total_mac"]//4096 for n in ("original_profile","folded_profile")]
    cost={"parameters":sum(p.size for p in model.get_parameters()),"updated":sum(v.size for v in initial.values()),
          "mac":{str(h):count(h,h,*per)["polyphase_mac"] for h in (64,96)}}
    summary = {}
    passed = True
    ix=np.random.default_rng(SEED).integers(len(VALID),size=(20000,len(VALID)))
    for region in REGIONS:
        vals={a:np.array([out[k][a][region] for k in VALID]) for a in ("zero",*ARMS)}
        pairs={}
        for a,b in [(a,"zero") for a in ARMS]+[("aligned",a) for a in ("hr","distill","shuffled")]:
            diff=vals[a]-vals[b]
            psnr,ssim=diff.mean(0)
            wins=int((diff[:,0]>0).sum())
            pairs[f"{a}-{b}"]={"delta":[psnr,ssim],"psnr_wins":wins,
                                "psnr_ci95":np.quantile(diff[ix,0].mean(1),[.025,.975]).tolist()}
            if a=="aligned" and ((b=="zero" and (psnr<.01 or ssim<0 or wins<=len(VALID)//2)) or
                                 (b!="zero" and psnr<=0)):
                passed=False
        summary[region]={"means":{a:v.mean(0).tolist() for a,v in vals.items()},"paired":pairs}
    result={"endpoints":record,"features_sha256":digest(cache/"features.json"),"rows":out,
            "summary":summary,"promote":passed,"cost":cost,"direct_max_abs":parity}
    dump(project/"CV_project/results/drct_directional_student.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("action",choices=["train","evaluate"])
    p.add_argument("--device",choices=["CPU","Ascend"],default="CPU")
    a=p.parse_args()
    configure(a.device)
    cache=a.project/"runs/drct-directional-student"
    feats=json.loads((cache/"features.json").read_text())
    if feats["spec"]["implementation"]!=digest(Path(__file__).with_name("prepare_drct_directional.py")):
        raise ValueError("Feature code changed")
    spec={"feature_protocol":feats["spec"],"train_features":{k:v["sha256"] for k,v in feats["rows"].items() if k.startswith("train-")},
          "program":digest(Path(__file__)),"device":a.device,"mindspore":ms.__version__}
    if len(spec["train_features"])!=64:
        raise ValueError("Training feature cache is incomplete")
    path=cache/"endpoints.json"
    record=json.loads(path.read_text()) if path.exists() else {"spec":spec,"arms":{}}
    if record["spec"]!=spec:
        raise ValueError("Different training protocol")
    model,_,_=load_base(a.project)
    if a.action=="train":
        train(a.project,cache,model,a.device,record,feats["rows"])
    else:
        evaluate(a.project,cache,model,record,feats["rows"])
