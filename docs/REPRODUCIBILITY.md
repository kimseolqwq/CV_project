# 复现实验

## 评分与硬件协议

- 输入是原始 bicubic ×4 配对的 LR RGB。推理仅用 LR，在补齐后裁回实际尺寸。模型输出限制于 0–1 后乘 255，四舍五入为 8 位 RGB。
- 评分用同一亮度转换，HR 四边各裁 4 个像素，计算 PSNR-Y 和高斯窗口 SSIM-Y。逐图取算术平均。实现见 [evaluate_set14.py](../evaluate_set14.py)。
- 正式评测锁定 **Set5 5 对**、Set14 14 对、BSD100 100 对、Urban100 100 对（合计 **219 对、438 张冻结 PNG**）。Set14 早期参与过 21 组候选比较，详见[选型说明](../README.md#选型历史与统计范围)。正式比较使用同一组输入、同一种权重版本和关闭随机增强的单视图推理。
- 记录端到端时延时，LR 已在主机内存，结束点为量化后 RGB 返回主机。Set14 和 Set5 全部计时，BSD100 和 Urban100 分别按 LR 面积选择最小、中位和最大样本，预热两次，原版与融合模型交替跑六次并同步设备。报告中位数。窗口掩码已准备好，单独报告它的初始化成本。
- 广州 ModelArts 使用 Ascend 910B4、MindSpore 2.7.2、CANN 8.5.2、PYNATIVE。本机复现资产使用 Python 3.11、MindSpore 2.11.0、NumPy 1.26.4。CPU 与 Ascend 的结果各自标明设备。

## 取得数据和权重

从仓库根目录执行以下命令。数据目录可设为独立的现有目录。准备脚本校验每幅图的上游 Git blob、PNG 格式、输入尺寸和配对比例，并与已有清单逐项核对。完整文件会复用。[数据和权重清单](ARTIFACTS.md)

```sh
python prepare_external_x4.py ../data results/set14_x4_manifest.json --datasets Set14
python prepare_external_x4.py ../data results/external_x4_manifest.json
```

使用作者的 `DRCT-L_X4.pth`，先以装有 PyTorch、safetensors 的 Python 导出 EMA，然后以 MindSpore 的 Python 转换。原作者文件 SHA-256 应为 `a99044c0275699d1a296ae21b8f322fa8c65d7b9be2213ee2a3dcc280ab8d64b`。[作者下载入口](https://drive.google.com/file/d/1bVxvA6QFbne2se0CQJ-jyHFy94UOi3h5/view) · [公开镜像](https://huggingface.co/ndkhanh95/DRCT/blob/main/DRCT-L_X4.pth)

```sh
shasum -a 256 ../references/DRCT-L_X4.pth
"$TORCH_PY" convert_drct_l.py export ../references/DRCT-L_X4.pth ../references/drct-l-ema.safetensors
"$MS_PY" convert_drct_l.py convert ../references/drct-l-ema.safetensors ../references/drct-l-ema.ckpt
"$MS_PY" prepare_drct_benchmark_assets.py ../references/drct-l-ema.ckpt prior
```

`TORCH_PY` 和 `MS_PY` 分别指向两个 Python 环境的解释器。准备入口使用原投影折叠和多相系数生成代码，逐项核对原版、折叠权重、多相核的 SHA-256，然后生成基准所需的 `prior/`。可用下面的命令在 CPU 做基准冒烟复现。

```sh
"$MS_PY" predict_set14.py ../data/Set14/image_SRF_4 prior/drct-l-ema.ckpt ../runs/repro-set14 --model drct-l
"$MS_PY" evaluate_set14.py ../data/Set14/image_SRF_4 --predictions ../runs/repro-set14
```

## 离线核验与统计复算

在仓库根目录执行下列命令（Python 3.11 和 NumPy）。脚本核对哈希记录并从逐图 JSON 复算统计量，不加载图像重新推理。四集主表和排除 Set14 的补充分析都按图像等权；后者依次拼接 Set5、BSD100、Urban100 的逐图差值，各集按图像名排序。用 NumPy 默认生成器、种子 20261206 有放回地抽取 20,000 组图像对，以平均差值分布的 2.5% 和 97.5% 分位数构成区间。

```sh
python verify_folded_drct_tod_dec10.py
```

如需从原始 JSON 重绘全部 7 张答辩高清配图（需要 Pillow + NumPy）：

```sh
python make_ppt_figures.py
```

## Ascend 910B4 完整复现流程（`Folded-DRCT-TOD`）

1. **三专家解耦训练（合计 `4,800` 步，`11.63h` 单卡 910B4，DF2K 3,450 对）**：
   - Specialist 1（亮度 MSE + 0.25 倍 RGB MSE，2,400 步）：[train_drct_folded_stage2.py](../train_drct_folded_stage2.py)（`--w-y-mse 1.0 --w-rgb-mse 0.25 --w-ssim 0.0 --steps 2400 --lr 2.5e-5 --min-lr 1e-6 --micro-batch 2 --accum-steps 4`）
   - Specialist 2（四视角旋转自蒸馏，1,200 步）：[train_drct_cwcab_stage2.py](../train_drct_cwcab_stage2.py)（`--arch folded --d4-views 4 --sed-weight 0.5 --w-ssim 0.0 --steps 1200 --lr 1.5e-5 --min-lr 1e-6`）
   - Specialist 3（两个子带等权 + 四选一难样本，1,200 步）：[train_drct_folded_stage2.py](../train_drct_folded_stage2.py)（`--w-y-mse 1.0 --w-rgb-mse 0.25 --w-hf-mse 2.0 --hard-patch-k 4 --w-ssim 0.0 --steps 1200 --lr 2.0e-5 --min-lr 1e-6`）
2. **权重融合与重折叠导出**：使用 [soup_drct_folded.py](../soup_drct_folded.py) 进行候选比较，最终采用按步数加权的三分支 EMA 组合 `0.50 S1_ema + 0.25 S2_ema + 0.25 S3_ema`（导出 `soup-folded.ckpt` 与 5×5 `soup-upsample-interior.npz`，核验 `max_uint8_diff <= 1`、`fused_max_uint8_diff <= 1`）。
3. **214 图同卡终评 + 5 臂推理消融 + 峰值显存与 214 图专家消融**：

```bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
# 1) 全 214 图终评（Set14 全 14 图测时，BSD100/Urban100 3 档代表尺寸测时）
python -u benchmark_drct_shape_aware_x4.py ~/work/data prior Set14 runs/Set14_shape_aware.json \
  --arch folded --ckpt soup-folded.ckpt --kernel soup-upsample-interior.npz --area-threshold 16384 --time-all --device Ascend
for dataset in BSD100 Urban100; do
  python -u benchmark_drct_shape_aware_x4.py ~/work/data prior "$dataset" "runs/${dataset}_shape_aware.json" \
    --arch folded --ckpt soup-folded.ckpt --kernel soup-upsample-interior.npz --area-threshold 16384 --device Ascend
done
# 2) 同卡 5 臂逐步推理消融（4 档代表尺寸，8 次正反交替测时）
python -u benchmark_drct_inference_ablation.py ~/work/data prior soup-folded.ckpt soup-upsample-interior.npz \
  runs/inference_ablation_5arm.json --area-threshold 16384 --warmups 2 --repeats 8 --device Ascend
# 3) 隔离峰值显存 + 掩码准备耗时 + 全 214 图三专家与 75/25/0 配对消融
python -u audit_specialists_and_memory.py ~/work/data prior \
  s1/final-ema.npz s2/final-ema.npz s3/final-ema.npz soup-folded.ckpt soup-upsample-interior.npz \
  runs runs/specialist_ablation_all214.json --area-threshold 16384 --device Ascend
# 4) 第 4 基准 Set5 + 更新方向/LMC/FFT 机理分析 + 7 臂同精度 FP32/BF16/FP16 & @ms.jit + SD-Soup 盲检对照
bash run_phase1_ccfa.sh .
```

### 历史参考：12 月 5 日无训练融合基线复现入口

早期无额外训练的 `benchmark_drct_fused_x4.py` 复现与损坏修复入口保留如下供溯源：

```sh
python evidence/drct-fused-attention/repair_standard_urban100.py ../data results/external_x4_manifest.json
python evidence/drct-fused-attention/verify_standard_drct_benchmark.py runs/standard-eval ../data .
```

## 独立开发实验

- [偏置缓存探针](../probe_drct_cached_bias.py) 的参数为 `prior experiment output.json`。 `experiment/` 包含此前冻结的 `images.json` 对应像素散列及 `val/DIV2K_valid_{LR_bicubic,HR}` 目录。该实验在标准集评测之后单独运行。
- [反射补边探针](../evidence/drct-fused-attention/probe_reflection_attention.py) 用 MindSpore CPU 显式注意力加速开发筛选。以仓库根目录运行 `PYTHONPATH=. python evidence/drct-fused-attention/probe_reflection_attention.py .. ../runs/reflection-confirm.json`。它读取相邻 `data/DIV2K` 及 `runs/drct-fold-projections` 下的冻结资产。可将上面验证过的 `prior/teacher-folded.ckpt` 和 `prior/kit/upsample-interior.npz` 放到该目录。
- [研究日志](../RESEARCH.md) 内的较早实验命令沿用当时的目录布局。其引用的可发布小型原始输出在 [evidence](../evidence)，旧输入、训练包和检查点的散列见 [资产清单](ARTIFACTS.md)。
