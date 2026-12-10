# Set14 ×4 单图像超分辨率（`Folded-DRCT-TOD` 最终定稿）

东南大学《计算机视觉》第 13 组课程项目（MindSpore / 华为昇腾 910B4）。在强基线 **DRCT-L**（`27.58M` 参数、`143.90 GMAC` @ `64×64` LR）上，提出 **无损投影折叠 + 5×5 批合并多相重建 + 静态偏置缓存 + 尺寸与精度双感知分流（`area_threshold = 16,384`）+ 三目标解耦权重空间模型汤（`Folded-DRCT-TOD`，EMA 50/25/25）**。本方案已正式锁定为项目**最终定稿（`v1`）**，并在完全未触碰任何测试集的 100% 零泄露设定下，完整交付 **`Set5`（5）+ `Set14`（14）+ `BSD100`（100）+ `Urban100`（100）四基准全 219 张冻结标准图**、**同卡 5 臂推理消融**、**同精度 FP32/BF16/FP16 与 `@ms.jit` 静态图实测**、**峰值显存/掩码开销审计**、**全 214 图三专家盲测消融**、**权重正交/LMC/FFT 机理证明**及 **7 张出版级高清配图**。

- [课程要求与交付](docs/PROJECT_REQUIREMENTS.md)
- [最终定稿结论与核心证据导航](docs/HANDOFF.md)
- [数据、权重、一键复核与复现实验](docs/REPRODUCIBILITY.md)
- [资产与校验值清单](docs/ARTIFACTS.md) · [Agent 协作指南](AGENTS.md)
- [完整研究日志](RESEARCH.md) · [逐图结果](results) · [核心实验归档](evidence/drct-folded-stage2-dec10) · [机理与精度扩展归档](evidence/ccfa-phase1) · [7 张答辩高清配图](docs/figures)

## 最终定稿总览（`Folded-DRCT-TOD v1 EMA 50/25/25` vs 原版 DRCT-L，100% 零泄露）

| 评价维度 / 标准集（100% 零泄露） | 原版 DRCT-L | **`Folded-DRCT-TOD` (Ours)** | 净改进与统计检验（Ascend 910B4 同卡同协议） |
| :--- | :---: | :---: | :--- |
| **部署参数量 / 理论算量（`64×64` LR）** | `27.58M` / `143.90 GMAC` | **`23.57M`** / **`125.12`** (显式) · `127.44` (融合) | 参数 **`-14.56%`**；显式算量 **`-13.05%`**，融合补零算量 `-11.44%` |
| **FP32 隔离峰值显存（`69×69` → `240×320`）** | `252.0` → `1,528.2 MiB` | **`236.7`** → **`1,153.1 MiB`** | FP32 显存 **`-3.20% ~ -24.55%`**（`240×320` 净省 **`375.2 MiB`**） |
| **选择性 FP16 + 批合并多相 + `@ms.jit`** | FP32 `1377.2 ms` / `1528.2 MiB`<br>FP16 `1080.8 ms` / `1841.6 MiB` | **`710.6 ms`** / **`957.5 MiB`**（`240×320`）<br>`Set14` **`29.594619 dB`** (`max_u8=2`) | 相对原版 FP32 提速 **`-48.4%`（`1.94×`）**、省显存 `-37.3%`；相对**同精度原版 FP16** 快 **`-34.3%`**、省显存 **`-48.0%`**；`@ms.jit` 静态图再降 `-14.70%`（`64×64`）/ `-20.36%`（`128×128`） |
| **`Set5`（5 图，全 5 图测时）** | `33.263452 / 0.906690` | **`33.278755 / 0.906650`** | **`+0.015303 dB`**（`4/5` 胜，95% CI **`[+0.0019, +0.0289]`**），SSIM `-4.1e-5`（跨零）；FP32 时延 **`-8.08%`**（`5/5` 全提速） |
| **`Set14`（14 图，全 14 图测时）** | `29.579839 / 0.800881` | **`29.594571 / 0.801046`** | **`+0.014732 dB`**（`13/14` 胜，95% CI **`[+0.0070, +0.0257]`**），SSIM `+0.000165`；FP32 时延 **`-10.11%`**（`14/14` 全提速） |
| **`BSD100`（100 图，3 尺寸测时）** | `28.112804 / 0.753723` | **`28.118121 / 0.753685`** | **`+0.005317 dB`**（`76/100` 胜，95% CI **`[+0.0026, +0.0081]`**），SSIM `-3.8e-5`（跨零）；FP32 时延 **`-6.61%`**（`3/3` 全提速） |
| **`Urban100`（100 图，3 尺寸测时）** | `28.781927 / 0.849330` | **`28.807106 / 0.849537`** | **`+0.025179 dB`**（`95/100` 胜，95% CI **`[+0.0201, +0.0308]`**），SSIM `+0.000207`；FP32 时延 **`-22.19%`**（`3/3` 全提速） |
| **四基准全 219 图汇总 / 增量成本与机理** | 复用 DRCT-L 公开预训练权重 | `4,800` 步（`11.63h` 单卡 910B4） | 全 219 图 **`+0.015216 dB`（`188/219` 胜，`85.8%`）**、**4/4 基准 95% CI 严格 `> 0`**、**`25/25` 测时图 100% 提速**；权重更新近正交（全局余弦 `0.250–0.272`，中层 `group_06` 谷底 `0.191–0.209`，`attn_rel_bias` `0.043–0.059`）且 `3/3` 线性模式连通负障碍 |

离线一键加密与统计全链路复核（校验全部 **438 张冻结 PNG 散列**、训练→导出→**219 图**→5 臂消融→214 图专家消融→正交/LMC/FFT 机理→7 臂精度/`@ms.jit`→`SD-Soup` 负消融的完整 SHA-256 链条、20,000 次 bootstrap 95% CI 与 7 张配图）：

```sh
python verify_folded_drct_tod_dec10.py
```

## 历史实验与基线

课程基准为 Set14 ×4。小样本联调使用 DIV2K 官方 bicubic ×4 配对图。训练样本编号为 0001 和 0002，验证样本编号为 0801。数据可从 [DIV2K 官网](https://data.vision.ee.ethz.ch/cvl/DIV2K/) 获取。

区域选择的研究问题、阶段性取舍和轻量模型 RLFN 的复现实验见[研究方案与实验](RESEARCH.md)。

## MindSpore 首次运行

使用包含 MindSpore、NumPy、Pillow、SciPy 的 Python 环境。本机实测组合为 Python 3.11、MindSpore 2.11.0 和 NumPy 1.26.4。昇腾环境使用与设备配套的 MindSpore 镜像。

```sh
# 广州 910B 的 CANN 8.5.2 镜像，先在同一个 Bash 会话加载运行库
source /usr/local/Ascend/cann/set_env.sh
python check_ascend.py
python pilot_div2k.py ../data/DIV2K-pilot ../runs/pilot-ascend --device Ascend
```

广州昇腾 910B 单卡在 MindSpore 2.7.2 上完成了 60 步固定图块训练，L1 从 0.282988 降至 0.071441，训练循环耗时 53.9 秒。同卡重载权重后，验证图块的输出最大绝对差为 0。本机 CPU 再次载入同一文件，重建图与昇腾导出的 PNG 各通道最大相差一个灰度级。逐步损失、验证图块指标和权重校验值见 [昇腾首跑记录](results/div2k_ascend_pilot.json)。镜像报告了 `te` 7.8 与 MindSpore 的版本提示，本次使用的训练与推理算子均执行成功。

本机可在第二条命令中使用 `--device CPU` 并指定新的输出目录。小样本脚本使用两张训练图各一个 16×16 的 LR 中心图块和对应的 HR 区域。它保存权重，再用重载后的模型重建验证图的 64×64 中心图块。输出包含权重、256×256 的预测 PNG 和记录每次实验配置及指标的 `pilot.json`。打包版已按相同坐标裁好这三对图块，目录与解压官方图片后的目录一致。

## DIV2K 随机图块训练

```sh
python train_div2k.py ../data/DIV2K-dev ../runs/dev-ascend --device Ascend
```

开发子集含训练图 0001–0012、验证图 0801–0804 及官方 ×4 配对图。默认从头训练 300 步，每批 4 个 24×24 的低分辨率图块，LR 和 HR 同步裁剪、旋转和翻转。程序用最后一步的检查点重建整张验证图，按与 Set14 相同的指标计算逐图成绩和平均值，并在同一批图上评测 Pillow 双三次插值。输出目录包含 `baseline.ckpt` 和 `result.json`。传入完整 DIV2K 时，程序会读取该目录下所有匹配的训练和验证图对。用 `--steps`、`--batch` 和 `--patch` 指定实验预算。

## 测试集评分

```sh
python evaluate_set14.py ../data/Set14/image_SRF_4
python evaluate_set14.py ../data/Set14/image_SRF_4 --predictions predictions
```

第一条命令用 Pillow 双三次插值，第二条读取模型生成的 14 张 PNG。两者均计算 8 位输出的 Y 通道指标，四边各裁去 4 个 HR 像素，再对 14 张图逐图取算术平均。图片命名见评分脚本。小样本权重仅用于联调。

从固定的检查点生成预测时，仅使用 Set14 的低分辨率输入。评分脚本再读取对应的高分辨率参考图。

```sh
python predict_set14.py ../data/Set14/image_SRF_4 ../runs/div2k-dev-1200/baseline.ckpt ../runs/dev-1200-set14
python evaluate_set14.py ../data/Set14/image_SRF_4 --predictions ../runs/dev-1200-set14
```

| Set14 ×4，14 张图平均 | PSNR-Y（dB） | SSIM-Y |
| --- | ---: | ---: |
| [Pillow 双三次插值](results/set14_x4_pillow_bicubic.csv) | 26.0884 | 0.7048 |
| [CompactSR，DIV2K 的 12 张训练图，CPU 训练 1,200 步](results/set14_x4_dev_cpu_1200.csv) | 25.5359 | 0.7247 |
| [CompactSR，完整 DIV2K 训练集，CPU 训练 1,200 步](results/set14_x4_full_cpu_1200.csv) | 26.5569 | 0.7288 |
| [CompactSR，验证集选中的第 4,800 步](results/set14_x4_selected_cpu_4800.csv) | 26.8719 | 0.7259 |
| [CompactSR，末三次检查点等权平均](results/set14_x4_average_cpu.csv) | **27.0486** | **0.7403** |
| [DRCT-L，作者公开预训练权重，MindSpore 实测](results/set14_x4_drct_l_ema.csv) | 29.5798 | 0.8009 |

使用相同的网络、种子和更新次数，扩大训练集后，14 张测试图的 PSNR 全部高于 12 张训练图的版本。相对双三次插值，13 张图的 PSNR 提高，增益范围为 −0.002 至 +1.096 dB。

本次在统一协议下测得 DRCT-L 为 29.5798 dB，与作者报告的 29.54 dB 相差 0.04 dB。二者存在评测流程或数据文件差异的可能，单凭均值无法定位差异来源。与本组 1,200 步基线的差距为 3.023 dB，比较时须同时注明预训练数据和训练预算。

## 完整 DIV2K 上的跨层融合对照

两组模型均从头训练，从 800 对训练图中按同一随机序列抽取 4,800 对图块。使用固定的第 1,200 步权重，逐张重建 100 张官方验证图。基线有 926,723 个可训练参数。融合版在第 2、4、6、8 个残差块后各用 1×1 卷积将 64 个通道压缩为 16 个，再拼接起来交给主干末端的 3×3 卷积。融合版有 930,883 个参数，增加约 0.45%。

```sh
python train_div2k.py ../data/DIV2K ../runs/div2k-full-1200 --steps 1200 --seed 13
python train_div2k.py ../data/DIV2K ../runs/div2k-fusion-1200 --model fusion --steps 1200 --seed 13
```

按单张 64×64 RGB 输入统计各卷积层的乘加次数，基线为 5.707 G MAC，融合版为 5.724 G MAC。两者输出均为 256×256。此计数只含卷积核的乘加。

训练脚本支持用 `--gradient-weight` 加入 Sobel 梯度损失，默认权重为零。该项在各 RGB 通道上分别计算水平及垂直梯度的平均绝对误差，两个 3×3 核均除以 8，忽略图块最外侧一圈。以下基线和融合对照均使用纯 L1。

| DIV2K ×4，100 张验证图平均 | PSNR-Y（dB） | SSIM-Y |
| --- | ---: | ---: |
| Pillow 双三次插值 | 28.1028 | 0.77431 |
| [CompactSR 基线](results/div2k_full_cpu_1200.json) | 28.5407 | 0.79260 |
| [CompactSR 加跨层融合](results/div2k_fusion_cpu_1200.json) | 28.5677 | 0.78949 |
| [跨层融合加 Sobel，λ=0.1](results/div2k_fusion_sobel01_cpu_1200.json) | 28.5772 | 0.79125 |
| [等参数量普通残差网络](results/div2k_capacity_cpu_1200.json) | 28.0452 | 0.79119 |

同一随机种子下，跨层融合的平均 PSNR 增加 0.0269 dB，逐图差值的中位数为 −0.0130 dB，100 张中有 32 张提高。编号 0844 的增幅最大，为 0.8762 dB。融合版的平均 SSIM 降低 0.00312，100 张中有 99 张下降。这个短程实验支持保留基础网络作为后续对照，尚需通过延长训练或重复随机种子检验差异是否稳定。

## DRCT-L 预训练参考模型

MindSpore 移植对应作者发布的 12 组 DRCT-L ×4（27,580,719 个参数），源码版本为 `c0a8b51e69241cf7f8ae598053235ff498517935`。按作者验证配置载入 `params_ema`，用不重复边缘像素的镜像填充将输入高宽补至 16 的倍数，整图推理后裁回目标尺寸。作者公开的 Set14 ×4 PSNR 为 29.54 dB。该模型使用公开预训练权重，单独作为课程参考。[作者模型库](https://github.com/ming053l/DRCT/tree/c0a8b51e69241cf7f8ae598053235ff498517935) · [验证配置](https://github.com/ming053l/DRCT/blob/c0a8b51e69241cf7f8ae598053235ff498517935/options/test/DRCT-L_SRx4_ImageNet-pretrain.yml)

原始文件 `DRCT-L_X4.pth` 的 SHA-256 为 `a99044c0275699d1a296ae21b8f322fa8c65d7b9be2213ee2a3dcc280ab8d64b`。本次使用镜像下载，文件长度 485,570,697 字节，哈希与作者下载链接对应的模型索引一致。两个环境均使用 Python 3.11、NumPy 和 safetensors，`TORCH_PY` 指向装有 PyTorch 的解释器，`MS_PY` 指向项目 MindSpore 解释器。[作者权重](https://drive.google.com/file/d/1bVxvA6QFbne2se0CQJ-jyHFy94UOi3h5/view) · [镜像文件](https://huggingface.co/ndkhanh95/DRCT/blob/main/DRCT-L_X4.pth) · [校验值来源](https://github.com/OpenModelDB/open-model-database/blob/main/data/models/4x-DRCT-L.json)

```sh
TORCH_PY=../references/.venv-drct/bin/python
MS_PY=../.venv-sr/bin/python
"$TORCH_PY" convert_drct_l.py export ../references/DRCT-L_X4.pth ../references/drct-l-ema.safetensors
"$MS_PY" convert_drct_l.py convert ../references/drct-l-ema.safetensors ../references/drct-l-ema.ckpt
"$MS_PY" predict_set14.py ../data/Set14/image_SRF_4 ../references/drct-l-ema.ckpt ../runs/drct-l-set14 --model drct-l
"$MS_PY" evaluate_set14.py ../data/Set14/image_SRF_4 --predictions ../runs/drct-l-set14
```

转换检查全部 916 个可训练张量和 84 个确定性注意力缓冲区。用官方 PyTorch 架构生成两组固定随机输入的浮点输出，MindSpore 按元素比较。32×48 和 64×64 输入分别覆盖动态掩码与原始训练尺寸，在 0–1 量纲上的最大绝对差为 0.00000310。复核脚本的 PyTorch 环境还需 BasicSR、torchvision、einops。[跨框架误差](results/drct_l_framework_parity.json) · [上游许可](third_party/DRCT-LICENSE.txt)

```sh
"$TORCH_PY" verify_drct_l.py reference ../references/DRCT/drct/archs/DRCT_arch.py ../references/DRCT-L_X4.pth reference.npz
"$MS_PY" verify_drct_l.py compare ../references/drct-l-ema.ckpt reference.npz parity.json
```

## 延长训练与等预算消融

延长训练沿用基线的超参数，从头连续更新 6,000 步，每 1,200 步保存模型权重。已有权重只包含网络参数，此次运行保留同一条训练轨迹上的中间点，用于比较步数。即使设置相同种子，本机独立运行的数值轨迹也出现过分歧。

```sh
python train_div2k.py ../data/DIV2K ../runs/div2k-full-6000 --steps 6000 --seed 13 --save-every 1200
python score_div2k_centers.py ../data/DIV2K ../runs/div2k-full-6000/step-1200.ckpt ../runs/div2k-full-6000/centers-1200.json
```

检查点的选择规则在查看成绩前固定。取全部 100 张 DIV2K 验证图的 64×64 低分辨率中心区域，每侧再读入 24 个低分辨率像素作为上下文。对中心对应的 256×256 重建区域按相同 Y 通道协议评分。对 1,200、2,400、3,600、4,800 和 6,000 步取平均 PSNR 最高者，同分时取较早的检查点。中心区域成绩单独列出，完整验证图和 Set14 分别评测。

另两组消融使用相同的 1,200 步、种子、学习率和图块大小。梯度约束组固定 λ=0.1，比较加入弱 Sobel 约束的影响。等参数量组只在最后一个残差块与主干末端卷积之间加入 64→64 的 1×1 卷积，其权重和偏置恰好与融合版的四个 64→16 投影同为 4,160 个参数。

```sh
python train_div2k.py ../data/DIV2K ../runs/div2k-fusion-sobel01-1200 --model fusion --gradient-weight 0.1 --steps 1200 --seed 13
python train_div2k.py ../data/DIV2K ../runs/div2k-capacity-1200 --model capacity-control --steps 1200 --seed 13
```


同一训练预算下，加入梯度约束相对纯 L1 融合模型增加 0.0096 dB 和 0.00177 SSIM，分别有 78 和 96 张验证图提高。只使用最后一层特征的等参数量模型，比跨层融合模型低 0.5224 dB，但 SSIM 高 0.00170。四组实验均只训练了一个随机种子，逐图计数反映这一组权重的表现。

| 同一条基线训练轨迹 | 1,200 步 | 2,400 步 | 3,600 步 | 4,800 步 | 6,000 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证集中心区域 PSNR-Y（dB） | 26.6718 | 27.2906 | 27.0815 | **27.4007** | 26.7615 |
| 验证集中心区域 SSIM-Y | 0.72817 | 0.73389 | 0.73757 | 0.73194 | **0.74903** |

预先约定的 PSNR 准则选中第 4,800 步。完整 Set14 ×4 实测为 26.8719 dB、0.72586 SSIM。最后一步的整图 DIV2K 验证均值为 27.9104 dB、0.80710 SSIM，说明两种指标的最优步数可能不同。[检查点选择记录](results/div2k_baseline_selection_6000.json)

## 权重平均与亮度误差诊断

为研究训练后期 PSNR 波动，另做一个探索性实验。保留原先选中的 4,800 步权重，另外取同一条轨迹最后三个已保存的检查点（3,600、4,800、6,000 步），各参数等权算术平均。累加使用 float64，再转换为 float32。本实验只比较这一个组合。先比较 DIV2K 验证集中心区域和整图的平均 PSNR，整图也提高后，再对该候选评测 Set14。两种模型推理时都只需一次前向计算。

```sh
exp=../runs/div2k-full-6000
avg=../runs/div2k-last3-average
python average_checkpoints.py "$avg/average.ckpt" "$exp/step-3600.ckpt" "$exp/step-4800.ckpt" "$exp/baseline.ckpt"
python score_div2k_centers.py ../data/DIV2K "$avg/average.ckpt" "$avg/centers.json"
python validate_checkpoint.py ../data/DIV2K "$exp/step-4800.ckpt" "$exp/selected-div2k-validation.json"
python validate_checkpoint.py ../data/DIV2K "$avg/average.ckpt" "$avg/validation.json"
python diagnose_luminance.py ../data/DIV2K "$avg/luminance.json" "$exp/step-4800.ckpt" "$exp/baseline.ckpt" "$avg/average.ckpt"
```

平均权重在验证中心区域得到 27.5641 dB、0.74190 SSIM；相对 4,800 步分别有 88、96 张图提高。将每个图块的亮度均方误差分解为「该块平均误差的平方」与「误差围绕均值的方差」两项。第 6,000 步的预测比参考图平均亮 3.33 个 Y 单位，平均偏移的平方占全部图块总平方误差的 6.71%；第 4,800 步和平均权重的对应占比分别为 0.24% 和 0.04%。这些数值说明亮度偏移是最后一步误差的一个来源。计算结果来自量化后的预测，没有按参考图修正任何输出。[逐图误差分解](results/div2k_center_luminance.json)

| 训练后的权重 | DIV2K 整图 PSNR-Y | DIV2K 整图 SSIM-Y | Set14 PSNR-Y | Set14 SSIM-Y |
| --- | ---: | ---: | ---: | ---: |
| [4,800 步](results/div2k_selected_cpu_4800.json) | 28.7886 | 0.78856 | 26.8719 | 0.72586 |
| [最后三个检查点等权平均](results/div2k_average_cpu.json) | 29.0100 | 0.80146 | 27.0486 | 0.74030 |

等权平均在 100 张整图上相对 4,800 步提高 0.2214 dB、0.01290 SSIM，分别有 98、99 张图提高。随后评测 Set14，平均提高 0.1768 dB、0.01444 SSIM，分别有 13、14 张图提高。该结果来自同一条训练轨迹的一次探索性实验。推荐保留此权重作为当前自训练基线，在不同种子上复核可重复性。与统一评测的 DRCT-L 相差 2.5312 dB。

本地权重为 `../runs/div2k-last3-average/average.ckpt`，SHA-256 为 `c247d440a2437b3bb6d9f516d1bf5a9fac426e0772e030710a675c53d9f3a400`。默认基线模型可直接加载。完整 Set14 重建图位于同目录的 `set14-x4`。[Set14 逐图成绩](results/set14_x4_average_cpu.csv) · [验证集中心区域成绩](results/div2k_average_centers.json)

## 第二个随机种子的复核方案

固定第二个种子为 17，使用同一批 DIV2K 配对图，从头训练 CompactSR 6,000 步。沿用每隔 1,200 步保存权重、根据全部 100 张验证图中心区域的平均 PSNR 选择单个检查点的规则；并列时取较早步数。平均模型固定取同次运行的第 3,600、4,800、6,000 步。在查看本次成绩前已固定上述设置。分别记录中心区域、100 张整图的配对差值。按第一轮的规则，平均权重通过 DIV2K 的两项 PSNR 比较后，再与单检查点在 Set14 上比较。两个种子各自保留整套结果。

```sh
python train_div2k.py ../data/DIV2K ../runs/div2k-seed17-6000 --steps 6000 --save-every 1200 --seed 17
```

### 两个种子的实测对照

所有数值均来自本机 MindSpore CPU。单点按 100 张验证图中心的平均 PSNR 确定，两个种子各自独立选择。表中差值为同一条训练轨迹下末三权重平均减去单点。

| 种子 | 选中单点（步） | 中心 PSNR 差 / dB | 整图 PSNR 差 / dB | 整图 SSIM 差 | 整图 PSNR 提高 | Set14 单点 / dB | Set14 平均权重 / dB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 | 4,800 | +0.1634 | +0.2214 | +0.01290 | 98/100 | 26.8719 | 27.0486 |
| 17 | 4,800 | -0.4965 | -0.5793 | -0.00068 | 0/100 | 27.1048 | 未通过验证筛选 |

种子 17 的平均权重未同时超过单点的两项验证 PSNR，按预定规则仅对选中的单点评测 Set14。保留种子 13 的平均权重作为原先确定的展示模型。两个种子的结果只用于检验上述固定选择规则，仍不足以估计大量重复训练下的表现。

[双种子完整核验结果](results/weight_average_replication.json) · [种子 17 的检查点选择](results/div2k_seed17_selection.json) · [100 张验证整图的平均模型成绩](results/div2k_seed17_average_full.json) · [种子 17 单点的 Set14 逐图成绩](results/set14_x4_seed17_selected.csv)

## 昇腾推理测速包

本地 `../ascend-sr-benchmark.tar.gz` 已包含 CompactSR（种子 13 的末三权重平均）、融合网络、等参数量对照、DRCT-L 的检查点，以及每个模型在同一个固定输入上的 CPU 浮点参考输出。压缩包大小为 115,767,766 字节，SHA-256 为 `d589bf8e169dfbf78451210b511bcd2045c33f814019c8c0632f1cbb340173ae`。包内文件另附独立哈希清单。

在 MindSpore 2.7.2 的昇腾环境解压后执行下列命令。脚本先校验包内文件，再依次运行四种网络。结果 ZIP 包含每次耗时、预热次数、中位数、P95、权重校验值、运行环境以及和 CPU 参考输出的浮点误差。

```sh
tar -xzf ascend-sr-benchmark.tar.gz
bash ascend-sr-benchmark/run_ascend_benchmark.sh
```

所有模型使用同一张 1×3×64×64 的 float32 合成输入，输出为 1×3×256×256。输入和掩码预先构造，每个模型先预热 10 次，再测 30 次。昇腾计时从模型调用前到本次设备计算同步完成，记录 PYNATIVE 模式的单图延迟。文件读写、载入权重和传回图像不计入其中。CPU 已完成打包试跑和参考图校验；CPU 测试以主机读回作为结束点，这些试跑耗时不进入正式结果表。[MindSpore 2.7.2 同步示例](https://www.mindspore.cn/docs/en/r2.7.2/api_python/runtime/mindspore.runtime.Stream.html)
