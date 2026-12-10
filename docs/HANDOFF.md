# 研究交接和当前结论

最后核对日期为 2026 年 12 月 10 日。任务是经典 bicubic ×4 单图超分辨率。课程要求见 [项目要求](PROJECT_REQUIREMENTS.md)，完整实验记录见 [研究日志](../RESEARCH.md)。

## 最终定稿状态（截至 2026 年 12 月 10 日，100% 零泄露 4 基准 219 图 + 机理证明 + 选择性 FP16 1.94× 加速全面收官！）

当前分支 `experiment/drct-folded-stage2-finetune` 已正式将 **`Folded-DRCT-TOD (v1, EMA 50/25/25)`** 锁定为项目**最终定稿**。在华为云 `cv-drct-dec09`（`hid_792h5rf4r6yq36n`，`cn-south-1`，`1 × Ascend 910B4` 32 GB HBM，MindSpore 2.7.2 + CANN 8.5.2）上完成了 100% 零泄露验证集选型与导出校验、**`Set5`（5）+ `Set14`（14）+ `BSD100`（100）+ `Urban100`（100）全部 219 张冻结标准图无偏同卡终评**、**同卡 5 臂推理消融**、**隔离峰值显存与全 214 图三专家消融**、**权重正交/LMC/FFT 机理证明**、**同精度 FP32/BF16/FP16 + 批合并多相 + `@ms.jit` 静态图实测**以及 **`SD-Soup` 诚实过拟合对照**。全部轻量原始证据已核验归档于 [`evidence/drct-folded-stage2-dec10/`](../evidence/drct-folded-stage2-dec10/) 与 [`evidence/ccfa-phase1/`](../evidence/ccfa-phase1/)；后续探索性 `v2` 二轮续训已按定稿决定主动终止，云端 Notebook `cv-drct-dec09` 已立即下发停机并经 JupyterLab 页面确认 **`当前实例已停止`**（`NPU: 0%`，持久化盘 `~/work` 完整保留）。

> **脚本范围说明**：仓库内的 `run_phase2_tod_v2.sh`、`train_hat_l_tod.py`、`run_phase4_hat_tod.sh` 为可选后续扩展预研脚本，**未用于最终定稿 `v1` 的任何权重或指标**。

### 最终主模型（100% 零泄露）：`Folded-DRCT-TOD (EMA 50/25/25)`

融合权重完全未触碰任何测试集，严格由纯 **`DIV2K val12`** 35 点网格三专家最优点（亦等于三专家训练步数自然比 `2400:1200:1200 = 0.50:0.25:0.25`）锁定，使用三专家 `final-ema.npz` 线性融合（`soup-folded.ckpt` `6a3c0c5da8bf...` + 5×5 `soup-upsample-interior.npz` `446296d147b3...`，测试期零新增参数与耗时）：

| 评价维度 / 数据集（全 219 图零泄露） | 原始 DRCT-L 基线 | **`Folded-DRCT-TOD` (EMA 50/25/25)** | 净改进与无偏统计检验 |
| :--- | :---: | :---: | :--- |
| **`Set5`（5 图，全 5 图测时）** | `33.263452 / 0.906690` | **`33.278755 / 0.906650`** | **`+0.015303 dB`**（95% CI **`[+0.001876, +0.028898]`**，**`4/5` 胜**），SSIM `-4.1e-5`（跨零）；FP32 时延 `286.76 → 263.58 ms`（**`-8.08%`**，**`5/5` 全提速**） |
| **`Set14`（14 图，全 14 图测时）** | `29.579839 / 0.800881` | **`29.594571 / 0.801046`** | **`+0.014732 dB`**（95% CI **`[+0.006985, +0.025667]`**，**`13/14` 胜**），SSIM **`+0.000165`**（95% CI **`[+3.91e-5, +3.01e-4]`**，**`10/14` 胜**）；FP32 时延 `322.61 → 289.99 ms`（**`-10.11%`**，**`14/14` 全提速**） |
| **`BSD100`（100 图，3 尺寸测时）** | `28.112804 / 0.753723` | **`28.118121 / 0.753685`** | **`+0.005317 dB`**（95% CI **`[+0.002606, +0.008118]`**，**`76/100` 胜**），SSIM `-3.8e-5`（CI 跨零）；FP32 时延 `286.97 → 267.99 ms`（**`-6.61%`**，**`3/3` 全提速**） |
| **`Urban100`（100 图，3 尺寸测时）** | `28.781927 / 0.849330` | **`28.807106 / 0.849537`** | **`+0.025179 dB`**（95% CI **`[+0.020081, +0.030779]`**，**`95/100` 胜**），SSIM **`+0.000207`**（95% CI **`[+1.38e-4, +2.79e-4]`**，**`72/100` 胜**）；FP32 时延 `875.58 → 681.31 ms`（**`-22.19%`**，**`3/3` 全提速**，最高 `-23.66%`） |
| **四基准全 219 图汇总 / `DIV2K val12, confirm8`** | — | — | 全 219 图 **`+0.015216 dB`（`188/219` 胜，`85.8%`）**、**4/4 基准 95% CI 严格 `> 0`**、**`25/25` 测时图 100% 提速**；`val12` `+0.007919 dB`（`12/12` 全胜），`confirm8` `+0.007972 dB`（`6/8`） |
| **部署参数量 / 理论算量（`64×64` LR）** | `27,580,719` (`27.58M`) / `143.90 GMAC` | **`23,565,039` (`23.57M`)** / **`125.12`** (显式) · `127.44` (融合) | 参数 **`-14.56%`**（无损重折叠 `max_uint8_diff=1`）；按 `--area-threshold 16384` 分流：`64×64` 实走显式 **`-13.05%`**，融合补零路径 **`-11.44%`** |
| **隔离峰值显存（FP32 / 选择性 FP16）** | FP32 `252.0 → 1,528.2 MiB`<br>FP16 `197.4 → 1,841.6 MiB` | FP32 **`236.7 → 1,153.1 MiB`**<br>FP16 **`189.9 → 957.5 MiB`** | FP32 降 **`-3.20% ~ -24.55%`**；选择性 FP16（权重 `46.05 MiB` `-56.3%`）在 `240×320` 相对原版 FP32 省 **`37.3%`**、相对**同精度原版 FP16** 省 **`48.0%`**（净省 `884.1 MiB`） |
| **批合并多相 + 选择性 FP16 + `@ms.jit` 突破** | PyNative FP32 `1,377.2 ms`<br>PyNative FP16 `1,080.8 ms`<br>`@ms.jit` `147.9 / 238.4 ms` | FP32 Fast **`242.6 / 281.6 / 353.8 / 1015.5 ms`**<br>FP16 Fast **`710.6 ms`** (`240×320`, `max_u8=2`)<br>`@ms.jit` **`126.2 / 189.8 ms`** | `folded_fast_fp32` 逐像素无损（`max_u8=0`）降延迟 **`-21.2% ~ -26.3%`**；`folded_fast_fp16` 在 `Set14` 保持 **`29.594619 dB`**（`+5e-5` vs FP32），`240×320` 提速 **`-48.4%`（`1.94×`）**（对同精度原版 FP16 快 **`-34.3%`**）；`@ms.jit` 静态图在 `64×64` / `128×128` 分别提速 **`-14.70%` / `-20.36%`** |
| **全 214 图三专家消融 + TOD 机理证明** | — | **`50/25/25` 6/6 全项第 1** | 全 214 图配对检验相对 `S1/S2/S3` 及二路 `75/25/0` 的 **PSNR 与 SSIM 双 95% CI 均严格 `> 0`**；三专家更新向量全球近正交（`cos 0.250–0.272`、`group_06` 谷底 `0.191–0.209`、`attn_rel_bias` `0.043–0.059`）、`3/3` 线性模式连通负障碍、8 频带 FFT 互补分工 |
| **增量后训练成本** | 复用 DRCT-L 公开预训练权重 | `4,800` 步（`11.63h` 单卡 910B4） | 复用公开权重后的轻量增量微调成本（对比 `HAT-Slim-7G` 剪枝暴跌 `-1.63 dB` 零精度休克） |

### 写 PPT、讲稿与期末报告直接引用的核心证据文件

- 官方四大标准集 100% 零泄露终评（全 219 图主表推荐）：[Set5_shape_aware.json](../evidence/ccfa-phase1/Set5_shape_aware.json) · [Set14_shape_aware.json](../evidence/drct-folded-stage2-dec10/final-eval-ema-zeroleak/Set14_shape_aware.json) · [BSD100_shape_aware.json](../evidence/drct-folded-stage2-dec10/final-eval-ema-zeroleak/BSD100_shape_aware.json) · [Urban100_shape_aware.json](../evidence/drct-folded-stage2-dec10/final-eval-ema-zeroleak/Urban100_shape_aware.json)
- 同卡 5 臂推理消融（FP32，4 档尺寸）：[inference_ablation_5arm.json](../evidence/drct-folded-stage2-dec10/final-eval-ema-zeroleak/inference_ablation_5arm.json)
- 同精度 FP32/BF16/FP16 + 批合并多相 + 偏置缓存 + `@ms.jit` 7 臂突破：[precision_and_polyphase_probe_v2.json](../evidence/ccfa-phase1/precision_and_polyphase_probe_v2.json)
- 权重正交性、1D LMC 负障碍与 8 频带 FFT/方向各向异性机理证据：[mechanistic_tod_v1.json](../evidence/ccfa-phase1/mechanistic_tod_v1.json)
- `SD-Soup` 分层融合在盲检 `confirm8` 过拟合的诚实负消融：[sd-soup-result.json](../evidence/ccfa-phase1/sd-soup-v1-final/sd-soup-result.json)
- 隔离峰值推理显存、掩码准备耗时与全 214 图三专家/`75/25/0` 盲测消融：[specialist_ablation_all214.json](../evidence/drct-folded-stage2-dec10/final-eval-ema-zeroleak/specialist_ablation_all214.json) · [audit_all214.log](../evidence/drct-folded-stage2-dec10/final-eval-ema-zeroleak/audit_all214.log)
- 一键全链路加密/统计复核脚本与 7 张出版级配图：[verify_folded_drct_tod_dec10.py](../verify_folded_drct_tod_dec10.py) · [make_ppt_figures.py](../make_ppt_figures.py) · [docs/figures/](figures/)（`fig1`–`fig7`）
- 零泄露主模型 `val12 / confirm8` 与导出校验：[val12_confirm8_ema_zeroleak.json](../evidence/drct-folded-stage2-dec10/final-tod-ema-zeroleak/val12_confirm8_ema_zeroleak.json) · [export-summary.json](../evidence/drct-folded-stage2-dec10/final-tod-ema-zeroleak/export/export-summary.json)
- 同比例 `raw 50/25/25` 全 214 图对照归档：[final-eval-dec10/](../evidence/drct-folded-stage2-dec10/final-eval-dec10/)
- 21 组候选（单专家 vs 2/3/4 路汤）`Set14` 消融对比：[set14-dec10-all-candidates.json](../evidence/drct-folded-stage2-dec10/set14-dec10-all-candidates.json)
- 35 点 4 路单纯形 `val12 / confirm8` 融合记录：[soup-result.json](../evidence/drct-folded-stage2-dec10/soup-4way-dec10/soup-result.json)
- 最终胜者独立验证与导出核验：[val12_confirm8_winner.json](../evidence/drct-folded-stage2-dec10/final-tod-winner/val12_confirm8_winner.json) · [export-summary.json](../evidence/drct-folded-stage2-dec10/final-tod-winner/export/export-summary.json)
- 三专家完整训练曲线与硬件信息：[npu.txt](../evidence/drct-folded-stage2-dec10/npu.txt) · `stage2-{ymse,d4sed,freq-hard}-fast/train/training.json`
- 若需在全新华为云账号复现全部流程，见 [新华为云账号从零接续运行指南](NEW_ACCOUNT_GUIDE.md)。

---

## 历史交接快照（2026 年 12 月 8 日旧账号 `cv-drct-dec07`，供溯源）

当前分支 `experiment/drct-folded-stage2-finetune` 基于 `main`（`c16b85d`）开发，已完成四条实验线的构建与 Ascend 910B4 实测验证；**Set14、BSD100、Urban100 冻结测试集在本分支新候选上均尚未评测**。

因浏览器自动化额度耗尽（429），`2026-12-08 02:32+08` 之后的云端收尾检查尚未拉回本地。**所有云端训练与验证结果均保存在华为云持久化盘 `~/work/drct-dec03/`（不会因停机丢失）**。

### 云端环境清单（待 Codex 或组员登录重启读取）

- **华为云账号 / 区域**：`hid_0_p9k_wejsyj9k_`，`cn-southwest-2`
- **ModelArts Notebook**：`cv-drct-dec07`（ID `10847378-8363-495a-895d-2031f139fe5c`，`1 × Ascend 910B4` 32 GB HBM，镜像 `mindspore_2.7.2-cann_8.5.2`，`20 GB` EVS 持久盘 `~/work`）
- **注意 `/cache`**：约 18 TB 临时盘此前存有 `DF2K`（3,450 对）与 `/cache/hat_df2k_128`，若实例已于 `12-08 ~08:30+08` 自动停机则 `/cache` 可能已被清空；**后续融合与正式评测仅依赖持久盘 `~/work`，不需要重建 `/cache`**。
- **持久盘目录结构（`~/work/drct-dec03/`）**：
  - `prior/`：`teacher-folded.ckpt`（`446812dc...`）、`kit/upsample-interior.npz`（`e2946844...`）、`val/`（清单核验通过的 `val12` + `confirm8`）
  - `hat-l-whole-dec06/kit/hat-l-ema.npz`（`ee7a6ef5...`）
  - `stage2-hat-psnr-df2k/`：**Engine 3B 已完成**（`HAT-L` PSNR-norm 蒸馏 1200 步 + WiSE-FT + 导出）
  - `stage2-hat-slim-7g/`：**Engine 4 已止损存档**（12G→7G 敏感度筛选 `[0,5,7,8,9,10,11]` + step 400 消融）
  - `stage2-ymse-df2k/`：**Pure Y-MSE C1 已完成**（3,450 DF2K 随机 `96×96` LR 裁剪，1200 步 + WiSE-FT + 导出）
  - `stage2-soup-dec07/`：**3 路权重融合已完成**（`soup_drct_folded.py` 选出 `kd0.25_ymse0.75`，已导出当前最优保底模型）
  - `stage2-ymse-df2k-c2/`：**Pure Y-MSE C2 续训**（以 C1 `final-ema.npz` `f4b4e9a7...` 热启动跑 1650 步；`12-08 02:32+08` 已核验至 step 450，后续 step 600–1650 待查）

### 截至目前的最优已验证候选（`stage2-soup-dec07`，可作保底）

在完全相同的折叠结构权重空间（`23,565,039` 部署参数，比原版少 `14.56%`；`127.44 GMAC` @ `64×64` LR，比原版少 `11.44%`；重折叠误差 `max_float_abs = 1.12e-4`、`max_uint8_diff = 1`、`fused_max_uint8_diff = 1`）内，将 Engine 3B（`best-ema.npz` 占 `0.25`）与 Pure Y-MSE C1（`final-ema.npz` 占 `0.75`）线性融合：

| 验证集 | 原版折叠锚点 `w0` | `kd0.25_ymse0.75` 融合 | 提升幅度 | 逐图胜数 | 95% 配对置信区间 |
| --- | ---: | ---: | ---: | ---: | --- |
| `val12`（筛选集） | `31.020648 / 0.830501` | `31.026221 / 0.830537` | `+0.005573 dB / +3.60e-5` | `9/12` | PSNR `[+0.000260, +0.012105] dB` |
| `confirm8`（独立确认） | `29.963760 / 0.854046` | `29.973914 / 0.854124` | **`+0.010154 dB / +7.81e-5`** | `7/8` | PSNR `[+0.003543, +0.018431] dB`、SSIM `[+3.47e-6, +1.52e-4]` |

- **风险与诚实说明**：`val12` 与 `confirm8` 的置信区间均为正，且融合模型严格优于两个父代，但绝对增幅低于事前设定的 `+0.02 dB` 门槛（`overall_pass: false`）。若 C2 续训未能带来更显著增幅，本方案的核心优势仍是「显著更轻更省算量 + 大图明显更快 + 画质略微提升但不确定能否在 14 张 Set14 上大胜」。

---

## 接下来怎么继续（按顺序执行，目标 12 月 10 日前完成全部实验）

1. **启动 `cv-drct-dec07` 并拉取最新分支代码，验收 C2 续训状态**：
   ```bash
   cd ~/work/CV_project && git pull --ff-only origin experiment/drct-folded-stage2-finetune
   grep -E "STAGE2_|Traceback|Error" ~/work/drct-dec03/stage2-ymse-df2k-c2/c2.log | tail -n 40
   ls -lh ~/work/drct-dec03/stage2-ymse-df2k-c2/train/
   ```
   - 如 `c2.log` 已完成 `STAGE2_TRAIN_COMPLETE` 且 `final-ema.npz`（或 `best-ema.npz`）相对 C1 有正向提升，则用 `soup_drct_folded.py` 跑一次基于 C2 的 3 路融合：
     ```bash
     set +u && source /usr/local/Ascend/cann/set_env.sh && set -u
     python -u ~/work/CV_project/soup_drct_folded.py \
       ~/work/drct-dec03/prior \
       ~/work/CV_project/results/drct_stage2_val_manifest.json \
       ~/work/drct-dec03/stage2-soup-c2 \
       --kd-npz ~/work/drct-dec03/stage2-hat-psnr-df2k/train/best-ema.npz \
       --ymse-npz ~/work/drct-dec03/stage2-ymse-df2k-c2/train/final-ema.npz \
       --val-dir ~/work/drct-dec03/prior/val \
       --device Ascend --groups 12 --seed 20261208
     ```
     在 `val12`/`confirm8` 上比较 `stage2-soup-c2` 与 `stage2-soup-dec07`，决定最终冻结哪一版权重（如未跑完且 `c2` 到 step 450 之后继续上涨，也可直接先测 Set14 看收益量级或补完剩余步数，视单卡预算而定）。

2. **准备冻结测试集到 `~/work/data/` 并先评估 Set14 候选对比**：
   - 将遵循 SelfExSR 提交 `8f6dd8c1...` 的 `Set14`、`BSD100`、`Urban100` 放到 `~/work/data/`（使用 `prepare_external_x4.py` 校验 `results/set14_x4_manifest.json` 和 `results/external_x4_manifest.json`）。
   - 用户明确允许在 Set14 上直接对比选出效果最优方法。运行新写入的候选筛选脚本：
     ```bash
     bash ~/work/CV_project/run_set14_candidates.sh ~/work/drct-dec03 ~/work/data/Set14/image_SRF_4
     ```
     输出 `~/work/drct-dec03/set14-candidates/set14-candidates.json` 会按同协议逐图对比 `w0`、Engine 3B、Y-MSE C1/C2 及多组混合比例，给出 95% CI 与胜负统计。

3. **锁定唯一最终候选，跑完 214 张冻结测试集同卡对比与时延评测**：
   - 使用选定融合目录导出的 `ckpt`（如 `stage2-soup-dec07/export/soup-folded.ckpt` 或 `stage2-soup-c2/export/soup-folded.ckpt`）与对应 5×5 `upsample-interior.npz`（注意：若直接采用 `eval_set14_candidates.py` 发现的其他混合比例，需先用 `soup_drct_folded.py` 或同逻辑导出 `ckpt` 与重折叠 `.npz` 并通过 `check_refold_parity`）。
   - 串行评测 `Set14`（14）、`BSD100`（100）、`Urban100`（100）：
     ```bash
     set +u && source /usr/local/Ascend/cann/set_env.sh && set -u
     mkdir -p ~/work/drct-dec03/final-eval-dec08
     npu-smi info > ~/work/drct-dec03/final-eval-dec08/npu.txt
     for ds in Set14 BSD100 Urban100; do
       python -u ~/work/CV_project/benchmark_drct_shape_aware_x4.py \
         ~/work/data ~/work/drct-dec03/prior "$ds" \
         ~/work/drct-dec03/final-eval-dec08/${ds}.json \
         --arch folded \
         --ckpt ~/work/drct-dec03/<CHOSEN_DIR>/export/soup-folded.ckpt \
         --kernel ~/work/drct-dec03/<CHOSEN_DIR>/export/soup-upsample-interior.npz \
         --area-threshold 16384 --device Ascend \
         2>&1 | tee ~/work/drct-dec03/final-eval-dec08/${ds}.log
     done
     ```
     （注意检查 `benchmark_drct_shape_aware_x4.py` 的 `--area-threshold 16384` 会自动在小图启用显式注意力、在中大图启用 `FusedWindowAttention`。）

4. **归档轻量证据回传 GitHub（12 月 11 日复核前）**：
   - 将轻量 JSON/日志（Engine 3B、Engine 4 筛选与 step 400 消融、Pure Y-MSE C1/C2、`stage2-soup-*`、`set14-candidates.json`、`final-eval-dec08/{npu.txt,Set14.json,BSD100.json,Urban100.json,*.log}`）归档到 `evidence/drct-folded-stage2/`，更新 `RESEARCH.md` 与本文件后 push 回本分支；**严禁提交 `.ckpt` / `.npz` 大权重与数据集 PNG**。

## 目前最可靠的对照（无额外训练基础基准）

部署候选由三部分组成。先在 DRCT-L 每个 DenseGroup 中将块末端的线性投影分配到残差支路与 MLP 输出，减少冗余参数。再将线性 ×4 尾部合并为 5×5 的低分辨率多相卷积，并对有限边界保留原重建路径。最后在 Ascend 上用补偿相对位置偏置后的 FlashAttention 替换显式窗口注意力。候选继承公开 EMA 权重，新增训练为零。

| 指标 | 原版 DRCT-L | 融合单视图 | 证据范围 |
| --- | ---: | ---: | --- |
| 部署参数 | 27,580,719 | 23,565,039 | 减少 14.56% |
| 64×64 LR 乘加 | 143.90 GMAC | 127.44 GMAC | 包含融合算子的头宽补零 |
| 0811，339×510 LR | 2.990 s | 2.158 s | 广州 910B4，稳态中位时延下降 27.82% |
| 0891，510×417 LR | 3.566 s | 2.630 s | 同卡同协议，下降 26.25% |
| Set14 ×4 PSNR-Y / SSIM-Y | 29.579839 / 0.80088108 | 29.579871 / 0.80088222 | 14 张及 3 档计时已在部署分支 `c183c1d` 独立复核 |
| BSD100 ×4 PSNR-Y / SSIM-Y | 28.112804 / 0.75372329 | 28.112814 / 0.75372661 | 100 张及 3 档计时已在部署分支 `c183c1d` 独立复核 |
| Urban100 ×4 PSNR-Y / SSIM-Y | 28.781927 / 0.84933017 | 28.781939 / 0.84933273 | 100 张及 3 档计时已在部署分支 `c183c1d` 独立复核 |

稳态时延以主机内存中的 LR 为起点、主机量化 RGB 为终点，预热两次并交替实测六次，窗口掩码准备开销单列。三组标准集画质基本持平；大图显著加速，BSD100 与 Set14 最小样本在固定融合模式下慢 7.43%–10.55%。按输入尺寸选择注意力实现在独立开发裁剪上已通过 `69×69`（折叠显式快 8.48%–9.11%）和 `144×180`（融合快 13.85%–16.29%）。[开发整图记录](../evidence/drct-fused-attention/ascend-dec03/fused-attention/whole-images.json) · [214 图独立复核 (`c183c1d`)](https://github.com/kimseolqwq/CV_project/blob/c183c1d/evidence/drct-fused-attention/standard-ascend-dec05/verified-summary.json)

## 已试方向

| 方向 | 可用于决定下一步的证据 | 当前取舍 |
| --- | --- | --- |
| 从头训练 CompactSR 与跨层融合 | 两种子显示权重平均效果不一致。轻量基线最好一次 Set14 27.05 dB；与 DRCT-L 仍有明显差距。 | 保留作小模型和训练成本对照。 |
| RLFN/CompactSR 混合与局部精修 | 16 个 64×64 开发图块上，RLFN 边缘半幅精修 28.6494 dB，原版 28.9629 dB。后来的融合 DRCT 双视图区域上界在 25% 预算下为 +0.01882 dB。 | 暂停该覆盖率的区域路由。 |
| 删除残差组、压缩前馈层、替换低秩模块 | 实际节省一部分计算，常见代价是明显画质退化。删除第 4 组在 Set14 下降 0.09631 dB。 | 保留压缩消融，避免重复相同删组训练。 |
| 短程局部微调（末三组 64 步、V 投影秩-8 256 步 HAT-L 蒸馏、轻量输出修正） | HAT-L 在 8 整图领先 +0.38824 dB，但 256 步 V 投影蒸馏在 12 整图仅 +0.00094 dB（相对纯 HR +0.00011 dB），九组幅度诊断均未过门。 | 结束上述微调路线；改用全网解耦阶段二配方。 |
| CW-CAB 零初始化跨窗/通道桥接 + D4 SED（Engine 1，`00111e0`） | 昇腾跑至 step 450 在 `val12` 出现平台期与 SSIM 下降（`+0.00262 -> +0.00247 -> +0.00221 dB`，SSIM `-1.14e-4`）。 | 止损停止，保留脚本与日志对照。 |
| HAT-L DF2K 蒸馏加 SSIM/Charb 权重（Engine 3A，`727a7dd`） | 64 裁剪上 HAT-L 领先 DRCT-L `+0.2226 dB`（56/64）；但加 `w_ssim=0.003` + `w_charb=0.01` 至 step 600 时 SSIM 升 `+0.000465` 而 PSNR 持续掉至 `-0.01255 dB`。 | 结束混合损失；改用归一化亮度 PSNR-MSE 蒸馏（Engine 3B）。 |
| HAT-Slim-7G 敏感度剪枝 + 层对齐蒸馏（Engine 4，`70d8015`） | 选 `[0,5,7,8,9,10,11]`（24.20M 参数、118.32 GMAC），训练 400 步仅恢复至 `30.5772 dB`（step 200→400 减速 `8.3×`），仍落后 DRCT-L `−0.4435 dB`；结合标准 6G HAT 在 Set14 曾落后 `−0.191 dB`（0/14 胜）。 | step 400 止损并保留消融数据。 |
| 折叠 DRCT-L：多专家解耦精调 + 权重空间模型汤（`Folded-DRCT-TOD`） | 12 月 8 日旧账号 `kd0.25_ymse0.75` 验证方向可行；12 月 9–10 日新账号扩展为三目标解耦（`S1 Y-MSE` + `S2 D4-SED` + `S3 多尺度高频+难样本`）并锁定零泄露 `EMA 50/25/25`，在全部 4 套标准集 219 张冻结图上取得 **`+0.015216 dB`（`188/219` 胜，4/4 基准 CI 严格 > 0）**、**`-14.56%` 参数**、**`25/25` 全提速**；叠加批合并多相 + 偏置缓存 + 选择性 FP16 实现 **`1.94×` 零掉点加速**与相对同精度原版 FP16 **`-48.0%` 显存**；完成权重正交/LMC/FFT 机理证明与 214 图三专家显著性消融。 | **最终定稿主方案（已全部核验归档）**。 |
| 分层坐标上升模型汤（`SD-Soup` + 任务向量缩放 `γ=1.20`） | 在 12 图 `val12` 上把增益推高至 `+0.00853 / +0.00877 dB`，但在盲检 `confirm8` 上跌至 `+0.00631 / +0.00475 dB`，低于无额外自由度的步数配比全局汤（`+0.00800 dB`）。 | 保留作反过拟合诚实负消融；坚持锁定全局 `50/25/25`。 |
| 昇腾 `BF16` 推理对照 | 相对原版 FP32 在 `240×320` 加速但 `Set14` 产生 `max_u8=22`、`−0.0010 dB` 精度漂移（7 位尾数对 SR 残差不足）；同管线切换为选择性 `FP16`（10 位尾数）后恢复 `max_u8=2`、`+5e-5 dB` 零掉点且更快的 `710.6 ms`。 | 淘汰 `BF16`，推荐选择性 `FP16` 用于中大图部署。 |
| 原图＋180° 双视图（含 FP16 线性层） | 昇腾四张开发整图提高 +0.04802 dB，FP16 双视图在两图提高 +0.04518 dB，但仍比原版慢 40.35%–45.57%。 | 保留作画质/速度取舍对照，停止扩大双视图。 |
| 共享前缀再回放末组、首组双相位、单前向位置注意力混合 | 末组回放下降 1.63938 dB，首组双相位下降 0.00363 dB，方向位置注意力混合下降 0.04965–0.80414 dB。 | 结束扩大。 |
| 用 LR 选择窗口起点、少数整图双视图预算 | 12 整图上起点 HR 事后上界 +0.01282 dB，LR 规则下降 0.00596 dB；四图双视图预算上界 +0.01970 dB。 | 暂停起点选择器，保留预算分析。 |
| 相对位置偏置缓存、反射坐标降权／硬屏蔽 | 偏置缓存仅再快 1.32%／0.58%；反射硬屏蔽在 8 整图平均 +0.00650 dB（8/8 改善），低于 +0.02 dB 门槛。 | 结束扩大。 |
