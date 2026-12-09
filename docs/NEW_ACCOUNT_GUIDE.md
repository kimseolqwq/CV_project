# 新华为云账号从零接续运行指南

本文档面向切换至**全新华为云账号**继续实验的 AI 或组员，列出所有不在 Git 仓库内的大体积权重/数据集的获取、校验与启动命令。全部代码与清单位于分支 **`experiment/drct-folded-stage2-finetune`**（而非 `main`）。

---

## 1. 新云端实例推荐配置（华为云 ModelArts）

- **计算规格**：`1 × Ascend 910B4`（`32 GB` HBM）
- **基础镜像**：`mindspore_2.7.2-cann_8.5.2`
- **持久化 EVS 云盘（`~/work`）**：建议 `≥ 20 GB`（用于存放代码、`prior/`、训练存档 `resume.npz` 与导出权重）
- **临时高速盘（`/cache`）**：约 `18 TB`（DF2K 图像约 `15–20 GB` 与 HAT-L 教师缓存约 `24 GB` **务必放 `/cache/datasets` 与 `/cache/hat_df2k_128`**，不要放进 `20 GB` 持久盘；注意实例每次停止后 `/cache` 可能被清空）

拉取代码：

```bash
cd ~/work
git clone -b experiment/drct-folded-stage2-finetune https://github.com/kimseolqwq/CV_project.git
# 若已有仓库则执行：
cd ~/work/CV_project && git fetch origin && git checkout experiment/drct-folded-stage2-finetune && git pull --ff-only
```

---

## 2. 非 Git 托管资产清单与制备方式

依据 `AGENTS.md` 与 GitHub 单文件限制，大体积权重与数据集不进仓库。按以下方式制备到 `~/work/drct-dec03/` 与 `~/work/data/`、`/cache/datasets/`：

### 2.1 基础模型 `prior/`（必须）

目标目录 `~/work/drct-dec03/prior/` 需包含：
- `drct-l-ema.ckpt`（SHA-256 `c6c4861359a8984d86e78839d07d58df0b3ace8471560045a59595c2e8d2154c`）
- `teacher-folded.ckpt`（SHA-256 `446812dc9906013e436d4e5caa077a006d6b63e7c76dd1e9542d66d4656ec01c`）
- `kit/upsample-interior.npz`（SHA-256 `e29468442a97c2cf7a3faca9d34204398a61933ba370176fd83ebd6161459538`）

**制备方式（任选其一）**：
- **方式 A（最快，从用户本机直接上传）**：项目成员本机已存在 `references/drct-l-ema.ckpt` 以及 `runs/drct-stage2-cpu-prior/{teacher-folded.ckpt, kit/upsample-interior.npz}`；或直接上传 `drct-l-ema.ckpt` 后在云端执行 `python prepare_drct_benchmark_assets.py drct-l-ema.ckpt ~/work/drct-dec03/prior` 自动生成并校验折叠权重与 5×5 多相核。
- **方式 B（纯公开权重从头转换）**：见 [复现说明](REPRODUCIBILITY.md#取得数据和权重)。注意 ModelArts MindSpore 镜像默认不含 PyTorch，仅 `convert_drct_l.py export` 一步需要临时安装 CPU 版 `torch` 与 `safetensors`（`pip install --no-deps torch safetensors`），也可在有 PyTorch 的本机导出 `.safetensors` 后再传上云端用 `convert_drct_l.py convert` 与 `prepare_drct_benchmark_assets.py`。

### 2.2 冻结标准测试集（`Set14` / `BSD100` / `Urban100`，共 214 对）

直接在云端用固定上游 commit (`8f6dd8c1d20cb7e8792a7177b4f6fd677633f598`) 拉取并逐张校验 Git blob SHA-1 与 SHA-256：

```bash
mkdir -p ~/work/data
cd ~/work/CV_project
python prepare_external_x4.py ~/work/data results/set14_x4_manifest.json --datasets Set14
python prepare_external_x4.py ~/work/data results/external_x4_manifest.json
```

### 2.3 `DF2K` 训练集与 `val12/confirm8` 验证集（仅需要重新训练时制备）

1. 将官方 `DIV2K`（`DIV2K_train_HR`、`DIV2K_valid_HR`、`DIV2K_valid_LR_bicubic/X4`）与 `Flickr2K`（`Flickr2K_HR`）下载解压至 `/cache/datasets/DIV2K` 与 `/cache/datasets/Flickr2K`。
2. 使用 [prepare_df2k_cloud.py](../prepare_df2k_cloud.py) 生成与 DIV2K 官方逐像素一致（`quantized=True`、`max_abs=0, eq_frac=1.0`）的 bicubic ×4 LR 图像，并将经过清单校验的 `val12 + confirm8`（共 20 对）拷贝至 `~/work/drct-dec03/prior/val`：

```bash
python -u ~/work/CV_project/prepare_df2k_cloud.py \
  --calibrate-hr /cache/datasets/DIV2K/DIV2K_valid_HR/0801.png \
  --calibrate-lr /cache/datasets/DIV2K/DIV2K_valid_LR_bicubic/X4/0801x4.png \
  --pair /cache/datasets/DIV2K/DIV2K_train_HR /cache/datasets/DIV2K/DIV2K_train_LR_bicubic/X4 \
  --pair /cache/datasets/Flickr2K/Flickr2K_HR /cache/datasets/Flickr2K/Flickr2K_LR_bicubic/X4 \
  --workers 8 \
  --manifest ~/work/CV_project/results/drct_stage2_val_manifest.json \
  --div2k-root /cache/datasets/DIV2K \
  --val-out ~/work/drct-dec03/prior/val
```

### 2.4 `HAT-L` 教师权重 `hat-l-ema.npz`（仅重跑 Engine 3B 蒸馏时需要）

- 期望 SHA-256：`ee7a6ef532e9bb2b0ce71897323b6d69bfe497a8d7e755054aa8857be05a1544`（约 158 MB），置于 `~/work/drct-dec03/hat-l-whole-dec06/kit/hat-l-ema.npz`。
- 可从成员本机 `runs/hat-l-whole-ascend/kit/hat-l-ema.npz` 直接上传（最快）。

---

## 3. 新账号两条推荐执行路线（不要重复已证伪方向）

> **重要避坑**：不要浪费新账号算力重跑已经明确淘汰的 Engine 1（`CW-CAB`）、Engine 3A（加 SSIM 惩罚的 KD）和 Engine 4（`HAT-Slim-7G`）。详情见 [HANDOFF.md](HANDOFF.md#已试方向)。

### 路线 A：若成员从旧账号 `hid_0_p9k_wejsyj9k_` 拷出了训练权重（约 30 分钟出终评）

将旧盘里的 `stage2-hat-psnr-df2k/train/best-ema.npz`、`stage2-ymse-df2k/train/final-ema.npz`、`stage2-soup-dec07/`（以及若已跑完的 `stage2-ymse-df2k-c2/train/`）传回新账号 `~/work/drct-dec03/`，然后：
1. 若 `stage2-ymse-df2k-c2` 有新检查点，按 [HANDOFF.md](HANDOFF.md#接下来怎么继续按顺序执行目标-12-月-10-日前完成全部实验) 跑 `soup_drct_folded.py`；
2. 执行 `bash ~/work/CV_project/run_set14_candidates.sh` 在 Set14 上对比选优；
3. 用唯一锁定候选在 Set14 / BSD100 / Urban100（214 图）串行运行 `benchmark_drct_shape_aware_x4.py`，归档推回 GitHub。

### 路线 B：全新账号完全从零复现有效主线（无需旧账号权重）

1. 完成第 2 节资产准备（`prior/` + `~/work/data/{Set14,BSD100,Urban100}` + `/cache/datasets/{DIV2K,Flickr2K}`）。
2. 先运行 Ascend 冒烟验证：
   ```bash
   set +u && source /usr/local/Ascend/cann/set_env.sh && set -u
   python -u ~/work/CV_project/train_drct_folded_stage2.py \
     ~/work/drct-dec03/prior ~/work/CV_project/results/drct_stage2_val_manifest.json \
     ~/work/drct-dec03/stage2-ymse-smoke \
     --train-dir /cache/datasets/DIV2K --train-dir /cache/datasets/Flickr2K \
     --val-dir ~/work/drct-dec03/prior/val --device Ascend --mode smoke
   ```
3. 运行 **纯 Y-MSE 全量 DF2K Stage-2 微调**（约 `4.5` 小时，`1,200` 步）：
   ```bash
   mkdir -p ~/work/drct-dec03/stage2-ymse-df2k
   nohup bash -c 'set +u; source /usr/local/Ascend/cann/set_env.sh; set -u; python -u ~/work/CV_project/train_drct_folded_stage2.py ~/work/drct-dec03/prior ~/work/CV_project/results/drct_stage2_val_manifest.json ~/work/drct-dec03/stage2-ymse-df2k --train-dir /cache/datasets/DIV2K --train-dir /cache/datasets/Flickr2K --val-dir ~/work/drct-dec03/prior/val --device Ascend --mode all --patch 96 --micro-batch 2 --accum-steps 8 --steps 1200 --warmup 50 --lr 1.5e-5 --min-lr 1e-6 --ema-decay 0.99 --grad-clip 1.0 --w-y-mse 1.0 --w-rgb-mse 0.25 --w-ssim 0.0 --w-l1 0.0 --eval-every 150 --save-every 150 --seed 20261207' > ~/work/drct-dec03/stage2-ymse-df2k/dec07_ymse.log 2>&1 < /dev/null &
   ```
4. **（若算力充足，约 +5 小时）补跑 Engine 3B 蒸馏并做 3 路权重融合**：
   - 生成教师缓存：`python -u ~/work/CV_project/fast_hat_teacher.py ~/work/drct-dec03/hat-l-whole-dec06/kit/hat-l-ema.npz ~/work/drct-dec03/prior ~/cache/hat_df2k_128 --train-dir /cache/datasets/DIV2K --train-dir /cache/datasets/Flickr2K --val-dir ~/work/drct-dec03/prior/val --device Ascend`（约 45 分钟，3,450 crops）
   - 跑 Engine 3B：`bash ~/work/CV_project/run_drct_hat_psnr_ascend.sh`（约 3.8 小时）
   - 跑 3 路融合：`python -u ~/work/CV_project/soup_drct_folded.py ~/work/drct-dec03/prior ~/work/CV_project/results/drct_stage2_val_manifest.json ~/work/drct-dec03/stage2-soup-dec07 --kd-npz ~/work/drct-dec03/stage2-hat-psnr-df2k/train/best-ema.npz --ymse-npz ~/work/drct-dec03/stage2-ymse-df2k/train/final-ema.npz --val-dir ~/work/drct-dec03/prior/val --device Ascend --groups 12 --seed 20261207`（约 15 分钟）
   - *(若预算紧张仅够跑一步第 3 步纯 Y-MSE，也可直接将第 3 步产生的 `final-ema.npz` 与原始 `w0` 做 `eval_set14_candidates.py` 混合选优，不跑 Engine 3B 也能直接评测。)*
5. 运行 [run_set14_candidates.sh](../run_set14_candidates.sh) 与 `benchmark_drct_shape_aware_x4.py`（Set14 + BSD100 + Urban100 共 214 图，约 20–30 分钟），将轻量 JSON 与日志归档至 `evidence/drct-folded-stage2/` 并更新 `RESEARCH.md` 推送回 GitHub。

> **模型与预算提醒**：以上训练与 `soup_drct_folded.py` / `eval_set14_candidates.py` 均运行在 `23,565,039` 部署参数（`−14.56%`）、`127.44 GMAC`（`−11.44%`）的同一折叠权重空间内。截至 12 月 8 日的实测增益为 `confirm8 +0.01015 dB / +7.81e-5 SSIM`（`7/8` 胜），建议新账号先评估 Set14 上界后尽快冻结出齐 214 图与端到端时延数据，确保在 **12 月 10 日完成实验、12 月 11 日完成复核归档**。
