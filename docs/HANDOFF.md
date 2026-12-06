# 研究交接和当前结论

最后核对日期为 2026 年 12 月 6 日。任务是经典 bicubic ×4 单图超分辨率。课程要求见 [项目要求](PROJECT_REQUIREMENTS.md)，完整实验记录见 [研究日志](../RESEARCH.md)。

## 当前串行交接（待 Codex 在昇腾 910B4 执行）

当前分支 `experiment/drct-folded-stage2-finetune` 从 `main`（`c16b85d`）创建，启动 **折叠 DRCT-L 阶段二解耦全网精调 + EMA + WiSE-FT + 多相重折叠**。代码、锁定验证清单和本地 CPU 12 组全参数冒烟已全部验证通过（[CPU 冒烟记录](../results/drct_folded_stage2_cpu_smoke.json)）。

请 Codex 在广州昇腾 910B4 按以下步骤串行执行并回传结果：

1. **检查与准备数据（支持 DIV2K 或 DF2K）**：
   - 如云盘已有 `DIV2K_train_HR`（及可选的 `Flickr2K_HR`），脚本会自动发现并严格排除 `val12` + `confirm8` 的 20 张验证 ID。若条件允许，强烈建议同时挂载 Flickr2K（DF2K 共 3,450 张）以获得更稳健的跨测试集泛化。
   - 先运行输入检查与昇腾 910B4 冒烟（含 `FusedWindowAttention` 导出校验）：
     ```bash
     bash run_drct_folded_stage2_ascend.sh ~/work/drct-dec03 ~/work/drct-dec03/stage2-finetune-dec06 inputs
     bash run_drct_folded_stage2_ascend.sh ~/work/drct-dec03 ~/work/drct-dec03/stage2-finetune-dec06 smoke --patch 64 --micro-batch 1 --accum-steps 2
     ```
2. **运行阶段二初筛训练、WiSE-FT 筛选与重折叠导出（1,500 步）**：
   ```bash
   bash run_drct_folded_stage2_ascend.sh ~/work/drct-dec03 ~/work/drct-dec03/stage2-finetune-dec06 all
   ```
   - 如需中断续跑，直接重复运行同一命令即可自动从 `resume.npz` 续训（支持 `train` / `wiseft` / `export` 分步执行）。
   - 如果 `96×96` + `micro-batch 2` 在 910B4 上发生显存不足，可改为 `--micro-batch 1 --accum-steps 16`（保持有效批量 16 不变，并在归档中写明）。
3. **独立复核与回传 GitHub**：
   - 取回结果目录或 `stage2-finetune-dec06-results.tgz` 后，在本机执行独立复核并保存摘要：
     ```bash
     python verify_drct_folded_stage2.py path/to/stage2-finetune-dec06 . > evidence/drct-folded-stage2/verified-summary.json
     ```
   - 将轻量产物（`npu.txt`、`inputs.json`、`smoke/`、`train/training.json`、`wiseft/wiseft-result.json`、`export/export-summary.json`、`*.log`、`verified-summary.json`）归档至 `evidence/drct-folded-stage2/`，更新 `RESEARCH.md` 与本文件后 **push 回本分支 `experiment/drct-folded-stage2-finetune`**，不要触碰 Set14/BSD100/Urban100 直到 `val12` 与 `confirm8` 均通过门控。

## 目前最可靠的对照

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

稳态时延以主机内存中的 LR 为起点、主机量化 RGB 为终点，预热两次并交替实测六次，窗口掩码准备开销单列。三组标准集画质基本持平；大图显著加速，BSD100 与 Set14 最小样本慢 7.43%–10.55%。按输入尺寸选择注意力实现在独立开发裁剪上已通过 `69×69`（折叠显式快 8.48%–9.11%）和 `144×180`（融合快 13.85%–16.29%）。[开发整图记录](../evidence/drct-fused-attention/ascend-dec03/fused-attention/whole-images.json) · [214 图独立复核 (`c183c1d`)](https://github.com/kimseolqwq/CV_project/blob/c183c1d/evidence/drct-fused-attention/standard-ascend-dec05/verified-summary.json)

## 已试方向

| 方向 | 可用于决定下一步的证据 | 当前取舍 |
| --- | --- | --- |
| 从头训练 CompactSR 与跨层融合 | 两种子显示权重平均效果不一致。轻量基线最好一次 Set14 27.05 dB；与 DRCT-L 仍有明显差距。 | 保留作小模型和训练成本对照。 |
| RLFN/CompactSR 混合与局部精修 | 16 个 64×64 开发图块上，RLFN 边缘半幅精修 28.6494 dB，原版 28.9629 dB。后来的融合 DRCT 双视图区域上界在 25% 预算下为 +0.01882 dB。 | 暂停该覆盖率的区域路由。 |
| 删除残差组、压缩前馈层、替换低秩模块 | 实际节省一部分计算，常见代价是明显画质退化。删除第 4 组在 Set14 下降 0.09631 dB。 | 保留压缩消融，避免重复相同删组训练。 |
| 短程局部微调（末三组 64 步、V 投影秩-8 256 步 HAT-L 蒸馏、轻量输出修正） | HAT-L 在 8 整图领先 +0.38824 dB，但 256 步 V 投影蒸馏在 12 整图仅 +0.00094 dB（相对纯 HR +0.00011 dB），九组幅度诊断均未过门。 | 结束上述微调路线；改用本分支全网解耦阶段二配方。 |
| 原图＋180° 双视图（含 FP16 线性层） | 昇腾四张开发整图提高 +0.04802 dB，FP16 双视图在两图提高 +0.04518 dB，但仍比原版慢 40.35%–45.57%。 | 保留作画质/速度取舍对照，停止扩大双视图。 |
| 共享前缀再回放末组、首组双相位、单前向位置注意力混合 | 末组回放下降 1.63938 dB，首组双相位下降 0.00363 dB，方向位置注意力混合下降 0.04965–0.80414 dB。 | 结束扩大。 |
| 用 LR 选择窗口起点、少数整图双视图预算 | 12 整图上起点 HR 事后上界 +0.01282 dB，LR 规则下降 0.00596 dB；四图双视图预算上界 +0.01970 dB。 | 暂停起点选择器，保留预算分析。 |
| 相对位置偏置缓存、反射坐标降权／硬屏蔽 | 偏置缓存仅再快 1.32%／0.58%；反射硬屏蔽在 8 整图平均 +0.00650 dB（8/8 改善），低于 +0.02 dB 门槛。 | 结束扩大。 |
