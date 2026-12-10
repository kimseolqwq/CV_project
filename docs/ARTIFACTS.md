# 数据、权重与工作区归档

## 公开输入与冻结模型

- **Set5**、Set14、BSD100、Urban100 均使用 SelfExSR 的固定提交 `8f6dd8c1d20cb7e8792a7177b4f6fd677633f598`（合计 219 对、438 张冻结 PNG）。每张 LR/HR 的文件和尺寸校验值见 [Set5 清单](../evidence/ccfa-phase1/set5_x4_manifest.json)、[Set14 清单](../results/set14_x4_manifest.json) 及 [BSD100 和 Urban100 清单](../results/external_x4_manifest.json)。[上游数据](https://github.com/jbhuang0604/SelfExSR/tree/8f6dd8c1d20cb7e8792a7177b4f6fd677633f598/data)
- DIV2K 官方训练和验证下载选择 HR 与 bicubic ×4 LR，用于开发、训练和整图时延对照。[DIV2K 官网](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- DRCT-L 使用官方验证配置与公开 EMA 权重，代码版本为 `c0a8b51e69241cf7f8ae598053235ff498517935`。本机已从公开权重的导出中重新生成三个冻结文件，散列与评测记录一致。[权重、转换与命令](REPRODUCIBILITY.md#取得数据和权重)

| 冻结文件 | SHA-256 |
| --- | --- |
| `drct-l-ema.ckpt` | `c6c4861359a8984d86e78839d07d58df0b3ace8471560045a59595c2e8d2154c` |
| `teacher-folded.ckpt` | `446812dc9906013e436d4e5caa077a006d6b63e7c76dd1e9542d66d4656ec01c` |
| `upsample-interior.npz` | `e29468442a97c2cf7a3faca9d34204398a61933ba370176fd83ebd6161459538` |

## 12 月 10 日 `Folded-DRCT-TOD` 最终权重与轻量归档校验值

三专家权重与导出部署权重留存于云端持久盘 `~/work/drct-dec03/`（大体积二进制不进入 Git），其 SHA-256 均已锁定在 [evidence/drct-folded-stage2-dec10/](../evidence/drct-folded-stage2-dec10/) 中并由 [verify_folded_drct_tod_dec10.py](../verify_folded_drct_tod_dec10.py) 自动逐位核验：

| 文件（云端路径 / 轻量归档） | 用途 | SHA-256 |
| --- | --- | --- |
| `stage2-ymse-fast/train/final-ema.npz` | Specialist 1（纯 Y-MSE，2,400 步） | `f9373e332decc10cd40b42d4233a0779990fb14689ab28a8a049122a1ff1ba3e` |
| `stage2-d4sed-fast/train/final-ema.npz` | Specialist 2（4 视角 $D_4$-SED，1,200 步） | `7317d8e17a34879faedcd5ac28126a68e736f94b70efffc3ab48fca52fdb61ba` |
| `stage2-freq-hard-fast/train/final-ema.npz` | Specialist 3（多尺度 HF + 难样本，1,200 步） | `ab87f8fbe521b33970cb527dc1bda133d5a8a482627d5d9d73f6a86032b1e9b3` |
| `final-tod-ema-zeroleak/export/soup-folded.ckpt` | 零泄露主模型折叠权重（`23,488,191` 参数） | `6a3c0c5da8bf9385f964fba78ef098d33976308a27fac5687fec769d62040b79` |
| `final-tod-ema-zeroleak/export/soup-upsample-interior.npz` | 零泄露主模型 5×5 多相内部核（部署 `23,565,039` 参数） | `446296d147b3325a48aaa58e6f5b1f9a1d214b49eda64abf18a5516fd2abd275` |
| `evidence-ema-zeroleak-dec10.tgz` | 全 214 图零泄露终评原始包（已解压入库） | `c3e644c30027a366c23e38a019f94790781314d03c1a5eae93e923223cb27b83` |
| `inference_ablation_5arm.json` | 同卡 5 臂推理消融（已入库） | `f61f44f5b00f73bf3ff51f63dff56f548b038e4415d557913ca70d13f61fdbcf` |
| `evidence-closure-dec10.tgz` | 峰值显存 + 全 214 图三专家消融 + 6 组展示样图包 | `48710bbdfa041a3c785a8c778e1ad1463a2ac05217d8663c633f5202b7ca51ae` |
| `specialist_ablation_all214.json` | 峰值显存/掩码开销与全 214 图三专家消融（已入库） | `c1bee51f7971fdcdb7c47f9c2bf0fda228edbe7ecb00e696583d4f0345e9b79e` |
| `evidence/ccfa-phase1/set5_x4_manifest.json` | 第 4 标准集 `Set5`（SelfExSR `8f6dd8c1...`）10 张 PNG 散列清单 | `a39463f2659d7b36ef629faf60280b48b9114e4b46c00b29670cce0e105a3afa` |
| `evidence/ccfa-phase1/Set5_shape_aware.json` | `Set5` 全 5 图零泄露同卡终评（`+0.015303 dB`, `-8.08%`） | `5d361fe0c6fb68c6579a0fc7a0532fa093f97523af800c78607af5bb1530aad0` |
| `evidence/ccfa-phase1/mechanistic_tod_v1.json` | 权重更新正交性、3/3 负障碍 1D LMC 与 8 频带 FFT/各向异性分析 | `1305e2e3f3932e03491e1834871b8f245d45db5e180e3f3351830aa0ce384643` |
| `evidence/ccfa-phase1/precision_and_polyphase_probe_v2.json` | 同精度 FP32/BF16/FP16 + 批合并多相 + 偏置缓存 + `@ms.jit` 7 臂实测 | `9df258d569128515df5cb13d1e2f294db9ee119a97eb1eb30c1e063fd884cfe3` |
| `evidence/ccfa-phase1/sd-soup-v1-final/sd-soup-result.json` | `SD-Soup` 分层融合盲检 `confirm8` 过拟合诚实负消融（含 `global_soup` 逐位复现导出） | `3168af510cc3837807ec24e7f4efc7e663c3717322327a34af07a6196b33cb1c` |

### 出版级答辩配图清单（[docs/figures/](figures/)，全部 `< 900 KB`）

- [`fig1_inference_ablation_crossover.png`](figures/fig1_inference_ablation_crossover.png)：同卡 5 臂 FP32 推理消融交叉曲线与 `area_threshold = 16,384` 下包络。
- [`fig2_training_trajectories_and_negatives.png`](figures/fig2_training_trajectories_and_negatives.png)：探索路线与负实验对比（含 `Engine 3A`、`HAT-Slim-7G` 止损与三专家轨迹）。
- [`fig3_zeroleak_214_waterfall.png`](figures/fig3_zeroleak_214_waterfall.png)：零泄露冻结测试集逐图 PSNR 增益分布与 95% 置信区间。
- [`fig4_specialist_ablation_214.png`](figures/fig4_specialist_ablation_214.png)：全 214 图三专家与二路/三路模型汤配对显著性消融。
- [`fig5_visual_sr_comparison.jpg`](figures/fig5_visual_sr_comparison.jpg)：6 组高增益代表图视觉放大与误差热图对比。
- [`fig6_mechanistic_proof.png`](figures/fig6_mechanistic_proof.png)：三目标解耦 U 型深度正交谷、3/3 负障碍 1D LMC 与 8 频带 2D FFT 分解。
- [`fig7_precision_and_jit_speedup.png`](figures/fig7_precision_and_jit_speedup.png)：同精度 FP32/BF16/FP16（`1.94×` 加速、`-48.0%` 显存）与 `@ms.jit` 静态图实测。

## 工作区归档

下表的路径相对项目工作区的 `runs/` 目录。它们用于核对历史实验包或取回组内留存的文件。对应的可公开逐图 JSON、脚本和日志见 [evidence](../evidence) 与 [results](../results)。

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `drct-dec2-cloud-kit/drct-dec2-inputs.tar.gz` | 228894982 | `0e9bf0d01ef72ba993f317eb49b8e570d15c8285d09ef80737aec29c0f133c14` |
| `drct-fused-attention/ascend-dec03/cv-ascend-fused-dec03.tgz` | 16055 | `571704c7ce67ff6be49af14fbae3074b05554ab0df25e11cd820613a2b5ecf88` |
| `drct-fused-attention/phase-ascend-dec03/cv-ascend-window-phase-dec03.tgz` | 24363 | `f45a99b46e4c4c9a46eccec5cd2d4a663a635a861ecbee03d02c05da0a4f72df` |
| `drct-fused-attention/suffix-ascend-dec03/cv-ascend-suffix-dec03.tgz` | 8466 | `93dd14ee7343ecce28c701ac5fe75256f7b11b4bc78fc9944e6d5b6d02958efe` |
| `drct-hat-l-training/train64.npz` | 6244877 | `8053cff5ebdd0326466cd7ab7e3b4e4dbcafdf58c497dc642aeea6336b744eb7` |
| `drct-last-three-finetune/ascend-dec03/cv-ascend-dec03-final.tgz` | 43511115 | `3ee293124511049f9889d357a40eba40297c31107c5fa46edc660d4de242780e` |
| `hat-branch-device-kit/hat-branch-training.tar.gz` | 29899606 | `3f067552c73c2a3adcfb449b632cb88d0feaf41c075ba3b26387c3557850c103` |
