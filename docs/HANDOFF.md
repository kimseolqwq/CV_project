# 研究交接和当前结论

最后核对日期为 2026 年 12 月 6 日。任务是经典 bicubic ×4 单图超分辨率。课程要求见 [项目要求](PROJECT_REQUIREMENTS.md)，完整实验记录见 [研究日志](../RESEARCH.md)。

HAT-L 在广州昇腾 910B4 的八张 DIV2K 整图平均领先 DRCT-L 0.38824 dB。256 步等预算训练后，蒸馏在 12 张整图上相对零步仅 +0.00094 dB、相对纯 HR 仅 +0.00011 dB，7/12 张改善，平均 SSIM-Y 略降。随后冻结权重的九组幅度诊断全部未过门槛。固定纯 HR 更新时，放大教师方向的最大净收益为 +0.000153 dB，SSIM-Y 仍下降。结束这一 V 投影幅度路线，保留折叠＋多相 DRCT-L 部署候选。[教师复核](../evidence/hat-l-whole-ascend/20261206/verified-summary.json) · [学生复核](../evidence/drct-hat-value-transfer/20261206/full/verified-summary.json) · [幅度诊断复核](../evidence/drct-hat-value-transfer/20261206/scale/verified-summary.json)

Set14、BSD100、Urban100 的 214 张标准集及同卡计时已在部署分支复核。[214 图逐图复核](https://github.com/kimseolqwq/CV_project/blob/c183c1d/evidence/drct-fused-attention/standard-ascend-dec05/verified-summary.json)

## 目前最可靠的对照

部署候选由三部分组成。先在 DRCT-L 每个 DenseGroup 中将块末端的线性投影分配到残差支路与 MLP 输出，减少冗余参数。再将线性 ×4 尾部合并为 5×5 的低分辨率多相卷积，并对有限边界保留原重建路径。最后在 Ascend 上用补偿相对位置偏置后的 FlashAttention 替换显式窗口注意力。候选继承公开 EMA 权重，新增训练为零。

| 指标 | 原版 DRCT-L | 融合单视图 | 证据范围 |
| --- | ---: | ---: | --- |
| 部署参数 | 27,580,719 | 23,565,039 | 减少 14.56% |
| 64×64 LR 乘加 | 143.90 GMAC | 127.44 GMAC | 包含融合算子的头宽补零 |
| 0811，339×510 LR | 2.990 s | 2.158 s | 广州 910B4，稳态中位时延下降 27.82% |
| 0891，510×417 LR | 3.566 s | 2.630 s | 同卡同协议，下降 26.25% |
| Set14 ×4 PSNR-Y / SSIM-Y | 29.579839 / 0.80088108 | 29.579871 / 0.80088222 | 14 张已独立复核 |
| BSD100 ×4 PSNR-Y / SSIM-Y | 28.112804 / 0.75372329 | 28.112814 / 0.75372661 | 100 张已独立复核 |
| Urban100 ×4 PSNR-Y / SSIM-Y | 28.781927 / 0.84933017 | 28.781939 / 0.84933273 | 100 张已独立复核 |

稳态时延以主机内存中的 LR 为起点、主机量化 RGB 为终点，预热两次并交替实测六次，窗口掩码准备开销单列。三个标准集的配对 PSNR-Y 区间均包含零。表中的两种开发图尺寸有明显提速，但 BSD100 的三个小尺寸计时样本慢 7.43% 至 8.42%。[原始时延与开发整图得分](../evidence/drct-fused-attention/ascend-dec03/fused-attention/whole-images.json)

## 已试方向

| 方向 | 可用于决定下一步的证据 | 当前取舍 |
| --- | --- | --- |
| 从头训练 CompactSR 与跨层融合 | 两种子显示权重平均效果不一致。轻量基线最好一次 Set14 27.05 dB；与 DRCT-L 仍有明显差距。 | 保留作小模型和训练成本对照。 |
| RLFN/CompactSR 混合与局部精修 | 16 个 64×64 开发图块上，RLFN 边缘半幅精修 28.6494 dB，原版 28.9629 dB。后来的融合 DRCT 双视图区域上界在 25% 预算下为 +0.01882 dB。 | 暂停该覆盖率的区域路由。 |
| 删除残差组、压缩前馈层、替换低秩模块 | 实际节省一部分计算，常见代价是明显画质退化。删除第 4 组在 Set14 下降 0.09631 dB。 | 保留压缩消融，避免重复相同删组训练。 |
| 末三组微调、HR 条件蒸馏、HAT-L 教师、轻量输出修正 | 有些短程训练降低训练误差，独立开发和整图收益没有稳定出现。末三组纯 HR 和双视图监督分别下降 0.00192 与 0.00182 dB。 | 新一轮训练需有不同于这些路线的假设和独立筛选。 |
| 原图＋180° 双视图 | 昇腾四张开发整图提高 +0.04802 dB，全部改善。两个计时尺寸比原版慢 41.92% 和 45.57%。 | 作为画质和速度取舍对照。 |
| 共享前缀再回放末组、首组双相位 | 共享前缀末组回放在四张整图下降 1.63938 dB，首组双相位在四张裁剪下降 0.00363 dB。 | 暂停扩大。 |
| 用 LR 选择窗口起点 | 十二张新开发整图上，HR 事后上界为 +0.01282 dB，低于 +0.02 dB。LR 规则平均下降 0.00596 dB。 | 暂停训练起点选择器。 |
| 只给少数整图分配双视图 | 四张开发图的事后上界 +0.01970 dB，估计整批快 6.95%。其中两图借用同尺寸计时，获选图单张仍慢 45.57%。 | 保留预算分析。 |
| 相对位置偏置缓存 | 910B4 两张开发整图量化 RGB 与未缓存版本逐值一致，单视图再快 1.32%、0.58%。 | 未通过 5% 门槛，停止扩大。[昇腾记录](https://github.com/kimseolqwq/CV_project/blob/c183c1d/evidence/drct-fused-attention/cached-bias-dec05/verified-summary.json) |
| 反射坐标降权、屏蔽反射键 | 降权在八个中心裁剪上平均 −0.00119 dB。硬屏蔽在独立整图平均 +0.00650 dB，8/8 改善。 | 整图增益低于 +0.02 dB 门槛，停止扩大。[逐图记录](https://github.com/kimseolqwq/CV_project/blob/c183c1d/results/drct_reflection_whole_cpu.json) |

逐图证据见 [末三组昇腾对照](../evidence/drct-last-three-finetune/ascend-dec03/results/device-trained/last_three_ascend.json)、[窗口起点独立复核](../evidence/drct-fused-attention/phase-transfer-ascend-dec04/phase-transfer-20261204T140314Z-5343/verified-summary.json)、[区域预算上界](../evidence/drct-fused-attention/ascend-dec03/fused-attention/oracle-full.json)、[反射补边](../evidence/drct-fused-attention/reflection-attention-cpu.json)及 [历史结果](../results)。

## 当前待办和并行分工

1. **HAT-L 学生对照和 V 投影幅度诊断已完成。** 已核验两组冻结终点及 12 张 DIV2K 整图。后续实验优先改变模型可用的重建信息，避免重复测试现有监督和权重幅度。[学生逐图 CSV](../evidence/drct-hat-value-transfer/20261206/full/scores.csv) · [九组诊断逐图结果](../evidence/drct-hat-value-transfer/20261206/scale/value-scale.json)
2. **核实输入尺寸与注意力实现的关系。** 两档时延方案在独立开发裁剪上通过。继续沿用部署分支的范围和证据。[同卡测试](https://github.com/kimseolqwq/CV_project/blob/c183c1d/evidence/drct-fused-attention/small-shape-confirm-ascend-dec06/verified-summary.json)
3. **独立研究 Agent。** 阅读 [已试方向](#已试方向) 与 [文献和研究日志](../RESEARCH.md)。提出一条不同的路线，解释其相对近期方法的差异，写清一个最小对照、训练或推理预算以及失败停止条件。训练或选参使用 DIV2K。
4. **独立复核 Agent。** 优先用 [复现说明](REPRODUCIBILITY.md) 检查数据与权重、量化、裁边和对照组计时，以逐图证据审读主结论。写明由原日志确认、由独立重算得到和仍缺的材料。
