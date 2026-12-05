# 数据、权重与工作区归档

## 公开输入与冻结模型

- Set14、BSD100、Urban100 使用 SelfExSR 的固定提交 `8f6dd8c1d20cb7e8792a7177b4f6fd677633f598`。每张 LR/HR 的文件和尺寸校验值见 [Set14 清单](../results/set14_x4_manifest.json) 及 [BSD100 和 Urban100 清单](../results/external_x4_manifest.json)。[上游数据](https://github.com/jbhuang0604/SelfExSR/tree/8f6dd8c1d20cb7e8792a7177b4f6fd677633f598/data)
- DIV2K 官方训练和验证下载选择 HR 与 bicubic ×4 LR，用于开发、训练和整图时延对照。[DIV2K 官网](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
- DRCT-L 使用官方验证配置与公开 EMA 权重，代码版本为 `c0a8b51e69241cf7f8ae598053235ff498517935`。本机已从公开权重的导出中重新生成三个冻结文件，散列与评测记录一致。[权重、转换与命令](REPRODUCIBILITY.md#取得数据和权重)

| 冻结文件 | SHA-256 |
| --- | --- |
| `drct-l-ema.ckpt` | `c6c4861359a8984d86e78839d07d58df0b3ace8471560045a59595c2e8d2154c` |
| `teacher-folded.ckpt` | `446812dc9906013e436d4e5caa077a006d6b63e7c76dd1e9542d66d4656ec01c` |
| `upsample-interior.npz` | `e29468442a97c2cf7a3faca9d34204398a61933ba370176fd83ebd6161459538` |

## 工作区归档

下表的路径相对项目工作区的 `runs/` 目录。它们用于核对历史实验包或取回组内留存的文件。对应的可公开逐图 JSON、脚本和日志见 [evidence](../evidence) 与 [results](../results)。

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `drct-dec2-cloud-kit/drct-dec2-inputs.tar.gz` | 228894982 | `0e9bf0d01ef72ba993f317eb49b8e570d15c8285d09ef80737aec29c0f133c14` |
| `drct-fused-attention/ascend-dec03/cv-ascend-fused-dec03.tgz` | 16055 | `571704c7ce67ff6be49af14fbae3074b05554ab0df25e11cd820613a2b5ecf88` |
| `drct-fused-attention/phase-ascend-dec03/cv-ascend-window-phase-dec03.tgz` | 24363 | `f45a99b46e4c4c9a46eccec5cd2d4a663a635a861ecbee03d02c05da0a4f72df` |
| `drct-fused-attention/suffix-ascend-dec03/cv-ascend-suffix-dec03.tgz` | 8466 | `93dd14ee7343ecce28c701ac5fe75256f7b11b4bc78fc9944e6d5b6d02958efe` |
| `drct-fused-attention/ascend-dec05-complete/standard-eval-dec05.tgz` | 48416 | `37a206228f302492f4f25dea812f6c387228167146cd8cb6565dd85dba6ed39d` |
| `drct-fused-attention/ascend-dec05-complete/fp16-dense-dec05.tgz` | 5422 | `cbc660cea8fc4a3c56971e67e5950d50006f7a0bb6cf391d0cc87beec14cc215` |
| `drct-fused-attention/ascend-dec06-timing/cached-bias-dec05.tgz` | 4697 | `adadabc9a868b548ea02eff637d80d61896413fea7da809325d6a8b385b8d4c7` |
| `drct-fused-attention/ascend-dec06-timing/small-shapes-dec06.tgz` | 8125 | `2c6dce1a2a58dd6b843ab9daa91831b11cb92bf4e6821246b046aef99a02360d` |
| `drct-fused-attention/ascend-dec06-timing/small-shape-confirm-ascend-dec06.tgz` | 13553 | `565de427c1a6710075253f942bc6bc6e46485de92dfc0a1749082792b24a1d51` |
| `drct-hat-l-training/train64.npz` | 6244877 | `8053cff5ebdd0326466cd7ab7e3b4e4dbcafdf58c497dc642aeea6336b744eb7` |
| `drct-last-three-finetune/ascend-dec03/cv-ascend-dec03-final.tgz` | 43511115 | `3ee293124511049f9889d357a40eba40297c31107c5fa46edc660d4de242780e` |
| `hat-branch-device-kit/hat-branch-training.tar.gz` | 29899606 | `3f067552c73c2a3adcfb449b632cb88d0feaf41c075ba3b26387c3557850c103` |
