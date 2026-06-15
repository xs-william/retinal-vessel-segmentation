# 基于 U-Net 及其轻量改进的眼底血管分割实验研究

## 摘要

[待填入：研究目的、方法、数据集、主要真实结果和结论。所有数值必须来自 `outputs/`。]

## 关键词

眼底图像；血管分割；U-Net；Attention U-Net；跨数据集泛化

## 1. 引言

[待填入：眼底血管分割的医学图像分析意义、课程任务背景、本文研究问题。]

## 2. 数据集与预处理

本文使用 DRIVE 与 CHASE_DB1 数据集。DRIVE 按官方划分包含 20 张训练图像与 20 张测试图像，其中从官方训练集划分 16 张用于训练、4 张用于验证。CHASE_DB1 默认使用前 20 张图像中的 16 张训练、4 张验证，其余 8 张测试。CHASE_DB1 默认使用 observer1 标注作为 ground truth。

所有图像尺寸由脚本动态读取，并记录在 `dataset_summary.csv` 中。模型输入尺寸由配置文件指定。FOV mask 存在时仅在 FOV 内计算指标；缺失时使用完整图像区域并在结果解释中说明。

## 3. 方法

### 3.1 传统图像处理 Baseline

[待填入：green channel、CLAHE、Frangi/black-hat vessel enhancement、阈值化和可选小连通域去除。]

### 3.2 U-Net

[待填入：encoder-decoder、skip connections、logits 输出、BCE/Dice/BCE+Dice loss。]

### 3.3 Attention U-Net

[待填入：轻量 attention gate 如何作用于 skip features，以及为何用于细血管区域。]

## 4. 实验设置

[待填入：硬件、conda 环境、随机种子、优化器、学习率、batch size、epoch、early stopping、阈值策略。]

测试集不参与训练、early stopping、阈值选择或超参数选择。若使用验证集选择 Dice 最优阈值，则该阈值固定后用于测试集。

## 5. 实验结果

[待插入：主结果表，来自 `outputs/tables/main_results.csv`。]

[待填入：DRIVE 测试集 Dice]

[待填入：CHASE_DB1 测试集 AUC]

## 6. 消融实验

[待插入：消融实验表，来自 `outputs/tables/ablation_results.csv`。]

[待填入：loss、预处理、增强或后处理消融的真实观察。]

## 7. 跨数据集泛化分析

[待插入：跨数据集表，来自 `outputs/tables/generalization_results.csv`。]

[待填入：DRIVE 到 CHASE_DB1 或 CHASE_DB1 到 DRIVE 的真实性能变化与 domain shift 分析。]

## 8. 可视化结果与失败案例

[待插入：预测可视化图，来自 `outputs/figures/qualitative_drive.png` 和 `outputs/figures/qualitative_chase_db1.png`。]

[待填入：误检、漏检、细血管断裂、病灶或低对比度区域的失败案例分析。]

## 9. 讨论

[待填入：方法优势、局限性、resize 对细血管的影响、小样本泛化风险、标注差异。不要写未经结果支持的结论。]

## 10. 结论

[待填入：基于真实结果的总结。]

## 11. 个人贡献说明

[待填入：本人在代码实现、实验运行、结果分析、报告撰写中的贡献。]

## 12. 参考文献

见 `references.bib`。

## 13. 附录：代码运行方式

```bash
conda activate deeplearning
pip install -r requirements.txt
python scripts/prepare_drive.py --raw_dir data/raw/DRIVE --out_dir data/processed/DRIVE
python scripts/prepare_chase.py --raw_dir data/raw/CHASE_DB1 --out_dir data/processed/CHASE_DB1
python scripts/check_dataset.py --summary_csv data/processed/DRIVE/dataset_summary.csv
python -m src.train --config configs/drive_unet_gpu.yaml
python -m src.evaluate --config configs/drive_unet_gpu.yaml --checkpoint outputs/checkpoints/drive_unet/best.pth --split test
python scripts/make_report_assets.py
```

