# PROJECT_SPEC.md

## 1. 项目名称

**基于 U-Net 及其轻量改进的眼底血管分割实验：在 DRIVE 与 CHASE_DB1 上的可复现实验、消融与跨数据集泛化分析**

本项目用于完成《医学图像分析》课程作业中的“作业2：眼底血管分割”。最终目标是提交一份论文式实验报告和完整可运行的原始代码。

---

## 2. 作业背景与选题理由

课程作业要求从给定题目中选择一个任务完成，并按照论文要求撰写实验报告。本文选择“眼底血管分割”，原因如下：

1. 任务目标明确：输入彩色眼底图像，输出二值血管分割 mask。
2. 数据集规模适中：DRIVE 和 CHASE_DB1 都是公开、经典、小规模眼底血管分割数据集，适合课程项目周期内完成。
3. 评价指标清晰：可使用 Dice、IoU、Sensitivity、Specificity、AUC、AUPR 等指标。
4. 结果可视化直观：可展示原图、人工标注、预测 mask、误差图，便于论文式报告呈现。
5. 容易体现博士生水平：不仅做 baseline，还做消融实验、跨数据集泛化分析和失败案例分析。

---

## 3. 核心研究问题

本项目不追求复杂堆模型，而追求完整、规范、可信、可复现。报告围绕以下问题展开：

### RQ1：标准 U-Net 在小样本眼底血管分割任务上表现如何？

实现标准 U-Net 作为深度学习 baseline，并在 DRIVE 和 CHASE_DB1 上进行定量和定性评估。

### RQ2：哪些训练和预处理策略真正提升血管分割性能？

通过消融实验分析：

- RGB 输入 vs green-channel/CLAHE 预处理；
- BCE loss vs Dice loss vs BCE+Dice loss；
- 无数据增强 vs 数据增强；
- 无后处理 vs 小连通域去除等简单后处理。

### RQ3：模型是否能跨数据集泛化？

做跨数据集实验：

- 在 DRIVE 训练，在 CHASE_DB1 测试；
- 在 CHASE_DB1 训练，在 DRIVE 测试。

该部分用于讨论 domain shift、图像采集差异、标注差异和泛化能力。

---

## 4. 任务定义

### 输入

彩色眼底图像，通常为 RGB 图像。

### 输出

与输入图像对应的二值血管分割 mask：

- 1 表示 vessel；
- 0 表示 background。

### 学习目标

训练一个模型 `f(x) -> p`，其中：

- `x` 为眼底图像；
- `p` 为每个像素属于血管类别的概率图；
- 通过阈值 `t` 得到最终二值分割结果。

---

## 5. 数据集

本项目使用两个数据集：

1. DRIVE
2. CHASE_DB1

具体信息见 `DATA_CARD.md`。

重要要求：

- 不允许把测试集用于训练、验证、early stopping、阈值选择或超参数选择。
- 阈值应在验证集上选择，或使用固定阈值 0.5。
- 所有数据划分必须写入配置文件或 split 文件，保证可复现。
- 不要硬编码图像尺寸。代码必须从实际文件读取尺寸。

---

## 6. 方法路线

### 6.1 Classical baseline

实现一个传统图像处理 baseline，用于论文对照：

- 绿色通道提取；
- CLAHE 对比度增强；
- Frangi/Gabor vessel enhancement，可二选一；
- Otsu 或 adaptive threshold；
- 小连通域去除。

该方法不一定取得高性能，但能体现传统医学图像处理与深度学习方法的差异。

### 6.2 Standard U-Net baseline

实现标准 U-Net：

- Encoder-decoder 结构；
- Skip connections；
- 输出单通道 probability map；
- 支持 BCE、Dice、BCE+Dice loss。

### 6.3 Proposed lightweight improvement

选择一个轻量改进模型，不要过度复杂：

优先选择：

- Attention U-Net；或
- Residual U-Net。

建议默认使用 Attention U-Net，因为其论文叙述更容易围绕“增强细血管区域关注”展开。

改进模型必须与 U-Net 使用相同训练/验证/测试划分，保证比较公平。

---

## 7. 训练策略

建议默认训练设置：

- Framework: PyTorch
- Optimizer: Adam 或 AdamW
- Learning rate: 1e-3，可使用 ReduceLROnPlateau 或 CosineAnnealing
- Batch size: 根据显存决定，默认 4 或 8
- Epochs: 默认 100，支持 early stopping
- Input size: 512×512 或 patch-based 256×256
- Seed: 2026
- Validation: 从训练集划分固定验证集
- Checkpoint: 保存 validation Dice 最优模型

注意：

- 如果显存有限，优先使用 256×256 patch training。
- 如果使用 resize，要在报告中说明 resize 对细血管的潜在影响。
- 所有随机性必须固定 seed。

---

## 8. 评价指标

必须实现并报告以下指标：

- Dice / F1
- IoU
- Sensitivity / Recall
- Specificity
- Accuracy
- AUC
- AUPR

说明：

- Dice、IoU、Sensitivity、Specificity、Accuracy 基于二值 mask 计算；
- AUC、AUPR 基于 probability map 计算；
- 如果数据集提供 FOV mask，优先只在 FOV 内评价；
- 如果没有 FOV mask，应明确说明评价区域。

---

## 9. 实验设计

实验矩阵详见 `EXPERIMENT_PLAN.md`。最低要求：

1. DRIVE 上的 classical baseline；
2. DRIVE 上的 U-Net baseline；
3. DRIVE 上的 Attention/Residual U-Net；
4. CHASE_DB1 上的 U-Net 或改进模型；
5. 至少 3 个消融实验；
6. 至少 1 组跨数据集泛化实验。

---

## 10. 输出要求

代码运行后必须自动生成以下内容：

```text
outputs/
  checkpoints/
  logs/
  predictions/
  tables/
    main_results.csv
    ablation_results.csv
    cross_dataset_results.csv
  figures/
    pipeline.png 或 pipeline_placeholder.md
    qualitative_drive.png
    qualitative_chase.png
    roc_curve.png
    pr_curve.png
```

---

## 11. 论文式报告要求

报告建议结构：

1. Title
2. Abstract
3. Introduction
4. Related Work
5. Dataset
6. Method
7. Experiments
8. Results
9. Discussion
10. Conclusion
11. References
12. Appendix: Reproducibility and individual contribution

写作重点：

- 不夸大创新；
- 不声称 SOTA，除非进行了严格公平比较；
- 强调可复现性、无数据泄漏、公平评估和失败案例分析；
- 每个数值必须来自实际实验日志，不允许编造。

---

## 12. 禁止事项

1. 不允许把测试集用于训练、验证、阈值选择或 early stopping。
2. 不允许在没有真实实验的情况下编造指标。
3. 不允许只提交 notebook，而没有模块化代码和 README。
4. 不允许硬编码本地绝对路径。
5. 不允许删除原始数据或把原始数据提交到仓库。
6. 不允许只报告 Accuracy，因为背景像素占比太高，Accuracy 容易误导。

---

## 13. 最小验收标准

Codex 完成项目后，至少应满足：

1. `python scripts/check_dataset.py --data_root ...` 能检查数据结构；
2. `python -m src.train --config configs/drive_unet.yaml` 能训练模型；
3. `python -m src.evaluate --config configs/drive_unet.yaml --checkpoint ...` 能输出指标；
4. `python scripts/make_tables.py` 能汇总实验结果；
5. `python scripts/make_figures.py` 能生成论文用图；
6. `README.md` 能让他人按步骤复现实验；
7. 最终报告中的所有表格和图像都能追溯到 `outputs/` 下的文件。
