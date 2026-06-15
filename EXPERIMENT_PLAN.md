# EXPERIMENT_PLAN.md

## 1. 实验目标

本项目的实验目标不是单纯跑通一个模型，而是形成一套可以写成论文式报告的完整证据链：

1. 有传统方法 baseline；
2. 有标准 U-Net baseline；
3. 有轻量改进模型；
4. 有消融实验说明性能提升来源；
5. 有跨数据集实验说明泛化能力；
6. 有可视化和失败案例分析；
7. 所有结果都能由代码自动复现。

---

## 2. 实验总览

建议实验表如下：

| ID | Dataset | Train | Val | Test | Method | Purpose |
|---|---|---|---|---|---|---|
| E0 | DRIVE | - | - | test | Classical | 传统方法 baseline |
| E1 | DRIVE | train | val | test | U-Net | 主 baseline |
| E2 | DRIVE | train | val | test | Attention U-Net 或 Residual U-Net | 改进模型 |
| E3 | CHASE_DB1 | train | val | test | U-Net | 第二数据集验证 |
| E4 | CHASE_DB1 | train | val | test | 改进模型 | 第二数据集改进模型 |
| E5 | DRIVE → CHASE_DB1 | DRIVE train | DRIVE val | CHASE test | best model | 跨数据集泛化 |
| E6 | CHASE_DB1 → DRIVE | CHASE train | CHASE val | DRIVE test | best model | 反向泛化，可选 |

如果时间紧张，最低完成 E0、E1、E2、E3、E5。

---

## 3. 主实验：DRIVE

### 3.1 目的

在 DRIVE 上建立主要结果，因为 DRIVE 划分清晰、经典、适合主表展示。

### 3.2 划分

```text
Official training set: 20 images
  train: 16 images
  validation: 4 images
Official test set: 20 images
  test: 20 images
```

### 3.3 模型

- Classical baseline
- U-Net
- Attention U-Net 或 Residual U-Net

### 3.4 指标

主表至少包含：

- Dice
- IoU
- Sensitivity
- Specificity
- Accuracy
- AUC
- AUPR

### 3.5 输出文件

```text
outputs/tables/drive_main_results.csv
outputs/figures/qualitative_drive.png
outputs/figures/drive_roc_curve.png
outputs/figures/drive_pr_curve.png
```

---

## 4. 第二数据集实验：CHASE_DB1

### 4.1 目的

验证方法是否只对 DRIVE 有效，还是在另一个眼底血管数据集上也有效。

### 4.2 推荐划分

```text
CHASE_DB1: 28 images
  train: first 16 images from the first 20
  validation: remaining 4 images from the first 20
  test: last 8 images
```

如果课程明确要求“前20张训练，其他测试”，报告中可说明：前20张中的一部分被划为验证集，仅用于模型选择，不参与最终测试。

### 4.3 模型

- U-Net
- 改进模型

### 4.4 输出文件

```text
outputs/tables/chase_main_results.csv
outputs/figures/qualitative_chase.png
```

---

## 5. 消融实验

消融实验用于回答“性能提升来自哪里”。建议做 4 类，至少完成 3 类。

### 5.1 输入预处理消融

| ID | Input | Description |
|---|---|---|
| A1 | RGB | 原始 RGB 输入 |
| A2 | Green | 只使用绿色通道 |
| A3 | Green + CLAHE | 绿色通道加局部直方图均衡 |

推荐主报告写 A1 vs A3。

### 5.2 Loss 消融

| ID | Loss | Description |
|---|---|---|
| L1 | BCE | 像素级二分类 baseline |
| L2 | Dice | 直接优化区域重叠 |
| L3 | BCE + Dice | 兼顾像素稳定性和类别不平衡 |

推荐最终模型使用 BCE + Dice。

### 5.3 数据增强消融

| ID | Augmentation | Description |
|---|---|---|
| G1 | None | 无随机增强 |
| G2 | Basic | flip + rotation |
| G3 | Strong | flip + rotation + brightness/contrast + crop |

推荐主结果使用 Basic 或 Strong，但需要避免过强增强破坏眼底结构。

### 5.4 后处理消融

| ID | Postprocess | Description |
|---|---|---|
| P1 | None | 直接阈值化 |
| P2 | Remove small components | 去除小连通域 |
| P3 | Morphology optional | 轻微形态学操作，可选 |

后处理不要太重，避免人为调参影响公平性。

### 5.5 输出文件

```text
outputs/tables/ablation_results.csv
outputs/figures/ablation_bar_dice.png
```

---

## 6. 跨数据集泛化实验

### 6.1 目的

展示模型面对 domain shift 的表现，体现报告深度。

### 6.2 实验设置

| ID | Train | Validation | Test | Description |
|---|---|---|---|---|
| C1 | DRIVE train | DRIVE val | CHASE_DB1 test | DRIVE 到 CHASE 的泛化 |
| C2 | CHASE train | CHASE val | DRIVE test | CHASE 到 DRIVE 的泛化，可选 |

### 6.3 注意事项

- 不允许用目标测试集调阈值；
- 阈值必须来自源数据集 validation set，或固定为 0.5；
- 报告中重点分析性能下降，而不是掩盖性能下降；
- 可展示失败案例，说明图像分辨率、视场、颜色、标注习惯差异的影响。

### 6.4 输出文件

```text
outputs/tables/cross_dataset_results.csv
outputs/figures/cross_dataset_examples.png
```

---

## 7. 推荐配置文件

Codex 应创建以下配置文件：

```text
configs/
  drive_classical.yaml
  drive_unet_rgb_bce.yaml
  drive_unet_rgb_bce_dice.yaml
  drive_unet_clahe_bce_dice.yaml
  drive_attention_unet_clahe_bce_dice.yaml
  chase_unet_clahe_bce_dice.yaml
  chase_attention_unet_clahe_bce_dice.yaml
  cross_drive_to_chase.yaml
  cross_chase_to_drive.yaml
```

每个配置文件至少包括：

```yaml
seed: 2026
experiment_name: drive_unet_clahe_bce_dice

data:
  dataset: DRIVE
  data_root: data/processed/DRIVE
  split_dir: data/processed/DRIVE/splits
  input_size: [512, 512]
  use_fov_mask: true

preprocess:
  input_mode: green_clahe
  normalize: true

model:
  name: unet
  in_channels: 1
  out_channels: 1
  base_channels: 32

training:
  epochs: 100
  batch_size: 4
  optimizer: adamw
  lr: 0.001
  weight_decay: 0.0001
  loss: bce_dice
  early_stopping_patience: 20

augmentation:
  enabled: true
  horizontal_flip: true
  vertical_flip: true
  rotation_degrees: 30
  brightness_contrast: true

evaluation:
  threshold: 0.5
  choose_threshold_on_val: true
  metrics:
    - dice
    - iou
    - sensitivity
    - specificity
    - accuracy
    - auc
    - aupr
```

---

## 8. 结果表格式

### 8.1 主结果表

`outputs/tables/main_results.csv`

```text
experiment,dataset,method,input,loss,dice,iou,sensitivity,specificity,accuracy,auc,aupr,threshold
```

### 8.2 消融实验表

`outputs/tables/ablation_results.csv`

```text
experiment,ablation_type,dataset,method,setting,dice,iou,sensitivity,specificity,auc,aupr
```

### 8.3 跨数据集表

`outputs/tables/cross_dataset_results.csv`

```text
experiment,train_dataset,test_dataset,method,dice,iou,sensitivity,specificity,auc,aupr,threshold_source
```

---

## 9. 图像输出要求

### 9.1 定性可视化

每张可视化图建议包含：

1. Original image
2. Ground truth
3. U-Net prediction
4. Proposed model prediction
5. Error map

Error map 建议区分：

- TP: 正确血管；
- FP: 误检血管；
- FN: 漏检血管。

### 9.2 曲线图

至少生成：

- ROC curve；
- PR curve；
- Dice bar plot for ablation。

所有图保存为 300 dpi PNG。

---

## 10. 报告中的结果叙述原则

1. 主表展示平均值，可以附标准差；
2. 如果结果不如预期，不要编造；
3. 强调小样本、细血管、标注差异和跨域泛化难点；
4. 对性能提升要谨慎归因；
5. 消融实验比单一高指标更重要；
6. 可视化失败案例是加分项，不是扣分项。

---

## 11. 最终验收清单

完成后检查：

- [ ] 数据检查脚本可运行；
- [ ] DRIVE U-Net 可训练；
- [ ] 改进模型可训练；
- [ ] 指标脚本通过 toy example 测试；
- [ ] 所有实验结果保存为 CSV；
- [ ] 所有论文图由脚本生成；
- [ ] README 说明完整；
- [ ] 报告中没有编造指标；
- [ ] 报告中说明了数据划分和无泄漏策略；
- [ ] 代码不包含本地绝对路径。
