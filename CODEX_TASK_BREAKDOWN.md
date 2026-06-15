# CODEX_TASK_BREAKDOWN.md

## 1. 使用方式

本文件用于把整个课程项目拆成多个 Codex 可执行的小任务。

不要让 Codex 一次性“完成整个项目”。更好的方式是：

1. 先让 Codex 读文档并制定计划；
2. 每次只完成一个阶段；
3. 每个阶段完成后运行检查；
4. 你审核后再进入下一阶段；
5. 所有实验结果必须由脚本产生，不允许编造。

---

## 2. Phase 0：仓库初始化与计划确认

### 目标

让 Codex 理解项目目标，建立基础仓库结构，但先不要实现复杂模型。

### 给 Codex 的任务

```text
请阅读 PROJECT_SPEC.md、DATA_CARD.md、EXPERIMENT_PLAN.md、CODEX_TASK_BREAKDOWN.md 和 AGENTS.md。
先不要实现训练代码。
请完成：
1. 检查并创建推荐仓库结构；
2. 创建 requirements.txt、README.md、.gitignore；
3. 给出整体实现计划；
4. 标出需要我确认的数据路径和潜在风险；
5. 不要编造任何实验结果。
```

### 交付物

- `README.md`
- `requirements.txt`
- `.gitignore`
- 基础目录结构
- Codex 的实现计划

### 验收标准

- README 有项目目标和基本命令；
- `.gitignore` 排除数据和 checkpoint；
- 目录结构清晰；
- Codex 明确指出需要用户提供 DRIVE/CHASE_DB1 数据路径。

---

## 3. Phase 1：数据准备与数据检查

### 目标

完成 DRIVE 和 CHASE_DB1 的数据读取、整理和完整性检查。

### 给 Codex 的任务

```text
请实现数据准备和检查部分。
要求：
1. 实现 scripts/check_dataset.py；
2. 实现 scripts/prepare_drive.py；
3. 实现 scripts/prepare_chase.py；
4. 自动读取图像尺寸，不硬编码；
5. 检查 image/mask 是否一一对应；
6. 检查 mask 是否二值化；
7. 生成 data/processed/<DATASET>/splits/*.txt；
8. 生成 outputs/tables/dataset_summary.csv；
9. 保存若干 image-mask overlay 到 outputs/figures/dataset_checks/。
先不要实现模型训练。
```

### 交付物

- `scripts/check_dataset.py`
- `scripts/prepare_drive.py`
- `scripts/prepare_chase.py`
- `src/datasets.py`
- `src/transforms.py`
- `outputs/tables/dataset_summary.csv`，如果本地有数据
- 数据检查图，若本地有数据

### 验收标准

- 没有硬编码绝对路径；
- 没有硬编码 CHASE_DB1 尺寸；
- 无数据泄漏；
- 数据不存在时，脚本能给出清晰错误提示。

---

## 4. Phase 2：指标、损失函数与测试

### 目标

先保证评价指标正确，再开始训练模型。

### 给 Codex 的任务

```text
请实现 metrics、losses 和单元测试。
要求：
1. 在 src/metrics.py 中实现 Dice、IoU、Sensitivity、Specificity、Accuracy、AUC、AUPR；
2. 支持可选 FOV mask；
3. 区分 threshold-based metrics 和 probability-based metrics；
4. 在 src/losses.py 中实现 BCE、Dice loss、BCE+Dice loss；
5. 在 tests/test_metrics.py 中用 toy masks 验证 TP/FP/FN/TN；
6. 运行测试并报告结果。
```

### 交付物

- `src/metrics.py`
- `src/losses.py`
- `tests/test_metrics.py`
- `tests/test_losses.py`，可选

### 验收标准

- Toy example 指标计算正确；
- 处理全 0 mask、全 1 mask 等边界情况；
- AUC/AUPR 在单类别边界情况下不崩溃。

---

## 5. Phase 3：传统图像处理 baseline

### 目标

实现 classical baseline，用于论文对照。

### 给 Codex 的任务

```text
请实现传统图像处理 baseline。
方法包括：green channel、CLAHE、vessel enhancement、thresholding、小连通域去除。
要求：
1. 实现 src/models/classical.py；
2. 支持命令行运行 classical baseline；
3. 输出 prediction masks；
4. 调用统一 metrics 计算结果；
5. 结果保存到 outputs/tables/classical_results.csv；
6. 生成若干可视化图。
```

### 交付物

- `src/models/classical.py`
- classical baseline 运行脚本或集成到 `src/evaluate.py`
- `outputs/tables/classical_results.csv`，若数据可用

### 验收标准

- 传统方法能在不训练的情况下运行；
- 输出格式与深度模型一致；
- 指标计算使用同一套 metrics。

---

## 6. Phase 4：标准 U-Net baseline

### 目标

实现主 baseline，完成训练、验证、测试闭环。

### 给 Codex 的任务

```text
请实现标准 U-Net baseline 的完整训练和评估流程。
要求：
1. 实现 src/models/unet.py；
2. 实现 src/train.py；
3. 实现 src/evaluate.py；
4. 使用 YAML config 控制实验；
5. 保存 best checkpoint，依据 validation Dice；
6. 保存训练日志 CSV；
7. 保存 test metrics CSV；
8. 保存 prediction probability map 和 binary mask；
9. README 中写明训练和评估命令。
```

### 交付物

- `src/models/unet.py`
- `src/train.py`
- `src/evaluate.py`
- `configs/drive_unet_clahe_bce_dice.yaml`
- `configs/chase_unet_clahe_bce_dice.yaml`
- README 更新

### 验收标准

- 能训练一个 epoch smoke test；
- 能从 checkpoint 做 evaluate；
- 输出路径稳定；
- 日志和指标可追溯。

---

## 7. Phase 5：轻量改进模型

### 目标

实现 Attention U-Net 或 Residual U-Net，并与标准 U-Net 公平比较。

### 给 Codex 的任务

```text
请在现有训练框架内添加轻量改进模型。
优先实现 Attention U-Net；如果实现复杂，可改为 Residual U-Net。
要求：
1. 不要重写整个训练框架；
2. 使用相同数据划分、loss、增强和指标；
3. 添加 configs/drive_attention_unet_clahe_bce_dice.yaml；
4. 添加 configs/chase_attention_unet_clahe_bce_dice.yaml；
5. 确保 evaluate.py 对不同模型通用。
```

### 交付物

- `src/models/attention_unet.py` 或 `src/models/residual_unet.py`
- 对应配置文件
- README 更新

### 验收标准

- 可完成 smoke test；
- 参数量和推理时间可选统计；
- 与 U-Net 比较时配置公平。

---

## 8. Phase 6：消融实验与跨数据集泛化

### 目标

生成论文高分所需的实验表格。

### 给 Codex 的任务

```text
请实现消融实验和跨数据集泛化实验的配置与汇总脚本。
要求：
1. 添加 RGB vs green/CLAHE 配置；
2. 添加 BCE vs BCE+Dice 配置；
3. 添加 no augmentation vs augmentation 配置；
4. 添加 DRIVE→CHASE_DB1 跨数据集配置；
5. 可选添加 CHASE_DB1→DRIVE 配置；
6. 实现 scripts/run_all_experiments.sh；
7. 实现 scripts/make_tables.py，从各实验 metrics.csv 汇总表格；
8. 不要编造未运行实验的结果。
```

### 交付物

- 多个 `configs/*.yaml`
- `scripts/run_all_experiments.sh`
- `scripts/make_tables.py`
- `outputs/tables/main_results.csv`，若实验已运行
- `outputs/tables/ablation_results.csv`，若实验已运行
- `outputs/tables/cross_dataset_results.csv`，若实验已运行

### 验收标准

- 未运行的实验不出现在最终结果表中，或明确标记为 not_run；
- 汇总表中的每个数值能追溯到对应 metrics 文件；
- 跨数据集实验没有使用目标测试集调参。

---

## 9. Phase 7：论文图像生成

### 目标

生成报告中可直接使用的图像。

### 给 Codex 的任务

```text
请实现论文图像生成脚本。
要求：
1. 实现 scripts/make_figures.py；
2. 生成 qualitative_drive.png；
3. 生成 qualitative_chase.png；
4. 生成 cross_dataset_examples.png；
5. 生成 ROC curve 和 PR curve；
6. 生成 ablation bar chart；
7. 每张图保存到 outputs/figures/；
8. 图像应清晰标注，但不要隐藏失败案例。
```

### 交付物

- `scripts/make_figures.py`
- `src/utils/visualization.py`
- `outputs/figures/*.png`，若数据和预测存在

### 验收标准

- 图像能由脚本自动生成；
- 图像中的样本 ID 可追溯；
- error map 区分 FP 和 FN；
- 不依赖手工截图。

---

## 10. Phase 8：报告材料整理

### 目标

为学生写最终论文式报告准备材料，但不让 Codex 编造论文结论。

### 给 Codex 的任务

```text
请整理报告材料，但不要编造实验结果。
要求：
1. 创建 report/outline.md；
2. 根据已有 outputs/tables 和 outputs/figures 生成结果索引；
3. 给出每个表格和图像应该放在报告哪一节；
4. 写出 Method 和 Experiment 部分的可用草稿；
5. Discussion 只写基于真实结果的观察；
6. 明确标注哪些地方需要我根据实际结果补充。
```

### 交付物

- `report/outline.md`
- `report/result_index.md`
- `report/method_draft.md`
- `report/experiment_draft.md`
- `report/references.bib`

### 验收标准

- 草稿不包含虚构指标；
- 每张表/图能链接到实际文件；
- 报告结构符合论文式实验报告。

---

## 11. Phase 9：最终复现检查

### 目标

确保项目可以被老师或助教复现。

### 给 Codex 的任务

```text
请做最终复现检查。
要求：
1. 检查 README 中的命令是否与代码一致；
2. 检查 requirements.txt 是否完整；
3. 检查 .gitignore 是否排除数据和大模型；
4. 检查所有配置文件路径是否相对路径；
5. 运行可行的 smoke tests；
6. 列出仍需用户手动完成的事项；
7. 生成 FINAL_CHECKLIST.md。
```

### 交付物

- `FINAL_CHECKLIST.md`
- README 最终版
- 测试/检查结果摘要

### 验收标准

- 他人拿到代码后知道如何准备数据、训练、评估、生成图表；
- 所有未完成或无法运行的部分被清楚说明；
- 没有假装已经运行的实验。

---

## 12. 推荐执行顺序

必须按顺序执行：

```text
Phase 0 → Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7 → Phase 8 → Phase 9
```

如果时间不足，优先级如下：

```text
必须完成：Phase 0, 1, 2, 4, 7, 8, 9
强烈建议：Phase 3, 5, 6
可选加强：反向跨数据集泛化、参数量/推理时间分析
```

---

## 13. 对 Codex 的统一要求

每个阶段结束时，Codex 必须回复：

```text
1. 本阶段完成了什么；
2. 修改/新增了哪些文件；
3. 运行了哪些命令；
4. 命令结果如何；
5. 哪些地方没有完成；
6. 下一阶段建议做什么。
```
