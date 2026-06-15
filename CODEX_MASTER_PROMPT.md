# CODEX_MASTER_PROMPT.md

下面这段是你可以直接复制给 Codex 的总提示词。

---

## 给 Codex 的总 Prompt

```text
你现在是我的医学图像分析课程项目工程助手。请严格阅读并遵守仓库根目录下的以下文档：

1. PROJECT_SPEC.md
2. DATA_CARD.md
3. EXPERIMENT_PLAN.md
4. AGENTS.md
5. CODEX_TASK_BREAKDOWN.md

项目主题是：眼底血管分割。我要完成课程作业中的“作业2：眼底血管分割”，最终需要提交论文式实验报告和原始代码。

请注意以下核心要求：

1. 不要编造任何实验结果、指标、图表或结论。
2. 如果当前没有真实数据或无法运行训练，请只完成代码、脚本和说明，并明确告诉我哪些命令需要在数据准备好后运行。
3. 严禁数据泄漏：测试集不能用于训练、验证、early stopping、阈值选择或超参数调优。
4. 所有路径必须使用相对路径、配置文件或命令行参数，不要硬编码本地绝对路径。
5. CHASE_DB1 的图像尺寸不要硬编码，必须从实际文件动态读取。
6. 所有实验结果都要保存为 CSV，所有论文图都要由脚本生成。
7. 代码应以 PyTorch 为主，结构清晰，可复现，可被他人按 README 运行。
8. 最终目标不是追求复杂模型，而是完成一个规范、扎实、可复现、适合写成论文式报告的医学图像分割项目。

请先执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 0。

Phase 0 的要求是：

- 先阅读所有项目文档；
- 检查并创建推荐仓库结构；
- 创建或完善 README.md、requirements.txt、.gitignore；
- 给出完整实现计划；
- 标出需要我确认的数据路径、数据格式和潜在风险；
- 暂时不要实现训练代码；
- 暂时不要编造任何实验结果。

你完成 Phase 0 后，请按以下格式回复我：

1. 本阶段完成了什么；
2. 新增或修改了哪些文件；
3. 你读取到的项目目标和关键约束；
4. 需要我确认的问题；
5. 下一阶段建议执行的任务；
6. 如果可以，请给出下一条我应该发给你的 Codex prompt。
```

---

## Phase 1 后续 Prompt

当 Codex 完成 Phase 0 后，你可以继续复制下面这段：

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 1：数据准备与数据检查。

要求：
1. 实现 scripts/check_dataset.py；
2. 实现 scripts/prepare_drive.py；
3. 实现 scripts/prepare_chase.py；
4. 自动读取图像尺寸，不硬编码；
5. 检查 image/mask 是否一一对应；
6. 检查 mask 是否二值化；
7. 生成 data/processed/<DATASET>/splits/*.txt；
8. 如果本地存在数据，生成 outputs/tables/dataset_summary.csv；
9. 如果本地存在数据，保存若干 image-mask overlay 到 outputs/figures/dataset_checks/；
10. 如果本地没有数据，请给出清晰的数据目录要求和运行命令。

不要实现模型训练。不要编造数据检查结果。

完成后请说明：修改了哪些文件、运行了哪些命令、哪些检查通过、哪些需要我提供数据后再运行。
```

---

## Phase 2 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 2：指标、损失函数与测试。

要求：
1. 在 src/metrics.py 中实现 Dice、IoU、Sensitivity、Specificity、Accuracy、AUC、AUPR；
2. 支持可选 FOV mask；
3. 区分 threshold-based metrics 和 probability-based metrics；
4. 在 src/losses.py 中实现 BCE、Dice loss、BCE+Dice loss；
5. 在 tests/test_metrics.py 中用 toy masks 验证 TP/FP/FN/TN；
6. 尽可能运行 pytest 或等价测试；
7. 报告测试结果。

不要编造测试结果；如果无法运行测试，请说明原因。
```

---

## Phase 3 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 3：传统图像处理 baseline。

请实现 classical baseline，包括 green channel、CLAHE、vessel enhancement、thresholding 和小连通域去除。

要求：
1. 实现 src/models/classical.py；
2. 支持通过命令行或 evaluate.py 运行；
3. 输出 prediction masks；
4. 使用统一 metrics 计算结果；
5. 如果有数据，保存 outputs/tables/classical_results.csv；
6. 如果有数据，生成可视化结果；
7. 如果没有数据，只保留可运行脚本和明确说明。

不要编造实验指标。
```

---

## Phase 4 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 4：标准 U-Net baseline。

要求：
1. 实现 src/models/unet.py；
2. 实现 src/train.py；
3. 实现 src/evaluate.py；
4. 使用 YAML config 控制实验；
5. 保存 best checkpoint，依据 validation Dice；
6. 保存训练日志 CSV；
7. 保存 test metrics CSV；
8. 保存 prediction probability map 和 binary mask；
9. 添加 DRIVE 和 CHASE_DB1 的 U-Net 配置文件；
10. 更新 README 中的训练和评估命令。

请先保证可以进行 1 epoch smoke test。不要编造完整训练结果。
```

---

## Phase 5 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 5：轻量改进模型。

优先实现 Attention U-Net。如果你认为实现风险较高，可以改为 Residual U-Net，但必须说明原因。

要求：
1. 不要重写训练框架；
2. 复用现有 train.py 和 evaluate.py；
3. 添加对应模型文件；
4. 添加 DRIVE 和 CHASE_DB1 的改进模型配置文件；
5. 与 U-Net 使用相同数据划分、loss、增强和指标，保证公平比较；
6. 进行 smoke test 或说明无法运行的原因。
```

---

## Phase 6 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 6：消融实验与跨数据集泛化。

要求：
1. 添加 RGB vs green/CLAHE 配置；
2. 添加 BCE vs BCE+Dice 配置；
3. 添加 no augmentation vs augmentation 配置；
4. 添加 DRIVE→CHASE_DB1 跨数据集配置；
5. 可选添加 CHASE_DB1→DRIVE 配置；
6. 实现 scripts/run_all_experiments.sh；
7. 实现 scripts/make_tables.py；
8. 汇总表只能来自真实 metrics 文件；
9. 未运行实验不得编造成已运行结果。
```

---

## Phase 7 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 7：论文图像生成。

要求：
1. 实现 scripts/make_figures.py；
2. 实现或完善 src/utils/visualization.py；
3. 生成 qualitative_drive.png；
4. 生成 qualitative_chase.png；
5. 生成 cross_dataset_examples.png；
6. 生成 ROC curve 和 PR curve；
7. 生成 ablation bar chart；
8. 如果缺少预测结果，请让脚本给出清晰提示，不要伪造图像。
```

---

## Phase 8 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 8：报告材料整理。

要求：
1. 创建 report/outline.md；
2. 创建 report/result_index.md，列出每张表和每张图来自哪个输出文件；
3. 创建 report/method_draft.md；
4. 创建 report/experiment_draft.md；
5. 创建 report/references.bib；
6. 不要编造实验结果；
7. 所有需要我根据实际结果补充的位置，请用 TODO 标注。
```

---

## Phase 9 后续 Prompt

```text
请继续执行 CODEX_TASK_BREAKDOWN.md 中的 Phase 9：最终复现检查。

要求：
1. 检查 README 命令是否与代码一致；
2. 检查 requirements.txt 是否完整；
3. 检查 .gitignore 是否排除数据和大模型；
4. 检查所有配置文件路径是否为相对路径；
5. 运行可行的 smoke tests；
6. 生成 FINAL_CHECKLIST.md；
7. 明确列出还需要我手动完成的事情，例如下载数据、运行完整训练、写最终报告。

请不要声称已经完成没有实际运行的实验。
```
