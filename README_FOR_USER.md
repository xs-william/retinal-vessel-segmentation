# README_FOR_USER.md

你现在有 6 个给 Codex 使用的文档：

1. `PROJECT_SPEC.md`：项目目标、研究问题、方法路线、输出要求。
2. `DATA_CARD.md`：DRIVE 和 CHASE_DB1 的数据说明、目录结构、泄漏风险。
3. `EXPERIMENT_PLAN.md`：主实验、消融实验、跨数据集实验设计。
4. `AGENTS.md`：给 Codex 的长期仓库规则。
5. `CODEX_TASK_BREAKDOWN.md`：把整个项目拆成多个 Codex 阶段任务。
6. `CODEX_MASTER_PROMPT.md`：可以直接复制给 Codex 的总 prompt 和后续 prompt。

推荐用法：

1. 新建项目文件夹，例如 `retinal-vessel-segmentation/`。
2. 把这 6 个文件放到项目根目录。
3. 打开 Codex CLI、Codex IDE extension 或 Codex web。
4. 先复制 `CODEX_MASTER_PROMPT.md` 中的“给 Codex 的总 Prompt”。
5. Codex 完成 Phase 0 后，再逐步复制 Phase 1、Phase 2、Phase 3……的 prompt。
6. 每一阶段都检查 Codex 的输出和运行结果，不要让它一次性生成所有东西。

关键原则：

- 不要让 Codex 编造指标。
- 不要让测试集参与训练或调参。
- 先做数据检查和指标测试，再训练模型。
- 最终论文中的所有图表必须来自真实输出文件。
