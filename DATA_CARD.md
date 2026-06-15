# DATA_CARD.md

## 1. 数据集总览

本项目使用两个公开眼底血管分割数据集：

1. DRIVE
2. CHASE_DB1

二者均用于彩色眼底图像的血管二值分割任务。输入为彩色 fundus image，标注为 vessel mask。

---

## 2. DRIVE

### 2.1 课程 PDF 中的信息

课程 PDF 对 DRIVE 的说明：

- DRIVE 包含 40 个彩色眼底图像；
- 20 张图像用于训练；
- 20 张图像用于测试；
- 每个图像具有 584×565 像素；
- 课程给出的链接：`https://drive.grand-challenge.org/`

### 2.2 项目中的使用方式

建议使用 DRIVE 作为主实验数据集。

推荐划分：

```text
DRIVE official training set: 20 images
  train: 16 images
  validation: 4 images
DRIVE official test set: 20 images
  test: 20 images
```

注意：

- validation 从官方 training set 内划出；
- official test set 只能用于最终评估；
- 不允许用 official test set 做 early stopping、阈值选择或模型选择。

### 2.3 建议目录结构

下载并解压后，建议整理为：

```text
data/raw/DRIVE/
  training/
    images/
    1st_manual/
    mask/                 # 如果存在 FOV mask
  test/
    images/
    1st_manual/
    2nd_manual/           # 如果存在第二位观察者标注
    mask/                 # 如果存在 FOV mask
```

项目内部建议转换为统一结构：

```text
data/processed/DRIVE/
  images/
    train/
    val/
    test/
  masks/
    train/
    val/
    test/
  fov_masks/
    train/
    val/
    test/
  splits/
    train.txt
    val.txt
    test.txt
```

### 2.4 需要 Codex 自动检查的内容

Codex 应实现数据检查脚本，至少检查：

- 图像数量；
- image 和 mask 是否一一对应；
- image 与 mask 尺寸是否一致；
- mask 是否为二值图；
- FOV mask 是否存在；
- 每张图像的实际尺寸；
- split 是否固定且无重复样本。

### 2.5 本次 Kaggle 下载说明

本次按用户指定链接下载的 Kaggle DRIVE 镜像为：

`https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction`

该镜像包含 DRIVE official training set 的 20 张图像及 `1st_manual` vessel 标注，也包含 official test set 图像和 FOV mask，但不包含 test set vessel ground truth。项目脚本不会把 FOV mask 当作 vessel label。因此，本次运行中 DRIVE 被用于 16 train / 4 val 训练和 DRIVE→CHASE_DB1 跨数据集泛化，不报告 DRIVE test Dice 等定量指标。

文件级核验结果：

```text
DRIVE/training/images: 20
DRIVE/training/1st_manual: 20
DRIVE/training/mask: 20
DRIVE/test/images: 20
DRIVE/test/1st_manual: 0
DRIVE/test/2nd_manual: 0
DRIVE/test/mask: 20
```

`DRIVE/test/mask` 的白色区域约为 68%，对应视场范围；训练集 vessel label 白色区域约为 6% 到 9%。因此 `test/mask` 不是 vessel ground truth。

---

## 3. CHASE_DB1

### 3.1 课程 PDF 中的信息

课程 PDF 对 CHASE_DB1 的说明：

- CHASE_DB1 包含 28 个彩色眼底图像；
- 前 20 张图像用于训练；
- 其他图像用于测试；
- 课程 PDF 中写的尺寸是 999×960；
- 下载链接：`https://blogs.kingston.ac.uk/retinal/chasedb1/`
- 文档链接：`https://www.idiap.ch/software/bob/docs/bob/bob.db.chasedb1/master/index.html#`

### 3.2 尺寸说明

不同来源对 CHASE_DB1 图像尺寸可能存在不一致描述。课程 PDF 写的是 999×960，而部分数据集说明页面写的是 1280×960。

因此本项目必须遵循以下原则：

- 不硬编码 CHASE_DB1 尺寸；
- 数据加载时动态读取实际图像尺寸；
- 在 `dataset_summary.csv` 中记录每张图像的实际尺寸；
- 报告中写明：本文以实际下载文件读取尺寸为准，并统一 resize 或 patch crop 到模型输入尺寸。

这一点可以作为报告中“数据质量核对”的严谨性体现。

### 3.3 项目中的使用方式

CHASE_DB1 有两个用途：

1. 独立数据集实验；
2. 跨数据集泛化实验。

建议划分：

```text
CHASE_DB1 images: 28 images
  train: first 20 images, according to course requirement
  test: remaining 8 images
```

也可以从前 20 张中划出验证集：

```text
train: first 16 images
validation: next 4 images from the first 20
test: remaining 8 images
```

如果执行此划分，必须在报告中说明原因：模型选择和 early stopping 需要 validation set，且 test set 不参与训练过程。

### 3.4 建议目录结构

原始目录建议为：

```text
data/raw/CHASE_DB1/
  images/
  masks_observer1/
  masks_observer2/
```

统一处理后建议为：

```text
data/processed/CHASE_DB1/
  images/
    train/
    val/
    test/
  masks/
    train/
    val/
    test/
  splits/
    train.txt
    val.txt
    test.txt
```

默认使用 observer1 作为 ground truth。如果同时使用 observer2，应在报告中写明：observer2 可用于分析标注差异或 human variability，不应混入训练标签造成不可控变量。

### 3.5 本次 Kaggle 下载说明

本次按用户指定链接下载的 Kaggle CHASE_DB1 镜像为：

`https://www.kaggle.com/datasets/rashasarhanalharthi/chase-db1`

该镜像已整理为 training/test 目录。本项目按其中 training 目录取 16 train / 4 val，test 目录 8 张作为最终测试集，并使用 `1st_manual` 作为 ground truth。

---

## 4. 预处理策略

建议实现为可配置选项，而不是写死。

### 4.1 基础预处理

- 读取 RGB 图像；
- 将 mask 二值化；
- 将 image 和 mask resize 或 crop 到统一输入尺寸；
- image 归一化到 `[0, 1]` 或按 ImageNet mean/std 归一化；
- 保证 image/mask 同步变换。

### 4.2 可选预处理

- green channel extraction；
- CLAHE；
- gamma correction；
- FOV mask 限制；
- padding 到可被 16 或 32 整除的尺寸。

建议将这些写入配置文件，例如：

```yaml
preprocess:
  input_mode: rgb        # rgb | green | green_clahe
  resize: [512, 512]
  use_fov_mask: true
```

---

## 5. 数据增强

推荐训练增强：

- random horizontal flip；
- random vertical flip；
- random rotation；
- random brightness/contrast；
- random crop 或 patch crop；
- mild elastic transform，可选。

注意：

- 验证集和测试集不得使用随机增强；
- mask 插值必须使用 nearest neighbor；
- 图像插值可以使用 bilinear；
- 所有增强应固定 seed 以便复现。

---

## 6. 评价区域

如果数据集提供 FOV mask，则指标优先在 FOV 内计算。

如果 FOV mask 缺失，则采用完整图像区域计算，并在报告中说明这一点。

不要只报告 Accuracy。眼底血管像素占比较低，背景占比很高，Accuracy 容易给出虚高结果。

---

## 7. 数据泄漏风险

Codex 在实现时必须避免：

1. 测试图像参与训练；
2. 测试图像参与 validation；
3. 测试标签用于阈值选择；
4. 根据测试集结果反复调超参数；
5. 数据增强时 image 和 mask 不同步；
6. patch-based training 时同一张测试图像的 patch 出现在训练中；
7. 跨数据集实验中混用目标数据集测试标签调参。

---

## 8. 数据不进入 Git

不要把原始数据或处理后的大文件提交到 Git 仓库。

建议 `.gitignore` 包含：

```text
data/raw/
data/processed/
outputs/checkpoints/
*.pth
*.pt
*.nii
*.nii.gz
```

但可以提交：

```text
data/README.md
configs/*.yaml
scripts/*.py
src/*.py
outputs/tables/*.csv      # 最终小型结果表可以提交
outputs/figures/*.png     # 最终论文图可以提交
```

---

## 9. 报告中的数据集描述建议写法

可在最终报告中使用以下表达，但需要根据实际下载和运行结果更新数字：

> 本文使用 DRIVE 和 CHASE_DB1 两个公开眼底血管分割数据集。DRIVE 包含 40 张彩色眼底图像，官方划分为 20 张训练图像和 20 张测试图像。本文从 DRIVE 官方训练集内进一步划分验证集，用于 early stopping 和阈值选择，官方测试集仅用于最终评价。CHASE_DB1 包含 28 张彩色眼底图像，本文按照课程要求采用前 20 张作为训练相关数据，其余 8 张作为测试数据。考虑到不同资料中对 CHASE_DB1 图像尺寸描述存在差异，本文在代码中动态读取图像尺寸，并在预处理阶段统一调整到模型输入尺寸。
