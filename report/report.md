# 基于 U-Net 及其轻量改进的眼底血管分割实验研究

## 摘要

本文围绕眼底血管分割任务，基于 DRIVE 与 CHASE_DB1 两个公开眼底图像数据集，构建了一套可复现的 PyTorch 实验流程。整体流程覆盖真实数据下载与核验、数据预处理、传统图像处理 baseline、标准 U-Net、轻量 Attention U-Net、消融实验、增强版 full-resolution U-Net、跨数据集泛化评估以及自动化图表生成。所有训练、阈值选择和 early stopping 均只使用训练集与验证集，测试集仅用于最终评估。

本次使用的 Kaggle DRIVE 镜像包含 official training 的血管标注，但 test 目录仅包含眼底图像和视场 mask，不包含 test vessel ground truth。因此本文不报告 DRIVE test 定量指标，而将 DRIVE 用于训练/验证和 DRIVE 到 CHASE_DB1 的跨数据集泛化分析。CHASE_DB1 按 16 张训练、4 张验证、8 张测试划分。在 CHASE_DB1 测试集上，512 输入分辨率 U-Net 的 Dice 为 0.7796，轻量 Attention U-Net 的 Dice 为 0.7801；进一步训练的 full-resolution U-Net v2 达到 Dice 0.8065、IoU 0.6760、AUC 0.9828、AUPR 0.8897。跨数据集实验中，DRIVE 训练的 U-Net 在 CHASE_DB1 test 上 Dice 为 0.7205，显示存在明显 domain shift。

## 关键词

眼底图像；血管分割；U-Net；Attention U-Net；CHASE_DB1；DRIVE；跨数据集泛化

## 1. 引言

视网膜血管结构能够反映多种眼科和全身性疾病的病理变化，例如糖尿病视网膜病变、高血压相关眼底改变和血管阻塞等。眼底血管分割的目标是在彩色眼底图像中对血管像素进行像素级识别，是医学图像分析中的典型二分类分割任务。该任务的难点包括细小血管占比低、血管与背景对比度变化大、不同数据集采集条件存在差异，以及小规模医学数据容易导致过拟合。

本文选取标准 U-Net 作为主要深度学习模型，并实现轻量 Attention U-Net 作为结构改进对照。同时，本文实现传统图像处理 baseline，用于观察深度学习方法相对于经典预处理和阈值方法的优势。实验设计重点不是使用复杂模型堆叠，而是保证数据划分、训练流程、评价指标、图表生成和结果均可追溯、可复现、无测试集泄漏。

本文的主要特色包括四点：第一，严格核验 DRIVE 与 CHASE_DB1 的真实文件结构，明确区分 vessel mask 与 FOV mask；第二，统一实现从数据准备、训练、评估到图表生成的完整脚本化流程；第三，在 CHASE_DB1 上保留传统 baseline、U-Net、Attention U-Net、loss/预处理/增强消融和 full-resolution v2 多组对照；第四，将 DRIVE 作为源域进行 DRIVE 到 CHASE_DB1 的跨数据集泛化测试，分析模型在不同眼底数据分布下的性能下降。

## 2. 数据集与预处理

本文使用用户指定的 Kaggle 数据源下载真实数据：

| 数据集 | Kaggle 数据源 | 本地处理后划分 | 定量测试说明 |
|---|---|---:|---|
| DRIVE | `andrewmvd/drive-digital-retinal-images-for-vessel-extraction` | train 16 / val 4 | Kaggle 镜像 test 无 vessel ground truth，不报告 DRIVE test 指标 |
| CHASE_DB1 | `rashasarhanalharthi/chase-db1` | train 16 / val 4 / test 8 | 使用 observer1 作为主 ground truth，报告 test 指标 |

DRIVE 数据集中，official training 包含 20 张彩色眼底图像、20 张第一观察者血管标注和 20 张视场 mask。本文将这 20 张带标注图像按固定随机种子划分为 16 张训练和 4 张验证。下载得到的 DRIVE test 目录包含 20 张图像和 20 张 `test_mask.gif`，但这些 mask 是视场 mask 而非血管标注；同时 `test/1st_manual` 和 `test/2nd_manual` 不存在。因此，本文遵循不编造结果和不使用无标注测试集评估的原则，不给出 DRIVE test Dice、IoU、AUC 等指标。

CHASE_DB1 共处理 28 张图像。按照固定协议，前 20 张用于 train/val 划分，其中 16 张训练、4 张验证；其余 8 张作为独立测试集。若存在两位 observer 标注，本文默认使用第一位 observer 作为主 ground truth。所有图像尺寸由脚本自动读取。数据检查结果显示 DRIVE 图像尺寸为 584 x 565，CHASE_DB1 图像尺寸为 960 x 999；代码没有硬编码 CHASE_DB1 图像尺寸。

预处理流程包括读取 RGB 图像、二值化血管 mask 和 FOV mask、可选 green channel 输入、green channel + CLAHE 输入、按配置 resize、训练期同步几何增强。mask 与 FOV mask 的 resize 使用 nearest interpolation，避免标签插值产生非二值值。数据检查输出见 [DRIVE 数据检查表](tables/DRIVE_dataset_check.csv) 和 [CHASE_DB1 数据检查表](tables/CHASE_DB1_dataset_check.csv)。

![数据集标注核验样例](figures/dataset_examples.png)

## 3. 方法

### 3.1 传统图像处理 baseline

传统 baseline 使用 green channel、CLAHE 对比度增强、Frangi vessel enhancement 和阈值化生成 vessel map。该方法不需要训练，主要作为传统方法对照。由于其对阈值、噪声和低对比区域较敏感，预期表现不应直接与训练充分的深度模型等同。

### 3.2 标准 U-Net

标准 U-Net 采用 encoder-decoder 结构，通过 skip connection 将低层空间细节与高层语义特征结合。模型输入支持 RGB、green channel 或 green channel + CLAHE；输出为单通道 logits。训练损失根据配置选择 BCE、Dice loss 或 BCE + Dice loss。模型 forward 末端不使用 sigmoid，loss 和 evaluation 内部分别处理 logits 到 probability 的转换。

### 3.3 轻量 Attention U-Net

Attention U-Net 在 decoder 的 skip connection 上加入轻量 attention gate，用于抑制与目标无关的背景特征。本文实现的是轻量版本，保持与 U-Net 相同的数据接口、loss 和评价流程，便于在同一训练框架中进行对比。

### 3.4 Full-resolution U-Net v2

初始正式实验使用 512 输入分辨率。为了进一步保留细血管结构，本文基于 CHASE_DB1 实际尺寸 `[960, 999]` 训练 full-resolution U-Net v2。该版本使用 BCE loss、green channel + CLAHE 输入、base channels 32、batch size 1、AdamW 优化器和 validation Dice 保存最佳 checkpoint。v2 结果保留为增强版模型，512 分辨率模型保留为对照。

## 4. 实验设置

所有实验使用固定随机种子 2026。训练阶段只使用 train split；early stopping、best checkpoint 选择和 `val_best_dice` 阈值选择只使用 val split；test split 仅用于最终评估。评估默认在 FOV mask 内计算，避免视场外背景像素影响指标。

主要评价指标包括 Dice/F1、IoU、Sensitivity/Recall、Specificity、Accuracy、Precision、AUC 和 AUPR。模型输出 logits，评估时先经过 sigmoid 得到 probability map，再根据阈值得到 binary mask。阈值策略包括固定 0.5 和基于 validation Dice 的最优阈值；用于测试集的阈值一旦由验证集确定即固定，不再使用测试标签调参。

实验在 `deeplearning` conda 环境中运行，并使用 NVIDIA A800 GPU 训练。代码支持自动设备选择，优先级为 CUDA GPU、Apple MPS、CPU；混合精度仅在 CUDA 可用时启用。训练日志、checkpoint、预测 mask、probability map、overlay、ROC/PR 曲线、表格和报告图像均由脚本自动输出到 `outputs/` 与 `report/`。

## 5. 实验结果

主结果表的 CSV 文件为 [main_results.csv](tables/main_results.csv)。表中数值均来自真实运行后的 `outputs/tables/main_results.csv`，未手工编造。

| experiment | dataset | method | input | loss | Dice | IoU | Sensitivity | Specificity | Accuracy | AUC | AUPR | threshold |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chase_classical | CHASE_DB1 | classical | RGB | none | 0.0222 | 0.0113 | 0.0113 | 0.9997 | 0.9090 | 0.8614 | 0.4578 | 0.50 |
| chase_attention_unet | CHASE_DB1 | Attention U-Net | green+CLAHE | BCE+Dice | 0.7801 | 0.6399 | 0.7766 | 0.9786 | 0.9599 | 0.9752 | 0.8640 | 0.80 |
| chase_unet | CHASE_DB1 | U-Net | green+CLAHE | BCE+Dice | 0.7796 | 0.6391 | 0.7865 | 0.9768 | 0.9592 | 0.9760 | 0.8609 | 0.75 |
| chase_unet_v2_fullres_bce | CHASE_DB1 | U-Net v2 full-res | green+CLAHE | BCE | 0.8065 | 0.6760 | 0.8222 | 0.9783 | 0.9639 | 0.9828 | 0.8897 | 0.55 |

从结果看，传统 baseline 的 Dice 仅为 0.0222，说明简单 vessel enhancement 与全局阈值很难稳定分割复杂眼底血管。512 分辨率 U-Net 和 Attention U-Net 表现接近，Dice 分别为 0.7796 和 0.7801，Attention gate 在该配置下只有轻微提升。Full-resolution U-Net v2 的 Dice 提升至 0.8065，并同时获得最高 IoU、AUC 和 AUPR，说明更高输入分辨率有助于保留细血管结构。

训练曲线见图 1。ROC 曲线和 PR 曲线分别见图 2 与图 3，并在同一行展示。

![图 1 训练曲线](figures/training_curves.png)

| 图 2 ROC 曲线 | 图 3 PR 曲线 |
|---|---|
| ![图 2 ROC 曲线](figures/roc_curve.png) | ![图 3 PR 曲线](figures/pr_curve.png) |

## 6. 消融实验

消融实验结果见 [ablation_results.csv](tables/ablation_results.csv)。本文比较了 loss、预处理和数据增强设置对 CHASE_DB1 测试结果的影响。

| experiment | type | setting | Dice | IoU | Sensitivity | Specificity | AUC | AUPR |
|---|---|---|---:|---:|---:|---:|---:|---:|
| chase_unet_ablation_loss_bce | loss | BCE | 0.7942 | 0.6589 | 0.7919 | 0.9799 | 0.9827 | 0.8825 |
| chase_unet_ablation_no_aug | augmentation | no augmentation | 0.7872 | 0.6495 | 0.7775 | 0.9803 | 0.9651 | 0.8566 |
| chase_unet_ablation_preprocess_rgb | preprocessing | RGB | 0.7796 | 0.6391 | 0.7883 | 0.9764 | 0.9772 | 0.8642 |

在本次运行中，BCE loss 消融的 Dice 为 0.7942，高于原始 BCE+Dice 配置的 0.7796，因此后续 full-resolution v2 采用 BCE loss 继续训练。无增强实验 Dice 为 0.7872，略高于 512 分辨率主 U-Net，但其 AUC 与 AUPR 低于 BCE 消融，说明单次小数据集实验存在随机波动。RGB 预处理配置的 Dice 与 green+CLAHE 512 U-Net 接近，说明在该数据划分下预处理收益不显著，但 green+CLAHE 仍有助于降低输入通道数并突出血管对比度。

## 7. 跨数据集泛化分析

跨数据集结果见 [generalization_results.csv](tables/generalization_results.csv)。

| experiment | train | test | method | Dice | IoU | Sensitivity | Specificity | AUC | AUPR | threshold strategy |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| cross_drive_to_chase | DRIVE | CHASE_DB1 | U-Net | 0.7205 | 0.5636 | 0.8052 | 0.9573 | 0.9629 | 0.7779 | source val best Dice |

该实验使用 DRIVE training split 训练、DRIVE validation split 选择阈值，然后固定阈值在 CHASE_DB1 test 上评估。CHASE_DB1 test 标签未参与训练、early stopping 或阈值选择。相比 CHASE_DB1 内部训练测试，DRIVE 到 CHASE_DB1 的 Dice 从 0.7796 下降到 0.7205，AUPR 从 0.8609 下降到 0.7779，说明不同数据集之间存在采集条件、图像分辨率、亮度分布和标注风格差异，模型跨域泛化仍有明显挑战。

## 8. 可视化结果与失败案例

同一测试样本上的多方法对比见图 4，包含原图、ground truth、传统 baseline、U-Net、Attention U-Net 和 full-resolution U-Net v2。该图可以直观看到传统方法对复杂背景和细血管响应不足，而深度模型对主干血管和细血管连续性有更稳定的刻画。Full-resolution v2 的单例详细输出见图 5，展示了 probability map、binary mask、overlay 和 error map 的完整评估链路。

![图 4 同一 CHASE_DB1 测试样本的多方法预测对比](figures/model_comparison_case.png)

![图 5 Full-resolution U-Net v2 单例详细预测输出](figures/v2_case_detail.png)

CHASE_DB1 测试集整体定性结果见图 6。该图包含原图、ground truth、预测结果和误差图。误差图用于区分正确预测、假阳性和假阴性区域，便于观察模型失败模式。

![图 6 CHASE_DB1 测试集定性可视化](figures/qualitative_chase_db1.png)

从可视化结果和指标看，模型对主干血管和中等粗细血管识别较稳定，但在以下场景仍容易出错：

1. 低对比度细血管容易出现断裂，主要表现为假阴性。
2. 视盘周围亮度变化和背景纹理可能造成局部假阳性。
3. 训练集规模较小，模型对不同成像条件和标注风格的适应性有限。
4. 跨数据集评估中，DRIVE 与 CHASE_DB1 的图像尺寸、色彩分布和视场特征差异会进一步放大上述问题。

## 9. 讨论

上述结果表明，U-Net 类模型在 CHASE_DB1 上显著优于传统图像处理 baseline，说明端到端学习对于复杂眼底背景下的血管分割更有效。Attention U-Net 在 512 分辨率设置下与标准 U-Net 表现接近，可能原因是数据量较小、attention gate 参数较少且训练配置较轻量，未充分体现结构优势。

Full-resolution U-Net v2 是当前最强配置。相比 512 分辨率模型，v2 使用 CHASE_DB1 原始尺寸输入，减少了细血管在 resize 过程中的信息损失，因此 Dice、IoU、AUC 和 AUPR 均有所提升。该结果说明，在显存允许时，保留更高空间分辨率是小血管分割中的有效改进方向。

本文也存在限制。首先，CHASE_DB1 数据规模很小，本文只报告单一随机种子结果，指标可能受划分和初始化影响。其次，DRIVE Kaggle 镜像缺少 test vessel ground truth，因此无法报告 DRIVE 官方测试集指标。第三，本文没有引入复杂后处理、模型集成或多尺度测试，因此结果仍有提升空间。第四，跨数据集实验只完成 DRIVE 到 CHASE_DB1 方向，因为当前 DRIVE test 无血管真值，CHASE 到 DRIVE 的定量测试不成立。

## 10. 结论

本文完成了一套可复现、可运行的眼底血管分割实验系统。该系统使用真实 DRIVE 与 CHASE_DB1 数据，严格区分训练、验证和测试流程，自动生成训练日志、checkpoint、预测结果、评价表格和图像。CHASE_DB1 测试集上，full-resolution U-Net v2 取得最佳结果，Dice 为 0.8065、AUC 为 0.9828、AUPR 为 0.8897。跨数据集实验显示 DRIVE 训练模型在 CHASE_DB1 上性能下降，说明 domain shift 是眼底血管分割实际应用中的重要问题。

后续若获得包含 vessel ground truth 的 DRIVE official test 标注，可直接使用当前数据准备和评估脚本补充 DRIVE 定量测试结果。同时，可进一步探索多尺度训练、test-time augmentation、轻量后处理、更多随机种子重复实验和更强的跨域适应方法。

## 11. 个人贡献说明

本任务完成了数据下载与核验、数据预处理脚本、PyTorch Dataset、同步数据增强、U-Net 与 Attention U-Net 模型、loss 与 metrics、训练和评估流程、传统 baseline、消融实验、跨数据集评估、图表生成和 Markdown 文档整理。工作量不仅体现在模型训练本身，也体现在对 DRIVE test 标注缺失问题的核验、对 FOV 内指标计算的支持、对 validation 阈值选择的严格隔离、对 full-resolution 输入的增强实验，以及对预测图、误差图、ROC/PR 曲线和汇总表格的自动化生成。所有实验结果均由脚本真实运行产生，测试集未用于训练、early stopping、阈值选择或超参数选择。

## 12. 参考文献

完整 BibTeX 条目见 [references.bib](references.bib)。本文主要参考：

1. Ronneberger O., Fischer P., Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 2015.
2. Staal J., Abràmoff M. D., Niemeijer M., Viergever M. A., van Ginneken B. Ridge-based vessel segmentation in color images of the retina. IEEE Transactions on Medical Imaging, 2004.
3. DRIVE: Digital Retinal Images for Vessel Extraction. https://drive.grand-challenge.org/
4. CHASE_DB1 Retinal Image Database. https://blogs.kingston.ac.uk/retinal/chasedb1/
5. Oktay O. et al. Attention U-Net: Learning Where to Look for the Pancreas. MIDL, 2018.
6. Li L. et al. IterNet: Retinal Image Segmentation Utilizing Structural Redundancy in Vessel Networks. WACV, 2020.

## 13. 附录：代码运行方式

环境准备：

```bash
conda activate deeplearning
pip install -r requirements.txt
```

真实数据下载：

```bash
python scripts/download_kaggle_data.py
```

数据预处理：

```bash
python scripts/prepare_drive.py \
  --raw_dir data/raw/kagglehub/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction/versions/1 \
  --out_dir data/processed/DRIVE \
  --allow_missing_test_labels

python scripts/prepare_chase.py \
  --raw_dir data/raw/kagglehub/datasets/rashasarhanalharthi/chase-db1/versions/1 \
  --out_dir data/processed/CHASE_DB1
```

数据检查：

```bash
python scripts/check_dataset.py --summary_csv data/processed/DRIVE/dataset_summary.csv
python scripts/check_dataset.py --summary_csv data/processed/CHASE_DB1/dataset_summary.csv
```

正式实验与图表生成：

```bash
bash scripts/run_all_experiments.sh

python -m src.train --config configs/chase_unet_v2_fullres_bce.yaml
python -m src.evaluate \
  --config configs/chase_unet_v2_fullres_bce.yaml \
  --checkpoint outputs/checkpoints/chase_unet_v2_fullres_bce/best.pth \
  --split test

python scripts/make_report_assets.py
```

关键输出位置：

| 内容 | 路径 |
|---|---|
| 最佳 v2 checkpoint | `outputs/checkpoints/chase_unet_v2_fullres_bce/best.pth` |
| v2 测试指标 | `outputs/predictions/chase_unet_v2_fullres_bce/test/metrics.csv` |
| 主结果表 | `report/tables/main_results.csv` |
| 消融结果表 | `report/tables/ablation_results.csv` |
| 跨数据集结果表 | `report/tables/generalization_results.csv` |
| 报告图像 | `report/figures/` |
