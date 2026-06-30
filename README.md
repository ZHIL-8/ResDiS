# ResDiS: RGB-NIR Stereo Matching with Residual Diffusion

ResDiS 是一个面向 RGB-NIR 跨模态双目匹配的实验项目。项目输入为校正后的左目 RGB 图像和右目近红外图像，目标是在左图坐标系下预测视差图。与常规 RGB-RGB 双目不同，RGB 和 NIR 图像在亮度、纹理和材料响应上存在明显差异，因此模型需要同时处理几何匹配和跨模态外观差异。

本项目的核心思路是先训练一个跨模态 stereo baseline，再在 baseline 的基础上使用条件残差扩散模型进行 refinement。baseline 通过 RGB/NIR 分支、共享 ResNet34-DualBN backbone、FPN 多尺度融合、特征对齐、GWC 代价体和 3D hourglass 聚合得到初始视差；随后 diffusion refiner 在冻结 baseline 的条件下，根据代价体统计、低分辨率 baseline 视差和左图特征预测残差修正。

## Pipeline

![ResDiS pipeline](assets/pipeline.png)

整体流程包括四个主要部分：

- 数据与几何处理：对 RGB 左图和 NIR 右图进行校正，并将深度标签重投影到左图坐标系，形成稀疏视差监督。
- 跨模态特征提取：使用 RGB/NIR-specific stem 和共享卷积、模态特定 BN 的 ResNet34-DualBN backbone 提取可匹配特征。
- Stereo baseline：构建 group-wise correlation cost volume，经 3D hourglass 聚合和 soft-argmin 回归得到 baseline disparity。
- Residual diffusion refiner：以 baseline matching context 为条件，预测低分辨率残差，再与 baseline disparity 相加得到最终视差。

## 可视化结果

![Qualitative results](assets/qualitative_results.png)

上图展示了同一验证样本上的 baseline、diffusion 和 joint 三个阶段的预测结果。实验中，frozen diffusion refiner 在部分指标上能对强 baseline 带来小幅改善；joint 阶段虽然在 teacher-forced 路径上表现更好，但 sampled inference 会明显退化。因此最终模型选择以真实 sampled inference 指标为准，而不是只看 teacher-forced reconstruction。

## 代码结构

```text
config/        常用训练配置
configs/       实验配置文件
cost_volume/   GWC 代价体构建
data/          数据集与 dataloader
feature/       RGB/NIR 特征提取模块
loss/          baseline 与 diffusion 训练损失
model/         stereo baseline、残差扩散和整体模型
training/      训练、验证、优化器和可视化工具
scripts/       训练、评估和诊断脚本
tools/         实验辅助工具与论文图生成脚本
tests/         单元测试与 smoke tests
visual_test/   checkpoint 可视化推理脚本
```

## 环境依赖

建议先根据本机 CUDA 版本安装 PyTorch，然后安装其余依赖：

```bash
pip install -r requirements.txt
```

主要依赖包括：

- PyTorch / torchvision
- NumPy
- OpenCV
- PyYAML
- Matplotlib
- tqdm

## 数据与权重

提交版代码不包含数据集、训练输出、checkpoint 和预训练权重。运行训练前，需要按照项目配置准备：

```text
datasets/
metadata/clean_manifest.csv
outputs/splits_cross_modal_v2/split.json
```

如需使用 ImageNet 预训练的 ResNet34 权重，可将权重文件放入：

```text
feature/pretrained_weight/
```

## 常用命令

训练 baseline：

```bash
python scripts/train_baseline.py --config config/baseline_cross_modal_resnet34_fpn.yaml
```

统一 staged training：

```bash
python training/train_resdis.py --config config/baseline.yaml
python training/train_resdis.py --config config/diffusion_refiner.yaml
python training/train_resdis.py --config config/joint.yaml
```

可视化不同阶段的 checkpoint：

```bash
python visual_test/visualize_baseline.py
python visual_test/visualize_diffusion.py
python visual_test/visualize_joint.py
```

运行测试：

```bash
pytest tests -q
```

## 项目说明

本项目主要用于验证 RGB-NIR 跨模态双目匹配中，基于 cost-volume context 的 residual diffusion refinement 是否能在强 stereo baseline 上进一步改善视差估计。实验结果表明，残差扩散可以提供一定的 refinement 能力，但 teacher-forced 指标和真实 sampled inference 之间存在明显差异，模型选择必须以部署时一致的 sampled inference 路径为准。