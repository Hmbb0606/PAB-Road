# PAB-Road

本仓库是论文 `2.PAB-Road.pdf` 的代码整理版本，本机论文路径为：

```text
/home/wenhai-li/HihiNote/Note/Project/PAB-Road/2.PAB-Road.pdf
```

当前代码主要包含训练、2048 尺寸推理、细化、拓扑后处理和评估流程。数据集、训练权重、日志和推理结果体积较大，默认不提交到 GitHub。

## 环境准备

本机已有 conda 环境：

```bash
conda activate sam-raod++
cd /home/wenhai-li/Code/PAB-Road
```

如果需要在新机器上配置环境，至少需要安装以下 Python 依赖：

```bash
pip install numpy tqdm scikit-learn scipy opencv-python scikit-image h5py pyyaml pillow matplotlib tensorboardX torchsummary
```

`torch` 和 `torchvision` 建议根据 CUDA 版本从 PyTorch 官方源安装。

## 数据目录

配置文件为：

```text
config/city-scale.yaml
```

当前默认数据路径：

```text
datasets/city-scale/train
datasets/city-scale/valid
datasets/city-scale/test
```

每个 split 目录下代码期望的数据结构大致如下：

```text
train_images_crop/              # 512 x 512 原图 crop，用于训练
train_labels_crop/              # 512 x 512 道路标签
train_sampling_labels_crop/     # 512 x 512 点标签
line_train_edges_4_crop/        # patch=4 边标签 .mat
line_train_edges_8_crop/        # patch=8 边标签 .mat
line_train_edges_16_crop/       # patch=16 边标签 .mat
```

2048 推理流程使用未切分大图目录：

```text
train_images/
train_labels/
train_sampling_labels/
line_train_edges_4_2048/
```

注意：当前 `dataloader_2048.py` 会读取 `line_train_edges_4_2048`，虽然推理本身没有使用 GT 边标签作为模型输入。

## 生成边标签

边标签生成脚本位于：

```text
datasets/city-scale/train/edge_new.py
datasets/city-scale/valid/edge_new.py
datasets/city-scale/test/edge_new.py
```

如果已有 `patch=4,8,16` 的边标签，可以跳过这一步。需要重新生成时，在对应 split 目录执行脚本：

```bash
cd /home/wenhai-li/Code/PAB-Road/datasets/city-scale/train
python edge_new.py
```

`valid` 和 `test` 同理。

## 训练

在项目根目录执行：

```bash
cd /home/wenhai-li/Code/PAB-Road
conda activate sam-raod++
python train_lines.py --name "project_name" --config "./config/city-scale.yaml"
```

训练输出默认写入：

```text
checkpoints/project_name/
logs/project_name/
```

这些目录已被 `.gitignore` 排除，不会上传到 GitHub。

## 2048 推理

确认 `inference_all_2048.py` 中的权重路径存在：

```python
path = './checkpoints/best-79.29.pth'
```

然后执行：

```bash
cd /home/wenhai-li/Code/PAB-Road
conda activate sam-raod++
python inference_all_2048.py --config "./config/city-scale.yaml"
```

预测结果默认输出到：

```text
results/lines_2048/
results/points_2048/
results/edges_2048/
```

## 后处理与评估

线结果细化：

```bash
python results/thinning.py
```

拓扑后处理：

```bash
python metrics/topo_2048_new.py
```

模型评估：

```bash
python metrics/TOPO.py
```

## 上传到 GitHub

本仓库只建议上传代码和说明文件，不建议上传：

```text
datasets/city-scale/ 下的原始数据
checkpoints/ 下的模型权重
logs/ 下的训练日志
results/ 下的推理结果
```

首次创建 Git 仓库并提交：

```bash
git init -b main
git add .
git commit -m "Initial commit"
```

在 GitHub 网页新建一个空仓库后，把下面命令中的地址替换成你的仓库地址：

```bash
git remote add origin git@github.com:<your-user>/<your-repo>.git
git push -u origin main
```

如果使用 HTTPS：

```bash
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```
