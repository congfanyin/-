
# 🍎 实时苹果质量检测与分类系统

## 🌟 项目简介

本项目利用**两阶段深度学习模型**实现对视频流（摄像头或视频文件）中苹果的实时自动化质量筛选。

1.  **第一阶段 (YOLOv8):** 快速、精准地在视频帧中定位出所有的苹果目标。
2.  **第二阶段 (PyTorch 分类):** 对 YOLOv8 检测到的每个苹果区域 (ROI) 进行裁剪和输入，使用预训练的 PyTorch 分类模型进行精细的质量分类（例如：优品果、疤口果、腐烂果等）。

本系统设计旨在兼顾检测速度与分类精度，适用于生产线上的快速质检场景。

## 📁 项目结构概览

```
.
├── apple_quality.pth           # PyTorch 苹果分类模型权重 (早期版本)
├── best_apple_quality_v2.pth   # 🍎 推荐使用：最佳 PyTorch 苹果分类模型权重 (5分类版本)
├── yolov8n.pt                  # YOLOv8 nano 预训练权重 (用于 train.py)
├── yolo11n.pt                  # YOLOv8 nano 预训练权重 (另一个版本)
|
├── train.py                    # YOLOv8 目标检测模型的训练脚本
├── main.py                     # PyTorch 苹果分类模型训练脚本 (5分类: 优品果/疤口果/腐烂苹果/色斑苹果/负样本)
├── apple_test.py               # 另一个 PyTorch 分类模型训练脚本 (2分类: 优品果/次品果)
|
├── opencv.py                   # 单阶段推理脚本：仅执行 YOLOv8 目标检测
├── yolo_ptorch.py              # ⭐ 核心推理脚本：YOLOv8 检测 + PyTorch 分类
└── README.md                   # 项目说明文件
```

## 🛠️ 环境配置

本项目主要依赖于 PyTorch 和 Ultralytics 框架。

### 1\. 软件要求

  * Python (3.8+)
  * CUDA (如果使用 GPU)

### 2\. 依赖安装

建议在虚拟环境中安装所需库：

```bash
# 核心依赖
pip install torch torchvision torchaudio 
# 深度学习框架
pip install ultralytics 
# 图像处理和中文显示依赖
pip install opencv-python numpy tqdm Pillow 
```

## ⚙️ 模型训练与准备

### 1\. YOLOv8 目标检测模型训练

`train.py` 脚本用于训练 YOLOv8 模型，以实现实时、轻量级的苹果检测。

  * **模型：** `yolov8n.pt` (nano 版，注重速度)
  * **输入尺寸：** 默认为 `IMGSZ = 320`，可进一步提升推理速度。
  * **训练配置 (在 `train.py` 中修改)：**
      * `DATA_YAML`: 您的 YOLO 格式数据集配置文件路径。
      * `PROJECT`, `NAME`: 训练结果保存目录 (`runs/apple_realtime/yolov8n_apple`)。

**运行训练：**

```bash
python train.py
```

训练完成后，请将最佳权重文件（通常在 `runs/apple_realtime/.../weights/best.pt`）用于推理阶段。

### 2\. PyTorch 苹果质量分类模型训练

项目提供了两个分类训练脚本：

#### A. 5 分类模型 (推荐)

`main.py` 训练了一个具有细致分类的 PyTorch 模型。

  * **分类类别 (`class_names`):**
    `["优品果", "疤口果", "腐烂苹果", "色斑苹果", "负样本"]`
  * **模型结构：** 使用 `torchvision.models` 中的模型（如 ResNet18），支持迁移学习。
  * **优化特性：** 采用 `AdamW` 优化器、`CosineAnnealingLR` 调度器和 **GPU 混合精度训练** (`autocast`, `GradScaler`)，加速训练并减少显存占用。

**运行训练：**

```bash
python main.py
```

最佳模型权重将保存为 `best_apple_quality_v2.pth`。

#### B. 2 分类模型 (备用/简单分类)

`apple_test.py` 训练一个更简单的分类模型，仅区分好坏：

  * **分类类别:** `["优品果", "次品果"]`

## 🏃 实时推理运行

### ⭐ 核心功能：两阶段检测与分类

`yolo_ptorch.py` 是项目的核心推理脚本，实现了 YOLOv8 检测与 PyTorch 分类的串联。

**运行脚本：**

```bash
python yolo_ptorch.py
```

#### 关键配置（在 `yolo_ptorch.py` 中修改）

| 配置项 | 默认值 | 描述 |
| :--- | :--- | :--- |
| `YOLO_WEIGHTS_PATH` | ... | YOLOv8 检测模型的权重路径。 |
| `PYTORCH_WEIGHTS_PATH` | `best_apple_quality_v2.pth` | PyTorch 质量分类模型的权重路径。 |
| `YOLO_CONF_THRESHOLD` | 0.85 | YOLOv8 检测框的置信度阈值。 |
| `PYTORCH_CONF_THRESHOLD` | 0.85 | PyTorch 分类结果的置信度阈值。 |
| `FONT_PATH` | `"C:/Windows/Fonts/simhei.ttf"` | **中文显示关键:** 必须设置为系统中的中文字体文件路径。 |
| `VIDEO_SOURCE` | `0` | 视频输入源：`0` 为默认摄像头；或输入视频文件路径。 |

**推理流程:**

1.  **初始化：** 加载 YOLOv8 模型和 PyTorch 分类模型。
2.  **YOLOv8 检测：** 对每一帧进行目标检测。
3.  **ROI 提取与分类：**
      * 筛选出置信度高于 `YOLO_CONF_THRESHOLD` 的检测框。
      * 将每个检测框内的苹果区域 (`ROI`) 裁剪、预处理，并输入 PyTorch 分类模型。
4.  **结果过滤：** 仅显示 PyTorch 分类置信度高于 `PYTORCH_CONF_THRESHOLD` 的结果。
5.  **可视化：** 使用 `cv2_draw_chinese` 辅助函数在图像上绘制中文标签和带有颜色区分的边框。

### 📄 纯检测功能

`opencv.py` 脚本提供了一个纯 YOLOv8 的实时检测示例，主要用于调试检测性能。

**运行脚本：**

```bash
python opencv.py --weights <您的YOLOv8模型路径>
```

-----

## ⚠️ 常见问题与注意事项

### 1\. 中文乱码

  * **问题原因：** OpenCV 默认不支持中文显示。
  * **解决方案：** `yolo_ptorch.py` 使用了 PIL 库的 `cv2_draw_chinese` 函数来解决此问题。您**必须**修改 `FONT_PATH` 变量，确保它指向您系统中一个有效的**中文字体文件**（如 Windows 上的 `simhei.ttf` 或 Linux/Mac 上的其他中文字体）。

### 2\. 数据集路径

  * 在运行 `train.py`、`main.py` 或 `apple_test.py` 之前，请务必检查并更新脚本顶部的**数据集路径**变量，例如 `DATA_YAML` 和 `data_dir`，以匹配您本地的实际数据存放位置。

### 3\. GPU/CPU 设备选择

  * 在 `train.py` 和 `opencv.py` 中，可以通过 `device` 参数指定训练或推理设备（如 `0` 代表第一个 GPU，`"cpu"` 代表 CPU）。
  * `yolo_ptorch.py` 会自动检查并使用 CUDA 设备。

-----