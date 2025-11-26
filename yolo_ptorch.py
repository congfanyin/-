"""
apple_realtime_inference.py
实时视频流中的苹果检测与质量分类（YOLOv8 & PyTorch 分类均要求置信度 >= 85%）。

核心修改：
1. YOLO_CONF_THRESHOLD 保持 0.85。
2. PyTorch 分类新增 PYTORCH_CONF_THRESHOLD (0.85) 过滤逻辑。
3. 标签显示 PyTorch 分类置信度。
"""

import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont

# --------------------------
# 0. 中文配置与辅助函数
# --------------------------

# 替换为您的中文字体路径
FONT_PATH = "C:/Windows/Fonts/simhei.ttf"
FONT_SIZE = 25

def cv2_draw_chinese(img, text, position, font_path, font_size, color):
    """
    使用 PIL 库在 OpenCV 图像 (NumPy 数组) 上绘制中文文本。
    """
    if not os.path.exists(font_path):
        # 尝试使用默认字体路径作为备用
        if os.name == 'nt': # Windows
            font_path = 'C:/Windows/Fonts/arial.ttf'
        else: # 非Windows系统
             font_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

        if not os.path.exists(font_path):
             # 字体仍不存在时，返回原图
             return img

    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    try:
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        font = ImageFont.load_default()

    rgb_color = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=rgb_color)

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# --------------------------
# 1. 模型与配置路径
# --------------------------
# YOLOv8 模型路径
YOLOV8_WEIGHTS = r"D:\apple\runs\apple_realtime\yolov8n_apple2\weights\best.pt"

# PyTorch 分类模型路径
PYTORCH_WEIGHTS = "best_apple_quality_v2.pth"

# **YOLOv8 过滤配置**
TARGET_CLASS_ID = 0
# *** YOLOv8 置信度阈值 ***
YOLO_CONF_THRESHOLD = 0.85

# PyTorch 分类模型配置
PYTORCH_IMGSZ = (224, 224)
CLASS_NAMES = ["优品果", "次品果"]
NUM_CLASSES = len(CLASS_NAMES) # 自动匹配类别数

# *** 核心修改：PyTorch 分类置信度阈值 ***
PYTORCH_CONF_THRESHOLD = 0.85

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# OpenCV 视频源配置 (0 代表默认摄像头)
VIDEO_SOURCE = 0


# --------------------------
# 2. PyTorch 分类模型准备
# --------------------------

def load_pytorch_model():
    """加载并配置 PyTorch ResNet18 分类模型。"""
    print(f"正在加载 PyTorch 分类模型到 {DEVICE}...")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES) # 确保 FC 尺寸匹配

    try:
        if not os.path.exists(PYTORCH_WEIGHTS):
             raise FileNotFoundError(f"PyTorch 模型文件不存在: {PYTORCH_WEIGHTS}")

        model.load_state_dict(torch.load(PYTORCH_WEIGHTS, map_location=DEVICE))
    except FileNotFoundError:
        print(f"🔴 错误：未找到 PyTorch 模型文件：{PYTORCH_WEIGHTS}")
        return None, None
    except Exception as e:
        print(f"🔴 错误：加载 PyTorch 模型权重失败 (请检查 NUM_CLASSES 是否为 {NUM_CLASSES})：{e}")
        return None, None

    model = model.to(DEVICE)
    model.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(PYTORCH_IMGSZ),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    print("🟢 PyTorch 分类模型加载完成。")
    return model, transform

# --------------------------
# 3. 推理函数 (新增置信度过滤)
# --------------------------

def infer_quality(model, transform, roi_img):
    """
    对裁剪的 ROI 图像进行 PyTorch 分类推理，并应用 0.85 置信度阈值。
    返回: (类别名称, 置信度百分比)
    """
    roi_img_rgb = cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB)

    tensor = transform(roi_img_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        # 转换为概率
        probabilities = torch.softmax(output, dim=1)

        # 找到最高置信度及其索引
        conf, predicted = torch.max(probabilities.data, 1)

    class_index = predicted.item()
    confidence = conf.item()

    # **应用 PyTorch 置信度阈值**
    if confidence >= PYTORCH_CONF_THRESHOLD:
        if class_index < 0 or class_index >= NUM_CLASSES:
             # 异常处理
            return f"IDX ERROR ({class_index})", 0.0
        return CLASS_NAMES[class_index], confidence * 100
    else:
        # 低于阈值，返回通用标签
        return "低置信度苹果", confidence * 100


# --------------------------
# 4. 主流程 (置信度阈值已修改)
# --------------------------

def main():
    # 1. 加载 YOLOv8 模型
    try:
        if not os.path.exists(YOLOV8_WEIGHTS):
            raise FileNotFoundError(f"YOLOv8 模型文件不存在: {YOLOV8_WEIGHTS}")

        yolo_model = YOLO(YOLOV8_WEIGHTS)
        print("🟢 YOLOv8 检测模型加载完成。")
    except Exception as e:
        print(f"🔴 错误：加载 YOLOv8 模型失败：{e}")
        return

    # 2. 加载 PyTorch 分类模型
    pytorch_model, pytorch_transform = load_pytorch_model()
    if pytorch_model is None:
        return

    # 3. 初始化视频捕获
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"🔴 错误：无法打开视频源 {VIDEO_SOURCE}。请检查摄像头连接或更换 VIDEO_SOURCE。")
        return

    # 4. 循环读取帧进行推理
    print("🎥 开始实时推理。按 'q' 退出。")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("警告：无法读取视频帧。")
            break

        # YOLOv8 检测 (使用 85% 置信度阈值)
        yolo_results_generator = yolo_model(frame, conf=YOLO_CONF_THRESHOLD, iou=0.7, verbose=False, stream=True)

        for results in yolo_results_generator:

            for r in results.boxes:

                # 提取 YOLOv8 结果
                class_id = int(r.cls[0].item())
                yolo_confidence = r.conf[0].item() * 100

                # 核心过滤逻辑：检查是否为目标苹果类别
                if class_id != TARGET_CLASS_ID:
                    continue

                # 提取边界框和坐标
                x1, y1, x2, y2 = map(int, r.xyxy[0].tolist())

                H, W, _ = frame.shape
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(W, x2)
                y2 = min(H, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                roi_img = frame[y1:y2, x1:x2]

                # --- C. PyTorch 分类 (返回质量标签和置信度) ---
                if roi_img.size != 0 and roi_img.shape[0] > 10 and roi_img.shape[1] > 10:
                    apple_quality, pytorch_conf = infer_quality(pytorch_model, pytorch_transform, roi_img)
                else:
                    apple_quality = "ROI Too Small"
                    pytorch_conf = 0.0

                # --- D. 结果可视化 ---

                # 1. 绘制边界框
                color_map = {
                    "优品果": (0, 255, 0),       # 绿色
                    "次品果": (0, 165, 255),    # 橙色
                    "低置信度苹果": (255, 128, 0), # 浅蓝/品红 (新标签)
                    "负样本": (255, 128, 0),     # 浅蓝/品红
                    "IDX ERROR": (255, 0, 255),
                    "ROI Too Small": (128, 128, 128)
                }
                box_color = color_map.get(apple_quality.split('(')[0].strip(), (255, 255, 255))

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                # 2. 绘制分类标签 (质量分类结果 + PyTorch/YOLOv8置信度)
                # 标签显示 PyTorch 分类置信度
                label_text = f"质量: {apple_quality} (Pytorch Conf: {pytorch_conf:.1f}%)"
                # 可以在另一行显示 YOLO Conf: {yolo_confidence:.1f}%

                # 估算文本绘制位置
                text_y = max(y1 - FONT_SIZE - 5, 0)
                text_x = x1

                # 绘制背景框
                # 粗略估算文本长度：中文字符数 * (FONT_SIZE / 2)
                text_len_approx = len(label_text) * (FONT_SIZE // 2 + 5)
                cv2.rectangle(frame, (text_x, text_y), (text_x + text_len_approx + 10, text_y + FONT_SIZE + 5), box_color, -1)

                # 使用辅助函数绘制中文文本
                frame = cv2_draw_chinese(
                    frame,
                    label_text,
                    (text_x + 5, text_y + 2),
                    FONT_PATH,
                    FONT_SIZE,
                    (255, 255, 255) # 白色文本
                )


        # 4. 显示画面
        cv2.imshow("Real-Time Apple Detection and Quality Classification", frame)

        # 退出条件
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 5. 清理资源
    cap.release()
    cv2.destroyAllWindows()
    print("程序退出。")


if __name__ == "__main__":
    main()