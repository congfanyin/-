"""
train_yolov8_apple.py
训练 YOLOv8 苹果检测模型（优先实时性能）
依赖: pip install ultralytics opencv-python
"""

from ultralytics import YOLO
import os

# -------------------- 配置区域 --------------------
DATA_YAML = r"D:\apple\Apple_Detection.v1i.yolov8\data.yaml"     # 数据集配置文件
MODEL = "yolov8n.pt"                  # 轻量 YOLOv8 nano
EPOCHS = 50
IMGSZ = 320                           # 输入尺寸（速度优先，可 256）
BATCH = 16
DEVICE = 0                            # GPU: 0；CPU: "cpu"
WORKERS = 8
PROJECT = "runs/apple_realtime"
NAME = "yolov8n_apple"
CACHE = "ram"                         # 提升数据加载速度
# -------------------------------------------------

def main():
    os.makedirs(PROJECT, exist_ok=True)

    # 加载预训练模型
    model = YOLO(MODEL)

    # 开始训练
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        project=PROJECT,
        name=NAME,
        cache=CACHE,
        optimizer="Adam",
        lr0=1e-3,
        patience=10,
    )

    print("训练完成！最优模型权重保存在：")
    print(f"{PROJECT}/{NAME}/weights/best.pt")


if __name__ == "__main__":
    main()
