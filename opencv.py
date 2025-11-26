"""
realtime_detect.py
YOLOv8 苹果实时检测（摄像头 / 视频）
依赖: pip install ultralytics opencv-python
"""

import argparse
import cv2
import time
import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        type=str,
        default=r"D:\apple\runs\apple_realtime\yolov8n_apple2\weights\best.pt",
        help="模型权重文件路径"
    )
    parser.add_argument("--source", type=str, default="0",
                        help="输入源：0 为摄像头；或视频路径")
    parser.add_argument("--imgsz", type=int, default=320,
                        help="推理输入尺寸")
    parser.add_argument("--conf", type=float, default=0.80,
                        help="置信度阈值")
    parser.add_argument("--device", type=str, default="0",
                        help="推理设备：如 0 / cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    # 加载模型
    model = YOLO(args.weights)

    # GPU 推理自动 half 精度
    use_fp16 = args.device != "cpu" and torch.cuda.is_available()

    # 打开摄像头或视频
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("无法打开视频源:", args.source)
        return

    prev_time = time.time()
    fps_smooth = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLOv8 推理
        results = model.predict(
            frame,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            half=use_fp16,
            verbose=False
        )

        r = results[0]

        # 绘制检测框
        for box in r.boxes:
            xyxy = box.xyxy.cpu().numpy().astype(int)[0]
            conf = float(box.conf.cpu().numpy()[0])

            x1, y1, x2, y2 = xyxy
            label = f"apple {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # FPS 计算
        now = time.time()
        fps = 1 / (now - prev_time + 1e-8)
        fps_smooth = fps_smooth * 0.9 + fps * 0.1
        prev_time = now

        cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("YOLOv8 Apple Realtime", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break  # ESC 退出

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
