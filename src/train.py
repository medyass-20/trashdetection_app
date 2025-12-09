# src/train.py
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="../data.yaml",   # ← À LA RACINE
    epochs=30,
    imgsz=640,
    batch=8,               # ← Réduit pour CPU
    device="cpu"
)