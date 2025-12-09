# src/train.py  → Windows + GPU 1050
if __name__ == "__main__":
    from ultralytics import YOLO
    import os

    # Charge modèle existant
    model_path = "../models/best.pt"
    if os.path.exists(model_path):
        print("Reprise avec ton meilleur modèle existant")
        model = YOLO(model_path)
    else:
        print("Nouveau modèle depuis zéro")
        model = YOLO("yolov8n.pt")

    print("Entraînement sur GPU (GTX 1050) en cours...")

    model.train(
        data="../data.yaml",
        epochs=30,
        imgsz=640,
        batch=20,          # GPU
        workers=0,         # ← Obligatoire sous Windows pour éviter l'erreur
        device=0,          # 0 = premier GPU  (1050)
        iou=0.6,
        conf=0.5,
        project="../runs",
        name="trash_detection_gpu_v1"
    )

    print("Entraînement terminé !")
    print("Nouveau best.pt → ../runs/detect/trash_detection_gpu_v1/weights/best.pt")