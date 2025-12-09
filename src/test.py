# src/test.py
from ultralytics import YOLO
import os

# Chemin absolu du projet
project_dir = r"C:/AI PROJECT/trash_detection_app"
model = YOLO(os.path.join(project_dir, "runs", "trash_detection_gpu_v14","weights","best.pt"))

# Image test
img_path = os.path.join(project_dir, "data", "test", "images", "beer-cans-litter-3efccd.jpg")

# Inférence
results = model(img_path)[0]

# Compte
nb_dechets = len(results.boxes)
print(f"Nombre de déchets détectés : {nb_dechets}")

# Chemin absolu de sortie
output_dir = os.path.join(project_dir, "outputs")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "resultat.jpg")

# Sauvegarde avec cv2 (plus fiable)
import cv2
annotated_img = results.plot()  # Image avec boîtes
cv2.imwrite(output_path, annotated_img)
print(f"Image sauvegardée dans {output_path}")

# Ouvre l'image
os.startfile(output_path)