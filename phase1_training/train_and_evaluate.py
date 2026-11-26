from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path("streetlight-detection-1/data.yaml").resolve()

def train_model():
    # Load pretrained YOLOv8 medium weights
    model = YOLO("yolov8m.pt")

    # Fine-tune on streetlight dataset
    model.train(
        data=str(DATA_YAML),
        epochs=80,
        patience=20,          # Early stopping if validation mAP plateaus
        imgsz=640,
        batch=16,             # Reduce to 8 if you hit GPU memory limits
        optimizer="AdamW",
        lr0=0.001,            # Initial learning rate for fine-tuning
        cos_lr=True,          # Cosine annealing scheduler
        hsv_h=0.015,          # Hue augmentation
        hsv_s=0.6,            # Saturation augmentation
        hsv_v=0.4,            # Brightness/value augmentation for varying darkness
        fliplr=0.5,           # Horizontal flip
        project="runs/streetlight",
        name="yolov8m_outage_v1",
        exist_ok=True
    )

def evaluate_model():
    best_weights = Path("runs/streetlight/yolov8m_outage_v1/weights/best.pt")
    if not best_weights.exists():
        raise FileNotFoundError(f"Trained weights not found at {best_weights}")

    trained_model = YOLO(str(best_weights))

    # Run evaluation on validation split (change split="test" if your dataset has a test folder)
    metrics = trained_model.val(data=str(DATA_YAML), imgsz=640, split="val")

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)

    print("\n--- Phase 1 Model Evaluation Summary ---")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"mAP@50    : {map50:.4f}")
    print(f"mAP@50-95 : {map50_95:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"Saved Best Weights: {best_weights.resolve()}")

if __name__ == "__main__":
    train_model()
    evaluate_model()