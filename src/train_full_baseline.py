
from pathlib import Path
from ultralytics import YOLO
import torch
import shutil


def main():

    root = Path(__file__).resolve().parents[1]

    dataset = (
        root / "processed_dataset"
        / "SSDD_YOLO_v2" / "data.yaml"
    )

    if not dataset.exists():
        raise FileNotFoundError(dataset)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Starting full baseline training")

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(dataset),
        epochs=100,
        patience=20,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        optimizer="AdamW",
        lr0=0.001,
        seed=42,
        deterministic=True,
        amp=True,
        project=str(root / "results" / "training"),
        name="baseline_full",
        plots=True,
        save=True,
        val=True
    )

    best_model = (
        Path(model.trainer.save_dir)
        / "weights"
        / "best.pt"
    )

    model_folder = root / "models"
    model_folder.mkdir(exist_ok=True)

    destination = model_folder / "baseline_yolov8n.pt"

    shutil.copy2(best_model, destination)

    print("\nFULL BASELINE TRAINING COMPLETED")
    print("Best model saved at:", destination)


if __name__ == "__main__":
    main()
