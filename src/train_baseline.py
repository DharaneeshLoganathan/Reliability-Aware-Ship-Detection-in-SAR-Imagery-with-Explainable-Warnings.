
from pathlib import Path
from ultralytics import YOLO
import torch

def main():

    root = Path(__file__).resolve().parents[1]

    dataset = (
        root / "processed_dataset"
        / "SSDD_YOLO_v2" / "data.yaml"
    )

    if not dataset.exists():
        raise FileNotFoundError(dataset)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(dataset),
        epochs=2,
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
        name="baseline_trial",
        plots=True,
        save=True,
        val=True
    )

    print("\nTRIAL TRAINING COMPLETED")

if __name__ == "__main__":
    main()
