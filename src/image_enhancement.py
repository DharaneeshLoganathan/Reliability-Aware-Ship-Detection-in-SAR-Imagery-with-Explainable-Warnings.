
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random


def lee_filter(image, size=5):

    img = image.astype(np.float32)

    local_mean = cv2.boxFilter(
        img, -1, (size, size)
    )

    local_square_mean = cv2.boxFilter(
        img ** 2, -1, (size, size)
    )

    local_variance = np.maximum(
        local_square_mean - local_mean ** 2,
        0
    )

    noise_variance = np.percentile(
        local_variance, 25
    )

    weights = np.maximum(
        local_variance - noise_variance,
        0
    ) / (local_variance + 1e-8)

    filtered = local_mean + weights * (
        img - local_mean
    )

    return np.clip(
        filtered, 0, 255
    ).astype(np.uint8)


def apply_clahe(image):

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(image)


def calculate_quality(image):

    img = image.astype(np.float32)

    brightness = float(np.mean(img))

    contrast = float(np.std(img))

    local_mean = cv2.blur(img, (5, 5))

    local_variation = float(
        np.mean(np.abs(img - local_mean))
    )

    laplacian_variance = float(
        cv2.Laplacian(
            img, cv2.CV_32F
        ).var()
    )

    return {
        "brightness": brightness,
        "contrast": contrast,
        "local_variation": local_variation,
        "laplacian_variance": laplacian_variance
    }


def generate_variants(image):

    lee = lee_filter(image)

    clahe = apply_clahe(image)

    combined = apply_clahe(lee)

    return {
        "Original": image,
        "Lee Filter": lee,
        "CLAHE": clahe,
        "Lee + CLAHE": combined
    }


def main():

    root = Path(__file__).resolve().parents[1]

    source = (
        root / "processed_dataset"
        / "SSDD_YOLO_v2"
        / "images" / "val"
    )

    output = (
        root / "results"
        / "image_enhancement"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    images = sorted(source.glob("*.jpg"))

    if not images:
        raise RuntimeError("No validation images found")

    selected = random.Random(42).sample(
        images,
        min(10, len(images))
    )

    for path in selected:

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(f"Cannot read {path}")

        variants = generate_variants(image)

        fig, axes = plt.subplots(
            1, 4,
            figsize=(16, 5)
        )

        for ax, (name, variant) in zip(
            axes, variants.items()
        ):

            ax.imshow(
                variant,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            ax.set_title(name)
            ax.axis("off")

            quality = calculate_quality(variant)

            print(
                path.name,
                name,
                quality
            )

        plt.tight_layout()

        plt.savefig(
            output / f"{path.stem}_comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("\nIMAGE ENHANCEMENT COMPLETED")
    print("Results saved to:", output)


if __name__ == "__main__":
    main()
