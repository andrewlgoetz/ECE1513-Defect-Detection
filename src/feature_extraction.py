from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


# Project settings
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/processed/wafer_splits.npz"
PIXEL_OUTPUT_PATH = PROJECT_ROOT / "data/processed/pixel_features.npz"
CNN_OUTPUT_PATH = PROJECT_ROOT / "data/processed/cnn_features.npz"

BATCH_SIZE = 32


def extract_pixel_features(images):
    # Flatten each 64x64 wafer map into a vector of 4096 pixel values.
    features = images.reshape(len(images), -1).astype(np.float32)
    return features / 2.0


def extract_cnn_features(images, model, device):
    features = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE]
        batch = torch.from_numpy(batch).float().to(device) / 2.0

        # Repeat grayscale into three channels and keep the entire wafer visible.
        batch = batch.unsqueeze(1).repeat(1, 3, 1, 1)
        batch = F.interpolate(batch, size=(224, 224), mode="nearest")

        # Use the normalization expected by pretrained ResNet-18.
        batch = (batch - mean) / std

        with torch.no_grad():
            output = model(batch)

        features.append(output.cpu().numpy())

    return np.concatenate(features)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    # Remove the classifier so ResNet-18 outputs 512 features per image.
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model = model.to(device)
    model.requires_grad_(False)
    model.eval()

    # Both representations use the same samples, labels, and row order.
    with np.load(DATA_PATH, allow_pickle=False) as data:
        pixel_results = {"class_names": data["class_names"]}
        cnn_results = {"class_names": data["class_names"]}

        for split in ["train", "val", "test"]:
            images = data[f"X_{split}"]
            labels = data[f"y_{split}"]
            pixel_results[f"X_{split}"] = extract_pixel_features(images)
            pixel_results[f"y_{split}"] = labels

            print(f"Extracting CNN features for {split}: {len(images)} images")
            cnn_results[f"X_{split}"] = extract_cnn_features(images, model, device)
            cnn_results[f"y_{split}"] = labels

    # Scaling and PCA that learn from data belong in the training experiments.
    CNN_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PIXEL_OUTPUT_PATH, **pixel_results)
    np.savez_compressed(CNN_OUTPUT_PATH, **cnn_results)
    print("Saved pixel features to:", PIXEL_OUTPUT_PATH)
    print("Saved CNN features to:", CNN_OUTPUT_PATH)


if __name__ == "__main__":
    main()
