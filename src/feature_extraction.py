from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


# Project settings
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/processed/wafer_splits.npz"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/cnn_features.npz"

BATCH_SIZE = 32


def extract_pixel_features(images):
    # Flatten each 64x64 wafer map into a vector of 4096 pixel values.
    features = images.reshape(len(images), -1).astype(np.float32)
    return features / 2.0


def extract_cnn_features(images, model, device):
    features = []

    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE]
        batch = torch.from_numpy(batch).float().to(device) / 2.0

        # ResNet expects 3-channel images. Resize to 224x224 as well.
        batch = batch.unsqueeze(1).repeat(1, 3, 1, 1)
        batch = F.interpolate(batch, size=(224, 224), mode="nearest")

        # Use the normalization expected by pretrained ResNet-18.
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        batch = (batch - mean) / std

        with torch.no_grad():
            output = model(batch)

        features.append(output.cpu().numpy())

    return np.concatenate(features)


def main():
    # Load the same train/validation/test splits used for all experiments.
    data = np.load(DATA_PATH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    # Remove the classifier so ResNet-18 outputs 512 features per image.
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model = model.to(device)
    model.eval()

    results = {}

    for split in ["train", "val", "test"]:
        images = data[f"X_{split}"]
        print(f"Extracting CNN features for {split}: {len(images)} images")
        results[f"X_{split}"] = extract_cnn_features(images, model, device)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_PATH, **results)
    print("Saved CNN features to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
