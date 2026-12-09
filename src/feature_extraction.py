from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# Project settings
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/processed/wafer_splits.npz"
PIXEL_OUTPUT_PATH = PROJECT_ROOT / "data/processed/pixel_features.npz"
CNN_OUTPUT_PATH = PROJECT_ROOT / "data/processed/cnn_features.npz"
CNN_MODEL_PATH = PROJECT_ROOT / "data/processed/wafer_cnn.pt"

BATCH_SIZE = 32
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
LEARNING_RATE = 0.001


def extract_pixel_features(images):
    # Flatten each 64x64 wafer map into a vector of 4096 pixel values.
    features = images.reshape(len(images), -1).astype(np.float32)
    return features / 2.0


class WaferCNN(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def encode(self, x):
        return self.features(x).flatten(1)

    def forward(self, x):
        return self.classifier(self.encode(x))


def make_loader(images, labels, shuffle):
    inputs = torch.from_numpy(images.astype(np.float32)).unsqueeze(1) / 2.0
    targets = torch.from_numpy(labels.astype(np.int64))
    dataset = TensorDataset(inputs, targets)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def train_cnn(model, train_images, train_labels, val_images, val_labels, device):
    train_loader = make_loader(train_images, train_labels, shuffle=True)
    val_loader = make_loader(val_images, val_labels, shuffle=False)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(inputs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                loss = loss_function(model(inputs), labels)
                val_loss += loss.item() * len(labels)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        print(
            f"Epoch {epoch + 1}/{MAX_EPOCHS}: "
            f"train loss {train_loss:.4f}, validation loss {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print("Early stopping.")
                break

    if best_state is None:
        raise RuntimeError("CNN training did not produce a best model checkpoint.")

    model.load_state_dict(best_state)
    return best_state


def extract_cnn_features(images, model, device):
    features = []
    model.eval()

    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE].astype(np.float32)
        batch = torch.from_numpy(batch).unsqueeze(1).to(device) / 2.0

        with torch.no_grad():
            output = model.encode(batch)

        features.append(output.cpu().numpy())

    return np.concatenate(features)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)

    # Both representations use the same samples, labels, and row order.
    with np.load(DATA_PATH, allow_pickle=False) as data:
        pixel_results = {"class_names": data["class_names"]}
        cnn_results = {"class_names": data["class_names"]}

        model = WaferCNN(num_classes=len(data["class_names"])).to(device)
        best_state = train_cnn(
            model,
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            device,
        )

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
    torch.save(best_state, CNN_MODEL_PATH)
    np.savez_compressed(PIXEL_OUTPUT_PATH, **pixel_results)
    np.savez_compressed(CNN_OUTPUT_PATH, **cnn_results)
    print("Saved pixel features to:", PIXEL_OUTPUT_PATH)
    print("Saved CNN features to:", CNN_OUTPUT_PATH)
    print("Saved trained CNN to:", CNN_MODEL_PATH)


if __name__ == "__main__":
    main()
