
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pandas.core.indexes.base as index_base
import pandas.core.indexes.range as index_range

from sklearn.model_selection import StratifiedGroupKFold


# Project settings
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data/LSWMD.pkl"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/wafer_splits.npz"

IMAGE_SIZE = 64
RANDOM_SEED = 42

CLASS_NAMES = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-full", "Random", "Scratch"
]


def extract_label(value):
    # Labels are stored as arrays, so extract the string inside
    values = np.asarray(value)

    if values.size == 0:
        return None

    return values.item()


def load_data():
    # Compatibility with the older pandas version used to save WM-811K
    sys.modules["pandas.indexes"] = pd.core.indexes
    sys.modules["pandas.indexes.base"] = index_base
    sys.modules["pandas.indexes.range"] = index_range

    with open(DATA_PATH, "rb") as file:
        data = pickle.load(file, encoding="latin1")

    print("Total wafers:", len(data))

    # Keep only the eight labelled defect classes
    data["label"] = data["failureType"].apply(extract_label)
    data = data[data["label"].isin(CLASS_NAMES)].copy()

    print("Labelled defect wafers:", len(data))
    print("\nClass distribution:")
    print(data["label"].value_counts())

    return data


def resize_images(wafer_maps):
    # Resize all wafer maps to 64x64 pixels
    # Nearest-neighbor interpolation preserves pixel values 0, 1 and 2
    images = []

    for wafer_map in wafer_maps:
        wafer_map = np.asarray(wafer_map, dtype=np.uint8)

        resized = cv2.resize(
            wafer_map,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        images.append(resized)

    return np.array(images, dtype=np.uint8)


def split_data(labels, lots):
    # Keep wafers from the same manufacturing lot in the same split

    # First, reserve approximately 20% for testing
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    train_val, test = next(
        splitter.split(np.zeros(len(labels)), labels, lots)
    )

    # Split the remaining data into training and validation
    # Final proportions are approximately 60% train, 20% val, 20% test
    splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    train, val = next(
        splitter.split(
            np.zeros(len(train_val)),
            labels[train_val],
            lots[train_val]
        )
    )

    train = train_val[train]
    val = train_val[val]

    return train, val, test


def main():
    # Load and resize the wafer maps
    data = load_data()
    images = resize_images(data["waferMap"])

    # Convert class names into integer labels (0 to 7)
    label_to_id = {}

    for i, name in enumerate(CLASS_NAMES):
        label_to_id[name] = i

    labels = data["label"].map(label_to_id).to_numpy()
    lots = data["lotName"].to_numpy()

    # Create shared splits for all ML experiments
    train, val, test = split_data(labels, lots)

    # Check that manufacturing lots do not overlap
    assert not (set(lots[train]) & set(lots[val]))
    assert not (set(lots[train]) & set(lots[test]))
    assert not (set(lots[val]) & set(lots[test]))

    # Check that all eight classes are present in each split
    for indices in [train, val, test]:
        assert len(np.unique(labels[indices])) == len(CLASS_NAMES)

    print("\nDataset splits:")
    print("Training:", len(train))
    print("Validation:", len(val))
    print("Testing:", len(test))

    # Save the processed images and labels
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_PATH,
        X_train=images[train],
        y_train=labels[train],
        X_val=images[val],
        y_val=labels[val],
        X_test=images[test],
        y_test=labels[test],
        class_names=np.array(CLASS_NAMES)
    )

    print("\nProcessed dataset saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
