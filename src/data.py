from __future__ import annotations

import os
from typing import Dict, List, Tuple
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader


def load_text_dataframe(text_csv_path: str, label_map: Dict[str, int]) -> pd.DataFrame:
    df = pd.read_csv(text_csv_path)
    if "label" in df.columns:
        # Robustly map string labels to ints; if already numeric, leave as-is
        if df["label"].dtype == object:
            df["label"] = df["label"].apply(lambda x: label_map.get(x, x))
        df["label"] = df["label"].astype(int)
    expected_cols = {"clean_text", "label", "filename"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in text CSV: {missing}")
    return df


def load_audio_npz(audio_npz_path: str):
    data = np.load(audio_npz_path, allow_pickle=True)
    features = data["features"]
    filenames = data["filenames"]
    labels = data.get("labels", None)
    return features, filenames, labels


def build_audio_map(filenames: List[str], features: np.ndarray, labels: List) -> Dict[str, Tuple[np.ndarray, int]]:
    audio_map: Dict[str, Tuple[np.ndarray, int]] = {}
    for fname, feat, lbl in zip(filenames, features, labels):
        key = fname.replace(".wav", "")
        audio_map[key] = (feat, lbl)
    return audio_map


def pad_or_truncate(a: np.ndarray, target_windows: int) -> np.ndarray:
    current_windows = a.shape[0]
    if current_windows < target_windows:
        pad = np.zeros((target_windows - current_windows, *a.shape[1:]))
        return np.vstack([a, pad])
    if current_windows > target_windows:
        return a[:target_windows]
    return a


def pad_audio_features(a: np.ndarray, max_windows: int) -> np.ndarray:
    windows, timesteps, feat_dim = a.shape
    if windows < max_windows:
        pad = np.zeros((max_windows - windows, timesteps, feat_dim))
        return np.vstack([a, pad])
    return a[:max_windows]


def align_modalities(
    text_df: pd.DataFrame,
    text_embeddings: np.ndarray,
    audio_map: Dict[str, Tuple[np.ndarray, int]],
    label_map: Dict[str, int],
    max_windows: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    aligned_text_embeddings: List[np.ndarray] = []
    aligned_audio_features: List[np.ndarray] = []
    aligned_labels: List[int] = []

    skipped = 0
    for i, fname in enumerate(text_df["filename"].tolist()):
        if fname in audio_map:
            audio_feat, lbl = audio_map[fname]
            if len(audio_feat.shape) == 3 and audio_feat.shape[0] > 0:
                aligned_text_embeddings.append(text_embeddings[i])
                aligned_audio_features.append(audio_feat)
                aligned_labels.append(lbl)
            else:
                skipped += 1
        else:
            skipped += 1

    if not aligned_audio_features:
        raise RuntimeError("No aligned samples between text and audio.")

    window_counts = [a.shape[0] for a in aligned_audio_features]
    median_windows = int(np.median(window_counts))

    aligned_audio_features = [pad_or_truncate(a, median_windows) for a in aligned_audio_features]
    aligned_audio_features = [pad_audio_features(a, max_windows) for a in aligned_audio_features]

    audio_tensor = torch.tensor(np.stack(aligned_audio_features), dtype=torch.float32)
    text_tensor = torch.tensor(np.stack(aligned_text_embeddings), dtype=torch.float32)
    labels_tensor = torch.tensor(np.array([label_map[l] if isinstance(l, str) else l for l in aligned_labels]), dtype=torch.long)

    return text_tensor, audio_tensor, labels_tensor


def make_dataloader(text_tensor: torch.Tensor, audio_tensor: torch.Tensor, label_tensor: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(text_tensor, audio_tensor, label_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4)


def create_synthetic_demo_data(data_dir: str, num_samples: int = 60, windows_range: Tuple[int, int] = (8, 16), timesteps: int = 93, feat_dim: int = 148) -> Tuple[str, str]:
    os.makedirs(data_dir, exist_ok=True)

    # Generate filenames and labels
    filenames = [f"demo_{i:04d}" for i in range(num_samples)]
    labels = [random.randint(0, 1) for _ in range(num_samples)]

    # Create synthetic text CSV
    clean_texts = [
        ("Patient conversation showing normal recall." if lbl == 0 else "Patient conversation with hesitations and word-finding pauses.")
        + f" Sample {i}."
        for i, lbl in enumerate(labels)
    ]
    text_csv_path = os.path.join(data_dir, "CHAT_full_clean_output.csv")
    pd.DataFrame({
        "clean_text": clean_texts,
        "label": labels,
        "filename": filenames,
    }).to_csv(text_csv_path, index=False)

    # Create synthetic audio features NPZ (variable windows per sample)
    feat_list = []
    for _ in range(num_samples):
        w = random.randint(*windows_range)
        feat_list.append(np.random.randn(w, timesteps, feat_dim).astype(np.float32))

    audio_npz_path = os.path.join(data_dir, "untitled3_Audio_extracted_features.npz")
    np.savez(
        audio_npz_path,
        features=np.array(feat_list, dtype=object),
        filenames=np.array([f + ".wav" for f in filenames], dtype=object),
        labels=np.array(labels, dtype=np.int64),
    )

    return text_csv_path, audio_npz_path


def ensure_data_files(text_csv_path: str, audio_npz_path: str) -> Tuple[str, str, bool]:
    """Ensure data files exist. If missing, generate synthetic demo data in the same directory.
    Returns (text_csv_path, audio_npz_path, created_synthetic)."""
    data_dir = os.path.dirname(text_csv_path) or "data"
    need_text = not os.path.exists(text_csv_path)
    need_audio = not os.path.exists(audio_npz_path)
    if need_text or need_audio:
        print("Data files not found. Generating synthetic demo data to proceed...")
        text_csv_path, audio_npz_path = create_synthetic_demo_data(data_dir)
        return text_csv_path, audio_npz_path, True
    return text_csv_path, audio_npz_path, False


def infer_audio_dims(features_array) -> Tuple[int, int]:
    """Infer (timesteps, feature_dim) from the first sample."""
    if isinstance(features_array, np.ndarray) and features_array.dtype == object:
        first = features_array[0]
    else:
        first = features_array[0]
    if first.ndim != 3:
        raise ValueError(f"Expected 3D audio features per sample, got shape: {first.shape}")
    _, timesteps, feat_dim = first.shape
    return timesteps, feat_dim



