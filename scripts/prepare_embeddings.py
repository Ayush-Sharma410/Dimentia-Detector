import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import torch

from src.config import load_config
from src.data import load_text_dataframe, ensure_data_files
from src.embeddings import generate_fold_safe_embeddings


def main() -> None:
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml"))

    text_csv, audio_npz, created = ensure_data_files(cfg.data.text_csv, cfg.data.audio_npz)
    if created:
        # Update paths if synthetic data was created
        cfg.data.text_csv = text_csv
        cfg.data.audio_npz = audio_npz
        # Speed up for demo
        cfg.text_model.folds = 2
        cfg.text_model.epochs = 1
        cfg.text_model.batch_size = 8

    df = load_text_dataframe(cfg.data.text_csv, cfg.data.label_map)
    texts = df["clean_text"].astype(str).values
    labels = df["label"].astype(int).values

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embs = generate_fold_safe_embeddings(
        texts=texts,
        labels=labels,
        model_name=cfg.text_model.model_name,
        max_length=cfg.text_model.max_length,
        folds=cfg.text_model.folds,
        epochs=cfg.text_model.epochs,
        batch_size=cfg.text_model.batch_size,
        device=device,
    )

    out_path = os.path.join(cfg.project.output_dir, "text_embeddings.npy")
    np.save(out_path, embs)
    print(f"Saved embeddings to {out_path}")


if __name__ == "__main__":
    main()


