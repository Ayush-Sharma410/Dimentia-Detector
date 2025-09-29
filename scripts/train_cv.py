import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import os
import numpy as np
import torch

from src.config import load_config
from src.data import (
    load_text_dataframe,
    load_audio_npz,
    build_audio_map,
    align_modalities,
    ensure_data_files,
    infer_audio_dims,
)
from src.embeddings import generate_fold_safe_embeddings
from src.train import run_cross_validation


def main() -> None:
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure or synthesize data
    text_csv, audio_npz, created = ensure_data_files(cfg.data.text_csv, cfg.data.audio_npz)
    if created:
        cfg.data.text_csv = text_csv
        cfg.data.audio_npz = audio_npz
        # Speed up for demo
        cfg.text_model.folds = 2
        cfg.text_model.epochs = 1
        cfg.text_model.batch_size = 8
        cfg.train.epochs = 5
        cfg.train.patience = 2

    # Load data
    text_df = load_text_dataframe(cfg.data.text_csv, cfg.data.label_map)
    audio_features, audio_filenames, audio_labels = load_audio_npz(cfg.data.audio_npz)
    a_map = build_audio_map(audio_filenames.tolist(), audio_features, audio_labels.tolist())

    # Load or build embeddings
    emb_path = os.path.join(cfg.project.output_dir, "text_embeddings.npy")
    if os.path.exists(emb_path):
        text_embs = np.load(emb_path)
        print(f"Loaded embeddings from {emb_path}")
    else:
        print("Embeddings not found. Generating...")
        texts = text_df["clean_text"].astype(str).values
        labels = text_df["label"].astype(int).values
        text_embs = generate_fold_safe_embeddings(
            texts=texts,
            labels=labels,
            model_name=cfg.text_model.model_name,
            max_length=cfg.text_model.max_length,
            folds=cfg.text_model.folds,
            epochs=cfg.text_model.epochs,
            batch_size=cfg.text_model.batch_size,
            device=device,
        )

    # Infer audio dims automatically if config placeholders don't match
    try:
        tsteps, fdim = infer_audio_dims(audio_features)
        cfg.fusion_model.audio_timesteps = tsteps
        cfg.fusion_model.audio_dim = fdim
    except Exception as e:
        print(f"Warning: could not infer audio dims automatically: {e}")

    # Align modalities
    text_t, audio_t, labels_t = align_modalities(
        text_df=text_df,
        text_embeddings=text_embs,
        audio_map=a_map,
        label_map=cfg.data.label_map,
        max_windows=cfg.data.max_windows,
    )

    # Run CV
    results = run_cross_validation(
        text_tensor=text_t,
        audio_tensor=audio_t,
        label_tensor=labels_t,
        fusion_params={
            "text_dim": cfg.fusion_model.text_dim,
            "audio_dim": cfg.fusion_model.audio_dim,
            "audio_timesteps": cfg.fusion_model.audio_timesteps,
            "hidden_dim": cfg.fusion_model.hidden_dim,
            "lstm_hidden_dim": cfg.fusion_model.lstm_hidden_dim,
            "num_classes": cfg.fusion_model.num_classes,
            "attn_heads": cfg.fusion_model.attn_heads,
        },
        train_params={
            "epochs": cfg.train.epochs,
            "patience": cfg.train.patience,
            "batch_size": cfg.train.batch_size,
            "lr": cfg.train.lr,
            "weight_decay": cfg.train.weight_decay,
            "label_smoothing": cfg.train.label_smoothing,
        },
        output_dir=cfg.project.output_dir,
        device=device,
        folds=cfg.text_model.folds,
    )

    print(results)


if __name__ == "__main__":
    main()


