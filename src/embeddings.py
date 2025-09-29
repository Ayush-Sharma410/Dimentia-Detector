from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


def _generate_fold_safe_embeddings_hf(
    texts: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    max_length: int,
    folds: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    all_embeddings = np.zeros((len(texts), 768), dtype=np.float32)

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        # Prepare datasets per fold
        train_df = {"clean_text": texts[train_idx], "label": labels[train_idx]}
        val_df = {"clean_text": texts[val_idx], "label": labels[val_idx]}

        def tokenize(batch):
            return tokenizer(batch["clean_text"], padding="max_length", truncation=True, max_length=max_length)

        train_dataset = Dataset.from_dict(train_df).map(tokenize, batched=True)
        val_dataset = Dataset.from_dict(val_df).map(tokenize, batched=True)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        training_args = TrainingArguments(
            output_dir=f"./deberta_fold_{fold}",
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            logging_strategy="steps",
            logging_steps=10,
            report_to="none",
            disable_tqdm=False,
        )
        trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, tokenizer=tokenizer)
        trainer.train()

        encoder = trainer.model.deberta.eval().to(device)

        def get_embedding(text: str) -> np.ndarray:
            tokens = tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=max_length).to(device)
            with torch.no_grad():
                output = encoder(**tokens)
            return output.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()

        train_embeddings = np.stack([get_embedding(t) for t in texts[train_idx]])
        val_embeddings = np.stack([get_embedding(t) for t in texts[val_idx]])
        all_embeddings[train_idx] = train_embeddings
        all_embeddings[val_idx] = val_embeddings

    return all_embeddings


def _generate_fold_safe_embeddings_tfidf(
    texts: np.ndarray,
    labels: np.ndarray,
    dim: int = 768,
    folds: int = 5,
) -> np.ndarray:
    """Offline fallback using TF-IDF + SVD per fold (fit on train only)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    all_embeddings = np.zeros((len(texts), dim), dtype=np.float32)

    for _, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2))
        X_train_tfidf = vec.fit_transform(texts[train_idx])
        n_feats = X_train_tfidf.shape[1]
        max_by_samples = max(2, min(X_train_tfidf.shape[0] - 1, n_feats - 1))
        n_comp = max(2, min(dim, max_by_samples))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        X_train = svd.fit_transform(X_train_tfidf)
        X_val = svd.transform(vec.transform(texts[val_idx]))

        # Insert into fixed-dim buffer (pad with zeros when reduced dim < target)
        out_dim = X_train.shape[1]
        all_embeddings[train_idx, :out_dim] = X_train.astype(np.float32)
        all_embeddings[val_idx, :out_dim] = X_val.astype(np.float32)

    return all_embeddings


def generate_fold_safe_embeddings(
    texts: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    max_length: int,
    folds: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Try HF embeddings first; if it fails, fall back to TF-IDF + SVD offline."""
    try:
        return _generate_fold_safe_embeddings_hf(
            texts, labels, model_name, max_length, folds, epochs, batch_size, device
        )
    except Exception as e:
        print(f"HF embeddings failed ({e}). Falling back to TF-IDF + SVD embeddings.")
        return _generate_fold_safe_embeddings_tfidf(texts, labels, dim=768, folds=folds)



