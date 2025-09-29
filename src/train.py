from __future__ import annotations

import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve
import json
import csv
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from .model import AttentionFusionBiLSTM


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Tuple[float, float, float, float]:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return acc, prec, rec, f1


def prepare_loader(text_t: torch.Tensor, audio_t: torch.Tensor, label_t: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(text_t, audio_t, label_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=4)


def train_one_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    patience: int,
    out_prefix: str,
) -> Tuple[float, float, float, float, float]:
    model.to(device)

    train_losses: List[float] = []
    val_losses: List[float] = []
    train_accs: List[float] = []
    val_accs: List[float] = []
    val_aucs: List[float] = []

    best_epoch_metrics = []
    best_f1 = 0.0
    best_epoch = 0
    patience_counter = 0

    # Learning-rate scheduler (ReduceLROnPlateau)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for text_b, audio_b, label_b in train_loader:
            text_b = text_b.to(device)
            audio_b = audio_b.to(device)
            label_b = label_b.to(device)

            optimizer.zero_grad()
            logits = model(text_b, audio_b)
            loss = criterion(logits, label_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(label_b.detach().cpu().numpy())

        train_acc, _, _, _ = compute_metrics(all_labels, all_preds)
        train_losses.append(total_loss / max(len(train_loader), 1))
        train_accs.append(train_acc)

        model.eval()
        val_preds, val_labels = [], []
        val_loss = 0.0
        val_probs = []

        with torch.no_grad():
            for text_b, audio_b, label_b in val_loader:
                text_b = text_b.to(device)
                audio_b = audio_b.to(device)
                label_b = label_b.to(device)
                logits = model(text_b, audio_b)
                loss = criterion(logits, label_b)
                val_loss += loss.item()
                probs = torch.softmax(logits, dim=1)
                val_probs.extend(probs.cpu().numpy())
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                val_labels.extend(label_b.cpu().numpy())

        val_acc, val_prec, val_rec, val_f1 = compute_metrics(val_labels, val_preds)
        avg_val_loss = val_loss / max(len(val_loader), 1)
        val_losses.append(avg_val_loss)
        val_accs.append(val_acc)

        try:
            val_probs_arr = np.vstack(val_probs)
            epoch_auc = roc_auc_score(val_labels, val_probs_arr[:, 1])
        except Exception:
            epoch_auc = 0.0
        val_aucs.append(epoch_auc)

        print(
            f"Epoch {epoch+1}/{epochs} | Train Loss: {train_losses[-1]:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val AUC: {epoch_auc:.4f}"
        )

        best_epoch_metrics.append(
            {
                "epoch": epoch,
                "f1": val_f1,
                "acc": val_acc,
                "prec": val_prec,
                "rec": val_rec,
                "auc": epoch_auc,
                "val_preds": val_preds,
                "val_labels": val_labels,
                "val_probs": val_probs,
            }
        )

        # Step scheduler
        scheduler.step(avg_val_loss)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    best = best_epoch_metrics[best_epoch]
    print(
        f"Best epoch: {best_epoch+1} | Val Acc: {best['acc']:.4f} | Val Prec: {best['prec']:.4f} | "
        f"Val Rec: {best['rec']:.4f} | Val F1: {best['f1']:.4f} | Val AUC: {best['auc']:.4f}"
    )

    # Visualizations
    plt.figure(figsize=(20, 12))
    plt.subplot(2, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend(); plt.title("Loss")

    plt.subplot(2, 2, 2)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.legend(); plt.title("Accuracy")

    plt.subplot(2, 2, 3)
    cm = confusion_matrix(best["val_labels"], best["val_preds"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Control", "Dementia"], yticklabels=["Control", "Dementia"]) 
    plt.title("Confusion Matrix")

    plt.subplot(2, 2, 4)
    probs_arr = np.vstack(best["val_probs"]) if len(best["val_probs"]) else np.zeros((1, 2))
    try:
        fpr, tpr, _ = roc_curve(best["val_labels"], probs_arr[:, 1])
        rauc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"ROC (AUC={rauc:.2f})")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    except Exception:
        plt.plot([0, 1], [0, 1], linestyle="--")
    plt.legend(); plt.title("ROC")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_metrics.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Precision-Recall curve
    try:
        precisions, recalls, _ = precision_recall_curve(best["val_labels"], probs_arr[:, 1])
        ap = np.trapz(recalls, precisions)
        plt.figure(figsize=(6, 4))
        plt.step(recalls, precisions, where="post", label=f"PR (area={ap:.2f})")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"{out_prefix}_pr_curve.png", dpi=200, bbox_inches="tight")
        plt.close()
    except Exception:
        pass

    # Calibration
    try:
        prob_true, prob_pred = calibration_curve(best["val_labels"], probs_arr[:, 1], n_bins=10, strategy="uniform")
        plt.figure(figsize=(6, 4))
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.plot(prob_pred, prob_true, marker="o")
        plt.xlabel("Mean Predicted Probability"); plt.ylabel("Fraction of Positives")
        plt.title("Calibration Curve")
        plt.tight_layout(); plt.savefig(f"{out_prefix}_calibration.png", dpi=200, bbox_inches="tight")
        plt.close()
    except Exception:
        pass

    # Score histograms per class
    try:
        plt.figure(figsize=(6, 4))
        p = probs_arr[:, 1]
        y = np.array(best["val_labels"])
        plt.hist(p[y == 0], bins=20, alpha=0.6, label="Control")
        plt.hist(p[y == 1], bins=20, alpha=0.6, label="Dementia")
        plt.xlabel("Predicted probability of Dementia")
        plt.ylabel("Count")
        plt.title("Score Distributions")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"{out_prefix}_score_hist.png", dpi=200, bbox_inches="tight")
        plt.close()
    except Exception:
        pass

    # AUC per epoch
    plt.figure(figsize=(6, 4))
    plt.plot(val_aucs, label="Val AUC", color="green")
    plt.ylim(0.0, 1.05); plt.legend(); plt.title("AUC per Epoch")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_auc_per_epoch.png", dpi=200, bbox_inches="tight")
    plt.close()

    return best["acc"], best["prec"], best["rec"], best["f1"], best["auc"]


def run_cross_validation(
    text_tensor: torch.Tensor,
    audio_tensor: torch.Tensor,
    label_tensor: torch.Tensor,
    fusion_params: dict,
    train_params: dict,
    output_dir: str,
    device: torch.device,
    folds: int = 5,
) -> dict:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    all_acc, all_prec, all_rec, all_f1, all_auc = [], [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(text_tensor, label_tensor)):
        print(f"\n=== Fold {fold+1}/{folds} ===")
        tr_y = label_tensor[tr_idx].numpy()
        class_counts = np.bincount(tr_y)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

        train_loader = prepare_loader(text_tensor[tr_idx], audio_tensor[tr_idx], label_tensor[tr_idx], batch_size=train_params["batch_size"], shuffle=True)
        val_loader = prepare_loader(text_tensor[va_idx], audio_tensor[va_idx], label_tensor[va_idx], batch_size=train_params["batch_size"], shuffle=False)

        model = AttentionFusionBiLSTM(
            text_dim=fusion_params["text_dim"],
            audio_dim=fusion_params["audio_dim"],
            audio_timesteps=fusion_params["audio_timesteps"],
            hidden_dim=fusion_params["hidden_dim"],
            lstm_hidden_dim=fusion_params["lstm_hidden_dim"],
            num_classes=fusion_params["num_classes"],
            attn_heads=fusion_params["attn_heads"],
            dropout_text=fusion_params.get("dropout_text", 0.1),
            dropout_audio=fusion_params.get("dropout_audio", 0.1),
            embedding_noise=fusion_params.get("embedding_noise", 0.0),
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=train_params["lr"], weight_decay=train_params["weight_decay"])
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=train_params["label_smoothing"]) 

        out_prefix = os.path.join(output_dir, f"fold_{fold+1}")
        acc, prec, rec, f1, auc_val = train_one_fold(
            model,
            train_loader,
            val_loader,
            optimizer,
            criterion,
            device,
            epochs=train_params["epochs"],
            patience=train_params["patience"],
            out_prefix=out_prefix,
        )

        all_acc.append(acc); all_prec.append(prec); all_rec.append(rec); all_f1.append(f1); all_auc.append(auc_val)

    results = {
        "accuracy": (float(np.mean(all_acc)), float(np.std(all_acc))),
        "precision": (float(np.mean(all_prec)), float(np.std(all_prec))),
        "recall": (float(np.mean(all_rec)), float(np.std(all_rec))),
        "f1": (float(np.mean(all_f1)), float(np.std(all_f1))),
        "auc": (float(np.mean(all_auc)), float(np.std(all_auc))),
    }

    print("\n=== Final Evaluation ===")
    for k, (m, s) in results.items():
        print(f"Average {k.title()}: {m:.4f} ± {s:.4f}")

    np.save(os.path.join(output_dir, "cv_metrics.npy"), results)

    # State-of-the-art style summary visualizations across folds (if probs captured)
    try:
        # Combine best fold preds for PR/ROC and calibration where available
        # Note: For simplicity, reusing last computed 'best' from the final fold plots is avoided;
        # users can extend to aggregate per-fold stored artifacts if needed.
        pass
    except Exception:
        pass
    return results


