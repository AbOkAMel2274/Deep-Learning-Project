"""Member 5 - Final evaluation on the TEST split.

Run from the project root (after train.py produced metal_cnn.pt):

    python evaluate.py

Positive class = defect (label 1), so Recall / False Negatives are about defects
that the model missed (the costly error in a quality-control setting).

Outputs (in outputs/):
    test_metrics.json         all numbers
    confusion_matrix.png      confusion matrix (counts + row-normalised %)
    roc_curve.png             ROC curve + AUC
    pr_curve.png              Precision-Recall curve + AP
    misclassified_samples.png a grid of false negatives / false positives
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from data_loader import CLASS_NAMES, OUTPUT_DIR, denormalize, get_loaders
from model import MetalCNN

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "metal_cnn.pt"
DEFECT = CLASS_NAMES.index("defect")   # positive class = 1
N_SAMPLES_PER_TYPE = 8                 # misclassified images to show per error type


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_all(model, loader, device):
    """Return (y_true, y_pred, p_defect, images_for_errors_lookup=None)."""
    model.eval()
    y_true, y_pred, p_defect = [], [], []
    for images, labels in loader:
        logits = model(images.to(device))
        probs = torch.softmax(logits, dim=1)
        y_pred.extend(probs.argmax(dim=1).cpu().tolist())
        p_defect.extend(probs[:, DEFECT].cpu().tolist())
        y_true.extend(labels.tolist())
    return np.array(y_true), np.array(y_pred), np.array(p_defect)


def plot_confusion_matrix(cm, save_path):
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Test)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_pct[i, j] > 50 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                    ha="center", va="center", color=color, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc(y_true, p_defect, auc, save_path):
    fpr, tpr, _ = roc_curve(y_true, p_defect)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, label=f"MetalCNN (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve (Test)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_pr(y_true, p_defect, ap, save_path):
    prec, rec, _ = precision_recall_curve(y_true, p_defect)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(rec, prec, label=f"MetalCNN (AP = {ap:.4f})")
    ax.set_xlabel("Recall (defect)")
    ax.set_ylabel("Precision (defect)")
    ax.set_title("Precision-Recall Curve (Test)")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_misclassified(test_ds, y_true, y_pred, p_defect, save_path):
    """Grid of false negatives (missed defects) and false positives (false alarms)."""
    fn_idx = np.where((y_true == DEFECT) & (y_pred != DEFECT))[0]
    fp_idx = np.where((y_true != DEFECT) & (y_pred == DEFECT))[0]
    # show the most confident mistakes first
    fn_idx = fn_idx[np.argsort(p_defect[fn_idx])][:N_SAMPLES_PER_TYPE]
    fp_idx = fp_idx[np.argsort(-p_defect[fp_idx])][:N_SAMPLES_PER_TYPE]

    rows = [("False Negatives (defect missed)", fn_idx),
            ("False Positives (false alarm)", fp_idx)]
    fig, axes = plt.subplots(2, N_SAMPLES_PER_TYPE, figsize=(2.2 * N_SAMPLES_PER_TYPE, 5.4))
    for r, (title, idxs) in enumerate(rows):
        for c in range(N_SAMPLES_PER_TYPE):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(idxs):
                i = int(idxs[c])
                img, _ = test_ds[i]
                ax.imshow(denormalize(img).permute(1, 2, 0).numpy())
                ax.set_title(f"P(defect)={p_defect[i]:.2f}", fontsize=8)
            if c == 0:
                ax.text(0, 1.25, title, transform=ax.transAxes, fontsize=11,
                        fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    device = get_device()
    print(f"Using device: {device}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"{MODEL_PATH.name} not found. Run train.py first.")

    _, _, test_loader = get_loaders(num_workers=0)
    test_ds = test_loader.dataset
    print(f"Test samples: {len(test_ds)} | {test_ds.class_counts()}")

    model = MetalCNN(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    y_true, y_pred, p_defect = predict_all(model, test_loader, device)

    # ---- metrics (positive class = defect) ----
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    metrics = {
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_defect": float(precision_score(y_true, y_pred, pos_label=DEFECT, zero_division=0)),
        "recall_defect": float(recall_score(y_true, y_pred, pos_label=DEFECT, zero_division=0)),
        "f1_defect": float(f1_score(y_true, y_pred, pos_label=DEFECT, zero_division=0)),
        "specificity_no_defect": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p_defect)),
        "average_precision": float(average_precision_score(y_true, p_defect)),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }

    print("\n" + "=" * 60 + "\nTEST RESULTS\n" + "=" * 60)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))
    print(f"Confusion matrix  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"Accuracy          : {metrics['accuracy']:.4f}")
    print(f"Recall (defect)   : {metrics['recall_defect']:.4f}   <- missed defects = {fn}")
    print(f"Precision (defect): {metrics['precision_defect']:.4f}")
    print(f"F1 (defect)       : {metrics['f1_defect']:.4f}")
    print(f"ROC-AUC           : {metrics['roc_auc']:.4f}")
    print(f"Avg Precision     : {metrics['average_precision']:.4f}")

    # ---- save everything ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    plot_confusion_matrix(cm, OUTPUT_DIR / "confusion_matrix.png")
    plot_roc(y_true, p_defect, metrics["roc_auc"], OUTPUT_DIR / "roc_curve.png")
    plot_pr(y_true, p_defect, metrics["average_precision"], OUTPUT_DIR / "pr_curve.png")
    plot_misclassified(test_ds, y_true, y_pred, p_defect, OUTPUT_DIR / "misclassified_samples.png")
    print(f"\nSaved metrics and figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
