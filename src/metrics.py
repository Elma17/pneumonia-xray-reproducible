"""Clinical-style evaluation metrics and plots.

Accuracy alone hides what matters clinically, so we also report:
  sensitivity (recall on pneumonia) - how many sick patients we catch
  specificity (recall on normal)    - how many healthy patients we clear
  AUC                               - threshold-free ranking quality
The test set is imbalanced (390 pneumonia vs 234 normal), which is
another reason not to trust accuracy alone.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true, prob_pos, threshold=0.5) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(prob_pos) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, prob_pos)) if len(set(y_true)) > 1 else float("nan"),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def plot_curves(history: dict, path: str):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(ep, history["train_loss"], label="train")
    ax[0].plot(ep, history["val_loss"], label="val")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(ep, history["val_auc"], label="val AUC")
    ax[1].plot(ep, history["val_acc"], label="val accuracy")
    ax[1].set(title="Validation", xlabel="epoch", ylim=(0.5, 1.0))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_and_roc(y_true, prob_pos, path: str, title=""):
    m = compute_metrics(y_true, prob_pos)
    cm = np.array(m["confusion_matrix"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    ax[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["normal", "pneumonia"],
              yticklabels=["normal", "pneumonia"], xlabel="predicted", ylabel="true",
              title="Confusion matrix (test)")

    fpr, tpr, _ = roc_curve(y_true, prob_pos)
    ax[1].plot(fpr, tpr, label=f"AUC = {m['auc']:.3f}")
    ax[1].plot([0, 1], [0, 1], "--", color="gray")
    ax[1].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC (test)")
    ax[1].legend(loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
