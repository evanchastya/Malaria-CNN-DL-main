"""Build report figures and the results tables from results/*.json.

Usage: python src/make_figures.py
Writes results/figures/*.png and results/results_table.csv.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import build, predict  # noqa: E402

FIG = ROOT / "results" / "figures"
ORDER = ["baseline", "e1_cnn_lr3e-4", "e2_resnet50", "e3_mobilenetv3", "e4_effb0", "e5_backbone_lr3e-5",
         "e6_bs64", "e7_sgd"]
LABEL = {"baseline": "Baseline: Custom CNN (lr 1e-3)", "e1_cnn_lr3e-4": "E1: Custom CNN, lr 3e-4",
         "e2_resnet50": "E2: ResNet50", "e3_mobilenetv3": "E3: MobileNetV3-Large", "e4_effb0": "E4: EfficientNet-B0",
         "e5_backbone_lr3e-5": "E5: backbone lr 3e-5", "e6_bs64": "E6: batch 64", "e7_sgd": "E7: SGD"}
NAVY, ORANGE = "#1f3b5c", "#e8704a"


def load():
    runs = {}
    for n in ORDER:
        p = ROOT / "results" / f"{n}.json"
        if p.exists():
            runs[n] = json.loads(p.read_text())
    return runs


def table(runs):
    rows = []
    for n, r in runs.items():
        t = r["test"]
        rows.append({"run": LABEL[n], "accuracy": t["accuracy"], "precision": t["precision"], "recall": t["recall"],
                     "f1": t["f1"], "roc_auc": t["roc_auc"], "val_auc": r["val"]["roc_auc"],
                     "val_loss": r["val"]["loss"], "params_M": r["params_total"] / 1e6,
                     "trainable_M": r["params_trainable_stage2"] / 1e6, "size_MB": r["size_mb"],
                     "train_min": r["train_time_s"] / 60, "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                     "cpu_ms": r["cpu_latency_ms"]})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "results_table.csv", index=False, float_format="%.4f")
    return df


def class_distribution():
    s = json.loads((ROOT / "results" / "data_summary.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    names = ["train", "val", "test"]
    for i, (cls, col) in enumerate([("Parasitized", ORANGE), ("Uninfected", NAVY)]):
        vals = [s["splits"][n][cls] for n in names]
        bars = ax[0].bar(np.arange(3) + (i - 0.5) * 0.38, vals, 0.38, label=cls, color=col)
        ax[0].bar_label(bars, fontsize=8)
    ax[0].set_xticks(range(3), names); ax[0].set_title("Images per split and class", fontsize=10); ax[0].legend(fontsize=8)
    pts = [s["splits"][n]["patients"] for n in names]
    bars = ax[1].bar(names, pts, color="#5a8fa8"); ax[1].bar_label(bars, fontsize=8)
    ax[1].set_title("Patients (slides) per split", fontsize=10)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "class_distribution.png", dpi=200); plt.close(fig)


def curves(runs):
    for n, r in runs.items():
        h = pd.DataFrame(r["history"])
        fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
        ax[0].plot(h.epoch, h.train_loss, color=NAVY, label="train"); ax[0].plot(h.epoch, h.val_loss, color=ORANGE, label="validation")
        ax[1].plot(h.epoch, h.train_acc, color=NAVY, label="train acc"); ax[1].plot(h.epoch, h.val_acc, color=ORANGE, label="val acc")
        ax[1].plot(h.epoch, h.val_auc, color=ORANGE, ls="--", label="val ROC-AUC")
        for a, t in zip(ax, ["loss", "accuracy / ROC-AUC"]):
            a.axvline(r["best_epoch"], color="grey", ls=":", lw=1)
            if r["config"]["frozen_epochs"]:
                a.axvspan(0.5, r["config"]["frozen_epochs"] + 0.5, color="grey", alpha=0.08)
            a.set_xlabel("epoch"); a.set_ylabel(t); a.legend(fontsize=7); a.spines[["top", "right"]].set_visible(False)
            a.set_xticks(h.epoch)
        ax[0].set_title(f"{LABEL[n]} - loss (dotted = selected epoch)", fontsize=9)
        ax[1].set_title("accuracy and ROC-AUC (shaded = frozen backbone)" if r["config"]["frozen_epochs"]
                        else "accuracy and ROC-AUC", fontsize=9)
        fig.tight_layout(); fig.savefig(FIG / f"curves_{n}.png", dpi=200); plt.close(fig)


def confusions(runs):
    cols = 3
    rows_ = -(-len(runs) // cols)
    fig, axes = plt.subplots(rows_, cols, figsize=(8.4, 3.0 * rows_))
    for a in axes.flat[len(runs):]:
        a.axis("off")
    for a, (n, r) in zip(axes.flat, runs.items()):
        cm = np.array(r["test"]["confusion"])
        a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks([0, 1], ["Uninf.", "Paras."]); a.set_yticks([0, 1], ["Uninf.", "Paras."])
        a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(LABEL[n].split(":")[0] + ":\n" + LABEL[n].split(": ")[1], fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrices.png", dpi=200); plt.close(fig)


def tradeoff(df):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.scatter(df.cpu_ms, df.roc_auc, s=df.params_M * 12 + 30, color=NAVY, alpha=0.75)
    for _, r in df.iterrows():
        ax.annotate(r.run.split(":")[0], (r.cpu_ms, r.roc_auc), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("CPU latency (ms / image, batch 1)"); ax.set_ylabel("test ROC-AUC")
    ax.set_title("Accuracy vs. cost (marker size = parameters)", fontsize=9); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "tradeoff.png", dpi=200); plt.close(fig)


def errors(runs, df):
    """Most confident test mistakes of the run with the best validation loss (selection never uses test)."""
    best = min(runs, key=lambda n: runs[n]["val"]["loss"])
    d = np.load(ROOT / "data" / "cache_128.npz")
    te = np.where(d["split"] == 2)[0]
    X, y = torch.from_numpy(d["images"][te]), d["labels"][te]
    model, _, _ = build(runs[best]["config"]["model"])
    model.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"{best}.pt"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = predict(model.to(dev), X, dev).softmax(1)[:, 1].numpy()
    wrong = np.where((p >= 0.5) != y)[0]
    conf = np.abs(p[wrong] - 0.5)
    pick = wrong[np.argsort(-conf)[:8]]
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 4.4))
    names = ["Uninf.", "Paras."]
    for a, i in zip(ax.flat, pick):
        a.imshow(X[i].numpy()); a.axis("off")
        a.set_title(f"true {names[y[i]]}\np(paras.)={p[i]:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "errors.png", dpi=200); plt.close(fig)
    pd.Series({"best_run": best, "test_errors": int(len(wrong)), "false_negatives": int(((p < 0.5) & (y == 1)).sum()),
               "false_positives": int(((p >= 0.5) & (y == 0)).sum()),
               "errors_conf_gt_0.9": int((conf > 0.4).sum())}).to_json(ROOT / "results" / "error_summary.json")
    # errors per patient: are mistakes concentrated on a few slides?
    g = d["groups"][te][wrong]
    vc = pd.Series(g).value_counts()
    (ROOT / "results" / "errors_per_patient.json").write_text(vc.to_json())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load()
    df = table(runs)
    print(df.round(4).to_string())
    class_distribution(); curves(runs); confusions(runs); tradeoff(df); errors(runs, df)


if __name__ == "__main__":
    main()
