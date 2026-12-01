"""Train one experiment scenario and save its history, test metrics and cost figures.

Examples:
  python src/train.py --name baseline --model cnn --lr 1e-3
  python src/train.py --name e2_resnet50 --model resnet50 --lr 1e-4
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
# fp16 autocast is 2-3x slower than fp32 on the GTX 1650 we measured on, so mixed precision is off.
AMP = False


class CustomCNN(nn.Module):
    """4 x [Conv3x3-BN-ReLU-MaxPool] (32-64-128-256) -> GAP -> dense classifier."""

    def __init__(self, n_classes=2):
        super().__init__()
        layers, c_in = [], 3
        for c_out in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                        nn.Linear(128, n_classes))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build(name):
    """Return (model, head_params, deep_backbone_params). The deep backbone part is unfrozen in stage 2."""
    if name == "cnn":
        m = CustomCNN()
        return m, list(m.parameters()), []
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m, list(m.fc.parameters()), list(m.layer4.parameters())
    if name == "mobilenetv3":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
        return m, list(m.classifier.parameters()), list(m.features[12:].parameters())
    if name == "effb0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        return m, list(m.classifier.parameters()), list(m.features[6:].parameters())
    raise ValueError(name)


def augment(x):
    """Per-sample GPU augmentation on float images in [0,1]: flips, rotation +-15 deg, brightness/colour jitter."""
    n = x.shape[0]
    dev = x.device
    x = torch.where((torch.rand(n, 1, 1, 1, device=dev) < 0.5), x.flip(3), x)
    x = torch.where((torch.rand(n, 1, 1, 1, device=dev) < 0.5), x.flip(2), x)
    a = (torch.rand(n, device=dev) * 2 - 1) * math.radians(15)
    theta = torch.stack([torch.stack([a.cos(), -a.sin(), torch.zeros_like(a)], 1),
                         torch.stack([a.sin(), a.cos(), torch.zeros_like(a)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")  # background of the cells is black
    bright = 1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * 0.1
    colour = 1 + (torch.rand(n, 3, 1, 1, device=dev) * 2 - 1) * 0.05
    return (x * bright * colour).clamp(0, 1)


def to_input(batch_u8, dev, aug):
    x = batch_u8.to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    if aug:
        x = augment(x)
    return (x - MEAN.to(dev)) / STD.to(dev)


@torch.no_grad()
def predict(model, X, dev, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            out.append(model(to_input(X[i:i + bs], dev, False)).float())
    return torch.cat(out).cpu()


def metrics(logits, y):
    p = logits.softmax(1)[:, 1].numpy()
    pred = (p >= 0.5).astype(int)
    y = y.numpy()
    return {"loss": float(F.cross_entropy(logits, torch.as_tensor(y)).item()),
            "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p),
            "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def cpu_latency_ms(model, runs=50):
    m = model.float().cpu().eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        for _ in range(10):
            m(x)
        t = time.perf_counter()
        for _ in range(runs):
            m(x)
    return (time.perf_counter() - t) / runs * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", choices=["cnn", "resnet50", "mobilenetv3", "effb0"], required=True)
    ap.add_argument("--lr", type=float, required=True, help="custom CNN: lr; pretrained: lr of unfrozen backbone")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--opt", choices=["adamw", "sgd"], default="adamw")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(ROOT / "data" / "cache_128.npz")
    X, y, split = torch.from_numpy(d["images"]), torch.from_numpy(d["labels"]), d["split"]
    tr, va, te = (torch.from_numpy(np.where(split == s)[0]) for s in range(3))

    model, head, deep = build(args.model)
    model.to(dev)
    pretrained = args.model != "cnn"
    max_epochs = 10 if pretrained else 20
    frozen_epochs = 2 if pretrained else 0

    def make_opt(groups):
        if args.opt == "sgd":
            return torch.optim.SGD(groups, momentum=0.9, weight_decay=1e-4)
        return torch.optim.AdamW(groups, weight_decay=1e-4)

    def set_stage(stage):
        """Stage 1: only the new head trains (lr 1e-3). Stage 2: head lr 1e-4 + deeper backbone layers at --lr."""
        if not pretrained:
            return make_opt([{"params": model.parameters(), "lr": args.lr}])
        for p in model.parameters():
            p.requires_grad = False
        for p in head:
            p.requires_grad = True
        if stage == 1:
            return make_opt([{"params": head, "lr": 1e-3}])
        for p in deep:
            p.requires_grad = True
        return make_opt([{"params": head, "lr": 1e-4}, {"params": deep, "lr": args.lr}])

    opt = set_stage(1)
    scaler = torch.amp.GradScaler(enabled=AMP)
    g = torch.Generator().manual_seed(args.seed)
    history, best, best_state, bad_epochs = [], math.inf, None, 0
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        if pretrained and epoch == frozen_epochs + 1:
            opt = set_stage(2)
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g)]
        tot_loss, correct = 0.0, 0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            xb, yb = to_input(X[idx], dev, not args.no_aug), y[idx].to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                out = model(xb)
                loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
        vm = metrics(predict(model, X[va], dev), y[va])
        row = {"epoch": epoch, "train_loss": tot_loss / len(tr), "train_acc": correct / len(tr),
               "val_loss": vm["loss"], "val_acc": vm["accuracy"], "val_f1": vm["f1"], "val_auc": vm["roc_auc"],
               "elapsed_s": time.perf_counter() - t0}
        history.append(row)
        print(json.dumps(row), flush=True)
        if vm["loss"] < best:
            best, bad_epochs = vm["loss"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    val_best = metrics(predict(model, X[va], dev), y[va])
    test = metrics(predict(model, X[te], dev), y[te])
    ckpt = ROOT / "results" / "ckpt" / f"{args.name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt)
    result = {
        "name": args.name, "config": vars(args) | {"max_epochs": max_epochs, "frozen_epochs": frozen_epochs},
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_trainable_stage2": sum(p.numel() for p in (head + deep)) if pretrained else
        sum(p.numel() for p in model.parameters()),
        "size_mb": ckpt.stat().st_size / 2**20, "train_time_s": train_time,
        "epochs_run": len(history), "best_epoch": best_epoch,
        "val": val_best, "test": test, "cpu_latency_ms": cpu_latency_ms(model),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__,
        "history": history,
    }
    (ROOT / "results" / f"{args.name}.json").write_text(json.dumps(result, indent=2))
    print("TEST", json.dumps({k: v for k, v in test.items() if k != "confusion"}))


if __name__ == "__main__":
    main()
