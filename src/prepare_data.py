"""Audit the NIH malaria cell images, split them by patient, and cache them at 128x128.

Usage: python src/prepare_data.py
Writes data/cache_128.npz (images, labels, split) and results/data_summary.json.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "cell_images"
CLASSES = ["Uninfected", "Parasitized"]  # label 1 = Parasitized (positive class)
SIZE = 128
SEED = 42


def patient_id(name: str) -> str:
    # File names look like C33P1thinF_IMG_..._cell_179.png or C1_thinF_IMG_...: the "C<n>" prefix is the slide/patient.
    m = re.match(r"(C\d+)", name)
    assert m, f"unexpected file name {name}"
    return m.group(1)


def main():
    rows, hashes, bad, sizes = [], {}, [], []
    for label, cls in enumerate(CLASSES):
        for p in sorted((SRC / cls).glob("*.png")):
            raw = p.read_bytes()
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                bad.append(str(p.name))
                continue
            h = hashlib.md5(raw).hexdigest()
            hashes.setdefault(h, []).append((p, label))
            rows.append((p, label, patient_id(p.name)))

    # Drop byte-identical duplicates (keep the first copy) and flag duplicates with conflicting labels.
    dup_groups = {h: v for h, v in hashes.items() if len(v) > 1}
    conflicting = sum(1 for v in dup_groups.values() if len({l for _, l in v}) > 1)
    drop = {p for v in dup_groups.values() for p, _ in v[1:]}
    if conflicting:  # an image labelled both ways is unusable
        drop |= {p for v in dup_groups.values() if len({l for _, l in v}) > 1 for p, _ in v}
    rows = [r for r in rows if r[0] not in drop]

    labels = np.array([r[1] for r in rows])
    groups = np.array([r[2] for r in rows])

    # 20 patient-grouped, class-stratified folds -> 14 train / 3 val / 3 test  (~70/15/15)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold = np.empty(len(rows), dtype=np.int64)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(rows)), labels, groups)):
        fold[idx] = k
    split = np.where(fold < 14, 0, np.where(fold < 17, 1, 2))  # 0 train, 1 val, 2 test
    for a in range(3):
        for b in range(a + 1, 3):
            assert not set(groups[split == a]) & set(groups[split == b]), "patient leakage between splits"

    images = np.empty((len(rows), SIZE, SIZE, 3), dtype=np.uint8)
    for i, (p, _, _) in enumerate(rows):
        with Image.open(p) as im:
            sizes.append(im.size)
            images[i] = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))

    np.savez(ROOT / "data" / "cache_128.npz", images=images, labels=labels, split=split, groups=groups)

    w = np.array([s[0] for s in sizes]); h = np.array([s[1] for s in sizes])
    per_patient = Counter(groups)
    summary = {
        "files_scanned": len(rows) + len(drop) + len(bad),
        "corrupted": len(bad),
        "duplicate_groups": len(dup_groups),
        "duplicates_dropped": len(drop),
        "conflicting_label_groups": conflicting,
        "images_used": len(rows),
        "class_counts": {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)},
        "patients": len(per_patient),
        "images_per_patient": {"min": min(per_patient.values()), "median": float(np.median(list(per_patient.values()))),
                               "max": max(per_patient.values())},
        "patients_per_class": {c: int(len(set(groups[labels == i]))) for i, c in enumerate(CLASSES)},
        "width": {"min": int(w.min()), "median": float(np.median(w)), "max": int(w.max())},
        "height": {"min": int(h.min()), "median": float(np.median(h)), "max": int(h.max())},
        "splits": {
            name: {"images": int((split == s).sum()), "patients": int(len(set(groups[split == s]))),
                   **{c: int(((split == s) & (labels == i)).sum()) for i, c in enumerate(CLASSES)}}
            for s, name in enumerate(["train", "val", "test"])
        },
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
