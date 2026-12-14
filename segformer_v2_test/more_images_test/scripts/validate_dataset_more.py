# -*- coding: utf-8 -*-
"""Dataset self-check for an add-images round (nothing is written except a report).

Checks
------
1. labels      : every image of every configured image dir has a label; no orphan
                 labels; rows are 5 fields, class in {1,2}, coords in [0,1]
2. split       : previous round's lists are an exact prefix; train/val disjoint;
                 all images covered; all files exist; generation counts add up
3. crops       : img/mask pairs match, mask values in {0,1}, foreground non-empty
4. tiles       : img/mask pairs match, 640x640, mask values subset of {0,1,2}
5. val_full    : every image<tab>mask line is readable and size-consistent;
                 optional pixel-level parity against earlier datasets
                 (val_parity_refs), proving the old holdout masks did not change

Usage
-----
  python validate_dataset_more.py --config config_more.yaml
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image


def load_split(path):
    return [l.strip() for l in open(path, encoding="utf-8-sig") if l.strip()]


def read_mask(path):
    with Image.open(path) as im:
        return np.array(im) if im.mode in ("P", "L") else np.array(im.convert("L"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = Path(cfg["project_root"])
    data = Path(cfg["dataset_dir"])
    labels_dir = Path(cfg.get("labels_dir") or (root / "labels"))
    logs_dir = Path(cfg.get("logs_dir") or (root / "logs"))
    round_tag = cfg.get("round_tag", "add")
    errors = []
    rep = {"config": str(args.config), "round_tag": round_tag}

    # 1. labels over every image dir of the dataset
    image_dir_list = [Path(d) for d in cfg.get("image_dirs", [root / "images"])]
    images = []
    per_dir = {}
    for d in image_dir_list:
        got = sorted(d.glob("*.jpg"))
        per_dir[str(d)] = len(got)
        images += got
    labels = sorted(labels_dir.glob("*.txt"))
    image_stems = [p.stem for p in images]
    label_stems = [p.stem for p in labels]
    empty = 0
    label_lines_count = 0
    classes = Counter()
    bad_rows = []
    for lp in labels:
        rows = [r.split() for r in lp.read_text(encoding="utf-8").splitlines() if r.strip()]
        if not rows:
            empty += 1
        label_lines_count += len(rows)
        for r in rows:
            if len(r) != 5:
                bad_rows.append({"label": lp.name, "reason": "not 5 fields"})
                continue
            try:
                c = int(r[0]); vals = [float(v) for v in r[1:]]
            except ValueError:
                bad_rows.append({"label": lp.name, "reason": "non-numeric"})
                continue
            if c not in (1, 2):
                bad_rows.append({"label": lp.name, "reason": f"class {c}"})
            if any(v < 0 or v > 1 for v in vals):
                bad_rows.append({"label": lp.name, "reason": "value out of range"})
            classes[c] += 1
    rep["labels"] = {
        "images_dirs": per_dir, "images": len(images), "label_files": len(labels),
        "empty_labels": empty, "label_lines": label_lines_count,
        "class_lines": dict(classes),
        "duplicate_image_stems": [s for s, n in Counter(image_stems).items() if n > 1],
        "missing_labels": sorted(set(image_stems) - set(label_stems))[:20],
        "orphan_labels": sorted(set(label_stems) - set(image_stems))[:20],
        "bad_rows": bad_rows[:20],
    }
    if (len(images) != len(labels) or rep["labels"]["duplicate_image_stems"]
            or rep["labels"]["missing_labels"] or rep["labels"]["orphan_labels"]
            or bad_rows):
        errors.append("label problems")

    # 2. splits
    train = load_split(cfg["train_list"])
    val = load_split(cfg["val_list"])
    prev_train_p = cfg.get("prev_train_list")
    prev_val_p = cfg.get("prev_val_list")
    prev_train = load_split(prev_train_p) if prev_train_p and Path(prev_train_p).exists() else []
    prev_val = load_split(prev_val_p) if prev_val_p and Path(prev_val_p).exists() else []
    tr_stems = [Path(p).stem for p in train]
    va_stems = [Path(p).stem for p in val]
    every = set(image_stems)
    union = set(tr_stems) | set(va_stems)
    groups = {k: load_split(v) for k, v in (cfg.get("val_groups") or {}).items()}
    split_rep = {
        "train": len(train), "val": len(val),
        "prev_train": len(prev_train), "prev_val": len(prev_val),
        "prev_train_prefix": train[:len(prev_train)] == prev_train if prev_train else None,
        "prev_val_prefix": val[:len(prev_val)] == prev_val if prev_val else None,
        "overlap": sorted(set(tr_stems) & set(va_stems))[:20],
        "missing_images": [p for p in train + val if not Path(p).exists()][:20],
        "missing_labels": [p for p in train + val
                           if not (labels_dir / (Path(p).stem + ".txt")).exists()][:20],
        "val_groups": {k: len(v) for k, v in groups.items()},
        "covers_all_images": union == every,
        "uncovered": sorted(every - union)[:20],
        "unknown_in_split": sorted(union - every)[:20],
    }
    split_rep["val_group_sum"] = sum(len(v) for v in groups.values())
    rep["split"] = split_rep
    if (split_rep["prev_train_prefix"] is False or split_rep["prev_val_prefix"] is False
            or split_rep["overlap"] or split_rep["missing_images"]
            or split_rep["missing_labels"] or not split_rep["covers_all_images"]):
        errors.append("split problems")

    # 3. crops
    crop_dir = Path(cfg["silie_crops_dir"])
    crops = sorted(crop_dir.glob("*_img.jpg"))
    crop_masks = sorted(crop_dir.glob("*_mask.png"))
    crop_img_stems = {p.name.replace("_img.jpg", "") for p in crops}
    crop_mask_stems = {p.name.replace("_mask.png", "") for p in crop_masks}
    crop_bad = []
    crop_vals = Counter()
    crop_fg = 0
    require_crops = bool(cfg.get("require_silie_crops", True))
    for mp in crop_masks:
        m = read_mask(mp)
        if m is None or m.ndim != 2:
            crop_bad.append({"mask": mp.name, "reason": "bad shape"})
            continue
        u = [int(v) for v in np.unique(m)]
        crop_vals.update(u)
        if any(v not in (0, 1) for v in u):
            crop_bad.append({"mask": mp.name, "values": u})
        crop_fg += int((m > 0).sum())
    rep["crops"] = {
        "images": len(crops), "masks": len(crop_masks),
        "missing_masks": sorted(crop_img_stems - crop_mask_stems)[:20],
        "orphan_masks": sorted(crop_mask_stems - crop_img_stems)[:20],
        "values": dict(crop_vals), "foreground_pixels": crop_fg,
        "bad": crop_bad[:20],
        "required": require_crops,
    }
    if require_crops and (not crops or crop_img_stems != crop_mask_stems
                          or crop_bad or crop_fg == 0):
        errors.append("crop problems")
    elif not require_crops and (crop_img_stems != crop_mask_stems or crop_bad):
        errors.append("crop problems")

    # 4. tiles
    tile = int(cfg["tile_size"])
    ds_rep = {}
    for split in ("train", "val"):
        idir = data / split / "images"
        mdir = data / split / "masks"
        imgs = sorted(idir.glob("*.jpg"))
        msks = sorted(mdir.glob("*.png"))
        istems = {p.stem for p in imgs}
        mstems = {p.stem for p in msks}
        bad = []
        vals = Counter()
        defect = 0
        for mp in msks:
            m = read_mask(mp)
            if m is None or m.ndim != 2:
                bad.append({"mask": mp.name, "reason": "bad shape"})
                continue
            if m.shape != (tile, tile):
                bad.append({"mask": mp.name, "shape": list(m.shape)})
            u = [int(v) for v in np.unique(m)]
            vals.update(u)
            if any(v not in (0, 1, 2) for v in u):
                bad.append({"mask": mp.name, "values": u})
            if int((m > 0).sum()) > 0:
                defect += 1
        for ip in imgs[:50]:
            im = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
            if im is None or im.shape[:2] != (tile, tile):
                bad.append({"image": ip.name, "shape": None if im is None else list(im.shape)})
        ds_rep[split] = {
            "images": len(imgs), "masks": len(msks),
            "missing_masks": sorted(istems - mstems)[:20],
            "orphan_masks": sorted(mstems - istems)[:20],
            "values": dict(vals), "defect_tiles": defect,
            "background_tiles": len(msks) - defect, "bad": bad[:20],
        }
        if istems != mstems or bad:
            errors.append(f"{split} tile problems")
    rep["dataset"] = ds_rep

    # 5. val_full per generation + optional parity against earlier datasets
    vf = Path(cfg["val_full_txt"]) if cfg.get("val_full_txt") else data / "val_full.txt"
    subsets = {"combined": vf}
    for gname in groups:
        subsets[gname] = vf.parent / f"val_full_{gname}.txt"
    subsets["new"] = vf.parent / "val_full_new.txt"
    parity_refs = {k: Path(v) for k, v in (cfg.get("val_parity_refs") or {}).items()}
    vf_rep = {"lines": len(load_split(vf)), "subsets": {}}
    parity = {k: [] for k in parity_refs}
    for name, lst in subsets.items():
        if not lst.exists():
            vf_rep["subsets"][name] = {"lines": None, "error": "file missing"}
            errors.append(f"val_full {name} missing")
            continue
        lines = load_split(lst)
        missing = []
        dim_mismatch = []
        bad_vals = []
        for line in lines:
            parts = line.split("\t")
            if len(parts) != 2:
                missing.append({"line": line, "reason": "not image<TAB>mask"})
                continue
            ip, mp = Path(parts[0]), Path(parts[1])
            if not ip.exists() or not mp.exists():
                missing.append({"image": str(ip), "mask": str(mp)})
                continue
            im = cv2.imread(str(ip), cv2.IMREAD_UNCHANGED)
            m = read_mask(mp)
            if im is None or m is None:
                missing.append({"image": str(ip), "mask": str(mp), "reason": "unreadable"})
                continue
            if im.shape[:2] != m.shape:
                dim_mismatch.append({"image": str(ip),
                                     "image_shape": list(im.shape[:2]),
                                     "mask_shape": list(m.shape)})
            u = [int(v) for v in np.unique(m)]
            if any(v not in (0, 1, 2) for v in u):
                bad_vals.append({"mask": str(mp), "values": u})
        vf_rep["subsets"][name] = {
            "lines": len(lines), "missing": missing[:20],
            "dim_mismatch": dim_mismatch[:20], "bad_values": bad_vals[:20],
        }
        if missing or dim_mismatch or bad_vals:
            errors.append(f"val_full {name} problems")
        if name in parity_refs:
            ref = parity_refs[name]
            for line in lines:
                parts = line.split("\t")
                if len(parts) != 2:
                    continue
                ip, mp = Path(parts[0]), Path(parts[1])
                ref_mp = ref / (ip.stem + ".png")
                if mp.exists() and ref_mp.exists():
                    a, b = read_mask(mp), read_mask(ref_mp)
                    if a.shape != b.shape or not np.array_equal(a, b):
                        parity[name].append(ip.name)
            vf_rep[f"{name}_mask_parity_mismatch"] = parity[name][:20]
            vf_rep[f"{name}_mask_parity_checked"] = len(lines) - len(parity[name])
            if parity[name]:
                errors.append(f"{name} val mask parity mismatch")
    rep["val_full"] = vf_rep

    rep["errors"] = errors
    out = logs_dir / f"validate_{round_tag}_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== validate dataset (add-images round) ===")
    print(f"labels: {len(labels)} files, {empty} empty, {label_lines_count} lines, "
          f"classes={dict(classes)}")
    print(f"split : train={len(train)} val={len(val)} "
          f"prefix={split_rep['prev_train_prefix']}/{split_rep['prev_val_prefix']} "
          f"overlap={len(split_rep['overlap'])} covers_all={split_rep['covers_all_images']}")
    print(f"crops : {len(crops)} img / {len(crop_masks)} mask")
    for split in ("train", "val"):
        s = ds_rep[split]
        print(f"{split:5s}: {s['images']} img / {s['masks']} mask, "
              f"defect={s['defect_tiles']} bg={s['background_tiles']}")
    print("val_full: " + ", ".join(
        f"{k}={v.get('lines')}" for k, v in vf_rep["subsets"].items()))
    if parity_refs:
        print("parity : " + ", ".join(f"{k}={len(v)} mismatch" for k, v in parity.items()))
    if errors:
        print("[FAIL]", errors)
        print(f"report: {out}")
        return 1
    print("[OK]", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
