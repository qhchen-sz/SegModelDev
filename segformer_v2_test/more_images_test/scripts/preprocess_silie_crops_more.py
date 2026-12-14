# -*- coding: utf-8 -*-
"""Silie crop extraction for the copy-paste augmentation of an add-images round.

Same logic as scripts/preprocess_silie_crops.py, but the report file name is
configurable so each round keeps its own report.

Usage
-----
  python preprocess_silie_crops_more.py --config config_more.yaml \
      --report crops_more3_report.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


def run(cfg, report_name="crops_more_report.json"):
    root = Path(cfg["project_root"])
    out = Path(cfg["silie_crops_dir"])
    out.mkdir(parents=True, exist_ok=True)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for f in list(out.glob("*_img.jpg")) + list(out.glob("*_mask.png")):
        f.unlink()

    train_imgs = [l.strip().replace("\\", "/")
                  for l in open(cfg["train_list"], encoding="utf-8-sig")
                  if l.strip()]
    n = 0
    skipped = []
    for ip in train_imgs:
        jp = Path(ip).with_suffix(".json")
        if not jp.exists():
            skipped.append({"image": ip, "reason": "missing json"})
            continue
        d = json.load(open(jp, encoding="utf-8"))
        img = cv2.imread(ip)
        if img is None:
            skipped.append({"image": ip, "reason": "unreadable image"})
            continue
        h, w = img.shape[:2]
        stem = Path(ip).stem
        for i, obj in enumerate(d.get("objects", [])):
            cat = str(obj.get("category", "")).strip().lower()
            if cat != "silie":
                continue
            seg = obj.get("segmentation", [])
            if not seg:
                skipped.append({"image": ip, "object": i, "reason": "no segmentation"})
                continue
            poly = np.array(seg, dtype=np.int32)
            x0, y0 = int(poly[:, 0].min()), int(poly[:, 1].min())
            x1, y1 = int(poly[:, 0].max()), int(poly[:, 1].max())
            pad = 15
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
            if x1 - x0 < 5 or y1 - y0 < 5:
                skipped.append({"image": ip, "object": i, "reason": "degenerate bbox"})
                continue
            crop = img[y0:y1, x0:x1].copy()
            cmask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(cmask, [poly - np.array([x0, y0])], 1)
            if int((cmask > 0).sum()) == 0:
                skipped.append({"image": ip, "object": i, "reason": "empty mask"})
                continue
            cv2.imwrite(str(out / f"{stem}_{i}_img.jpg"), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / f"{stem}_{i}_mask.png"), cmask)
            n += 1

    report = {"train_images": len(train_imgs), "crops": n,
              "skipped": skipped, "config": str(cfg.get("project_root", ""))}
    (logs / report_name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"silie crops: {n} -> {out}")
    if skipped:
        print(f"skipped: {len(skipped)} (logs/{report_name})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--report", default="crops_more_report.json")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run(cfg, args.report)


if __name__ == "__main__":
    main()
