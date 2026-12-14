# -*- coding: utf-8 -*-
"""Append-only ISAT(JSON) -> YOLO(txt) label conversion for one new image round.

Principles
----------
* write-only-add : never deletes or rewrites an existing label in the target dir;
* refuse-to-clobber: if a new image stem already has a label, the new folder
  duplicates older data -> abort BEFORE writing anything (no half-done labels);
* report first   : every run drops a JSON report with counts and all anomalies.

Usage
-----
  python add_more_labels.py --config config_more.yaml
  python add_more_labels.py --images D:/ds/images_more3 --labels D:/ds/labels \
      --report D:/ds/logs/labels_more3_report.json

Config keys (all optional, CLI wins)
------------------------------------
  new_images_dirs : [D:/ds/images_more3, ...]   # one or more folders per round
  labels_dir      : D:/ds/labels
  logs_dir        : D:/ds/logs
  round_tag       : more3                       # used for the report file name
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

CAT2ID = {"silie": 1, "fanzhe": 2}
BACKGROUND = {"", "background", "__background__"}


def load_cfg(path):
    import yaml
    return yaml.safe_load(open(path, encoding="utf-8"))


def obj_bbox(obj, width, height):
    """bbox if present, else the bbox of the segmentation polygon."""
    bbox = obj.get("bbox")
    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    else:
        seg = obj.get("segmentation") or []
        if len(seg) < 3:
            return None
        xs = [float(p[0]) for p in seg]
        ys = [float(p[1]) for p in seg]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
    x1 = max(0.0, min(width - 1.0, x1))
    x2 = max(0.0, min(width - 1.0, x2))
    y1 = max(0.0, min(height - 1.0, y1))
    y2 = max(0.0, min(height - 1.0, y2))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return x1, y1, x2, y2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--images", nargs="+", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--round", default=None)
    args = ap.parse_args()
    if not args.config and not args.images:
        ap.error("need --config or --images")

    cfg = load_cfg(args.config) if args.config else {}
    images_dirs = args.images or [str(x) for x in cfg.get("new_images_dirs", [])]
    labels_arg = args.labels or cfg.get("labels_dir")
    if not images_dirs or not labels_arg:
        ap.error("images dirs and labels dir are required")
    round_tag = args.round or cfg.get("round_tag") or "add"
    report_arg = args.report
    if not report_arg:
        logs = cfg.get("logs_dir")
        report_arg = str(Path(logs) / f"labels_{round_tag}_report.json") if logs \
            else f"logs_labels_{round_tag}_report.json"

    labels_dir = Path(labels_arg)
    labels_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_arg)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    jpgs = []
    per_dir = {}
    for d in images_dirs:
        got = sorted(Path(d).glob("*.jpg"))
        per_dir[str(d)] = len(got)
        jpgs += got

    stems = [p.stem for p in jpgs]
    dup_new = sorted({s for s in stems if stems.count(s) > 1})
    collisions = sorted({p.stem for p in jpgs if (labels_dir / (p.stem + ".txt")).exists()})
    if dup_new:
        print(f"[ERROR] duplicate stems inside the new round: {dup_new[:10]}")
        return 2
    if collisions:
        print(f"[ERROR] {len(collisions)} new images already have labels "
              f"(duplicate of an older round?): {collisions[:10]}")
        return 2

    written = empty = lines_total = 0
    obj_count = {"silie": 0, "fanzhe": 0}
    img_count = {"silie": 0, "fanzhe": 0}
    missing = []
    size_mismatch = []
    unknown = []

    for ip in jpgs:
        jp = ip.with_suffix(".json")
        if not jp.exists():
            missing.append(ip.name)
            continue
        d = json.load(open(jp, encoding="utf-8"))
        img = cv2.imread(str(ip))
        if img is None:
            raise RuntimeError(f"cannot read image: {ip}")
        h, w = img.shape[:2]
        info = d.get("info", {})
        if info.get("width") and info.get("height"):
            if int(info["width"]) != w or int(info["height"]) != h:
                size_mismatch.append({"image": ip.name,
                                      "json": [int(info["width"]), int(info["height"])],
                                      "actual": [w, h]})
        rows = []
        present = set()
        for obj in d.get("objects", []):
            cat = str(obj.get("category", "")).strip().lower()
            if cat in BACKGROUND:
                continue
            if cat not in CAT2ID:
                unknown.append({"image": ip.name, "category": cat})
                continue
            box = obj_bbox(obj, w, h)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) * 0.5 / w, (y1 + y2) * 0.5 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            rows.append(f"{CAT2ID[cat]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            obj_count[cat] += 1
            present.add(cat)
        (labels_dir / (ip.stem + ".txt")).write_text(
            "".join(r + "\n" for r in rows), encoding="utf-8")
        written += 1
        if not rows:
            empty += 1
        lines_total += len(rows)
        for cat in present:
            img_count[cat] += 1

    report = {
        "round_tag": round_tag,
        "images_dirs": per_dir,
        "labels_dir": str(labels_dir),
        "jpg": len(jpgs),
        "labels_written": written,
        "existing_collisions": len(collisions),
        "missing_json": missing,
        "unknown_categories": unknown,
        "size_mismatch": size_mismatch,
        "empty_labels": empty,
        "label_lines": lines_total,
        "objects": obj_count,
        "images_with": img_count,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"jpg={len(jpgs)} written={written} empty={empty} lines={lines_total} "
          f"silie={obj_count['silie']} fanzhe={obj_count['fanzhe']}")
    print(f"report: {report_path}")
    if missing or unknown or size_mismatch:
        print(f"[ERROR] missing={len(missing)} unknown={len(unknown)} "
              f"size_mismatch={len(size_mismatch)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
