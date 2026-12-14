# -*- coding: utf-8 -*-
"""Append-only stratified 8:2 split for one new image round.

The previous round's train/val lists are kept as an EXACT prefix; only the new
images are grouped by class combination (neg / silie-only / fanzhe-only / both)
and split 8:2 with a fixed seed. This keeps every older validation image
comparable across rounds.

First round? Just omit --old-train/--old-val (empty prefix).

Usage
-----
  python split_more.py --config config_more.yaml
  python split_more.py --old-train train_strat_more2.txt --old-val val_strat_more2.txt \
      --new-images images_more3 --labels labels \
      --out-train train_strat_more3.txt --out-val val_strat_more3.txt \
      --report logs/split_more3_report.json --expect-new-train 30 --expect-new-val 8

Outputs
-------
  <out-train>            old train lines (verbatim) + new train lines
  <out-val>              old val lines   (verbatim) + new val lines
  <out-val stem>_new.txt only the new-round val lines (easy to inspect)

Assertions (hard failure, nothing is written)
---------------------------------------------
  * old lists are an exact prefix of the new lists
  * no duplicated stems inside train / inside val
  * train and val are disjoint
  * optionally: the union covers every image of --all-images
  * optional --expect-* counts
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

GROUP_NAME = {
    frozenset(): "neg",
    frozenset({1}): "silie-only",
    frozenset({2}): "fanzhe-only",
    frozenset({1, 2}): "both",
}


def load_cfg(path):
    import yaml
    return yaml.safe_load(open(path, encoding="utf-8"))


def read_lines(path):
    return [l.rstrip("\r\n") for l in
            open(path, encoding="utf-8-sig") if l.strip()]


def write_lines(path, lines):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(l + "\n" for l in lines), encoding="utf-8")


def defect_classes(label_path):
    cs = set()
    p = Path(label_path)
    if not p.exists():
        return cs
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and parts[0].isdigit():
            c = int(parts[0])
            if c in (1, 2):
                cs.add(c)
    return cs


def stem_of(line):
    return Path(line.strip()).stem


def to_abs_backslash(p):
    """Absolute path with backslashes (the training loader rewrites \\images\\)."""
    return str(Path(p).resolve()).replace("/", "\\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--old-train", default=None)
    ap.add_argument("--old-val", default=None)
    ap.add_argument("--new-images", nargs="+", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out-train", default=None)
    ap.add_argument("--out-val", default=None)
    ap.add_argument("--out-new-val", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--all-images", nargs="+", default=None,
                    help="all image dirs of the dataset, used for coverage assertion")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--val-ratio", type=float, default=None)
    ap.add_argument("--min-group", type=int, default=None)
    ap.add_argument("--expect-new-train", type=int, default=None)
    ap.add_argument("--expect-new-val", type=int, default=None)
    ap.add_argument("--expect-total-train", type=int, default=None)
    ap.add_argument("--expect-total-val", type=int, default=None)
    args = ap.parse_args()
    if not args.config and not args.out_train:
        ap.error("need --config or --out-train")

    cfg = load_cfg(args.config) if args.config else {}
    sp = cfg.get("split", {}) or {}
    seed = args.seed if args.seed is not None else int(sp.get("seed", 42))
    val_ratio = args.val_ratio if args.val_ratio is not None else float(sp.get("val_ratio", 0.2))
    min_group = args.min_group if args.min_group is not None else int(sp.get("min_group", 5))

    old_train_p = args.old_train or cfg.get("prev_train_list")
    old_val_p = args.old_val or cfg.get("prev_val_list")
    new_dirs = args.new_images or [str(x) for x in cfg.get("new_images_dirs", [])]
    labels_arg = args.labels or cfg.get("labels_dir")
    out_train = args.out_train or cfg.get("train_list")
    out_val = args.out_val or cfg.get("val_list")
    all_dirs = args.all_images or [str(x) for x in cfg.get("image_dirs", [])]
    round_tag = cfg.get("round_tag", "add")
    report_arg = args.report
    if not report_arg:
        logs = cfg.get("logs_dir")
        report_arg = str(Path(logs) / f"split_{round_tag}_report.json") if logs \
            else f"logs_split_{round_tag}_report.json"
    out_new_val = args.out_new_val or str(Path(out_val).with_name(
        Path(out_val).stem + "_new.txt"))

    if not new_dirs or not labels_arg or not out_train or not out_val:
        ap.error("new images, labels, out-train and out-val are required")

    old_train = read_lines(old_train_p) if old_train_p and Path(old_train_p).exists() else []
    old_val = read_lines(old_val_p) if old_val_p and Path(old_val_p).exists() else []
    labels_dir = Path(labels_arg)

    new_jpgs = []
    for d in new_dirs:
        new_jpgs += sorted(Path(d).glob("*.jpg"))
    if not new_jpgs:
        print(f"[ERROR] no jpg under {new_dirs}")
        return 2

    old_stems = {stem_of(x) for x in old_train + old_val}
    dup_with_old = sorted({p.stem for p in new_jpgs} & old_stems)
    if dup_with_old:
        print(f"[ERROR] {len(dup_with_old)} new images already in previous splits: "
              f"{dup_with_old[:10]}")
        return 2

    groups = defaultdict(list)
    for ip in new_jpgs:
        lp = labels_dir / (ip.stem + ".txt")
        if not lp.exists():
            raise RuntimeError(f"missing label for new image: {lp}")
        groups[frozenset(defect_classes(lp))].append(str(ip.resolve()))

    random.seed(seed)
    new_train, new_val = [], []
    group_rows = []
    for key in sorted(groups, key=lambda k: (len(k), sorted(k))):
        items = groups[key][:]
        random.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio)) if len(items) >= min_group else 0
        new_val += items[:n_val]
        new_train += items[n_val:]
        group_rows.append({
            "group": GROUP_NAME.get(key, str(sorted(key))),
            "total": len(items), "train": len(items) - n_val, "val": n_val,
        })

    total_train = old_train + [to_abs_backslash(p) for p in new_train]
    total_val = old_val + [to_abs_backslash(p) for p in new_val]
    if total_train[:len(old_train)] != old_train:
        raise RuntimeError("old train lines are not an exact prefix")
    if total_val[:len(old_val)] != old_val:
        raise RuntimeError("old val lines are not an exact prefix")

    tr_stems = [stem_of(x) for x in total_train]
    va_stems = [stem_of(x) for x in total_val]
    if len(set(tr_stems)) != len(tr_stems):
        raise RuntimeError("duplicate stems in train")
    if len(set(va_stems)) != len(va_stems):
        raise RuntimeError("duplicate stems in val")
    overlap = sorted(set(tr_stems) & set(va_stems))
    if overlap:
        raise RuntimeError(f"train/val overlap: {overlap[:5]}")

    cover = None
    if all_dirs:
        every = set()
        for d in all_dirs:
            every |= {p.stem for p in Path(d).glob("*.jpg")}
        union = set(tr_stems) | set(va_stems)
        cover = {
            "all_images": len(every),
            "covered": len(union & every),
            "union": len(union),
            "missing": sorted(every - union)[:20],
            "extra": sorted(union - every)[:20],
        }
        if cover["missing"] or cover["extra"]:
            raise RuntimeError(f"split does not cover all images: {cover}")

    expected = [
        ("new train", len(new_train), args.expect_new_train),
        ("new val", len(new_val), args.expect_new_val),
        ("total train", len(total_train), args.expect_total_train),
        ("total val", len(total_val), args.expect_total_val),
    ]
    for name, actual, exp in expected:
        if exp is not None and actual != exp:
            raise RuntimeError(f"{name}: expected {exp}, got {actual}")

    write_lines(out_train, total_train)
    write_lines(out_val, total_val)
    write_lines(out_new_val, total_val[len(old_val):])

    report = {
        "round_tag": round_tag,
        "old_train": len(old_train), "old_val": len(old_val),
        "new_images": len(new_jpgs), "new_train": len(new_train),
        "new_val": len(new_val), "total_train": len(total_train),
        "total_val": len(total_val), "groups": group_rows,
        "seed": seed, "val_ratio": val_ratio, "min_group": min_group,
        "old_train_prefix_ok": True, "old_val_prefix_ok": True,
        "train_val_overlap": 0, "coverage": cover,
        "outputs": {"train": out_train, "val": out_val, "new_val": out_new_val},
    }
    rp = Path(report_arg)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"old train/val={len(old_train)}/{len(old_val)} "
          f"new={len(new_train)}/{len(new_val)} "
          f"total={len(total_train)}/{len(total_val)}")
    for g in group_rows:
        print(f"  {g['group']}: {g['total']} -> {g['train']}/{g['val']}")
    if cover:
        print(f"coverage: {cover['all_images']} images, missing={len(cover['missing'])}, "
              f"extra={len(cover['extra'])}")
    print(f"report: {report_arg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
