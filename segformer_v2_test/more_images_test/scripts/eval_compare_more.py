# -*- coding: utf-8 -*-
"""Score several training runs on the validation generations of one dataset.

Why: after an add-images round you need to know not only "is the new model
better overall" but "did the new images help on the OLD holdout". So every run
is scored on

  combined : all val images
  <group>  : one subset per config val_groups entry (older holdouts)
  new      : the val images added by this round (optimistic, same-batch frames)

Predictor is the frozen inference口径: 640 tile / 448 stride / batch 16 / fp16 /
no TTA, full-resolution masks, coverage-weighted logit averaging.

Usage
-----
  python eval_compare_more.py --config config_more.yaml \
      --runs sw_s4,sw_s4_more,sw_s4_more2 --out-dir validation_results_more2
  # optional reproducibility gate: compare one run/subset against a stored json
  python eval_compare_more.py ... --sanity-ref validation_results_more/oldmodel_oldval.json \
      --sanity-key sw_s4_more_old
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.amp import autocast
from transformers import SegformerForSemanticSegmentation

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
TILE, STRIDE, BATCH = 640, 448, 16
CLASSES = ("bg", "silie", "fanzhe")
KEYS = ["subset", "n_val", "n_pos", "n_neg", "mIoU", "bg", "silie", "fanzhe",
        "neg_avg_fp", "neg_max_fp", "neg_gt100", "neg_gt1000", "neg_clean",
        "pred_defect_px_positive", "gt_defect_px_positive", "pred_area_ratio",
        "pred_defect_px_negative", "avg_ms", "p50_ms", "p90_ms"]


def load_val_full(txt):
    out = []
    for line in open(txt, encoding="utf-8-sig"):
        line = line.rstrip("\n")
        if line.strip():
            parts = line.split("\t")
            if len(parts) == 2:
                out.append((parts[0], parts[1]))
    return out


def collect(img):
    H, W = img.shape[:2]
    ys = list(range(0, max(1, H - TILE + 1), STRIDE))
    if ys[-1] + TILE < H:
        ys.append(max(0, H - TILE))
    xs = list(range(0, max(1, W - TILE + 1), STRIDE))
    if xs[-1] + TILE < W:
        xs.append(max(0, W - TILE))
    return ([(y0, x0, img[y0:y0 + TILE, x0:x0 + TILE]) for y0 in ys for x0 in xs], H, W)


def predict(m, img):
    tiles, H, W = collect(img)
    acc = None
    cov = np.zeros((H, W), np.float32)
    for i in range(0, len(tiles), BATCH):
        b = tiles[i:i + BATCH]
        ps = []
        for _, _, p in b:
            ph, pw = p.shape[:2]
            if ph < TILE or pw < TILE:
                p = cv2.copyMakeBorder(p, 0, TILE - ph, 0, TILE - pw, cv2.BORDER_REFLECT)
            ps.append(p)
        a = [p[:, :, ::-1].astype(np.float32) / 255.0 for p in ps]
        a = [(x - MEAN) / STD for x in a]
        t = torch.from_numpy(np.stack(a, 0)).permute(0, 3, 1, 2).to("cuda").float()
        with torch.no_grad():
            with autocast("cuda", dtype=torch.float16):
                lg = m(pixel_values=t).logits
        lg = F.interpolate(lg.float(), size=(TILE, TILE), mode="bilinear",
                           align_corners=False).cpu().numpy()
        if acc is None:
            acc = np.zeros((lg.shape[1], H, W), np.float32)
        for j, (y0, x0, p) in enumerate(b):
            ph, pw = p.shape[:2]
            acc[:, y0:y0 + ph, x0:x0 + pw] += lg[j][:, :ph, :pw]
            cov[y0:y0 + ph, x0:x0 + pw] += 1
    cov = np.maximum(cov, 1e-6)
    return (acc / cov[None]).argmax(0).astype(np.uint8)


def iou_prec_rec(cm, c):
    tp = float(cm[c, c])
    fp = float(cm[:, c].sum() - tp)
    fn = float(cm[c, :].sum() - tp)
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else None
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec and (prec + rec)) else None
    return iou, prec, rec, f1


def evaluate(model, name, lines, out_dir):
    rows = []
    cm = np.zeros((3, 3), dtype=np.int64)
    neg_fp = []
    times = []
    pred_px = np.zeros(3, dtype=np.int64)
    gt_px = np.zeros(3, dtype=np.int64)
    pred_def_pos = gt_def_pos = pred_def_neg = 0

    warm = cv2.imread(lines[0][0])
    _ = predict(model, warm)
    torch.cuda.synchronize()

    for ip, mp in lines:
        img = cv2.imread(ip)
        gt = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
        if img is None or gt is None:
            raise RuntimeError(f"unreadable pair: {ip} / {mp}")
        if gt.ndim != 2:
            raise RuntimeError(f"mask not single-channel: {mp} {gt.shape}")
        if gt.shape[:2] != img.shape[:2]:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = predict(model, img)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        times.append(ms)

        gt = np.clip(gt, 0, 2).astype(np.uint8)
        pred = np.clip(pred, 0, 2).astype(np.uint8)
        cm += np.bincount((gt.astype(np.int64) * 3 + pred).ravel(),
                          minlength=9).reshape(3, 3)
        pp = [int((pred == c).sum()) for c in (0, 1, 2)]
        gp = [int((gt == c).sum()) for c in (0, 1, 2)]
        pred_px += pp
        gt_px += gp
        pred_def = pp[1] + pp[2]
        gt_def = gp[1] + gp[2]
        is_neg = gp[1] + gp[2] == 0
        if is_neg:
            neg_fp.append(int(pred_def))
            pred_def_neg += int(pred_def)
        else:
            pred_def_pos += int(pred_def)
            gt_def_pos += int(gt_def)

        row = {
            "image": Path(ip).name, "width": img.shape[1], "height": img.shape[0],
            "gt_bg_px": gp[0], "gt_silie_px": gp[1], "gt_fanzhe_px": gp[2],
            "pred_bg_px": pp[0], "pred_silie_px": pp[1], "pred_fanzhe_px": pp[2],
            "pred_defect_px": pred_def, "gt_defect_px": gt_def,
            "is_neg": int(is_neg), "neg_fp": int(pred_def) if is_neg else 0,
            "ms": round(ms, 2),
        }
        for c, cn in enumerate(CLASSES):
            inter = int(((pred == c) & (gt == c)).sum())
            union = int(((pred == c) | (gt == c)).sum())
            row[f"inter_{cn}"] = inter
            row[f"union_{cn}"] = union
            row[f"iou_{cn}"] = round(inter / union, 6) if union else ""
            tp = int(((pred == c) & (gt == c)).sum())
            fp = int(((pred == c) & (gt != c)).sum())
            fn = int(((pred != c) & (gt == c)).sum())
            row[f"prec_{cn}"] = round(tp / (tp + fp), 6) if (tp + fp) else ""
            row[f"rec_{cn}"] = round(tp / (tp + fn), 6) if (tp + fn) else ""
        rows.append(row)

    ious, precs, recs, f1s = [], [], [], []
    for c in range(3):
        iou, prec, rec, f1 = iou_prec_rec(cm, c)
        ious.append(iou); precs.append(prec); recs.append(rec); f1s.append(f1)

    n_neg = len(neg_fp)
    neg = np.asarray(neg_fp, dtype=np.int64)
    times = np.asarray(times, dtype=np.float64)
    n = len(lines)
    metrics = {
        "model": name, "n_val": n, "n_pos": n - n_neg, "n_neg": n_neg,
        "mIoU": round(float(np.mean([v for v in ious if v is not None])), 6),
        "bg": round(ious[0], 6) if ious[0] is not None else None,
        "silie": round(ious[1], 6) if ious[1] is not None else None,
        "fanzhe": round(ious[2], 6) if ious[2] is not None else None,
        "precision": {"bg": precs[0], "silie": precs[1], "fanzhe": precs[2]},
        "recall": {"bg": recs[0], "silie": recs[1], "fanzhe": recs[2]},
        "f1": {"bg": f1s[0], "silie": f1s[1], "fanzhe": f1s[2]},
        "pixels": {
            "pred": {"bg": int(pred_px[0]), "silie": int(pred_px[1]),
                     "fanzhe": int(pred_px[2])},
            "gt": {"bg": int(gt_px[0]), "silie": int(gt_px[1]),
                   "fanzhe": int(gt_px[2])},
        },
        "pred_defect_px_positive": pred_def_pos,
        "gt_defect_px_positive": gt_def_pos,
        "pred_area_ratio": round(pred_def_pos / gt_def_pos, 6) if gt_def_pos else None,
        "pred_defect_px_negative": pred_def_neg,
        "neg_avg_fp": round(float(neg.mean()), 1) if n_neg else 0.0,
        "neg_max_fp": int(neg.max()) if n_neg else 0,
        "neg_gt100": int((neg > 100).sum()),
        "neg_gt1000": int((neg > 1000).sum()),
        "neg_clean": int((neg == 0).sum()),
        "avg_ms": round(float(times.mean()), 1),
        "p50_ms": round(float(np.percentile(times, 50)), 1),
        "p90_ms": round(float(np.percentile(times, 90)), 1),
    }
    fields = list(rows[0].keys()) if rows else ["image"]
    with open(out_dir / f"per_image_{name}.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    return metrics, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", default="", help="comma separated run tags under out_dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sanity-ref", default=None,
                    help="previous <run>_<subset>.json to reproduce")
    ap.add_argument("--sanity-key", default=None,
                    help="key inside this run, e.g. sw_s4_more_old")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out_root = Path(cfg["out_dir"])
    validation = Path(args.out_dir)
    validation.mkdir(parents=True, exist_ok=True)
    if cfg.get("val_full_txt"):
        vf_path = Path(cfg["val_full_txt"])
    else:
        vf_path = Path(cfg["dataset_dir"]) / "val_full.txt"
    vf_dir = vf_path.parent
    subsets = {"combined": vf_dir / "val_full.txt"}
    for gname in (cfg.get("val_groups") or {}):
        subsets[str(gname)] = vf_dir / f"val_full_{gname}.txt"
    subsets["new"] = vf_dir / "val_full_new.txt"

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    if not runs:
        ap.error("--runs is empty")
    for r in runs:
        if not (out_root / r / "best" / "config.json").exists():
            raise RuntimeError(f"missing best for {r}: {out_root / r / 'best'}")

    all_metrics = {}
    for run in runs:
        model = SegformerForSemanticSegmentation.from_pretrained(
            out_root / run / "best").to("cuda").eval()
        for sname, path in subsets.items():
            if not path.exists():
                print(f"[skip] {sname}: {path} missing", flush=True)
                continue
            lines = load_val_full(path)
            print(f"[{run} / {sname}] {len(lines)} images ...", flush=True)
            metrics, _ = evaluate(model, f"{run}_{sname}", lines, validation)
            metrics["subset"] = sname
            metrics["val_full_txt"] = str(path)
            metrics["best"] = str(out_root / run / "best")
            all_metrics[f"{run}_{sname}"] = metrics
            (validation / f"{run}_{sname}.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        del model
        torch.cuda.empty_cache()

    sanity = {"checks": []}
    if args.sanity_ref and Path(args.sanity_ref).exists() and args.sanity_key:
        ref = json.loads(Path(args.sanity_ref).read_text(encoding="utf-8"))
        cur = all_metrics.get(args.sanity_key)
        if cur:
            for key in ("mIoU", "bg", "silie", "fanzhe", "neg_avg_fp", "neg_clean"):
                if key not in ref or key not in cur:
                    continue
                a, b = ref[key], cur[key]
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    tol = 1e-3 if key in ("mIoU", "bg", "silie", "fanzhe") else 1.0
                    sanity["checks"].append({"key": key, "ref": a, "now": b,
                                             "diff": abs(float(a) - float(b)),
                                             "ok": abs(float(a) - float(b)) <= tol})
        sanity["ref"] = args.sanity_ref
        sanity["key"] = args.sanity_key
        sanity["ok"] = all(c["ok"] for c in sanity["checks"]) if sanity["checks"] else None
        (validation / "sanity.json").write_text(
            json.dumps(sanity, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for run in runs:
        for sname in subsets:
            m = all_metrics.get(f"{run}_{sname}")
            if not m:
                continue
            row = {"run": run}
            for k in KEYS:
                v = m.get(k)
                if k in ("precision", "recall"):
                    for cls in ("silie", "fanzhe"):
                        row[f"{k}_{cls}"] = v.get(cls) if isinstance(v, dict) else None
                else:
                    row[k] = v
            rows.append(row)
    if rows:
        with open(validation / "summary.csv", "w", newline="",
                  encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    (validation / "summary.json").write_text(
        json.dumps({"config": str(Path(args.config).resolve()), "runs": runs,
                    "metrics": all_metrics, "sanity": sanity, "rows": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt(v):
        return "n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))

    md = ["# add-images validation comparison", "", f"runs: {', '.join(runs)}", "",
          "| run | subset | n | mIoU | bg | silie | fanzhe | fanzhe P/R | neg avg FP | pred/GT |",
          "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for run in runs:
        for sname in subsets:
            m = all_metrics.get(f"{run}_{sname}")
            if not m:
                continue
            md.append(f"| {run} | {sname} | {m['n_val']} | {fmt(m['mIoU'])} | "
                      f"{fmt(m['bg'])} | {fmt(m['silie'])} | {fmt(m['fanzhe'])} | "
                      f"{fmt(m['precision']['fanzhe'])} / {fmt(m['recall']['fanzhe'])} | "
                      f"{m['neg_avg_fp']} | {fmt(m['pred_area_ratio'])} |")
    if sanity["checks"]:
        md += ["", f"sanity ({args.sanity_key} vs {args.sanity_ref}): {sanity['ok']}"]
    (validation / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[OK] {validation}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
