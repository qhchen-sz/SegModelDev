# -*- coding: utf-8 -*-
"""全图预测可视化：验证集 / 任意目录 / 单张图片。

复用 pipeline/sweep_eval.py 的口径：bs16 fp16 tile640 stride448 noTTA 全图滑窗。

输入源（三选一，默认 --val）：
    --val                验证集（读 config 的 val_full_txt，图+GT 成对）
    --images-dir DIR     指定目录批量（可配 --glob / --recursive / --gt-dir）
    --image FILE         单张（可配 --gt）

产物（默认 <out_dir>/<run>/vis）：
    mask/<stem>.png     0/1/2 索引掩码（单通道，可直接喂 score_masks.py）
    <stem>_vis.png      原图 + 缺陷染色叠加（silie=红 / fanzhe=蓝）
    <stem>_tri.png      三联：原图 | GT（无 GT 时占位） | 预测
    summary.json        汇总（有 GT 出 IoU，无 GT 出缺陷像素统计）

用法：
    python scripts/predict_vis.py --config config_sw_s4.yaml --run sw_s4
    python scripts/predict_vis.py --config config_sw_s4.yaml --run sw_s4 --limit 5
    python scripts/predict_vis.py --model runs_strat/sw_s4/best --image D:/a.jpg --out-dir tmp_vis
    python scripts/predict_vis.py --model runs_strat/sw_s4/best --images-dir D:/batch --glob "*.jpg"
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from transformers import SegformerForSemanticSegmentation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pipeline"))
from sweep_eval import load_val_full, predict  # noqa: E402

# 类别配色（BGR）：1 silie=红，2 fanzhe=蓝，0 背景不染色
COLORS = {1: (40, 40, 235), 2: (235, 120, 30)}
EDGE = {1: (10, 10, 255), 2: (255, 160, 10)}
NAMES = {1: "silie", 2: "fanzhe"}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

FONT_CANDIDATES = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
                   r"C:\Windows\Fonts\simsun.ttc"]


# ---------------- IO（支持中文/Unicode 路径） ----------------
def imread_u(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread 在中文路径下返回 None，统一用 fromfile+imdecode。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, flags)
    except Exception:
        return None


def imwrite_u(path, img):
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def read_index_mask(path):
    """索引掩码读取：调色板(P)/灰度(L) 直接取像素值，其余转 L（与 score_masks 一致）。"""
    try:
        from PIL import Image
        im = Image.open(str(path))
        if im.mode in ("P", "L"):
            return np.array(im)
        return np.array(im.convert("L"))
    except Exception:
        return None


# ---------------- 绘制 ----------------
def _font(size):
    try:
        from PIL import ImageFont
        for f in FONT_CANDIDATES:
            if Path(f).exists():
                return ImageFont.truetype(f, size)
    except Exception:
        pass
    return None


def _pil_text(bgr, text, xy, size=26, fg=(255, 255, 255), bg=None, bar=False):
    """在 BGR 图上写中文（PIL），返回新图。失败退回 cv2 ASCII。"""
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im)
        font = _font(size)
        if font is None:
            raise RuntimeError("no font")
        box = dr.textbbox(xy, text, font=font)
        if bar or bg is not None:
            pad = 8
            dr.rectangle([box[0] - pad, box[1] - pad // 2, box[2] + pad, box[3] + pad // 2],
                         fill=bg or (0, 0, 0))
        dr.text(xy, text, font=font, fill=(fg[2], fg[1], fg[0]))
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        asc = text.encode("ascii", "ignore").decode() or "panel"
        cv2.putText(bgr, asc, (xy[0], xy[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 28.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(bgr, asc, (xy[0], xy[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 28.0, fg, 2, cv2.LINE_AA)
        return bgr


def draw_label(bgr, text, color=(255, 255, 255)):
    return _pil_text(bgr, text, (16, 12), 26, fg=color, bar=True)


def placeholder_panel(h, w, text="无GT（未提供标注）"):
    panel = np.full((h, w, 3), 34, np.uint8)
    size = max(20, int(min(h, w) * 0.05))
    return _pil_text(panel, text, (int(w * 0.5 - size * len(text) * 0.28), int(h * 0.5 - size * 0.5)),
                     size, fg=(170, 170, 170))


def colorize(mask, base, alpha):
    """mask: HxW uint8 (0/1/2)。base: HxWx3 BGR 底图。返回染色叠加图。"""
    out = base.copy()
    ov = np.zeros_like(base)
    has = np.zeros(mask.shape, dtype=bool)
    for c, col in COLORS.items():
        sel = mask == c
        if not sel.any():
            continue
        ov[sel] = col
        has |= sel
        cnts, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnts, -1, EDGE[c], 2, lineType=cv2.LINE_8)
    out[has] = ((1 - alpha) * out[has] + alpha * ov[has]).astype(np.uint8)
    return out


def fit(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def hstack(panels, gap=10):
    h = min(p.shape[0] for p in panels)
    out = []
    for p in panels:
        if p.shape[0] != h:
            p = cv2.resize(p, (int(p.shape[1] * h / p.shape[0]), h), interpolation=cv2.INTER_AREA)
        out.append(p)
    sep = np.full((h, gap, 3), 255, np.uint8)
    res = out[0]
    for p in out[1:]:
        res = np.hstack([res, sep, p])
    return res


# ---------------- 输入源解析 ----------------
def build_items(args, cfg):
    """返回 (mode, items, src) —— items: List[(img_path: Path, gt_path: Path|None)]"""
    n_src = sum([bool(args.image), bool(args.images_dir), bool(args.val)])
    if n_src > 1:
        raise SystemExit("[ERROR] --val / --images-dir / --image 只能选一个")

    if args.image:
        img = Path(args.image)
        if not img.exists():
            raise SystemExit(f"[ERROR] 图片不存在: {img}")
        gt = Path(args.gt) if args.gt else None
        if gt is not None and not gt.exists():
            raise SystemExit(f"[ERROR] GT 不存在: {gt}")
        return "image", [(img, gt)], img.parent

    if args.images_dir:
        d = Path(args.images_dir)
        if not d.is_dir():
            raise SystemExit(f"[ERROR] 目录不存在: {d}")
        pats = [p.strip() for p in args.glob.replace(";", ",").split(",") if p.strip()]
        files = []
        for pat in pats:
            files.extend(d.rglob(pat) if args.recursive else d.glob(pat))
        files = sorted({f for f in files if f.is_file() and f.suffix.lower() in IMG_EXTS})
        if not files:
            raise SystemExit(f"[ERROR] {d} 下没有匹配 {args.glob} 的图片")
        if args.gt:
            print("[WARN] 目录模式忽略 --gt，请用 --gt-dir")
        gt_dir = Path(args.gt_dir) if args.gt_dir else None
        items = []
        for f in files:
            gt = None
            if gt_dir is not None:
                cand = gt_dir / (f.stem + ".png")
                if cand.exists():
                    gt = cand
                else:
                    hit = sorted(gt_dir.glob(f.stem + ".*"))
                    gt = hit[0] if hit else None
            items.append((f, gt))
        return "images-dir", items, d

    # 默认：验证集
    if not cfg or not cfg.get("val_full_txt"):
        raise SystemExit("[ERROR] --val 模式需要 --config（内含 val_full_txt）")
    lines = load_val_full(str(cfg["val_full_txt"]))
    items = [(Path(ip), Path(mp)) for ip, mp in lines]
    return "val", items, Path(str(cfg["val_full_txt"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="配置 yaml（--val 模式必需）")
    ap.add_argument("--run", default="sw_s4")
    ap.add_argument("--model", default=None, help="模型目录，默认 <out_dir>/<run>/best")
    ap.add_argument("--val", action="store_true", help="验证集模式（默认）")
    ap.add_argument("--image", default=None, help="单张图片")
    ap.add_argument("--images-dir", default=None, help="图片目录（批量）")
    ap.add_argument("--glob", default="*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff")
    ap.add_argument("--recursive", action="store_true", help="目录模式递归")
    ap.add_argument("--gt", default=None, help="单张模式的 GT 掩码")
    ap.add_argument("--gt-dir", default=None, help="目录模式的 GT 掩码目录（按 <stem> 匹配）")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张")
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--max-side", type=int, default=1000, help="三联图每格最长边")
    ap.add_argument("--vis-max-side", type=int, default=0, help="叠加图最长边（0=原尺寸，约9MB/张）")
    ap.add_argument("--no-tri", action="store_true", help="不生成三联图")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8")) if a.config else {}
    mode, items, src = build_items(a, cfg)
    if a.limit > 0:
        items = items[: a.limit]

    # 模型目录
    if a.model:
        model_dir = Path(a.model)
    elif a.config and cfg.get("out_dir"):
        model_dir = Path(cfg["out_dir"]) / a.run / "best"
    else:
        raise SystemExit("[ERROR] 需要 --model，或 --config+--run 推导模型目录")
    if not model_dir.exists():
        raise SystemExit(f"[ERROR] 模型目录不存在: {model_dir}")

    # 输出目录
    if a.out_dir:
        out_dir = Path(a.out_dir)
    elif a.config and cfg.get("out_dir"):
        out_dir = Path(cfg["out_dir"]) / a.run / "vis"
    else:
        out_dir = Path(src) / "vis_pred"
    (out_dir / "mask").mkdir(parents=True, exist_ok=True)

    n_gt = sum(1 for _, g in items if g is not None)
    print(f"模式: {mode}  源: {src}")
    print(f"模型: {model_dir}")
    print(f"输出: {out_dir}  共 {len(items)} 张（其中带 GT {n_gt} 张）")

    model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to("cuda").eval()

    t_all, fail = [], 0
    pred_pix = np.zeros(3, np.int64)
    gt_pix = np.zeros(3, np.int64)
    inter = np.zeros(3, np.float64)
    union = np.zeros(3, np.float64)
    defect_imgs, defect_px = 0, 0
    per_img = []

    for i, (ip, gp) in enumerate(items, 1):
        img = imread_u(ip, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[SKIP] 读不出图片: {ip}")
            fail += 1
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        gt = None
        if gp is not None:
            gt = read_index_mask(gp)
            if gt is None:
                print(f"[WARN] GT 读不出，按无 GT 处理: {gp}")
            else:
                if gt.ndim != 2:
                    gt = gt[:, :, 0] if gt.ndim == 3 else gt
                if gt.shape[:2] != img.shape[:2]:
                    gt = cv2.resize(gt, (img.shape[1], img.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = predict(model, img)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000
        t_all.append(dt)

        stem = ip.stem
        imwrite_u(out_dir / "mask" / f"{stem}.png", pred)
        vis = colorize(pred, img, a.alpha)
        if a.vis_max_side > 0:
            vis = fit(vis, a.vis_max_side)
        imwrite_u(out_dir / f"{stem}_vis.png", vis)

        n_silie, n_fanzhe = int((pred == 1).sum()), int((pred == 2).sum())
        if n_silie + n_fanzhe > 0:
            defect_imgs += 1
        defect_px += n_silie + n_fanzhe

        if not a.no_tri:
            dim = (img * 0.35).astype(np.uint8)
            p1 = draw_label(fit(img, a.max_side), "原图")
            if gt is not None:
                p2 = draw_label(fit(colorize(gt, dim, 0.85), a.max_side), "GT（红 silie / 蓝 fanzhe）")
            else:
                h, w = fit(img, a.max_side).shape[:2]
                p2 = placeholder_panel(h, w)
            p3 = draw_label(fit(colorize(pred, dim, 0.85), a.max_side), "预测")
            imwrite_u(out_dir / f"{stem}_tri.png", hstack([p1, p2, p3]))

        for c in range(3):
            pred_pix[c] += int((pred == c).sum())
        if gt is not None:
            for c in range(3):
                gt_pix[c] += int((gt == c).sum())
                inter[c] += int(((pred == c) & (gt == c)).sum())
                union[c] += int(((pred == c) | (gt == c)).sum())

        per_img.append({
            "image": str(ip), "gt": str(gp) if gp else None,
            "size": [int(img.shape[1]), int(img.shape[0])], "ms": round(dt, 1),
            "pred_px": {"silie": n_silie, "fanzhe": n_fanzhe},
        })
        print(f"[{i}/{len(items)}] {stem}  {img.shape[1]}x{img.shape[0]}  "
              f"缺陷px silie={n_silie} fanzhe={n_fanzhe}  {dt:.0f} ms", flush=True)

    ious = inter / (union + 1e-9)
    n_gt_done = sum(1 for p in per_img if p["gt"])
    summary = {
        "mode": mode,
        "source": str(src),
        "model": str(model_dir),
        "out_dir": str(out_dir),
        "n_images": len(items),
        "n_processed": len(per_img),
        "n_gt": n_gt_done,
        "n_failed": fail,
        "params": {"limit": a.limit, "alpha": a.alpha, "max_side": a.max_side,
                   "vis_max_side": a.vis_max_side, "recursive": a.recursive, "glob": a.glob},
        "pred_pixels": {"bg": int(pred_pix[0]), "silie": int(pred_pix[1]),
                        "fanzhe": int(pred_pix[2])},
        "defect_images": defect_imgs,
        "defect_px_total": defect_px,
        "timing_ms": {"avg": round(float(np.mean(t_all)), 1) if t_all else 0.0,
                      "p90": round(float(np.percentile(t_all, 90)), 1) if t_all else 0.0},
        "images": per_img,
    }
    if n_gt_done > 0:
        summary["gt_pixels"] = {"bg": int(gt_pix[0]), "silie": int(gt_pix[1]),
                                "fanzhe": int(gt_pix[2])}
        summary["iou"] = {"bg": round(float(ious[0]), 4), "silie": round(float(ious[1]), 4),
                          "fanzhe": round(float(ious[2]), 4),
                          "mIoU": round(float(ious.mean()), 4)}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n汇总：")
    print(f"  处理 {len(per_img)}/{len(items)} 张（失败 {fail}），带缺陷 {defect_imgs} 张，"
          f"缺陷像素合计 {defect_px}")
    print(f"  预测像素  bg={pred_pix[0]} silie={pred_pix[1]} fanzhe={pred_pix[2]}")
    if n_gt_done > 0:
        print(f"  GT像素    bg={gt_pix[0]} silie={gt_pix[1]} fanzhe={gt_pix[2]}")
        print(f"  IoU       bg={ious[0]:.4f} silie={ious[1]:.4f} fanzhe={ious[2]:.4f} "
              f"mIoU={ious.mean():.4f}  （GT 覆盖 {summary['n_gt']} 张）")
    else:
        print("  无 GT：仅统计预测缺陷像素，不计算 IoU")
    if t_all:
        print(f"  耗时      平均 {np.mean(t_all):.0f} ms/图, p90 {np.percentile(t_all, 90):.0f} ms")
    print(f"  输出目录  {out_dir}")
    print(f"  汇总文件  {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
