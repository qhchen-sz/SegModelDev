# -*- coding: utf-8 -*-
"""Tile conversion (640 sliding window) for an add-images round.

Policy (same as the zhengmian sw_s4_more round, proven against over-kill):
  train, tile with defect        -> keep
  train, background tile of a NEGATIVE image -> keep ALL (bg_keep_ratio_negative)
  train, background tile of a POSITIVE image -> keep with bg_keep_ratio
  val,   background tile         -> keep with bg_keep_ratio_val

Val output is written per "generation" so older holdouts stay separately
scorable:
  val_full.txt            all val images
  val_full_<group>.txt    one file per entry of config val_groups
  val_full_new.txt        val images that belong to no group (= this round)

Edge-tile origins are deduplicated (0, stride, ..., n-tile), so no tile is
written twice at the same origin. Output dir is cleaned before conversion.

Note: because train/val lists keep the previous round as an exact prefix and the
RNG is seeded identically, tiles of the prefix images come out identical to the
previous round's dataset (verified by mask-by-mask comparison).

Usage
-----
  python convert_strat_b_more.py --config config_more.yaml
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

CAT2ID = {"silie": 1, "fanzhe": 2}


def load_split(txt):
    return [l.strip().replace("\\", "/") for l in
            open(txt, encoding="utf-8-sig") if l.strip()]


def json_for(ip):
    return Path(ip).with_suffix(".json").as_posix()


def rasterize(objects, W, H):
    """Polygons -> uint8 mask; smaller objects painted last (they win overlaps)."""
    mask = np.zeros((H, W), dtype=np.uint8)
    items = []
    for o in objects:
        cat = o.get("category", "").strip().lower()
        if cat in ("background", "__background__"):
            continue
        if cat not in CAT2ID:
            raise ValueError(f"unknown category {o.get('category')!r}")
        seg = o.get("segmentation", [])
        if not seg:
            continue
        poly = np.array(seg, dtype=np.int32)
        area = float(o.get("area", cv2.contourArea(poly)))
        items.append((area, CAT2ID[cat], poly))
    items.sort(key=lambda x: x[0])
    for _, cid, poly in items:
        cv2.fillPoly(mask, [poly], cid)
    return mask


def origins(n, tile, stride):
    """Unique tile origins, including a final flush-aligned origin at n-tile."""
    if n <= tile:
        return [0]
    p = list(range(0, n - tile + 1, stride))
    if p[-1] != n - tile:
        p.append(n - tile)
    return p


def stems_of(txt):
    return {Path(p).stem for p in load_split(txt)} if txt else set()


def run(cfg):
    out = Path(cfg["dataset_dir"])
    if cfg.get("clean_output", True) and out.exists():
        shutil.rmtree(out)
    train_dir = out / "train"
    val_dir = out / "val"
    full_dir = out / "val_full"
    for d in (train_dir / "images", train_dir / "masks",
              val_dir / "images", val_dir / "masks", full_dir):
        d.mkdir(parents=True, exist_ok=True)

    tile = int(cfg["tile_size"])
    stride = int(cfg["stride"])
    bg_pos = float(cfg["bg_keep_ratio"])
    bg_neg = float(cfg.get("bg_keep_ratio_negative", 1.0))
    bg_val = float(cfg.get("bg_keep_ratio_val", bg_pos))
    rng_train = random.Random(int(cfg["seed"]))
    rng_val = random.Random(int(cfg["seed"]) + 1)

    groups = {}
    for name, txt in (cfg.get("val_groups") or {}).items():
        groups[str(name)] = stems_of(txt)

    splits = {"train": cfg["train_list"], "val": cfg["val_list"]}
    report = {"tile": tile, "stride": stride,
              "bg_keep_ratio": bg_pos,
              "bg_keep_ratio_negative": bg_neg,
              "bg_keep_ratio_val": bg_val,
              "val_groups": {k: len(v) for k, v in groups.items()},
              "splits": {}}

    for split, txt in splits.items():
        img_dir = out / split / "images"
        msk_dir = out / split / "masks"
        lines = load_split(txt)
        st = {
            "n_images": 0, "n_neg_images": 0,
            "total_tiles": 0, "defect_tiles": 0, "background_tiles": 0,
            "neg_bg_kept": 0, "pos_bg_total": 0, "pos_bg_kept": 0,
            "pos_bg_dropped": 0, "val_bg_total": 0, "val_bg_kept": 0,
            "val_bg_dropped": 0, "edge_duplicates_avoided": 0,
            "missing": [],
        }
        val_all = []
        val_by_group = {k: [] for k in groups}
        val_new = []
        for ip in lines:
            jp = json_for(ip)
            if not Path(ip).exists() or not Path(jp).exists():
                st["missing"].append(ip)
                continue
            d = json.load(open(jp, encoding="utf-8"))
            img = cv2.imread(ip)
            if img is None:
                st["missing"].append(ip)
                continue
            H, W = img.shape[:2]
            mask = rasterize(d.get("objects", []), W, H)
            is_neg = not bool(mask.any())
            st["n_images"] += 1
            st["n_neg_images"] += int(is_neg)
            stem = Path(ip).stem
            if split == "val":
                fp = full_dir / (stem + ".png")
                cv2.imwrite(str(fp), mask)
                line = f"{ip}\t{fp.as_posix()}"
                val_all.append(line)
                hit = None
                for gname, gstems in groups.items():
                    if stem in gstems:
                        hit = gname
                        break
                if hit is None:
                    val_new.append(line)
                else:
                    val_by_group[hit].append(line)
            ys_old = len(range(0, H, stride))
            xs_old = len(range(0, W, stride))
            ys = origins(H, tile, stride)
            xs = origins(W, tile, stride)
            st["edge_duplicates_avoided"] += ys_old * xs_old - len(ys) * len(xs)
            for y0 in ys:
                for x0 in xs:
                    mt = mask[y0:y0 + tile, x0:x0 + tile]
                    it = img[y0:y0 + tile, x0:x0 + tile]
                    has = bool(mt.any())
                    if has:
                        keep = True
                        st["defect_tiles"] += 1
                    elif split == "train" and is_neg:
                        keep = True
                        st["neg_bg_kept"] += 1
                    elif split == "train":
                        st["pos_bg_total"] += 1
                        keep = rng_train.random() <= bg_pos
                        if keep:
                            st["pos_bg_kept"] += 1
                        else:
                            st["pos_bg_dropped"] += 1
                    else:
                        st["val_bg_total"] += 1
                        keep = rng_val.random() <= bg_val
                        if keep:
                            st["val_bg_kept"] += 1
                        else:
                            st["val_bg_dropped"] += 1
                    if not keep:
                        continue
                    if not has:
                        st["background_tiles"] += 1
                    st["total_tiles"] += 1
                    cv2.imwrite(str(img_dir / f"{stem}_{y0}_{x0}.jpg"), it,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    cv2.imwrite(str(msk_dir / f"{stem}_{y0}_{x0}.png"), mt)
        if split == "val":
            files = [("val_full.txt", val_all)]
            for gname in groups:
                files.append((f"val_full_{gname}.txt", val_by_group[gname]))
            files.append(("val_full_new.txt", val_new))
            for name, lst in files:
                (out / name).write_text("".join(l + "\n" for l in lst),
                                        encoding="utf-8")
            st["val_full"] = {"combined": len(val_all),
                              "new": len(val_new),
                              **{k: len(v) for k, v in val_by_group.items()}}
            if len(val_all) != len(val_new) + sum(len(v) for v in val_by_group.values()):
                raise RuntimeError("val generations do not add up")
        report["splits"][split] = st

    (out / "convert_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== convert_strat_b_more ===")
    for split, st in report["splits"].items():
        print(f"{split}: images={st['n_images']} neg_images={st['n_neg_images']} "
              f"tiles={st['total_tiles']} defect={st['defect_tiles']} "
              f"bg={st['background_tiles']} neg_bg_kept={st['neg_bg_kept']} "
              f"pos_bg={st['pos_bg_kept']}/{st['pos_bg_total']} "
              f"val_bg={st['val_bg_kept']}/{st['val_bg_total']} "
              f"edge_dups={st['edge_duplicates_avoided']}")
        if st["missing"]:
            print(f"  [ERROR] missing image/json: {len(st['missing'])} "
                  f"e.g. {st['missing'][:3]}")
    if "val" in report["splits"]:
        print(f"val_full: {report['splits']['val']['val_full']}")
    print(f"output: {out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
