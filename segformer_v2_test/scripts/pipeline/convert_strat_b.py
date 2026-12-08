# -*- coding: utf-8 -*-
"""SegFormer v2 切块（B 方案, bg_keep_ratio=0.40）: 输出 dataset_strat_b/。
读 config_strat_b.yaml。绝不改动 convert_strat.py / 旧 dataset。"""
import os, json, glob, random, yaml
import numpy as np
import cv2
from pathlib import Path

CAT2ID = {'silie': 1, 'fanzhe': 2}

def load_split(txt):
    return [l.strip().replace('\\','/') for l in open(txt, encoding='utf-8') if l.strip()]

def json_for(ip): return Path(ip).with_suffix('.json').as_posix()

def rasterize(objects, W, H):
    mask = np.zeros((H, W), dtype=np.uint8)
    items = []
    for o in objects:
        cat = o.get('category','').strip().lower()
        if cat in ('background','__background__'): continue
        if cat not in CAT2ID: raise ValueError(f'未知类别 {o.get("category")!r}')
        seg = o.get('segmentation',[])
        if not seg: continue
        poly = np.array(seg, dtype=np.int32)
        area = float(o.get('area', cv2.contourArea(poly)))
        layer = o.get('layer')                      # ISAT 图层序：越大越靠上
        try:
            layer = float(layer) if layer is not None else 0.0
        except (TypeError, ValueError):
            layer = 0.0                             # 脏值/缺省当第 0 层
        items.append((layer, area, CAT2ID[cat], poly))
    # layer 升序（后画的在上），同层内面积降序（大块先铺、小块后压）
    items.sort(key=lambda x: (x[0], -x[1]))
    for layer, area, cid, poly in items:
        cv2.fillPoly(mask, [poly], cid)
    return mask

def gen_tiles(img, mask, tile, stride):
    H, W = mask.shape
    for y in range(0, H, stride):
        y2 = min(y+tile, H); y0 = max(0, y2-tile)
        for x in range(0, W, stride):
            x2 = min(x+tile, W); x0 = max(0, x2-tile)
            yield (y0, x0, img[y0:y2, x0:x2], mask[y0:y2, x0:x2])

def run(cfg):
    out = Path(cfg['dataset_dir'])
    tile, stride, bg = cfg['tile_size'], cfg['stride'], cfg['bg_keep_ratio']
    rng = random.Random(cfg['seed'])
    splits = {'train': cfg['train_list'], 'val': cfg['val_list']}
    stats = {}
    for split, txt in splits.items():
        img_dir = out / split / 'images'; img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir = out / split / 'masks'; msk_dir.mkdir(parents=True, exist_ok=True)
        full_dir = out / 'val_full' if split == 'val' else None
        if full_dir: full_dir.mkdir(parents=True, exist_ok=True)
        nt = nd = nb = 0; val_lines = []
        for ip in load_split(txt):
            jp = json_for(ip)
            if not os.path.exists(ip) or not os.path.exists(jp): continue
            d = json.load(open(jp, encoding='utf-8'))
            W, H = d['info']['width'], d['info']['height']
            img = cv2.imread(ip)
            if img is None: continue
            mask = rasterize(d.get('objects',[]), W, H)
            if split == 'val':
                fp = full_dir / (Path(ip).stem + '.png')
                cv2.imwrite(str(fp), mask)
                val_lines.append(f'{ip}\t{fp.as_posix()}')
            stem = Path(ip).stem
            for (y0, x0, it, mt) in gen_tiles(img, mask, tile, stride):
                has = (mt > 0).any()
                if not has and rng.random() > bg: continue
                if has: nd += 1
                else: nb += 1
                nt += 1
                cv2.imwrite(str(img_dir / f'{stem}_{y0}_{x0}.jpg'), it, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(msk_dir / f'{stem}_{y0}_{x0}.png'), mt)
        stats[split] = (len(load_split(txt)), nt, nd, nb)
        if split == 'val':
            (out / 'val_full.txt').write_text('\n'.join(val_lines), encoding='utf-8')
    print('=== v2 切块(B方案, bg_keep_ratio=%.2f) ===' % bg)
    for s,(ni,nt,nd,nb) in stats.items():
        print(f'{s}: 原图 {ni}, 总块 {nt} (含缺陷 {nd}, 背景 {nb})')
    print(f'输出目录: {out}')

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config_strat_b.yaml')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(Path(__file__).parent / a.config, encoding='utf-8'))
    run(cfg)
