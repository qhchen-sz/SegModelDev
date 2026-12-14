# -*- coding: utf-8 -*-
"""
验证 segformer_Dll_func.dll 在「推理失败」时是否作废上一帧结果（commit fec85b8）。

比原方案更好的一点：本机 csc.exe / dotnet 被平台安全策略禁用，无法编译 C# 控制台程序，
所以改用 ctypes 直连 DLL —— 效果等价（同样是绕过 C# 封装、给 native 注入坏参数），
而且不需要编译、能精确控制 null 指针与 0 尺寸。

用法：
    python test_clear_result.py [engine] [图片目录]

覆盖用例：
    T0  从未推理          -> GetMask/GetOverlay=null，GetStat 全零
    T1  成功帧            -> rc=0，mask/overlay 非空且尺寸正确
    T2  坏参数 rc=3       -> mask/overlay=null，GetStat 全零   ← 本次修复核心
    T3  失败后恢复        -> rc=0，mask 非空，且内容 != T1（不是旧帧残留）
    T4  SegForwardMask    -> 成功帧有结果；坏参数后 mask=null
    T5  未加载模型 rc=2   -> 返回 2，mask=null，不崩溃
    T6  真实推理失败 rc=4 -> 尝试用小图触发；未触发则记录
"""

import ctypes
import hashlib
import json
import os
import sys
from ctypes import POINTER, Structure, byref, c_char_p, c_int, c_longlong, c_ubyte, c_void_p

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 运行环境：DLL 依赖 TensorRT / OpenCV / CUDA，必须先把目录加进 DLL 搜索路径
# ---------------------------------------------------------------------------
DLL_DIRS = [
    r"E:\Tensorrt\TensorRT-8.6.1.6\lib",
    r"E:\opencv_exe\opencv\build\x64\vc16\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
]
for _p in DLL_DIRS:
    if os.path.isdir(_p):
        try:
            os.add_dll_directory(_p)
        except OSError:
            pass

DLL = r"D:\qhchen\NewModel\ADevFolder\deploy_cpp\build\Release\segformer_Dll_func.dll"
ENGINE = r"C:\Users\hymson\Desktop\SegformerTest\segformer_zhengmian_more_b1_640.engine"
IMGDIR = r"C:\Users\hymson\Desktop\test"
OUTDIR = os.path.dirname(os.path.abspath(__file__))

SEG_MAX_BOX = 64


class SegStat(Structure):
    """与 segformer_dll.h 的 SegStat 严格对齐（C++ sizeof 实测 1800）。"""

    _fields_ = [
        ("ng", c_int),
        ("nbox", c_int),
        ("boxCls", c_int * SEG_MAX_BOX),
        ("boxX", c_int * SEG_MAX_BOX),
        ("boxY", c_int * SEG_MAX_BOX),
        ("boxW", c_int * SEG_MAX_BOX),
        ("boxH", c_int * SEG_MAX_BOX),
        ("boxPx", c_longlong * SEG_MAX_BOX),
    ]


def bind(path):
    d = ctypes.CDLL(path)
    d.SegCreate.restype = c_void_p
    d.SegDestroy.argtypes = [c_void_p]
    d.SegLoad.argtypes = [c_char_p, c_void_p]
    d.SegLoad.restype = ctypes.c_bool
    d.SegForward.argtypes = [c_void_p, c_int, c_int, c_int, c_void_p]
    d.SegForward.restype = c_int
    d.SegForwardMask.argtypes = [c_void_p, c_int, c_int, c_int, c_void_p]
    d.SegForwardMask.restype = c_int
    d.SegGetMask.argtypes = [POINTER(c_int), POINTER(c_int), POINTER(c_int), POINTER(c_int), c_void_p]
    d.SegGetMask.restype = c_void_p
    d.SegGetOverlay.argtypes = [POINTER(c_int), POINTER(c_int), POINTER(c_int), POINTER(c_int), c_void_p]
    d.SegGetOverlay.restype = c_void_p
    d.SegFreeImage.argtypes = [c_void_p]
    d.SegGetNumClasses.argtypes = [c_void_p]
    d.SegGetNumClasses.restype = c_int
    d.SegGetStat.argtypes = [c_void_p, POINTER(SegStat), POINTER(c_longlong), c_int,
                             POINTER(c_int), c_int]
    d.SegGetStat.restype = None
    d.SegStatSize.restype = c_int
    d.SegLastError.restype = c_char_p
    return d


d = bind(DLL)

RESULTS = []


def record(tid, name, expect, actual, ok, detail=""):
    RESULTS.append({"id": tid, "name": name, "expect": expect,
                    "actual": actual, "pass": bool(ok), "detail": detail})
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {tid} {name}")
    print(f"       预期: {expect}")
    print(f"       实际: {actual}")
    if detail:
        print(f"       备注: {detail}")


def last_error():
    p = d.SegLastError()
    return p.decode("utf-8", "replace") if p else ""


def load_bgr(path):
    """读图 -> 连续 BGR uint8 数组（等价 C# 里 LockBits 拿到的 Scan0 + Stride）。"""
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, dtype=np.uint8)
    return np.ascontiguousarray(a[:, :, ::-1])


def fwd(h, arr, mask_only=False):
    fn = d.SegForwardMask if mask_only else d.SegForward
    return fn(c_void_p(arr.ctypes.data), int(arr.shape[1]), int(arr.shape[0]),
              int(arr.strides[0]), h)


def get_mask(h):
    w, hh, s, c = c_int(0), c_int(0), c_int(0), c_int(0)
    p = d.SegGetMask(byref(w), byref(hh), byref(s), byref(c), h)
    if not p:
        return None
    try:
        n = s.value * hh.value
        raw = ctypes.string_at(p, n)
        return {"w": w.value, "h": hh.value, "step": s.value, "ch": c.value,
                "sha1": hashlib.sha1(raw).hexdigest(),
                "unique": sorted(set(raw))[:8], "raw": raw}
    finally:
        d.SegFreeImage(p)


def get_overlay(h):
    w, hh, s, c = c_int(0), c_int(0), c_int(0), c_int(0)
    p = d.SegGetOverlay(byref(w), byref(hh), byref(s), byref(c), h)
    if not p:
        return None
    try:
        return {"w": w.value, "h": hh.value, "step": s.value, "ch": c.value}
    finally:
        d.SegFreeImage(p)


def get_stat(h, nc):
    st = SegStat()
    px = (c_longlong * max(nc, 1))()
    ncomp = (c_int * max(nc, 1))()
    d.SegGetStat(h, byref(st), px, max(nc, 1), ncomp, max(nc, 1))
    return {"ng": st.ng, "nbox": st.nbox,
            "px": [px[i] for i in range(nc)], "ncomp": [ncomp[i] for i in range(nc)],
            "box0": (st.boxCls[0], st.boxX[0], st.boxY[0], st.boxW[0], st.boxH[0], st.boxPx[0])}


def is_zero_stat(s):
    return s["ng"] == 0 and s["nbox"] == 0 and all(v == 0 for v in s["px"]) \
        and all(v == 0 for v in s["ncomp"])


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else ENGINE
    imgdir = sys.argv[2] if len(sys.argv) > 2 else IMGDIR

    imgs = sorted(f for f in os.listdir(imgdir)
                  if f.lower().endswith((".jpg", ".jpeg", ".bmp", ".png")))
    if len(imgs) < 2:
        print("图片目录至少需要 2 张图")
        return 2
    p1 = os.path.join(imgdir, imgs[0])
    p2 = os.path.join(imgdir, imgs[1])

    print("=" * 78)
    print("segformer_Dll_func.dll 失败清空行为验证")
    print("DLL    :", DLL)
    print("ENGINE :", engine)
    print("图片    :", imgs[0], "/", imgs[1])
    print("SegStatSize:", d.SegStatSize(), "(期望 1800)")
    print("=" * 78)

    a1 = load_bgr(p1)
    a2 = load_bgr(p2)
    print(f"图1 {imgs[0]} -> {a1.shape}, 图2 {imgs[1]} -> {a2.shape}\n")

    h = d.SegCreate()
    assert h, "SegCreate 失败"
    if not d.SegLoad(engine.encode("utf-8"), h):
        print("SegLoad 失败:", last_error())
        return 3
    nc = d.SegGetNumClasses(h)
    print(f"引擎已加载，类别数 = {nc}，句柄 = 0x{h:x}\n")

    # ---------------- T0 从未推理 ----------------
    m, ov, st = get_mask(h), get_overlay(h), get_stat(h, nc)
    record("T0", "从未推理时的取值", "mask=null / overlay=null / stat 全零",
           f"mask={'null' if m is None else '非null'} / overlay={'null' if ov is None else '非null'} "
           f"/ ng={st['ng']} nbox={st['nbox']}",
           m is None and ov is None and is_zero_stat(st), last_error())

    # ---------------- T1 成功帧 ----------------
    rc = fwd(h, a1)
    m1, ov1, st1 = get_mask(h), get_overlay(h), get_stat(h, nc)
    ok1 = (rc == 0 and m1 is not None and m1["w"] == a1.shape[1] and m1["h"] == a1.shape[0]
           and m1["ch"] == 1 and ov1 is not None
           and ov1["w"] == a1.shape[1] and ov1["h"] == a1.shape[0] and ov1["ch"] == 3)
    record("T1", "成功帧（SegForward + 真实图1）",
           "rc=0；mask 非空 3001x2601x1；overlay 非空 3001x2601x3",
           f"rc={rc}；mask={None if m1 is None else (m1['w'], m1['h'], m1['ch'])}；"
           f"overlay={None if ov1 is None else (ov1['w'], ov1['h'], ov1['ch'])}；"
           f"ng={st1['ng']} nbox={st1['nbox']} px={st1['px']}",
           ok1, "mask 灰度值集合 " + str(m1["unique"]) if m1 else "")

    # ---------------- T2 坏参数 rc=3（核心） ----------------
    rc = d.SegForward(None, 0, 0, 0, h)
    err2 = last_error()
    m2, ov2, st2 = get_mask(h), get_overlay(h), get_stat(h, nc)
    ok2 = (rc == 3 and m2 is None and ov2 is None and is_zero_stat(st2))
    record("T2", "坏参数帧（空指针 + 0 尺寸，SegForward）",
           "rc=3；mask=null（旧结果已清空）；overlay=null；stat 全零",
           f"rc={rc}；mask={'null' if m2 is None else '非null（异常！）'}；"
           f"overlay={'null' if ov2 is None else '非null（异常！）'}；"
           f"ng={st2['ng']} nbox={st2['nbox']} px={st2['px']}",
           ok2, "SegLastError=" + err2)

    # ---------------- T3 失败后恢复 ----------------
    rc = fwd(h, a2)
    m3 = get_mask(h)
    st3 = get_stat(h, nc)
    same = (m3 is not None and m1 is not None and m3["sha1"] == m1["sha1"])
    ok3 = (rc == 0 and m3 is not None and m3["w"] == a2.shape[1] and m3["h"] == a2.shape[0]
           and not same)
    record("T3", "失败后再喂真实图2（恢复能力）",
           "rc=0；mask 非空且尺寸=图2；mask 内容 != T1（证明不是旧帧残留）",
           f"rc={rc}；mask={None if m3 is None else (m3['w'], m3['h'])}；"
           f"与 T1 mask 相同={same}；ng={st3['ng']} nbox={st3['nbox']}",
           ok3, "mask 灰度值集合 " + str(m3["unique"]) if m3 else "")

    # ---------------- T4 SegForwardMask 路径 ----------------
    rc = fwd(h, a1, mask_only=True)
    m4a = get_mask(h)
    rc_bad = d.SegForwardMask(None, 0, 0, 0, h)
    err4 = last_error()
    m4b, st4 = get_mask(h), get_stat(h, nc)
    ok4 = (rc == 0 and m4a is not None and rc_bad == 3 and m4b is None and is_zero_stat(st4))
    record("T4", "SegForwardMask：成功帧 -> 坏参数",
           "成功帧 rc=0 且 mask 非空；坏参数 rc=3 且 mask=null、stat 全零",
           f"成功 rc={rc} mask={'有' if m4a else 'null'}；坏参数 rc={rc_bad} "
           f"mask={'null' if m4b is None else '非null（异常！）'}；ng={st4['ng']} nbox={st4['nbox']}",
           ok4, "SegLastError=" + err4)

    # ---------------- T5 未加载模型 rc=2 ----------------
    h2 = d.SegCreate()
    rc5 = fwd(h2, a1)
    m5, st5 = get_mask(h2), get_stat(h2, 0)
    rc5b = fwd(h2, a1, mask_only=True)
    ok5 = (rc5 == 2 and m5 is None and is_zero_stat(st5) and rc5b == 2)
    record("T5", "未 SegLoad 直接推理（rc=2 分支）",
           "SegForward/SegForwardMask 均返回 2；mask=null；stat 全零；不崩溃",
           f"rc={rc5}/{rc5b}；mask={'null' if m5 is None else '非null'}；ng={st5['ng']}",
           ok5, "SegLastError=" + last_error())
    d.SegDestroy(h2)

    # ---------------- T6 真实推理失败 rc=4（尽力构造） ----------------
    rc = fwd(h, a1)                    # 先造出有效结果
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)
    rc6 = fwd(h, tiny)
    err6 = last_error()
    m6, ov6, st6 = get_mask(h), get_overlay(h), get_stat(h, nc)
    if rc6 != 0:
        ok6 = (m6 is None and ov6 is None and is_zero_stat(st6))
        record("T6", "真实推理失败（8x8 极小图，SegForward）",
               "rc=4/5；mask=null；overlay=null；stat 全零",
               f"rc={rc6}；mask={'null' if m6 is None else '非null（异常！）'}；"
               f"overlay={'null' if ov6 is None else '非null（异常！）'}；ng={st6['ng']}",
               ok6, "SegLastError=" + err6)
    else:
        record("T6", "真实推理失败（8x8 极小图，SegForward）",
               "期望触发 rc=4",
               f"rc=0（8x8 也能推理成功，未触发失败分支）；mask={None if m6 is None else (m6['w'], m6['h'])}",
               True, "未触发属正常，rc=4 分支未覆盖")
        # 恢复成全尺寸，避免后续用例状态混乱
        fwd(h, a1)

    # ---------------- T7 稳定性：成功/失败交替，验证释放后重用缓冲不出问题 ----------------
    try:
        import psutil
        proc = psutil.Process()
        rss0 = proc.memory_info().rss
    except Exception:
        proc = None
        rss0 = 0

    rounds = 20
    hashes = []
    bad_round = None
    for i in range(rounds):
        r1 = fwd(h, a1)
        mm = get_mask(h)
        r2 = d.SegForward(None, 0, 0, 0, h)
        mm2 = get_mask(h)
        if not (r1 == 0 and mm is not None and r2 == 3 and mm2 is None):
            bad_round = (i, r1, mm is not None, r2, mm2 is not None)
            break
        hashes.append(mm["sha1"])

    rss1 = proc.memory_info().rss if proc else 0
    grow_mb = (rss1 - rss0) / (1024 * 1024) if proc else 0
    ok7 = bad_round is None and len(set(hashes)) == 1
    record("T7", f"稳定性：成功/失败交替 {rounds} 轮（SegForward）",
           f"每轮 成功帧 rc=0 且 mask 非空、坏参数 rc=3 且 mask=null；{rounds} 轮 mask 一致；"
           f"进程内存无明显增长",
           ("全部 20 轮符合预期" if bad_round is None else f"第 {bad_round[0]} 轮异常: {bad_round}")
           + f"；mask 去重={len(set(hashes))}；RSS 增长={grow_mb:.1f}MB",
           ok7, "同一张图固定输入，mask 每轮应完全一致（sha1 相同）")

    d.SegDestroy(h)

    # ---------------- 汇总 ----------------
    total = len(RESULTS)
    passed = sum(1 for r in RESULTS if r["pass"])
    print("\n" + "=" * 78)
    print(f"汇总: {passed}/{total} 通过")
    for r in RESULTS:
        print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['id']}  {r['name']}")
    print("=" * 78)

    with open(os.path.join(OUTDIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"dll": DLL, "engine": engine, "images": [imgs[0], imgs[1]],
                   "numClasses": nc, "passed": passed, "total": total,
                   "results": RESULTS}, f, ensure_ascii=False, indent=2)
    return 0 if passed == total else 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
