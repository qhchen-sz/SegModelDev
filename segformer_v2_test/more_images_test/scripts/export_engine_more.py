# -*- coding: utf-8 -*-
"""Export best/ -> ONNX -> TensorRT engine for one run, into a round-specific dir.

Identical to scripts/export_engine.py except that the output directory is a
parameter, so a new round never overwrites the previous round's engine.

Usage
-----
  python export_engine_more.py --config config_more.yaml --run sw_s4_more3 \
      --name zhengmian_more3 --out-dir D:/ds/export_more3
  # optional: also copy the engine next to the C++ test harness
  python export_engine_more.py ... --deploy-dir D:/work/deploy_cpp/models

Needs: trtexec (--trt), CUDA bin (--cuda), and the frozen
scripts/pipeline/export_best_onnx.py of the parent project.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def find_pipeline():
    for cand in (HERE / "pipeline",
                 HERE.parent.parent / "scripts" / "pipeline",
                 HERE.parent / "pipeline"):
        if (cand / "export_best_onnx.py").exists():
            return cand
    raise RuntimeError("cannot locate pipeline/export_best_onnx.py")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", default=None, help="model/engine name (default: run)")
    ap.add_argument("--out-dir", default=None,
                    help="default: config export_dir, else <project_root>/export")
    ap.add_argument("--deploy-dir", default=None)
    ap.add_argument("--trt", default=r"E:\Tensorrt\TensorRT-8.6.1.6")
    ap.add_argument("--cuda", default=r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    pipe = find_pipeline()
    ds = Path(cfg["project_root"])
    # absolute: onnxruntime/trtexec are launched with cwd=pipeline/, a relative
    # path would be resolved against that cwd instead of the caller's cwd
    export_dir = Path(args.out_dir or cfg.get("export_dir") or (ds / "export")).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or args.run
    best = (Path(cfg["out_dir"]) / args.run / "best").resolve()
    if not (best / "config.json").exists():
        print(f"[ERROR] best not found: {best}")
        return 1
    prec = "fp32" if args.fp32 else "fp16"
    onnx = export_dir / f"segformer_{name}_b1_640.onnx"
    engine = export_dir / f"segformer_{name}_b1_{prec}_640.engine"

    if engine.exists() and not args.force:
        print(f"[skip] engine exists: {engine} (use --force)")
    else:
        trtexec = Path(args.trt) / "bin" / "trtexec.exe"
        if not trtexec.exists():
            print(f"[ERROR] trtexec not found: {trtexec}")
            return 1
        print(f"[1/2] export ONNX -> {onnx}")
        subprocess.run([sys.executable, str(pipe / "export_best_onnx.py"),
                        "--src", str(best), "--out", str(onnx),
                        "--opset", str(args.opset)], cwd=str(pipe), check=True)
        print(f"[2/2] build {prec} engine -> {engine}")
        env = os.environ.copy()
        env["PATH"] = (str(Path(args.trt) / "lib") + os.pathsep +
                       str(Path(args.trt) / "bin") + os.pathsep +
                       str(Path(args.cuda) / "bin") + os.pathsep +
                       env.get("PATH", ""))
        cmd = [str(trtexec), f"--onnx={onnx}", f"--saveEngine={engine}"]
        if not args.fp32:
            cmd.append("--fp16")
        cmd += ["--minShapes=pixel_values:1x3x640x640",
                "--optShapes=pixel_values:16x3x640x640",
                "--maxShapes=pixel_values:16x3x640x640",
                "--memPoolSize=workspace:4096"]
        subprocess.run(cmd, check=True, env=env)
        if not engine.exists():
            print(f"[ERROR] engine missing after trtexec: {engine}")
            return 1

    deployed = None
    if args.deploy_dir:
        d = Path(args.deploy_dir); d.mkdir(parents=True, exist_ok=True)
        deployed = d / engine.name
        shutil.copy2(engine, deployed)
        print(f"[copy] {engine} -> {deployed}")

    report = {
        "name": name, "run": args.run, "precision": prec,
        "best": str(best), "onnx": str(onnx),
        "onnx_bytes": onnx.stat().st_size, "onnx_sha256": sha256(onnx),
        "engine": str(engine), "engine_bytes": engine.stat().st_size,
        "engine_sha256": sha256(engine),
        "deployed": str(deployed) if deployed else None,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (export_dir / f"export_report_{name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] {engine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
