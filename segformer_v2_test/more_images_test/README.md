# more_images_test —— 「新增一批现场图片 + 重新训练」工具包

> **定位**：`segformer_v2_test` 原本只覆盖「从零做一轮数据集」的流程（划分 → 切块 → 训练 → 评估 → 导出）。
> 本目录补上另一半：**已有模型/已有数据集的情况下，追加一批新拍的图，重训一版模型**，
> 并且保证历史产物、历史验证集、历史指标都还能对比。
>
> 脚本全部参数化，**不绑定任何具体数据集**；换产品线只要换一份 config。
> 不复制数据、不修改上级 `scripts/` 与 `pipeline/`。

---

## 1. 为什么不能直接用上级脚本

| 能力 | 上级现有脚本 | 加图轮的要求 | 本目录对应 |
|---|---|---|---|
| ISAT → YOLO 标签 | `scripts/isat_to_yolo_labels.py`（全量、会覆盖同名 label） | **只增不删、重名即停**，避免把旧标签覆盖坏 | `add_more_labels.py` |
| 数据划分 | `scripts/split_stratified_debug.py`（对全部图重新 8:2） | **旧列表原样作前缀**，只切新图；否则旧 val 被打散，指标不可比 | `split_more.py` |
| 切块 | `scripts/pipeline/convert_strat_b.py`（老版：单一 `bg_keep_ratio`、无 edge 去重、只出一个 `val_full`） | 负样本背景全保留 + 正样本背景按比例 + **val 按"代"分文件** | `convert_strat_b_more.py` |
| silie 抠图 | `scripts/preprocess_silie_crops.py`（报告名固定） | 每轮报告名独立，不覆盖上一轮 | `preprocess_silie_crops_more.py` |
| 数据集自检 | `scripts/validate_dataset.py`（只认 `images/`） | 多图片目录 + 前缀断言 + 三代 val mask 逐像素一致性 | `validate_dataset_more.py` |
| 评估 | `scripts/eval_full.py`（单模型单集） | 多 run × 多子集，还要能复现旧数字 | `eval_compare_more.py` |
| 导出 | `scripts/export_engine.py`（固定 `<project_root>/export`） | 输出目录按轮区分，不覆盖旧 engine | `export_engine_more.py` |

---

## 2. 目录结构

```
more_images_test/
├── README.md                        本文件
├── SOP_add_more_images.md           主 SOP：一轮加图重训的完整步骤与验收
├── config_more_template.yaml        配置模板（复制改名后逐项填路径）
├── run_add_more.bat                 一键串联 8 步（标签→…→导出）
└── scripts/
    ├── add_more_labels.py           追加式标签（重名即停，不覆盖）
    ├── split_more.py                追加式 8:2 分层（旧列表严格前缀）
    ├── preprocess_silie_crops_more.py  抠 silie 小块（--report 可指定）
    ├── convert_strat_b_more.py      切块（负样本 bg 全保留 + val 分代输出）
    ├── validate_dataset_more.py     自检（标签/划分/素材/tile/val_full/parity）
    ├── eval_compare_more.py         多 run × 多子集评估 + 旧数字复现校验
    └── export_engine_more.py        ONNX + TensorRT engine（--out-dir 分轮）
```

**位置约束**：`run_add_more.bat` 里训练用的是 `..\scripts\pipeline\train_strat_b.py`，
`export_engine_more.py` 会去 `../scripts/pipeline/` 找 `export_best_onnx.py`。
所以本目录必须留在 `segformer_v2_test/` 下，不要单独挪走。

---

## 3. 快速开始

```bat
cd /d D:\qhchen\NewModel\ADevFolder\segformer_v2_test\more_images_test

rem 1) 复制模板，把 <...> 全部换成真实路径，round_tag 改成这一轮的标记
copy config_more_template.yaml config_sw_s4_more3.yaml

rem 2) 分步执行（推荐第一次这样做，每步都能看输出）
set PY=F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe
set CFG=config_sw_s4_more3.yaml
%PY% scripts\add_more_labels.py            --config %CFG%
%PY% scripts\split_more.py                 --config %CFG%
%PY% scripts\preprocess_silie_crops_more.py --config %CFG% --report crops_more3_report.json
%PY% scripts\convert_strat_b_more.py       --config %CFG%
%PY% scripts\validate_dataset_more.py      --config %CFG%

rem 3) 冒烟 1 epoch，确认能训
%PY% ..\scripts\pipeline\train_strat_b.py --config %CFG% --tag sw_s4_more3_smoke --epochs 1 --no_resume

rem 4) 正式训练（长任务，建议单独开窗口或后台）
%PY% -u ..\scripts\pipeline\train_strat_b.py --config %CFG% --tag sw_s4_more3 --no_resume

rem 5) 训练结束后：评估 + 导出
%PY% scripts\eval_compare_more.py  --config %CFG% --runs sw_s4_more2,sw_s4_more3 --out-dir validation_more3
%PY% scripts\export_engine_more.py --config %CFG% --run sw_s4_more3 --name zhengmian_more3
```

一键版（前 5 步 + 训练 + 导出 + 自评）：

```bat
run_add_more.bat config_sw_s4_more3.yaml sw_s4_more3
rem 跳过某些步骤：--skip-smoke / --skip-train / --skip-export / --skip-eval
```

---

## 4. 每轮真正要改的只有两件事

1. `new_images_dirs` 加上这一轮的图片目录、`image_dirs` 补一行（用于"全覆盖"断言）；
2. `round_tag` 与所有 `more<N>` 路径改成新一轮；`prev_train_list` / `prev_val_list`
   指向**上一轮**的列表，`val_groups` 继续累加上一轮的 holdout 分段。

训练超参（epochs / patience / lr / focal / tile / stride / 背景比例）**一律不动**，
否则新旧模型不可比。

---

## 5. 环境

| 项目 | 值 |
|---|---|
| Python | `F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe` |
| 训练/评估依赖 | torch + transformers + albumentations + opencv + pyyaml（上级 `requirements.txt`） |
| 导出依赖 | `trtexec`（默认 `E:\Tensorrt\TensorRT-8.6.1.6`）、CUDA 12.1 bin |
| 训练入口 | `../scripts/pipeline/train_strat_b.py`（上级冻结快照，本目录不改） |

---

## 6. 三条硬约束（踩过坑）

1. **旧产物一律不动**：所有输出都落在配置里的新路径；`labels/` 只追加、同名即报错退出。
2. **不要和训练并行跑评估/导出**：两边同时占内存/显存，会让 DataLoader worker 抛
   `MemoryError`（系统 RAM 打满，表现为 `Unable to allocate 1.17 MiB`），训练直接崩。
   评估、导出、engine 构建都排在训练之后。
3. **导出前确认 GPU 空闲**：`trtexec` 至少要 1–2 GB workspace，训练在跑时容易
   `Engine set up failed`。
