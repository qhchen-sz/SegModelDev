# `cemian1103` SegFormer-B1（sw_s4 配方）SOP

> 数据集：`D:\qhchen\NewModel\hefeic1\cemian1103`
> 模型：SegFormer-B1，3 类 `0 background / 1 silie / 2 fanzhe`
> 训练配方：与 `newsiliec9/segformer_v2/runs_strat/sw_s4` 一致
> 生成时间：2026-10-23 08:44
>
> 本次范围：数据划分、训练、测试、导出与部署验证。
> **未修改生产软件目录 `E:\Release - 14.0.5.1-exe\dll`。**

---

## 1. 数据清单

| 项目 | 数值 |
|---|---:|
| JPG | 183 |
| JSON | 183 |
| 缺失 JSON | 0 |
| label 文件 | 183 |
| 空 label（纯背景） | 68 |
| label 行数（目标数） | 177 |
| silie 对象 / 图 | 68 / 42 |
| fanzhe 对象 / 图 | 109 / 74 |

类别来自 `images/isat.yaml`；JSON 里的 `fanzhe ` 带尾随空格，标签生成和切块脚本都用
`.strip().lower()` 归一化。原始 `images/` 下的 JPG / JSON / isat.yaml 未修改。

---

## 2. 数据划分（与现有 `split_stratified.py` 一致）

- 脚本：`D:\qhchen\NewModel\hefeic1\cemian1103\split_stratified.py`（从 `newsiliec9/split_stratified.py` 逐字复制）
- 规则：按每张图的缺陷类别组合分组（neg / silie-only / fanzhe-only / both），
  组内 8:2，`VAL_RATIO=0.2`，`SEED=42`；组内样本 <5 时该组全部进 train。
- 输出：`D:\qhchen\NewModel\hefeic1\cemian1103\train_strat.txt`、`D:\qhchen\NewModel\hefeic1\cemian1103\val_strat.txt`（绝对路径，一行一张原图）。
- 划分结果：

| 组 | 总数 | train | val |
|---|---:|---:|---:|
| neg（纯背景） | 68 | 54 | 14 |
| silie-only | 41 | 33 | 8 |
| fanzhe-only | 73 | 58 | 15 |
| both | 1 | 1 | 0 |
| **合计** | **183** | **146** | **37** |

| split | 图数 | silie 实例/图 | fanzhe 实例/图 | 负样本图 |
|---|---:|---:|---:|---:|
| train | 146 | 56 / 34 | 83 / 59 | 54 |
| val | 37 | 12 / 8 | 26 / 15 | 14 |

命令：

```bat
python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\isat_to_yolo_labels.py --images D:\qhchen\NewModel\hefeic1\cemian1103\images --labels D:\qhchen\NewModel\hefeic1\cemian1103\labels --report D:\qhchen\NewModel\hefeic1\cemian1103\logs\labels_report.json
python D:\qhchen\NewModel\hefeic1\cemian1103\split_stratified.py
```

---

## 3. 标签、切块与掩膜

- 切块：`D:\qhchen\NewModel\hefeic1\cemian1103\scripts\pipeline\convert_strat_b.py`，
  `tile_size=640`、`stride=512`、`bg_keep_ratio=0.12`、`seed=42`。
- 掩膜：单通道 `uint8`，`0=背景 1=silie 2=fanzhe`；每个 val 原图另有全分辨率
  `dataset_strat/val_full/<stem>.png`。
- 实际落盘（`logs/validate_report.json`）：

| split | 图像 tile | mask tile | 含缺陷 tile | 背景 tile |
|---|---:|---:|---:|---:|
| train | 934 | 934 | 622 | 312 |
| val | 232 | 232 | 149 | 83 |

> 切块脚本在图像右/下边缘会把最后两个 stride 位置 clamp 到同一 `(y0,x0)`，
> 同名文件会覆盖；因此 `convert.log` 的“总块数”会比落盘 unique 文件数多。
> 上表是实际 unique 文件数，训练实际使用这些 tile。重复 tile 内容相同，
> 不损失覆盖范围。

- val 全图：`val_full.txt` 37 行，37 个 PNG；
  尺寸等于原图，mask 值 ⊆ {0,1,2}。
- silie copy-paste：从本数据集 train split 抠出 `56`
  对 `_img.jpg/_mask.png`，供 `copy_paste_prob=0.5` 使用。

命令：

```bat
python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\preprocess_silie_crops.py --config D:\qhchen\NewModel\hefeic1\cemian1103\config_sw_s4.yaml
python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\pipeline\convert_strat_b.py --config D:\qhchen\NewModel\hefeic1\cemian1103\config_sw_s4.yaml
python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\validate_dataset.py --config D:\qhchen\NewModel\hefeic1\cemian1103\config_sw_s4.yaml --stage all
```

---

## 4. 训练（与 sw_s4 完全一致）

| 参数 | 值 |
|---|---|
| 初始化 | `D:/qhchen/NewModel/newsiliec9/segformer_baseline/models/segformer-b1-ade`，3 类头，`ignore_mismatched_sizes=True` |
| epochs / patience | 5000 / 100 |
| batch size / workers | 16 / 4 |
| optimizer / lr / wd | AdamW / 6e-05 / 0.01 |
| LR schedule | polynomial `(1-step/total)^0.9` |
| AMP / grad clip | fp16 autocast + GradScaler / 1.0 |
| loss | Focal 1.0 + Dice 1.0 + Lovasz 1.0 |
| focal gamma / alpha | 2.0 / [0.8, 2.0, 1.0] |
| tile / stride / bg_keep | 640 / 512 / 0.12 |
| copy-paste | `prob=0.5`，素材为本数据集 `silie_crops` |
| 增强 | HFlip .5 / VFlip .3 / Rotate90 .3 / RandomScale 1.0–1.3 / RandomCrop 640 / ColorJitter / GaussianBlur |
| resume | `True`，读 `runs_strat/sw_s4/ckpt.pt` |
| GPU 温度保护 | ≥85°C 暂停，≤72°C 恢复 |

- 实际训练：208 个 epoch，best epoch 107，
  early stop @ep207，累计约 1.3 小时
  （按日志每 epoch 时间累加，不含首次模型加载）。

冒烟（1 epoch，独立 tag，不污染正式 run）：

```bat
D:\qhchen\NewModel\hefeic1\cemian1103\scripts\smoke_sw_s4.bat
```

正式训练（后台/前台均可，日志 `D:\qhchen\NewModel\hefeic1\cemian1103\logs\train_sw_s4.log`）：

```bat
D:\qhchen\NewModel\hefeic1\cemian1103\scripts\train_sw_s4.bat
```

后台执行命令
```bat
Start-Process -FilePath "D:\qhchen\NewModel\hefeic1\cemian1103\scripts\train_sw_s4.bat" -WindowStyle Hidden
```

查看后台命令的执行情况
```
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*train_strat_b*" } | Select-Object ProcessId, CommandLine
```


直接命令：

```bat
python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\pipeline\train_strat_b.py --config D:\qhchen\NewModel\hefeic1\cemian1103\config_sw_s4.yaml --tag sw_s4
```

产出：`D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\best`、`best_meta.pt`、`ckpt.pt`、`train_log.csv`、`final_miou.txt`。
中断后用同一命令续训；要彻底重来先删除 `D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4`。

---

## 5. 测试结果

### 5.1 PyTorch 全图评估

```bat
python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\eval_full.py --config D:\qhchen\NewModel\hefeic1\cemian1103\config_sw_s4.yaml --run sw_s4
```

已写入 `D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\eval_metrics.json`。

| 指标 | 数值 |
|---|---|
| 训练期 best tile mIoU（final_miou.txt） | 0.7943 |
| best epoch | 107 |
| 全图 mIoU（PyTorch, stride 448, no TTA） | 0.7785 |
| background IoU | 0.9909 |
| silie IoU | 0.6048 |
| fanzhe IoU | 0.7398 |
| pos_silie（正样本图上的 IoU） | 0.6048 |
| pos_fanzhe | 0.7445 |
| 负样本图数 | 14 |
| 负样本假阳均值 / 最大 | 2652.3 / 21191 |
| 负样本 >100px 图数 / 全干净图数 | 3 / 11 |
| 平均耗时（含滑窗） | 505.3 ms |


> `final_miou.txt` 是训练期 **tile-level** 指标，不是全图验收值。
> 参考：sw_s4 在 89 张 val_strat 全图上 mIoU 0.7593 / bg 0.9908 / silie 0.5833 / fanzhe 0.7039。
> 本数据集样本更小且类别分布不同，不要求达到同一 mIoU；重点看漏检、假阳和两类 IoU。

### 5.2 C++ / C# 对比

```bat
cd /d D:\qhchen\NewModel\newsiliec9\deploy_cpp
run.bat --model cemian1103 --eval D:\qhchen\NewModel\hefeic1\cemian1103\dataset_strat\val_full.txt --out D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\cpp_eval --mask

EVDll_Segformer\SegTest\SegTest.bat D:\qhchen\NewModel\hefeic1\cemian1103\export\segformer_cemian_b1_fp16_640.engine --eval D:\qhchen\NewModel\hefeic1\cemian1103\dataset_strat\val_full.txt D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\cs_eval

python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\score_masks.py --val-full D:\qhchen\NewModel\hefeic1\cemian1103\dataset_strat\val_full.txt --pred-dir D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\cs_eval --ref-dir D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\cpp_eval --out D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\cs_eval_metrics.json
```

| 路径 | mIoU | bg | silie | fanzhe |
|---|---|---|---|---|
| PyTorch 全图 | 0.7785 | 0.9909 | 0.6048 | 0.7398 |
| C++ `seg_infer.exe` | 0.778492 | 0.990932 | 0.604702 | 0.739842 |
| C# `SegTest.exe` | 0.778268 | 0.990947 | 0.603626 | 0.740232 |


C# vs C++ mask 差异：11273 像素 / 26 张图（ref_pairs=37）。

> 这里输入的是原始 JPG：GDI+（C# `new Bitmap`）与 OpenCV（C++ `cv::imread`）的 JPEG
> 解码结果不完全相同，因此会有少量像素/mask 差异。换成同一张无损 PNG 输入时，
> `SegTest.exe` 与 `seg_infer.exe` 的 mask 应逐像素一致；若仍有差异，先检查
> `src/` 与 `segformer_dll/` 两份推理代码是否同步。

### 5.3 效果图可视化（`predict_vis.py`）

脚本：`F:\segworkspace\segformer_v2_test\scripts\predict_vis.py`

复用 `scripts/pipeline/sweep_eval.py` 的 `predict()`（滑窗 640 / stride 448 / fp16 / noTTA），
**只做前向 + 落图**，不改变训练与评估口径；调用它不会影响 `eval_full.py`、`score_masks.py` 的统计结果。

#### 三种输入源（`--val` / `--image` / `--images-dir` 三选一，互斥校验）

```bat
:: 1) 验证集（默认模式，读 config 里的 val_full_txt，图 + GT 成对）
python F:\segworkspace\segformer_v2_test\scripts\predict_vis.py --config config_sw_s4.yaml --run sw_s4
python F:\segworkspace\segformer_v2_test\scripts\predict_vis.py --config config_sw_s4.yaml --run sw_s4 --limit 5

:: 2) 单张图片（测试新图，可不给 --config）
python F:\segworkspace\segformer_v2_test\scripts\predict_vis.py --model runs_strat\sw_s4\best --image F:\test\a.jpg --out-dir F:\test\out
python F:\segworkspace\segformer_v2_test\scripts\predict_vis.py --model runs_strat\sw_s4\best --image a.jpg --gt a_mask.png --out-dir D:\out

:: 3) 任意目录（现场批，无 GT）
python F:\segworkspace\segformer_v2_test\scripts\predict_vis.py --model runs_strat\sw_s4\best --images-dir D:\batch --glob "*.jpg"
python F:\segworkspace\segformer_v2_test\scripts\predict_vis.py --model runs_strat\sw_s4\best --images-dir D:\batch --glob "*.jpg" --gt-dir D:\gt --recursive
```

#### 参数说明

| 参数 | 默认 | 含义 |
|---|---|---|
| `--val` | 开（默认模式） | 读 `cfg['val_full_txt']`，图 + GT 成对，行为与历史版本一致 |
| `--image PATH` | 无 | 单张图片测试；配 `--gt` 可选 GT |
| `--images-dir PATH` | 无 | 指定目录批量测试；配 `--glob` / `--recursive` / `--gt-dir` |
| `--glob PAT` | `*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff` | 目录模式过滤，分号分隔；内部按图片扩展名二次过滤，不会误收 `.json` |
| `--recursive` | 关 | 目录模式递归子目录 |
| `--gt PATH` | 无 | 单张模式的 GT 掩码（PIL 取索引，调色板 PNG 安全） |
| `--gt-dir PATH` | 无 | 目录模式的 GT 掩码目录，按 `<stem>.png` 匹配，找不到即按无 GT 处理 |
| `--config PATH` | 无 | 配置 yaml，**仅 `--val` 模式必需**；给了它就按 `<out_dir>/<run>/best` 找模型 |
| `--run NAME` | `sw_s4` | run 名，与 `--config` 搭配决定模型路径与默认输出目录 |
| `--model PATH` | 无 | 直接指定模型目录（含 `config.json` + 权重），给了就不必传 `--config` |
| `--out-dir PATH` | 见下 | 显式输出目录。不填时：val 模式 → `<out_dir>/<run>/vis`；单张/目录模式 → `<源目录>/vis_pred` |
| `--limit N` | 0（全部） | 只处理前 N 张，三种模式均生效 |
| `--alpha F` | 0.45 | 缺陷染色透明度 |
| `--max-side N` | 1000 | 三联图**每格**最长边（只影响输出尺寸，不影响推理分辨率） |
| `--vis-max-side N` | 0（原尺寸） | 叠加图 `_vis.png` 最长边；原尺寸约 9 MB/张，压到 1600 约 1.5 MB/张 |
| `--no-tri` | 关 | 不生成三联图，只出叠加图与索引掩码 |

#### 产物（默认目录 `runs_strat/sw_s4/vis/`）

| 文件 | 内容 |
|---|---|
| `mask/<stem>.png` | 0/1/2 单通道索引掩码，可直接喂 `score_masks.py` 做部署链路比对 |
| `<stem>_vis.png` | 原图 + 缺陷染色：**silie 红 / fanzhe 蓝 / 背景不染色 + 2 px 描边** |
| `<stem>_tri.png` | 三联图：原图 ｜ GT ｜ 预测（后两格底图压暗到 35% 再染色，便于肉眼找差异） |
| `summary.json` | 汇总：参数回显 + `n_processed/n_failed/n_gt` + 指标；**有 GT 与无 GT 都落盘** |

- **无 GT 时仍出三联图**，中间面板是深灰占位块 + `无GT（未提供标注）`。
- 有 GT：汇总含 `iou{bg,silie,fanzhe}`、`mIoU`、`gt_pixels`；无 GT：只有预测侧缺陷像素统计
  （有缺陷图数 / 缺陷像素合计 / 分类像素 / 单图均值·最大值 / 耗时）。
- 扩展名非 ASCII 的路径用 `np.fromfile + cv2.imdecode` 读、`cv2.imencode + tofile` 写，
  **中文路径不会读不出**。

#### 实测（本机 A4000，`runs_strat/sw_s4/best`）

| 用例 | 结果 |
|---|---|
| val 前 3 张 | `bg 0.9862 / fanzhe 0.8962 / mIoU 0.6274`，与升级前逐位一致 |
| val 全量 96 张（3001×2601） | `bg 0.9833 / fanzhe 0.6792 / silie 0 / mIoU 0.5541`，带缺陷 81 张，平均 1434 ms/图（p90 1446 ms） |
| 单张无 GT | 三联图正常，中间占位文字正确，`summary.json` 无 `iou` 字段 |
| 目录 + `--gt-dir` | `bg 0.9759 / fanzhe 0.9443 / mIoU 0.6401（GT 覆盖 1 张）` |

体积参考：全量 96 张 → `_vis.png` 747 MB + `_tri.png` 230 MB + `mask/` 1.6 MB ≈ 978 MB；
长期跑新批次建议加 `--vis-max-side 1600`。

> 注意：**无 GT 模式只出假阳像素，无法判断漏检**；要算 IoU 必须配 `--gt`/`--gt-dir`。
> `--max-side` 只缩输出图，不缩推理；超大图（8K）耗时按像素线性增长。

---

## 6. 导出与部署

### 6.1 导出 ONNX + fp16 engine

```bat
D:\qhchen\NewModel\hefeic1\cemian1103\scripts\export_engine.bat
```

等价命令：

```bat
python D:\qhchen\NewModel\hefeic1\cemian1103\scripts\pipeline\export_best_onnx.py --src D:\qhchen\NewModel\hefeic1\cemian1103\runs_strat\sw_s4\best --out D:\qhchen\NewModel\hefeic1\cemian1103\export\segformer_cemian_b1_640.onnx
trtexec --onnx=D:\qhchen\NewModel\hefeic1\cemian1103\export\segformer_cemian_b1_640.onnx --saveEngine=D:\qhchen\NewModel\hefeic1\cemian1103\export\segformer_cemian_b1_fp16_640.engine --fp16 ^
  --minShapes=pixel_values:1x3x640x640 ^
  --optShapes=pixel_values:16x3x640x640 --maxShapes=pixel_values:16x3x640x640 ^
  --memPoolSize=workspace:4096
```

| 项目 | 值 |
|---|---|
| ONNX | `D:\qhchen\NewModel\hefeic1\cemian1103\export\segformer_cemian_b1_640.onnx` |
| fp16 engine | `D:\qhchen\NewModel\hefeic1\cemian1103\export\segformer_cemian_b1_fp16_640.engine` |
| 测试用 engine 副本 | `D:\qhchen\NewModel\newsiliec9\deploy_cpp\models\segformer_cemian_b1_fp16_640.engine` |
| ONNX 大小 / SHA256 | 54961131 B / `c723b35ac02baa6994601ef78fe9eecfc254a18e507b702c28e509830bf37d4d` |
| engine 大小 / SHA256 | 34864308 B / `1463f381f6ceec988171012e82bc97526e8ccad54dca1ae7cc0486ccf3ce0777` |


### 6.2 引擎加载

```bat
trtexec --loadEngine=D:\qhchen\NewModel\hefeic1\cemian1103\export\segformer_cemian_b1_fp16_640.engine --iterations=10 --warmUp=500 --avgRuns=10
```

最后应为 `&&&& PASSED`。engine 与 TensorRT 版本、GPU 绑定；换机器需用
`deploy_cpp/SOP_ENGINE_EXPORT.md` 的流程重建。

### 6.3 软件 C# 调用

单模型（与现有 `AI_Seg1` 一致）：

```csharp
using EVDll_Segformer;

AI_Seg1.Init(@"D:\qhchen\NewModel\newsiliec9\deploy_cpp\models\segformer_cemian_b1_fp16_640.engine", ref erro);
var overlay = AI_Seg1.Run(GetBitMap("采集图像.图像"), ref erro);
SetBitMap(AI_Seg1.GetMask(), "采集图像.图像");   // 斑点分析用单通道掩膜
```

两个模型在同一进程（`AI_Seg1` 只能装一个，推荐 `SegModel`）：

```csharp
using EVDll_Segformer;

SegModel front = new SegModel(@"D:\qhchen\NewModel\newsiliec9\deploy_cpp\models\segformer_zhengmian_b1_fp16_640.engine");
SegModel side  = new SegModel(@"D:\qhchen\NewModel\newsiliec9\deploy_cpp\models\segformer_cemian_b1_fp16_640.engine");

var ovFront = front.Run(GetBitMap("正面上相机.图像"), ref erro);
var ovSide  = side.Run(GetBitMap("侧面上相机.图像"), ref erro);
SetBitMap(front.GetMask(), "正面结果.掩膜");
SetBitMap(side.GetMask(),  "侧面结果.掩膜");
```

斑点分析必须链接 `GetMask()` 的 8bpp 单通道掩膜，阈值：

- 同时检测两类：1~2
- 只撕裂：1~1
- 只翻折：2~2

不能链接 `Run()` 的 3 通道叠加图，否则会报
`输入图像是多通道图像,无法进行blob分析`。

---

## 7. 验收清单

- [ ] `labels/183` 个，空 label 68 个
- [ ] train/val = 146/37，交集 0
- [ ] train tiles 934 对，val tiles 232 对，mask 值 ⊆ {0,1,2}
- [ ] val_full 37 行，尺寸等于原图
- [ ] 冒烟 1 epoch 成功，loss 非 NaN
- [ ] 正式训练生成 `best/`、`ckpt.pt`、`train_log.csv`、`final_miou.txt`
- [ ] `eval_metrics.json` 已生成
- [ ] `trtexec --loadEngine` 输出 PASSED
- [ ] C++ mIoU 与 PyTorch 差异 ≤ 0.01
- [ ] `SegTest` 布局 OK、engine 加载成功、mask 与 C++ 一致
- [ ] 生产目录 `E:\Release - 14.0.5.1-exe\dll` 未被修改

---

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| `FileNotFoundError ... pipeline\config_sw_s4.yaml` | 必须给 `train_strat_b.py` 传 **绝对** config 路径；本目录的 .bat 已传绝对路径 |
| 续训到了错误的 run | `resume: true` 会读 `runs_strat/sw_s4/ckpt.pt`；彻底重来先删除该目录；冒烟用 `sw_s4_smoke` |
| `trtexec` 找不到 `cudart64_12.dll` | 把 CUDA 12.1 `bin` 加到 PATH；export 脚本已自动加 |
| 引擎加载失败 / 版本不匹配 | engine 与目标 `nvinfer.dll` 必须是同一 TensorRT 版本；按 `deploy_cpp/SOP_ENGINE_EXPORT.md` 重建 |
| 斑点分析报多通道 | 链接 `GetMask()` 掩膜，不要链接 `Run()` 叠加图 |
| 训练显存 OOM | 关闭其他 GPU 程序；不要擅自改 batch/分辨率，先确认是否与其他任务并发 |
| silie IoU 低 / 波动大 | val 中 silie 实例很少，属正常高方差；先看漏检和假阳，调参需另行批准 |

---

## 9. 版本记录

| 日期 | 内容 |
|---|---|
| 2026-10-23 | 基于 sw_s4 配方完成数据准备、训练、评估与导出 SOP |
