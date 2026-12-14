# SOP：新增一批现场图片并重新训练（Add-Images Round）

> 适用工程：`D:\qhchen\NewModel\ADevFolder\segformer_v2_test`（SegFormer-B1 / 3 类 bg-silie-fanzhe）
> 工具目录：`segformer_v2_test\more_images_test`
> 适用场景：已有可用模型与历史数据集，现场又回来一批新标注图，需要**追加数据重训一版**
> 版本：v1.0

---

## 0. 适用范围与前置条件

### 0.1 本 SOP 解决什么

在**不动历史数据、历史验证集、历史产物**的前提下，把新一批图片并入训练集，重训一版模型，
并且能回答三个问题：

1. 新模型在**老 holdout** 上有没有退步？
2. 新模型在**新场景**上提升了多少？
3. 新模型的过杀（负样本假阳）有没有恶化？

### 0.2 前置条件（缺一不可）

| 条件 | 检查方法 |
|---|---|
| 新图片已标注（ISAT JSON 与 JPG **同名同目录**） | 目录里每个 `.jpg` 都有 `.json` |
| 历史数据集可读：`images*/`、`labels/`、上一轮 `train_strat*.txt` / `val_strat*.txt` | `split_more.py` 会断言旧列表是前缀 |
| 上一轮 `dataset_strat*/val_full`（做 mask 逐像素对比用，可选但强烈建议） | 路径写进 `val_parity_refs` |
| Python 环境 `F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe` 可用 | `%PY% -c "import torch,transformers,cv2"` |
| GPU 空闲（训练要 ~10 GB，导要 1–2 GB workspace） | `nvidia-smi` |

### 0.3 不适用范围

- 类别体系变化（新增/删除类别）→ 属于重做数据集，不是加图；
- 标注规范变化（新类别名、不同标注工具）→ 先统一标签再按本 SOP 走；
- 只想提升精度不想加数据 → 调超参/patience，与本 SOP 无关。

---

## 1. 术语与命名约定

设当前是第 N 轮（`<round>` = `more3`、`more4`…），**所有新产物都带这一轮的标记**，
旧产物一个都不改：

| 对象 | 命名 | 说明 |
|---|---|---|
| 新图片目录 | `images_<round>/` | 一轮一个目录，不要往旧目录里混图 |
| 标签 | `labels/<stem>.txt` | 追加式，同名即报错 |
| 训练/验证列表 | `train_strat_<round>.txt` / `val_strat_<round>.txt` | 旧列表作前缀 |
| 本轮新增验证列表 | `val_strat_<round>_new.txt` | 自动生成，便于核对 |
| 配置 | `config_sw_s4_<round>.yaml` | 从 `config_more_template.yaml` 复制 |
| 切块数据集 | `dataset_strat_<round>/` | 每轮独立目录 |
| silie 素材 | `silie_crops_<round>/` | 每轮独立目录 |
| 训练 run | `runs_strat/sw_s4_<round>/` | `--tag sw_s4_<round>` |
| 评估结果 | `validation_results_<round>/` | 每轮独立 |
| 导出 | `export_<round>/` | `--out-dir` 指定 |
| SOP 记录 | `SOP_<product>_<round>.md` | 本轮实测写在这里，不写进本文件 |

**验证集的"代"（generation）**：验证集是逐轮累加的，必须分段看

| 段名 | 含义 | 怎么用 |
|---|---|---|
| `old` | 第一轮的老 holdout | 主结论依据（最干净） |
| `more` / 更早的段 | 中间轮次新增的 holdout | 跨版本对比，绝对值略偏乐观 |
| `new` | 本轮新增的 holdout | 与训练图同批次相邻帧，只看趋势 |

在配置里用 `val_groups` 声明前两代，**没落进任何段的 val 图自动归入 `new`**。

---

## 2. 步骤 1：入库前检查（5 分钟，能省掉后面几小时）

```bat
set PY=F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe
set DS=D:\path\to\dataset_root
set ROUND=more3
```

逐项确认：

1. **数量对齐**：`images_<round>` 里 `.jpg` 与 `.json` 数量相等；
2. **尺寸一致**：JSON 的 `info.width/height` 与图片实际尺寸一致（脚本会做，但先看一眼更省事）；
3. **类别名合法**：只能是 `silie` / `fanzhe`（大小写、尾随空格都会被 `strip().lower()` 归一化，
   但拼错的类别会被判为 unknown 并让脚本非 0 退出）；
4. **无重名**：新图的 stem 不能和 `labels/` 里已有的重名（重名的图 = 旧图翻拍/复用，
   混进来会造成训练/验证泄漏）。`add_more_labels.py` 会直接拒绝；
5. **多边形完整**：`segmentation` 至少 3 个点（只有 bbox 的标注也能用，切块会跳过无多边形的对象，
   但那样这类对象就没有 mask）。

> 判断"这批新图有没有负样本"很关键：全是正样本时，过杀只能靠**历史负样本图的背景 tile 全保留**压制；
> 如果这批里有负样本，模型会更好。这个结论要写进本轮 SOP。

---

## 3. 步骤 2：追加标签（append-only）

```bat
%PY% scripts\add_more_labels.py --config config_sw_s4_%ROUND%.yaml
```

它做什么：ISAT JSON 的每个对象 → YOLO 行 `class cx cy w h`（类别 1=silie，2=fanzhe），
写入 `labels/<stem>.txt`。

**硬规则**

- 目标 label 已存在 → **整批中止，一个文件都不写**（先做完全量重名检查再动手）；
- 空的 label 文件是合法的（纯背景负样本图），会在报告里计为 `empty_labels`；
- 报告落 `logs/labels_<round>_report.json`。

期望输出与判定：

```
jpg=46 written=46 empty=0 lines=65 silie=0 fanzhe=65
```

| 字段 | 判定 |
|---|---|
| `written == jpg` | 必须相等 |
| `existing_collisions == 0` | 否则中止，先查重名 |
| `missing_json`、`unknown_categories`、`size_mismatch` 为空 | 否则非 0 退出，必须修 |
| `empty_labels` | 允许 >0（负样本图），但要和预期一致 |
| `objects.fanzhe / objects.silie` | 记录下表，写进本轮 SOP，用于解释指标变化 |

---

## 4. 步骤 3：追加划分（旧列表严格前缀 + 新图 8:2）

```bat
%PY% scripts\split_more.py --config config_sw_s4_%ROUND%.yaml
```

策略：

1. 上一轮 `train_strat_<prev>.txt` / `val_strat_<prev>.txt` **逐行原样**作为新列表前缀；
2. 只对本轮新图按**类别组合**分组（`neg` / `silie-only` / `fanzhe-only` / `both`）；
3. 组内随机 8:2（`seed=42`），组内样本数 < `min_group`（默认 5）时该组不进 val（避免 val 里出现孤例）；
4. 全部通过断言后才落盘。

**必须通过的断言**（任一失败即抛异常、不写文件）

| 断言 | 为什么 |
|---|---|
| 旧行是新行的严格前缀 | 保证历史 val 图像没被重新洗牌 |
| train/val 无交集 | 防泄漏 |
| train、val 内部无重复 stem | 防同一图进两次 |
| `image_dirs` 全集 == train ∪ val | 防漏图、防多出来的图 |
| `--expect-*`（可选） | 人工核对数量，防止脚本"静默跑偏" |

期望输出：

```
old train/val=241/60 new=37/9 total=278/69
  fanzhe-only: 46 -> 37/9
coverage: 347 images, missing=0, extra=0
```

> 数量含义：`total_train / total_val` 必须等于 `image_dirs` 全部图片数之和。
> 报告落 `logs/split_<round>_report.json`。

---

## 5. 步骤 4：派生本轮配置

```bat
copy config_more_template.yaml config_sw_s4_%ROUND%.yaml
```

必须改的地方（其余保持与上一轮一致）：

| 键 | 改成 |
|---|---|
| `project_root` / `round_tag` | 数据集根目录 / 本轮标记 |
| `new_images_dirs` | 本轮新图目录（可多个） |
| `image_dirs` | **全量**图片目录（含所有历史轮次 + 本轮） |
| `labels_dir` / `logs_dir` | 不变 |
| `prev_train_list` / `prev_val_list` | **上一轮**的列表 |
| `train_list` / `val_list` | 本轮列表（输出） |
| `val_groups` | 前几代 holdout（累加，别丢老段） |
| `dataset_dir` / `val_full_txt` / `silie_crops_dir` | 本轮新目录 |
| `val_parity_refs` | 历史 `dataset_strat*/val_full`（可选，做 mask 一致性校验） |
| `out_dir` / `export_dir` | 不变 / 本轮导出目录 |

**切块相关参数为什么这么定**（这套值在多次过杀优化中验证过，不要随意改）

| 键 | 值 | 理由 |
|---|---|---|
| `tile_size` / `stride` | 640 / 512 | 与推理口径、历史数据集一致 |
| `bg_keep_ratio` | 0.30 | 正样本图里纯背景 tile 只留 30%，防止背景压倒缺陷 |
| `bg_keep_ratio_negative` | 1.0 | **负样本图的背景 tile 全保留**，这是压过杀的主力 |
| `bg_keep_ratio_val` | 0.12 | val 侧背景比例固定，保证跨轮指标可比 |

> `seed` 必须与上一轮相同（42）。因为新列表 = 旧列表 + 追加行、RNG 顺序也一致，
> **前缀图片的 tile 会与上一轮逐像素一致**，这一点会在步骤 7 被验证。

---

## 6. 步骤 5：silie 素材与切块

```bat
%PY% scripts\preprocess_silie_crops_more.py --config config_sw_s4_%ROUND%.yaml --report crops_%ROUND%_report.json
%PY% scripts\convert_strat_b_more.py       --config config_sw_s4_%ROUND%.yaml
```

### 6.1 silie 素材（copy-paste 增广用）

- 从训练集的每张 silie 图里抠出多边形外扩 15 px 的小块，输出 `*_img.jpg` + `*_mask.png`；
- 只扫 `train_list`（不含 val，防泄漏）；
- 每轮报告名独立（`crops_<round>_report.json`），不覆盖上一轮；
- 本轮没有 silie 对象时数量为 0：此时要么 `require_silie_crops: false`（校验放过），
  要么把 `copy_paste_prob` 设 0，否则训练时 dataset 找不到素材会报错。

### 6.2 切块

| 情况 | 处理 |
|---|---|
| tile 内有缺陷 | 全部保留 |
| tile 是背景，且属于**负样本图** | 全部保留（`bg_keep_ratio_negative`） |
| tile 是背景，属于正样本图（train） | 按 `bg_keep_ratio` 抽样保留 |
| tile 是背景（val） | 按 `bg_keep_ratio_val` 抽样保留 |
| 边缘 tile 起点重复 | 起点去重（`0, stride, …, n-tile`），避免同位置重复写 |

val 输出按代分文件：`val_full.txt`（全部）、`val_full_<group>.txt`（每代一个）、`val_full_new.txt`（本轮新增）。

期望输出：

```
train: images=278 neg_images=34 tiles=4508 defect=1879 bg=2629 neg_bg_kept=1020 pos_bg=1609/5441 ...
val:   images=69  neg_images=8  tiles=638  defect=443  bg=195  val_bg=195/1627 ...
val_full: {'combined': 69, 'new': 9, 'old': 43, 'more': 17}
```

判读要点：

- `tiles` 相对上一轮应增加约「新图数量 × 每图 tile 数 × 保留率」（640/512 下 3000×2600 的图约 30 tile/张）；
- `val_full.combined` 必须等于 `val_list` 行数，且 `new + Σgroups == combined`（脚本内部断言）；
- `defect_tiles / tiles` 明显下降 → 新图里缺陷占比太低，考虑加大新图或调 `bg_keep_ratio`。

---

## 7. 步骤 6：数据集自检（不进训练，先让它说 OK）

```bat
%PY% scripts\validate_dataset_more.py --config config_sw_s4_%ROUND%.yaml
```

六组检查，任一失败都会在末尾打印 `[FAIL] [...]` 并非 0 退出：

| 组 | 检查内容 | 期望 |
|---|---|---|
| labels | 每个图片目录的每张图都有 label；无孤儿 label；每行 5 字段；类别 ∈ {1,2}；坐标 ∈ [0,1] | `label_files == images`，`orphan=0`，`bad_rows=0` |
| split | 旧列表是前缀；train/val 不相交；**覆盖全部图片**；文件都存在；各代之和 = val 总数 | `covers_all_images=True`、`overlap=0` |
| crops | img/mask 成对；mask 取值 ∈ {0,1}；前景非空 | 成对且非空（无 silie 时设 `require_silie_crops: false`） |
| tiles | img/mask 成对、640×640、mask 取值 ⊆ {0,1,2} | `bad=0` |
| val_full | 每行 `image<TAB>mask` 可读、尺寸一致、mask 取值 ⊆ {0,1,2} | 各 subset 都无 missing |
| parity | 老段的 mask 与历史 `dataset_strat*/val_full` **逐像素相同** | `0 mismatch` |

> parity 这项是这套流程的"防翻车保险"：它证明老 holdout 的数据没被这轮改动碰到。
> 第一次跑出来 `mismatch=0`，之后的指标对比才是可信的。

---

## 8. 步骤 7：冒烟 + 正式训练

### 8.1 冒烟（1 epoch，3–5 分钟）

```bat
%PY% ..\scripts\pipeline\train_strat_b.py --config config_sw_s4_%ROUND%.yaml --tag sw_s4_%ROUND%_smoke --epochs 1 --no_resume
```

判读：`train tiles=... val tiles=...` 与步骤 6 的 `dataset` 数字一致；跑完不报错；
首轮 mIoU 大约 0.3–0.5（从 ADE20K 初始化，1 epoch 只需证明链路通）。

### 8.2 正式训练

```bat
%PY% -u ..\scripts\pipeline\train_strat_b.py --config config_sw_s4_%ROUND%.yaml --tag sw_s4_%ROUND% --no_resume > logs\train_sw_s4_%ROUND%.log 2>&1
```

| 参数 | 值（除数据外不要改） |
|---|---|
| 初始化 | `model_ckpt`（ADE20K），3 类头 |
| epochs / patience | 5000 / 100 |
| batch / workers | 16 / 4 |
| optimizer / lr / wd | AdamW / 6e-05 / 0.01 |
| LR | polynomial `(1-step/total)^0.9` |
| AMP / clip | fp16 + GradScaler / 1.0 |
| loss | Focal 1.0 + Dice 1.0 + Lovasz 1.0（gamma 2.0，alpha [0.8,2.0,1.0]） |

**时长估算**：先看日志里的 `(Ns)`，第一个 epoch 含 warmup，用第 2–3 个 epoch 的稳定值。
`tiles` 越多越慢，经验值 4000 tile ≈ 95 s/epoch（RTX 3090），4500 tile ≈ 115 s/epoch。
最好轮次通常在 ep300–450，早停 ≈ best + patience，据此估总时长。

**训练期间禁止**：跑 eval、跑 export、跑另一个训练。两个进程抢内存会让 DataLoader worker
抛 `MemoryError`（见 §12 常见问题 1），训练直接崩、ckpt 可能被写坏。

**断点**：`runs_strat\<tag>/ckpt.pt` 每个 epoch 覆盖；崩溃后去掉 `--no_resume` 即可续训。
若 ckpt 大小明显小于正常值（< 300 MB），说明是崩溃时写坏的，删掉 run 目录重来。

---

## 9. 步骤 8：验证对比

```bat
%PY% scripts\eval_compare_more.py --config config_sw_s4_%ROUND%.yaml ^
    --runs sw_s4_<prev>,sw_s4_%ROUND% --out-dir validation_results_%ROUND%
```

- 同一套推理口径：640 tile / 448 stride / batch 16 / fp16 / no TTA / 覆盖率加权平均 logits；
- 每个 run × 每个子集（`combined` + `val_groups` 各代 + `new`）各出一份 JSON + per-image CSV，
  末尾汇总 `summary.json` / `summary.csv` / `summary.md`；
- `--sanity-ref` + `--sanity-key`：拿**上一轮模型在 `old` 段**的数字与历史 JSON 对比，
  差异 ≤1e-3 才说明本轮评估环境没变（复现性检查，务必做一次）。

判读顺序（重要）：

1. 先看 sanity 是否通过 —— 不通过就别信后面的数；
2. 再看 `old` 段 mIoU / silie / fanzhe：**这是唯一能跨轮直比的数字**；
3. 看负样本假阳（`neg_avg_fp` / `neg_gt100` / `neg_clean`）：过杀不能恶化；
4. 看 `pred_area_ratio`（预测缺陷面积/GT 面积）：< 1 偏保守（漏检多），> 1 偏激进（过杀多）；
5. `new` 段只作趋势参考：它与本轮训练图同批次相邻帧，一定偏乐观；
6. 决策：老段不退步 + 新段提升 + 过杀不恶化 → 新版可作主用；否则保留旧版回退。

---

## 10. 步骤 9：导出与部署

```bat
rem 确认 GPU 空闲后再执行
%PY% scripts\export_engine_more.py --config config_sw_s4_%ROUND%.yaml ^
    --run sw_s4_%ROUND% --name <product>_%ROUND% --out-dir D:\path\to\export_%ROUND%
rem 需要给 C++ 测试工程一份副本时再加：
rem   --deploy-dir D:\path\to\deploy_cpp\models
```

| 产物 | 说明 |
|---|---|
| `segformer_<name>_b1_640.onnx` | opset 17，输入 `pixel_values` 动态 batch 1–16 |
| `segformer_<name>_b1_fp16_640.engine` | fp16，min 1 批 / opt-max 16 批，workspace 4096 |
| `export_report_<name>.json` | 两个文件的字节数与 SHA256 |

验证：

```bat
trtexec --loadEngine=<engine> --iterations=10 --warmUp=500 --avgRuns=10
```

看到 `&&&& PASSED` 即通过。engine 与 TensorRT 版本 + GPU 绑定，换机器必须重建。

**部署前建议再做一次 C++ / PyTorch 的掩膜对比**（`scripts/score_masks.py`），
mIoU 差异 ≤0.01 才算通过（历史上 fp16 与 PyTorch 差异约 0.0002）。

---

## 11. 一键串联

```bat
run_add_more.bat config_sw_s4_more3.yaml sw_s4_more3
rem 可选开关：--skip-smoke --skip-train --skip-export --skip-eval
```

步骤与日志：

| 步 | 动作 | 失败即停 |
|---|---|---|
| 1 | `add_more_labels` | ✔ |
| 2 | `split_more` | ✔ |
| 3 | `preprocess_silie_crops_more` | ✔ |
| 4 | `convert_strat_b_more` | ✔ |
| 5 | `validate_dataset_more` | ✔ |
| 6 | 冒烟 1 epoch（tag `<tag>_smoke`） | ✔ |
| 7 | 正式训练（输出进 `logs\train_<tag>.log`） | ✔ |
| 8 | 导出 ONNX + fp16 engine | ✔ |
| eval | 自评（仅本轮 run） | ✔ |

统一日志：`more_images_test\logs\run_add_more_<tag>.log`（第 1–5 步与 7–8 步都追加在里面）。

---

## 12. 验收清单

- [ ] `labels/` 新增数量 == 新图数量，`existing_collisions == 0`，无 unknown/size_mismatch
- [ ] 新 `train_strat/total` + `val_strat/total` == `image_dirs` 全部图片数
- [ ] 旧列表是新列表的严格前缀（`split_<round>_report.json` 中 `*_prefix_ok: true`）
- [ ] train/val 交集 0，`covers_all_images: true`
- [ ] `val_full` 各代之和 == `combined`，且各代 mask 与历史数据集 parity = 0 mismatch
- [ ] tile 数、缺陷 tile 数、背景 tile 数与上一轮趋势合理（缺陷占比没有异常下跌）
- [ ] 冒烟 1 epoch 通过；正式训练 `logs\train_sw_s4_<round>.log` 无 Traceback
- [ ] 评估 sanity 通过（上一轮模型在 `old` 段复现历史数字，≤1e-3）
- [ ] `old` 段：mIoU 不退步、负样本假阳不恶化、`pred_area_ratio` 在 0.9–1.1
- [ ] 导出 ONNX/engine 生成 + `trtexec` PASSED + `export_report` 有 SHA256
- [ ] 历史产物（旧 `dataset_strat*`、旧 run、旧 `export*`、旧 engine）逐个确认未被修改
- [ ] 生产 dll 目录未被改动（如有）

---

## 13. 常见问题

**1. 训练中途 `RuntimeError: Caught MemoryError in DataLoader worker process N`，末尾
`numpy ... Unable to allocate X MiB`**
系统内存被打满（不是显存）。原因通常是同机还跑着评估/导出/另一个训练。
处理：确认无其它大内存进程后重跑；若反复出现，把 `num_workers` 降到 0–2，或减小
`batch_size`（但会偏离历史口径，需在 SOP 里注明）。崩溃时 `ckpt.pt` 可能被写坏，
先看文件大小是否正常，异常就删 run 目录重来。

**2. 训练启动即报 `Couldn't open shared file mapping ... error code: 1455`**
Windows 共享内存/页面文件不足，同样多发生在内存紧张时。处理同问题 1。

**3. `add_more_labels` 直接退出，提示 `N new images already have labels`**
新图与已有 label 重名 → 新目录里混进了旧图（或这批图之前已入库）。这不是 bug，
请核对是不是重复投放；确需重标就先确认旧的标签可以删，再手工接线，不要改脚本绕过。

**4. `split_more` 报 `split does not cover all images`**
`image_dirs` 少了某个历史图片目录，或者多了本轮还没标注的目录。

**5. `validate_dataset_more` 报 `crop problems`**
本轮没有 silie 对象（crops=0）。两种处理：设 `require_silie_crops: false`，
或把 `copy_paste_prob` 设为 0。

**6. `trtexec ... Failed to parse onnx file`**
ONNX 没真正生成。检查 `--out-dir` 是否被传成了**相对路径**（脚本已强制转绝对路径，
如果还报，先确认 onnx 文件存在且大小 ≈ 55 MB）。

**7. `trtexec ... Engine set up failed`**
多半是 GPU 显存/workspace 不足（训练在跑）。确认 `nvidia-smi` 空闲后重试。

**8. engine 加载失败 / 版本不匹配**
engine 与目标机器的 `nvinfer.dll` 必须同一 TensorRT 版本、同一 GPU 架构，换机重建。

**9. 评估数字比上一轮"全面变好"却不敢用**
先查 sanity 有没有过；再确认 `new` 段是否被当成了主结论。老段（`old`）才是决策依据。

**10. 训练很久都不早停**
看日志 `(Ns)` 与 `best mIoU` 的变化。数据量增加后 best 会明显后移（可能 ep400+），
这是正常的；不要在中途改 `patience` 重启，否则与上一轮口径不一致。

---

## 14. 与基础工程的关系

- 本目录脚本**不修改**上级 `scripts/` 与 `scripts/pipeline/`，只读取
  `pipeline/train_strat_b.py`（训练）与 `pipeline/export_best_onnx.py`（导出）；
- `convert_strat_b_more.py` / `validate_dataset_more.py` / `eval_compare_more.py` 是自包含实现，
  不依赖上级同名脚本，可以单独拷到别处用（只有训练和导出需要上级 `pipeline/`）；
- 基础工程的 `SOP_cemian1103.md` 描述"从零做一轮"；本文件描述"在已有基础上加一轮"。
  两者共用同一套训练配方，冲突时以本文档的"加图轮"约束为准（前缀、分代 val、parity 校验）。
- 如果要把这里的改进回同步到 hefeic1 的生产数据集目录，注意两处路径差异，
  并保持 `*_more*.py` 的历史文件名不变，避免已有 SOP 的引用失效。

---

## 15. 命令速查

```bat
set PY=F:\HymsonSoftWare\MiniForge\envs\yolov10\python.exe
set CFG=config_sw_s4_more3.yaml
set R=more3

%PY% scripts\add_more_labels.py             --config %CFG%
%PY% scripts\split_more.py                  --config %CFG%
%PY% scripts\preprocess_silie_crops_more.py --config %CFG% --report crops_%R%_report.json
%PY% scripts\convert_strat_b_more.py        --config %CFG%
%PY% scripts\validate_dataset_more.py       --config %CFG%

%PY% ..\scripts\pipeline\train_strat_b.py --config %CFG% --tag sw_s4_%R%_smoke --epochs 1 --no_resume
%PY% -u ..\scripts\pipeline\train_strat_b.py --config %CFG% --tag sw_s4_%R% --no_resume > logs\train_sw_s4_%R%.log 2>&1

%PY% scripts\eval_compare_more.py  --config %CFG% --runs sw_s4_more2,sw_s4_%R% --out-dir validation_results_%R% ^
     --sanity-ref validation_results_more2\sw_s4_more2_old.json --sanity-key sw_s4_more2_old

%PY% scripts\export_engine_more.py --config %CFG% --run sw_s4_%R% --name zhengmian_%R%

run_add_more.bat %CFG% sw_s4_%R%
```
