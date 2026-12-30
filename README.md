# roadmap_improve.py 使用指南

> 环境要求：**Windows PowerShell** + **Python 3.10+**。  
> 先进入项目根目录，首次运行前安装依赖：

```powershell
python -m pip install -r requirements.txt
```

整个脚本分为 4 个步骤（子命令）：**`train`（训练）→ `predict`（预测关联与融合）→ `evaluate`（算指标）→ `plot`（画图）**。  
所有命令的 `--output` 目录会自动创建；**如果重复运行且文件名相同，旧文件会被直接覆盖**，做对比实验时记得改输出文件名。

---

## 1. 快速上手：一键跑通全流程（方案 C）

按顺序复制下面 4 条命令，即可完成：**在基础训练集训练“方案 C” → 在基础验证集预测 → 评估指标 → 导出 `scene-0103` 的可视化地图**。

```powershell
# 1. 训练模型
python roadmap_improve.py train --input data/train.json --truth data/train_truth.json --geometry signed --epochs 100 --neg-weight 2 --output tmp/cli_demo/C.json

# 2. 模型预测（注意：最终方案 C 必须加上 --fusion distance）
python roadmap_improve.py predict --input data/val.json --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion distance --output tmp/cli_demo/val.json

# 3. 评估指标
python roadmap_improve.py evaluate --input tmp/cli_demo/val.json --truth data/val_truth.json --output tmp/cli_demo/val_metrics.json

# 4. 画出单个场景地图（SVG）
python roadmap_improve.py plot --input tmp/cli_demo/val.json --truth data/val_truth.json --scene scene-0103 --output tmp/cli_demo/val_0103.svg
```

**怎么看结果图**：直接把生成的 `.svg` 拖进浏览器打开，鼠标悬停在折线上就能看到它的 ID 和来源（黑色虚线是真值参考线）。  
想看另一个验证场景，把 `--scene` 换成 `scene-0796` 并改一下输出文件名即可；不加 `--scene` 默认只画第一个场景。

### 四个子命令分别是干嘛的？

| 子命令 | `--input` 传什么 | `--truth` 怎么传 | `--output` 生成什么 |
| :--- | :--- | :--- | :--- |
| `train` | 训练集候选数据 | **必填**，对应训练集真值 | 模型文件（含权重、标准化参数、几何版本） |
| `predict` | 待预测的候选数据 | 不用传 | 预测结果（候选得分、关联的折线对、融合后地图及来源） |
| `evaluate` | `predict` 的输出文件 | **必填**，对应数据集真值 | 评估指标 JSON（分场景结果、均值、PR 曲线数据） |
| `plot` | `predict` 的输出文件 | **选填**（传了会画出黑色虚线真值） | 单个场景的 SVG 矢量图 |

*(注：所有子命令都必须显式写 `--input` 和 `--output`。)*

---

## 2. 怎么看六项评估指标

`evaluate` 默认使用 `0.65 m` 作为几何匹配容差（可用 `--tolerance` 修改）；关联分数阈值则在 `predict` 阶段由 `--threshold` 决定。

运行下面这几行 PowerShell 命令，可以直接把第 1 节跑出来的**六项核心指标**打印在终端里：

```powershell
$m = Get-Content tmp/cli_demo/val_metrics.json -Raw -Encoding UTF8 | ConvertFrom-Json

# 前 2 项：阈值 0.5 下的候选对 Precision 和 Recall
$m.candidate_pr | Where-Object { $_.threshold -eq 0.5 } | Format-List threshold, precision, recall

# 后 4 项：地图级指标（错误合并率、覆盖率、重复覆盖长度、横向平均误差）
$m.scene_mean | Format-List false_merge_rate, coverage, duplicate_coverage_x_m, matched_lateral_mae_m
```

指标说明：
* **Precision / Recall**：按所有候选对的打分在阈值 `0.5` 下统计，算的是**一对一贪心匹配之前**的分类表现。JSON 里的 `candidate_pr` 记录了阈值从 `0` 到 `1`（步长 `0.01`）的完整 PR 表；`stack` 方法不打分，所以该表为空。
* **后四项（`scene_mean`）**：依次为**错误合并率**、**地图覆盖率**、**重复覆盖长度（单位 m）**、**匹配点横向平均绝对误差（单位 m）**。其中比例类指标乘以 100 就是百分比；若显示 `null` 说明该项无法计算。每个场景的单独指标在 JSON 的 `scenes` 字段里。

---

## 3. 常见实验怎么跑

### 实验 A/B/C（几何特征对比）
第 1 节已经跑完了方案 C（`signed`），下面循环一次补齐方案 A（`legacy`）和方案 B（`local`）。三者统一用基础训练集、7 维特征、100 轮、`--neg-weight 2`：

```powershell
foreach ($g in 'legacy','local') {
    python roadmap_improve.py train --input data/train.json --truth data/train_truth.json --geometry $g --epochs 100 --neg-weight 2 --output "tmp/cli_demo/$g.json"
}
```

### 融合策略对比（无需重新训练）
固定已经训好的 `C.json` 和阈值 `0.5`，直接批量跑三种融合规则并算指标：

```powershell
foreach ($f in 'equal','confidence','distance') {
    python roadmap_improve.py predict --input data/val.json --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion $f --output "tmp/cli_demo/val_$f.json"
    python roadmap_improve.py evaluate --input "tmp/cli_demo/val_$f.json" --truth data/val_truth.json --output "tmp/cli_demo/val_${f}_metrics.json"
}
```

### RGB 数据集实验

1. **直接用基础集训好的方案 C 测 RGB 验证集**（先确保第 1 节已生成 `C.json`）：

```powershell
python roadmap_improve.py predict --input data/val_rgb.json --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion distance --output tmp/cli_demo/val_rgb.json
python roadmap_improve.py evaluate --input tmp/cli_demo/val_rgb.json --truth data/val_rgb_truth.json --output tmp/cli_demo/val_rgb_metrics.json
python roadmap_improve.py plot --input tmp/cli_demo/val_rgb.json --truth data/val_rgb_truth.json --scene scene-0103 --output tmp/cli_demo/val_rgb_0103.svg
```

2. **拓展实验：在 RGB 训练集上单独重训**（负样本权重为 `48/132`，直接让 PowerShell 算小数；输出改名保存，别把正式用的 `C.json` 覆盖了）：

```powershell
python roadmap_improve.py train --input data/train_rgb.json --truth data/train_rgb_truth.json --geometry signed --epochs 100 --neg-weight $(48/132) --output tmp/cli_demo/rgb_bal.json
python roadmap_improve.py predict --input data/val_rgb.json --method mlp --model tmp/cli_demo/rgb_bal.json --threshold 0.5 --fusion distance --output tmp/cli_demo/val_rgb_bal.json
python roadmap_improve.py evaluate --input tmp/cli_demo/val_rgb_bal.json --truth data/val_rgb_truth.json --output tmp/cli_demo/val_rgb_bal_metrics.json
```

### 正式测试集预测（无真值，只出结果和图）
两个测试集都直接用第 1 节训好的 `C.json`，由于没有测试真值，无法跑 `evaluate`，画图时也不要传 `--truth`：

```powershell
foreach ($split in 'test','test_rgb') {
    python roadmap_improve.py predict --input "data/$split.json" --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion distance --output "tmp/cli_demo/$split.json"
}
python roadmap_improve.py plot --input tmp/cli_demo/test_rgb.json --scene scene-0655 --output tmp/cli_demo/test_rgb_0655.svg
```

---

## 4. 参数速查与注意事项

### `train` 训练参数

| 参数 | 默认值 | 干嘛用的 |
| :--- | :--- | :--- |
| `--baseline` | 关闭 | 只用 **5 维基础特征**（依然会走改版后的候选筛选逻辑） |
| `--endpoint-only` | 关闭 | 用 **6 维特征**（在 5 维基础上加“端点外推误差”） |
| `--geometry` | `signed` | 几何特征计算方式，可选 `legacy`（方案 A）/ `local`（方案 B）/ `signed`（方案 C） |
| `--epochs` | `100` | 训练轮数 |
| `--neg-weight` | 5/6 维默认 `1`，7 维默认 `2` | 负样本权重（正样本权重固定为 `1`，这里填正数） |

* **关于特征维度**：`--baseline` 和 `--endpoint-only` 不能同时加；**都不加默认用 7 维特征**（在 6 维基础上增加“重叠比例”）。前 5 维依次为：横向距离、方向差、X 方向重叠长度、帧间隔、两条观测中较低的置信度。
* **⚠️ 消融实验防踩坑**：做 5/6/7 维特征对比时，因为 5/6 维和 7 维的默认 `--neg-weight` 不一样，**三组必须手动指定相同的 `--neg-weight` 和 `--geometry`**，否则变量没控制住！
* **三种几何方案（A / B / C）的差异**：

| 方案 | `--geometry` | 折线相接或分离时的“方向差” | 折线分离时的“第 3 维特征” |
| :--- | :--- | :--- | :--- |
| **A** | `legacy` | 直接记为 `0` | 记为 `0` |
| **B** | `local` | 用相邻端点附近的局部方向算 | 记为 `0` |
| **C** | `signed` | 同方案 B | 记为**间隙长度的负值** |

### `predict` 预测参数

| 参数 | 默认值 | 干嘛用的 |
| :--- | :--- | :--- |
| `--method` | **必填** | `stack` 直接叠加观测；`rule` 按距离和方向打分；`mlp` 用训练好的模型预测 |
| `--model` | 无 | `--method mlp` 时**必填**，填模型 JSON 路径；用 `stack` 或 `rule` 时不填 |
| `--threshold` | `0.5` | 分数达标的候选才进入一对一贪心匹配（进入后仍可能因冲突被丢弃） |
| `--fusion` | `equal` | `equal` 等权；`confidence` 按观测置信度加权；`distance` 按采样点纵向距离加权（越近权重越高） |
| `--geometry` | 自动推断 | 新模型直接从 JSON 读（若手动指定必须与模型一致）；旧模型缺该字段时默认 `local`（复现 `my_runs5` 需手动写 `legacy`）；无模型时默认 `signed` |
| `--jitter` | `0` | 抗噪测试：每帧给所有观测加同一个随机 Y 偏移（高斯噪声标准差，单位 m） |
| `--bias` | `0` | 抗偏测试：给每个场景后半段帧额外加固定 Y 偏移（单位 m） |
| `--seed` | `42` | 仅控制预测阶段的随机扰动（训练随机种子已在代码里单独固定） |

### ⚠️ 这些设定目前改不了（代码里写死了）
1. **最终方案 C 记得显式加上 `--fusion distance`**（因为默认是 `equal`）。
2. 三种融合方式都会对同一轨迹内 **$\le 3\text{ m}$ 的 X 方向空隙做线性插值**，目前没有开关可以关掉。
3. 报告里提到的“原版等权”结果，**没法仅靠加 `--fusion equal` 复现**。
4. 以下超参/逻辑目前没有命令行参数可调：候选筛选阈值、同帧关联、插值开关、MLP 隐藏层宽度、学习率、批大小。

---

## 5. 查看完整帮助

想看全部参数细节，可以随时在终端跑 `--help`：

```powershell
python roadmap_improve.py --help
python roadmap_improve.py predict --help
```