# roadmap_improve.py 命令行指南

以下命令在 Windows PowerShell 中运行。先进入项目目录，使用 Python 3.10 或更高版本。首次使用时安装依赖。

```powershell
Set-Location E:\Deep_Learning_Final
python -m pip install -r requirements.txt
```

## 1. 从训练到查看地图

按顺序复制下面四条命令，即可用基础训练集训练方案 C，在基础验证集预测、评估并画出 scene-0103。输出目录自动创建，重复运行会覆盖同名输出。比较不同实验时请更换文件名。

```powershell
python roadmap_improve.py train --input data/train.json --truth data/train_truth.json --geometry signed --epochs 100 --neg-weight 2 --output tmp/cli_demo/C.json
python roadmap_improve.py predict --input data/val.json --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion distance --output tmp/cli_demo/val.json
python roadmap_improve.py evaluate --input tmp/cli_demo/val.json --truth data/val_truth.json --output tmp/cli_demo/val_metrics.json
python roadmap_improve.py plot --input tmp/cli_demo/val.json --truth data/val_truth.json --scene scene-0103 --output tmp/cli_demo/val_0103.svg
```

| 子命令 | --input 读取什么 | --truth 的用法 | --output 写出什么 |
|---|---|---|---|
| train | 训练候选 | 必填，同一训练集的标签 | 模型 JSON，含网络参数、标准化参数和几何版本 |
| predict | 待预测的候选 | 无此参数 | 预测 JSON，含候选得分、已关联的折线对、融合结果及来源 |
| evaluate | predict 的输出 | 必填，对应划分的标签 | 指标 JSON，含各场景结果、场景均值和 PR 数据 |
| plot | predict 的输出 | 可选，提供后显示黑色虚线参考线 | 单个场景的 SVG |

四条命令都必须指定 `--input` 和 `--output`。用浏览器打开 SVG，悬停查看折线 ID 和来源。要画另一个验证场景，把 `--scene` 改成 `scene-0796` 并换一个输出名。省略该参数只画第一个场景。

## 2. 训练参数 train

| 参数 | 默认值 | 用法 |
|---|---|---|
| --baseline | 关闭 | 加上此开关使用 5 维特征，仍沿用改版的候选筛选逻辑 |
| --endpoint-only | 关闭 | 使用 6 维特征，在前 5 维上增加端点外推误差 |
| --geometry | signed | 可选 legacy、local、signed，见下表 |
| --epochs | 100 | 训练轮数，例如 --epochs 50 |
| --neg-weight | 5、6 维为 1，7 维为 2 | 正样本权重固定为 1。这里填正数，表示负样本权重 |

两个维度开关互斥。都不加时使用 7 维，进一步增加重叠比例。前 5 维依次是横向距离、方向差、X 方向重叠长度、帧间隔、两条观测中较低的置信度。

| 方案 | --geometry | 两条折线相接或分离时的方向差 | 分离时的第 3 维 |
|---|---|---|---|
| A | legacy | 记为 0 | 0 |
| B | local | 用相邻端点附近的局部方向计算 | 0 |
| C | signed | 同 B | 间隙长度的负值 |

复现 A、B、C 时均用基础训练集、7 维、100 轮、负样本权重 2。只改变几何版本和输出文件名。下面的循环一次训练 A 和 B，C 沿用第 1 节的结果。

```powershell
foreach ($g in 'legacy','local') {
    python roadmap_improve.py train --input data/train.json --truth data/train_truth.json --geometry $g --epochs 100 --neg-weight 2 --output "tmp/cli_demo/$g.json"
}
```

做特征维度消融时，三组都应显式指定相同的 `--neg-weight` 和 `--geometry`，防止默认损失权重随维度变化。要复现老师原始流程，请使用 `roadmap.py`。

## 3. 预测参数 predict

| 参数 | 默认值 | 用法 |
|---|---|---|
| --method | 必填 | stack 直接叠加观测，rule 按距离和方向打分，mlp 使用训练模型 |
| --model | 无 | mlp 必填，指向训练输出的模型 JSON。stack、rule 省略 |
| --threshold | 0.5 | 分数达到阈值的候选进入一对一贪心匹配，仍可能因冲突被舍弃 |
| --fusion | equal | equal 等权，confidence 按观测置信度加权，distance 按观测位置与采样点的纵向距离加权，越近权重越高 |
| --geometry | 自动 | 新模型从 JSON 读取，手动指定须与模型一致。旧模型缺失该字段时默认 local，复现 my_runs5 用 legacy。无模型时默认 signed |
| --jitter | 0 | 每帧给全部观测施加同一个随机 Y 偏移，参数为高斯噪声标准差，单位 m |
| --bias | 0 | 对每个场景后半段帧额外施加固定 Y 偏移，单位 m |
| --seed | 42 | 控制预测时随机扰动，训练随机种子另行固定 |

**最终方案 C 需要显式写 --fusion distance。** 只改变融合规则无需重新训练。以下循环固定模型和阈值，分别导出三套预测及指标。

```powershell
foreach ($f in 'equal','confidence','distance') {
    python roadmap_improve.py predict --input data/val.json --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion $f --output "tmp/cli_demo/val_$f.json"
    python roadmap_improve.py evaluate --input "tmp/cli_demo/val_$f.json" --truth data/val_truth.json --output "tmp/cli_demo/val_${f}_metrics.json"
}
```

三种融合均会对同一轨迹内不超过 3 m 的 X 方向空隙进行线性插值。报告中的“原版等权”无法仅靠 `--fusion equal` 复现。候选筛选阈值、同帧关联、插值开关、隐藏层宽度、学习率和批大小目前也没有命令行开关。

## 4. RGB 验证和测试集预测

### 冻结方案 C

先运行第 1 节。保持模型、阈值和融合规则不变，换用 RGB 候选。输入是已提取的折线 JSON，无需直接传入图片。

```powershell
python roadmap_improve.py predict --input data/val_rgb.json --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion distance --output tmp/cli_demo/val_rgb.json
python roadmap_improve.py evaluate --input tmp/cli_demo/val_rgb.json --truth data/val_rgb_truth.json --output tmp/cli_demo/val_rgb_metrics.json
python roadmap_improve.py plot --input tmp/cli_demo/val_rgb.json --truth data/val_rgb_truth.json --scene scene-0103 --output tmp/cli_demo/val_rgb_0103.svg
```

### RGB 单独训练的拓展实验

负样本权重为 48/132。参数接收小数，可让 PowerShell 先计算比值。单独保存模型，避免覆盖正式评分用的 C。

```powershell
python roadmap_improve.py train --input data/train_rgb.json --truth data/train_rgb_truth.json --geometry signed --epochs 100 --neg-weight $(48/132) --output tmp/cli_demo/rgb_bal.json
python roadmap_improve.py predict --input data/val_rgb.json --method mlp --model tmp/cli_demo/rgb_bal.json --threshold 0.5 --fusion distance --output tmp/cli_demo/val_rgb_bal.json
python roadmap_improve.py evaluate --input tmp/cli_demo/val_rgb_bal.json --truth data/val_rgb_truth.json --output tmp/cli_demo/val_rgb_bal_metrics.json
```

### 正式测试预测

两个测试集均沿用基础训练集训练的 C。项目未提供测试真值，可以预测并绘图，无法本地评估。绘图时省略 `--truth`。

```powershell
foreach ($split in 'test','test_rgb') {
    python roadmap_improve.py predict --input "data/$split.json" --method mlp --model tmp/cli_demo/C.json --threshold 0.5 --fusion distance --output "tmp/cli_demo/$split.json"
}
python roadmap_improve.py plot --input tmp/cli_demo/test_rgb.json --scene scene-0655 --output tmp/cli_demo/test_rgb_0655.svg
```

## 5. 如何查看六项指标

`evaluate --tolerance 0.65` 指定地图几何匹配容差，单位 m，默认 0.65。关联分数阈值由预测阶段的 `--threshold` 设置。下面的命令读取第 1 节结果。

```powershell
$m = Get-Content tmp/cli_demo/val_metrics.json -Raw -Encoding UTF8 | ConvertFrom-Json
$m.candidate_pr | Where-Object { $_.threshold -eq 0.5 } | Format-List threshold, precision, recall
$m.scene_mean | Format-List false_merge_rate, coverage, duplicate_coverage_x_m, matched_lateral_mae_m
```

第一组输出的 precision 和 recall 按全部候选对在该阈值下的得分统计，发生在贪心匹配之前。PR 表阈值从 0 到 1，步长 0.01。stack 不打分，PR 表为空。

第二组依次是错误合并率、地图覆盖率、重复覆盖长度（m）和匹配点横向平均绝对误差（m）。比例乘 100 后写成百分数。`null` 表示该项无法计算。各场景明细见 `scenes`。

查看完整帮助可运行 `python roadmap_improve.py --help`，或在子命令后加 `--help`，例如 `python roadmap_improve.py predict --help`。

