# 连续前视图像的矢量地图融合

题目、评分和提交要求见《深度学习大作业_连续前视矢量地图融合.docx》。解压后进入包含 roadmap.py 的目录。使用 Python 3.10 以上及 NumPy 即可，无需 GPU、视觉模型权重或另行下载 nuScenes。

## 数据

本包从官方 nuScenes v1.0-mini 和 Map Expansion v1.3 提取了六个真实场景的连续路段，共 99 张 CAM_FRONT 关键帧。影像缩为 640×360，内参随像素坐标变换更新。保留官方时间戳、外参和参考位姿。每隔一个关键帧取样，并挑选了方向相对稳定、适合走廊坐标表示的连续片段。每个划分保留完整场景。选取的官方参考线实例跨划分无重复。

| 划分 | 场景 | 图像 |
|---|---|---:|
| 训练 | scene-1077、scene-0061 | 25 |
| 验证 | scene-0103、scene-0796 | 40 |
| 测试 | scene-0655、scene-1094 | 34 |

- images/ 是真实前视图像，可根据 JSON 中的 image 字段查看。
- data/{train,val,test}.json 是根据官方分隔线裁切并扰动得到的基础实验候选。噪声模拟重复、丢失和偏移，无需先实现视觉感知。
- data/{train,val,test}_rgb.json 是从这些真实图像使用颜色阈值、边缘检测和 Hough 线段检测，再经参考标定与平地求交得到的候选。包含遮挡、误检和几何偏差，可用于检验方法遇到真实视觉噪声时的表现。分数是启发式长度分数。
- 训练与验证的 *_truth.json 内含由官方 lane_divider 和 road_divider 截取的米制参考线，以及候选与参考实例的关联标签。RGB 候选按空间重叠与距离弱匹配，null 表示未获可靠匹配。测试评分文件单列给教师。

每帧在 JSON 中保留图像路径、frame_id、timestamp_us、K、相机到车体及车体到地图的 R 和 t。所有 points_xy_m 已统一到该场景的走廊平面坐标。X 沿选段总体前进方向，Y 向左，单位米。origin_world_xy_m 与 basis_corridor_to_world_xy 可用于恢复原地图坐标。每个预测的 id 在场景内唯一。

## 基础命令

```bash
python -m pip install -r requirements.txt
python roadmap.py train --input data/train.json --truth data/train_truth.json --output runs/model.json
python roadmap.py predict --input data/val.json --method stack --output runs/stack.json
python roadmap.py predict --input data/val.json --method rule --output runs/rule.json
python roadmap.py predict --input data/val.json --method mlp --model runs/model.json --output runs/mlp.json
python roadmap.py evaluate --input runs/stack.json --truth data/val_truth.json --output runs/stack_metrics.json
python roadmap.py evaluate --input runs/rule.json --truth data/val_truth.json --output runs/rule_metrics.json
python roadmap.py evaluate --input runs/mlp.json --truth data/val_truth.json --output runs/mlp_metrics.json
python roadmap.py plot --input runs/mlp.json --truth data/val_truth.json --scene scene-0103 --output runs/mlp.svg
python roadmap.py predict --input data/test.json --method mlp --model runs/model.json --output runs/test_submission.json
```

```bash
python -m pip install -r requirements.txt
python roadmap_improve.py train --input data/train.json --truth data/train_truth.json --output my_runs1/model.json
python roadmap_improve.py predict --input data/val.json --method stack --output my_runs1/stack.json
python roadmap_improve.py predict --input data/val.json --method rule --output my_runs1/rule.json
python roadmap_improve.py predict --input data/val.json --method mlp --model my_runs1/model.json --output my_runs1/mlp.json
python roadmap_improve.py evaluate --input my_runs1/stack.json --truth data/val_truth.json --output my_runs1/stack_metrics.json
python roadmap_improve.py evaluate --input my_runs1/rule.json --truth data/val_truth.json --output my_runs1/rule_metrics.json
python roadmap_improve.py evaluate --input my_runs1/mlp.json --truth data/val_truth.json --output my_runs1/mlp_metrics.json
python roadmap_improve.py plot --input my_runs1/mlp.json --truth data/val_truth.json --scene scene-0103 --output my_runs1/mlp.svg
python roadmap_improve.py predict --input data/test.json --method mlp --model my_runs1/model.json --output my_runs1/test_submission.json
```

Windows 若使用 Python 启动器，可将 python 换成 py -3。图形可用浏览器打开，横向轴有放大。修改阈值时为 predict 增加 --threshold，固定容差运行各组 evaluate。candidate_pr 记录候选对的阈值扫描结果，最终地图的 false_merge_rate 统计实际接受的关联，mixed_tracks 统计同时吸收多条真值实例的输出。重复覆盖和未匹配长度沿走廊 X 轴采样，使用米作单位。

需要运行真实 RGB 分支时，使用对应的 *_rgb.json 和 *_rgb_truth.json。先冻结基础方法再在 RGB 分支验证可考查跨噪声来源的泛化。若使用 RGB 训练集重训，请和直接迁移分开报告。附加实验可使用 --jitter 或 --bias，分别模拟逐帧随机横移和后半段同向横移，以米为单位。

## 数据来源与许可

数据归原权利人所有。来源为 Motional 的 nuScenes v1.0-mini 和 nuScenes Map Expansion v1.3。请在报告中引用 Caesar 等人的 nuScenes: A Multimodal Dataset for Autonomous Driving（CVPR 2020）。课程数据的修改包括选景、下采样、坐标转换、地图裁切、生成扰动观测以及从相机图像提取候选。课程包中的 nuScenes 原始数据与衍生数据按 CC BY-NC-SA 4.0 提供，仅限非商业使用。见 [nuScenes](https://www.nuscenes.org/nuscenes)、[原论文](https://openaccess.thecvf.com/content_CVPR_2020/html/Caesar_nuScenes_A_Multimodal_Dataset_for_Autonomous_Driving_CVPR_2020_paper.html) 及 [许可](https://creativecommons.org/licenses/by-nc-sa/4.0/)。
