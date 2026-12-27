"""CPU starter: temporal association on cached divider polylines."""

##另一个py作为基准，方便借鉴和对比，此py为尝试的各种改进
import argparse
from html import escape
import json
from pathlib import Path

import numpy as np

# 读取文件
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

# 写文件
def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

#对点顺序，从小到大
def ordered(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("Each observation needs at least two XY points")
    if points[0, 0] > points[-1, 0]:
        points = points[::-1]
    if not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError("Starter expects forward-monotone polylines in corridor XY")
    return points

# 端部方向与双向外推误差
#实验内容#########################################################################################################
def endpoint_geometry(pa, pb):
    """用相邻端点各自最多 3 m 的观测，返回局部方向差（弧度）和外推误差（m）。"""
    left, right = sorted((pa, pb), key=lambda p: p[0, 0])
    x1, y1 = left[-1]
    x2, y2 = right[0]
    gap = x2 - x1
    # 在各自真实观测范围内取最多 3 m 估计局部斜率
    start = max(left[0, 0], x1 - 3.0)
    end = min(right[-1, 0], x2 + 3.0)
    k1 = (y1 - np.interp(start, *left.T)) / (x1 - start)
    k2 = (np.interp(end, *right.T) - y2) / (end - x2)
    angle = float(abs(np.arctan(k1) - np.arctan(k2)))
    if gap <= 0:
        return angle, 0.0
    forward = abs(y1 + k1 * gap - y2)
    backward = abs(y2 - k2 * gap - y1)
    return angle, float((forward + backward) / 2)


def endpoint_error(pa, pb):
    """保留原外推误差接口。"""
    return endpoint_geometry(pa, pb)[1]


def candidate_features(a, b, frame_gap, use_endpoint=True, use_overlap=True, geometry="signed"):
    """Extension point. Add one feature and test it in an ablation."""
    pa, pb = a["points"], b["points"]
    lo, hi = max(pa[0, 0], pb[0, 0]), min(pa[-1, 0], pb[-1, 0])

    # 第三维保留正负号；第七维仍为非负的重叠比例。
    signed_overlap = hi - lo
    overlap_x = max(0.0, signed_overlap)
    if signed_overlap < -3 or abs(np.median(pa[:, 1]) - np.median(pb[:, 1])) > 3:
        return None

    if hi > lo:
        # 有重叠时保持原来的九点采样和方向差
        grid = np.linspace(lo, hi, 9)
        ya = np.interp(grid, pa[:, 0], pa[:, 1])
        yb = np.interp(grid, pb[:, 0], pb[:, 1])
        distance = np.median(np.abs(ya - yb))
        slope_a = (ya[-1] - ya[0]) / (hi - lo)
        slope_b = (yb[-1] - yb[0]) / (hi - lo)
        angle = abs(np.arctan(slope_a) - np.arctan(slope_b))
        error = 0.0
    else:
        # 相接或分离时，分别沿左线末端、右线起始处估计方向
        left, right = sorted((pa, pb), key=lambda p: p[0, 0])
        distance = abs(left[-1, 1] - right[0, 1])
        angle, error = endpoint_geometry(left, right)
        if geometry == "legacy":  # 仅用于复现实验早期的几何特征
            angle = 0.0
    span = signed_overlap if geometry == "signed" else overlap_x
    features = [float(distance), float(angle), float(span), frame_gap,
                min(a["score"], b["score"])]
    if use_endpoint:
        features.append(error)  # 消融实验第6维
        if use_overlap:
            # 第7维：重叠长度占较短折线 X 跨度的比例，ordered 已保证 X 严格递增
            shorter = min(pa[-1, 0] - pa[0, 0], pb[-1, 0] - pb[0, 0])
            features.append(float(overlap_x / shorter))
    return features

#候选解放到scene里
def prepare(scene):
    for frame in scene["frames"]:
        for obs in frame["observations"]:
            obs["points"] = ordered(obs["points_xy_m"])
            obs["station_m"] = frame["station_m"]

#为当前帧寻找过去可能相匹配的线
def frame_candidates(scene, index, lookback=3, use_endpoint=True, use_overlap=True, geometry="signed"):
    frames = scene["frames"]
    for previous in frames[max(0, index - lookback):index]:
        for old in previous["observations"]:
            for new in frames[index]["observations"]:
                features = candidate_features(old, new, frames[index]["frame_id"] - previous["frame_id"], use_endpoint, use_overlap, geometry)
                if features is not None:
                    yield old, new, features


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def train(args):
    geometry = getattr(args, "geometry", "signed")
    # 默认七维模型使用加权二元交叉熵；旧五、六维复现实验默认仍为等权。
    neg_weight = getattr(args, "neg_weight", None)
    if neg_weight is None:
        legacy = getattr(args, "baseline", False) or getattr(args, "endpoint_only", False)
        neg_weight = 1.0 if legacy else 2.0
    if not np.isfinite(neg_weight) or neg_weight <= 0:
        raise ValueError("--neg-weight must be finite and positive")
    lookup = {s["scene_id"]: s["obs_to_ref"] for s in read(args.truth)}
    xs, ys = [], []
    for scene in read(args.input):
        prepare(scene)
        labels = lookup[scene["scene_id"]]
        for index in range(len(scene["frames"])):
            for old, new, feat in frame_candidates(
                    scene, index, use_endpoint=not getattr(args, "baseline", False),
                    use_overlap=not getattr(args, "endpoint_only", False), geometry=geometry):
                xs.append(feat)
                ys.append(float(labels[old["id"]] is not None and labels[old["id"]] == labels[new["id"]]))
    if not xs or len(set(ys)) < 2:
        raise ValueError("Training requires both positive and negative candidate pairs")
    x, y = np.asarray(xs), np.asarray(ys)[:, None]
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    x = (x - mean) / scale
    rng = np.random.default_rng(42)
    # 两组共用相同的初始网络，新增行从零开始学习，不改变随机数序列。
    w = rng.normal(0, 0.3, (5, 16))
    if x.shape[1] > 5:
        w = np.vstack([w, np.zeros((x.shape[1] - 5, 16))])
    b = np.zeros(16)
    v = rng.normal(0, 0.3, (16, 1))
    c = np.zeros(1)
    for _ in range(args.epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 128):
            batch = order[start:start + 128]
            z = x[batch] @ w + b
            hidden = np.maximum(z, 0)
            # 正样本权重为1，负样本权重可调。按权重之和归一化。
            weights = np.where(y[batch] == 1, 1.0, neg_weight)
            gradient = (sigmoid(hidden @ v + c) - y[batch]) * weights / weights.sum()

            #反向传播
            dz = (gradient @ v.T) * (z > 0)
            w -= 0.05 * x[batch].T @ dz
            b -= 0.05 * dz.sum(axis=0)
            v -= 0.05 * hidden.T @ gradient
            c -= 0.05 * gradient.sum(axis=0)
    save(args.output, {"geometry": geometry, **{name: value.tolist() for name, value in
                      zip(("mean", "scale", "w", "b", "v", "c"), (mean, scale, w, b, v, c))}})
    print(f"Trained on {len(x)} pairs, positives {int(y.sum())}")

#标线合并，实验内容
###############################################################################################################
def fuse_track(observations, fusion="equal"):
    """固定轨迹后逐点加权，保持原有插值与分段方式。"""
    if len(observations) == 1:
        return [observations[0]["points"].tolist()]
    intervals = [obs["points"] for obs in observations]
    start = min(p[0, 0] for p in intervals)
    end = max(p[-1, 0] for p in intervals)
    xs = np.arange(start, end + 1e-9, 0.5)
    values = np.zeros(len(xs))
    support = np.zeros(len(xs))
    for obs in observations:
        points = obs["points"]
        valid = (xs >= points[0, 0]) & (xs <= points[-1, 0])
        # 加分项二：只改变同一 X 位置各次观测的权重
        if fusion == "distance":
            weight = 1.0 / (1.0 + np.abs(xs[valid] - obs["station_m"]))
        elif fusion == "confidence":
            weight = max(float(obs["score"]), 1e-12)
        elif fusion == "equal":
            weight = 1.0
        else:
            raise ValueError(f"Unknown fusion method: {fusion}")
        values[valid] += weight * np.interp(xs[valid], points[:, 0], points[:, 1])
        support[valid] += weight
    # 融合插值改动：同一轨迹内的首尾线性插值，保留有观测处的加权平均。
    max_gap_m = 3.0  # 按原始端点的 X 间距判断，设为 0 可关闭补线。
    valid = support > 0
    ys = np.divide(values, support, out=np.zeros_like(values), where=valid)

    # 按起点排序，始终记录已覆盖区域最右侧的端点，避免重叠折线造成假空隙。
    intervals.sort(key=lambda p: p[0, 0])
    x_left, y_left = intervals[0][-1]
    for points in intervals[1:]:
        x_right, y_right = points[0]
        if 0 < x_right - x_left <= max_gap_m:
            gap = (xs > x_left) & (xs < x_right)
            ys[gap] = np.interp(xs[gap], [x_left, x_right], [y_left, y_right])
            valid[gap] = True
        if points[-1, 0] > x_left:
            x_left, y_left = points[-1]

    # 超过阈值的空隙仍分段输出。
    indices = np.flatnonzero(valid)
    chunks = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [np.column_stack((xs[idx], ys[idx])).tolist()
            for idx in chunks if len(idx) >= 2]
    # 改动结束

#两种预测，rule，stack和mlp
def predict(args):
    if args.method == "mlp" and args.model is None:
        raise ValueError("--model is required for mlp")
    data = read(args.model) if args.model else {}
    saved = data.pop("geometry", None)
    requested = getattr(args, "geometry", None)
    if saved and requested and requested != saved:
        raise ValueError("Requested geometry differs from the training features")
    if data and not saved and not requested:
        import warnings
        warnings.warn("旧模型未记录特征版本，默认使用 local；复现 my_runs5 请指定 --geometry legacy")
    geometry = saved or requested or ("local" if data else "signed")
    model = {k: np.asarray(v) for k, v in data.items()}
    dims = len(model["mean"]) if args.method == "mlp" else 5
    if dims not in (5, 6, 7):
        raise ValueError("Expected a 5-, 6- or 7-feature MLP")
    result = []
    rng = np.random.default_rng(args.seed)
    for scene in read(args.input):
        prepare(scene)
        for index, frame in enumerate(scene["frames"]):
            shift = rng.normal(0, args.jitter) if args.jitter else 0
            if index >= len(scene["frames"]) // 2:
                shift += args.bias
            for obs in frame["observations"]:
                obs["points"][:, 1] += shift
        owner, tracks, accepted, scores = {}, [], [], []
        for index, frame in enumerate(scene["frames"]):
            offers = []
            if args.method != "stack":
                for old, new, feat in frame_candidates(scene, index, use_endpoint=dims >= 6, use_overlap=dims == 7, geometry=geometry):
                    if args.method == "rule":
                        score = float(np.exp(-feat[0] * 0.5 - 2 * feat[1]))
                    else:
                        x = (np.asarray(feat) - model["mean"]) / model["scale"]
                        h = np.maximum(x @ model["w"] + model["b"], 0)
                        score = float(sigmoid(h @ model["v"] + model["c"])[0])
                    scores.append([old["id"], new["id"], score])
                    if score >= args.threshold:
                        offers.append((score, old["id"], new["id"], owner[old["id"]]))
            used = set()
            by_id = {obs["id"]: obs for obs in frame["observations"]}
            for score, old_id, new_id, track_id in sorted(offers, reverse=True):
                if track_id in used or new_id in owner:
                    continue
                tracks[track_id].append(by_id[new_id])
                owner[new_id] = track_id
                used.add(track_id)
                accepted.append([old_id, new_id])
            for obs in frame["observations"]:
                if obs["id"] not in owner:
                    owner[obs["id"]] = len(tracks)
                    tracks.append([obs])
        vectors = [{"map_instance_id": index, "source_ids": [obs["id"] for obs in track],
                    "parts_xy_m": fuse_track(track, getattr(args, "fusion", "equal"))} for index, track in enumerate(tracks)]
        result.append({"scene_id": scene["scene_id"], "vectors": vectors,
                       "accepted_pairs": accepted, "candidate_scores": scores})
    save(args.output, {"method": args.method, "threshold": args.threshold, "jitter_m": args.jitter,
                       "bias_m": args.bias, "seed": args.seed, "scenes": result})
    print(f"Saved {len(result)} scenes to {args.output}")

#安全除法，像是GPT干出来的防御编程
def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None

#评估预测场景正确度
def assess_scene(pred, truth, tolerance):
    refs = [np.asarray(line) for line in truth["references"].values()]
    counts = [np.zeros(len(line), dtype=int) for line in refs]
    labels = truth["obs_to_ref"]
    errors = []
    unmatched = 0.0
    mixed = 0
    for vector in pred["vectors"]:
        known = {labels[oid] for oid in vector["source_ids"] if labels[oid] is not None}
        mixed += len(known) > 1
        seen = [np.zeros(len(line), dtype=bool) for line in refs]
        for raw in vector["parts_xy_m"]:
            points = ordered(raw)
            for k, ref in enumerate(refs):
                support = (ref[:, 0] >= points[0, 0]) & (ref[:, 0] <= points[-1, 0])
                values = np.interp(ref[support, 0], points[:, 0], points[:, 1])
                distance = np.abs(values - ref[support, 1])
                seen[k][np.flatnonzero(support)[distance <= tolerance]] = True
            samples = np.arange(points[0, 0], points[-1, 0], 0.5)
            y = np.interp(samples, points[:, 0], points[:, 1])
            nearest = np.full(len(samples), np.inf)
            for ref in refs:
                valid = (samples >= ref[0, 0]) & (samples <= ref[-1, 0])
                separation = np.abs(y[valid] - np.interp(samples[valid], ref[:, 0], ref[:, 1]))
                nearest[valid] = np.minimum(nearest[valid], separation)
            errors.extend(nearest[nearest <= tolerance].tolist())
            unmatched += float(np.count_nonzero(nearest > tolerance) * 0.5)
        for count, mask in zip(counts, seen):
            count += mask
    hits = sum(int(np.count_nonzero(count)) for count in counts)
    total = sum(len(count) for count in counts)
    duplicate = sum(int(np.count_nonzero(count >= 2)) for count in counts)
    def is_positive(a, b):
        return labels[a] is not None and labels[a] == labels[b]
    possible = sum(is_positive(a, b) for a, b, _ in pred["candidate_scores"])
    correct = sum(is_positive(a, b) for a, b in pred["accepted_pairs"])
    accepted = len(pred["accepted_pairs"])
    return {"scene_id": pred["scene_id"], "coverage": ratio(hits, total),
            "duplicate_coverage_x_m": duplicate * 0.5, "unmatched_prediction_x_m": unmatched,
            "matched_lateral_mae_m": float(np.mean(errors)) if errors else None,
            "matched_samples": len(errors), "mixed_tracks": mixed,
            "candidate_positive_link_fraction": ratio(correct, possible),
            "false_merge_rate": ratio(accepted - correct, accepted), "accepted_links": accepted}


def evaluate(args):
    dataset = read(args.input)
    truth = {s["scene_id"]: s for s in read(args.truth)}
    ids = [scene["scene_id"] for scene in dataset["scenes"]]
    if len(ids) != len(set(ids)) or set(ids) != set(truth):
        raise ValueError("Evaluation requires exactly one prediction for each scene in the chosen split")
    rows = [assess_scene(s, truth[s["scene_id"]], args.tolerance) for s in dataset["scenes"]]
    means = {}
    for key in rows[0]:
        if key == "scene_id":
            continue
        values = [row[key] for row in rows if row[key] is not None]
        means[key] = float(np.mean(values)) if values else None
    scores, positives = [], []
    for scene in dataset["scenes"]:
        labels = truth[scene["scene_id"]]["obs_to_ref"]
        for a, b, score in scene["candidate_scores"]:
            scores.append(score)
            positives.append(labels[a] is not None and labels[a] == labels[b])
    pr = []
    if scores:
        scores, positives = np.asarray(scores), np.asarray(positives)
        for threshold in np.linspace(0, 1, 101):
            accepted = scores >= threshold
            tp = int(np.count_nonzero(accepted & positives))
            pr.append({"threshold": round(float(threshold), 2),
                       "precision": ratio(tp, int(accepted.sum())),
                       "recall": ratio(tp, int(positives.sum()))})
    save(args.output, {"method": dataset["method"], "tolerance_m": args.tolerance,
                       "scene_mean": means, "scenes": rows, "candidate_pr": pr})
    print(json.dumps(means, indent=2))


def plot(args):
    data = read(args.input)
    scene = next((s for s in data["scenes"] if args.scene is None or s["scene_id"] == args.scene), None)
    if scene is None:
        raise ValueError("Scene ID was not found")
    scene_id = scene["scene_id"]
    tracks = []
    labels = {}
    if args.truth:
        truth = next(s for s in read(args.truth) if s["scene_id"] == scene_id)
        labels = truth.get("obs_to_ref", {})
        # 真值线列出对应的原始观测，即使没有观测也保留参考线。
        by_ref = {}
        for oid, rid in labels.items():
            by_ref.setdefault(rid, []).append(oid)
        for rid, points in truth["references"].items():
            ids = ", ".join(by_ref.get(rid, [])) or "无"
            title = f"场景 {scene_id} · 参考线 ID {rid}\n对应观测：{ids}"
            tracks.append((-1, np.asarray(points), title))

    for vector in scene["vectors"]:
        index = vector["map_instance_id"]
        ids = vector.get("source_ids", [])
        details = [f"场景 {scene_id} · {data.get('method', '预测')} · 地图实例 ID {index}",
                   "来源折线：" + (", ".join(ids) or "未提供")]
        if labels:
            # 按真值分组，便于发现同一预测实例混入了不同参考线的观测。
            groups = {}
            for oid in ids:
                groups.setdefault(labels.get(oid), []).append(oid)
            for rid, observations in groups.items():
                ref = f"参考线 ID {rid}" if rid is not None else "无可靠匹配"
                details.append(f"{ref} ← {', '.join(observations)}")
        parts = vector["parts_xy_m"]
        for number, part in enumerate(parts, 1):
            title = "\n".join(details)
            if len(parts) > 1:
                title += f"\n线段 {number}/{len(parts)}"
            tracks.append((index, np.asarray(part), title))
    if not tracks:
        raise ValueError("No lines to plot")
    points = np.concatenate([p for _, p, _ in tracks])
    xlo, ylo = np.floor(points.min(axis=0))
    xhi, yhi = np.ceil(points.max(axis=0))
    # Enlarge the lateral axis for easy inspection. The axis labels disclose this.
    def screen(x, y):
        return 80 + float(x - xlo) * 7, 55 + float(yhi - y) * 18
    width, height = int(140 + (xhi - xlo) * 7), int(145 + (yhi - ylo) * 18)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="#fff"/>']
    for x in range(int(np.ceil(xlo / 10)) * 10, int(xhi) + 1, 10):
        u, _ = screen(x, yhi)
        _, bottom = screen(x, ylo)
        svg += [f'<line x1="{u}" x2="{u}" y1="52" y2="{bottom}" stroke="#ddd"/>',
                f'<text x="{u}" y="{bottom+19}" font-size="11">{x}</text>']
    for y in range(int(ylo), int(yhi) + 1, 2):
        u, v = screen(xlo, y)
        right, _ = screen(xhi, y)
        svg += [f'<line x1="{u}" x2="{right}" y1="{v}" y2="{v}" stroke="#ddd"/>',
                f'<text x="{u-32}" y="{v+4}" font-size="11">{y}</text>']
    colors = ["#1769a0", "#d24736", "#007966", "#7b4696", "#bb7100"]
    svg.append("<style>polyline:hover { stroke-width: 4; cursor: crosshair; }</style>")
    for index, polyline, title in tracks:
        path = " ".join(f"{u:.2f},{v:.2f}" for u, v in (screen(x, y) for x, y in polyline))
        style = ('stroke="#262626" stroke-width="3" stroke-dasharray="4 4"' if index == -1 else
                 f'stroke="{colors[index % len(colors)]}" stroke-width="1.6"')
        svg.append(f'<polyline points="{path}" fill="none" {style}>'
                   f'<title>{escape(title)}</title></polyline>')
    svg.extend([f'<text x="45" y="26" font-size="14">Y (m) | reference dashed when provided</text>',
                f'<text x="60" y="{height-20}" font-size="14">X (m) | lateral axis enlarged   ·   在浏览器中悬停查看折线 ID 与来源</text>', "</svg>"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(svg), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(required=True)
    for name, func in [("train", train), ("predict", predict), ("evaluate", evaluate), ("plot", plot)]:
        sub = actions.add_parser(name)
        sub.set_defaults(action=func)
        sub.add_argument("--input", required=True, type=Path)
        sub.add_argument("--output", required=True, type=Path)
        if name in {"train", "evaluate", "plot"}:
            sub.add_argument("--truth", required=name != "plot", type=Path)
        if name in {"train", "predict"}:
            sub.add_argument("--geometry", choices=["legacy", "local", "signed"],
                             default="signed" if name == "train" else None,
                             help="早期版本、局部方向、局部方向及有符号重叠。新模型预测时自动读取")
        if name == "train":
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--baseline", action="store_true", help="仅用原5维特征")
            group.add_argument("--endpoint-only", action="store_true", help="用6维特征，默认7维含重叠比例")
            sub.add_argument("--neg-weight", type=float, help="负样本权重，7维默认2，设为1复现等权模型")
            sub.add_argument("--epochs", type=int, default=100)    #这里改训练轮数，个人不习惯用脚本
        if name == "predict":
            sub.add_argument("--method", required=True, choices=["stack", "rule", "mlp"])
            sub.add_argument("--model", type=Path)
            sub.add_argument("--threshold", type=float, default=0.5)
            sub.add_argument("--fusion", choices=["equal", "distance", "confidence"], default="equal")
            sub.add_argument("--jitter", type=float, default=0.0)
            sub.add_argument("--bias", type=float, default=0.0)
            sub.add_argument("--seed", type=int, default=42)
        if name == "evaluate":
            sub.add_argument("--tolerance", type=float, default=0.65)
        if name == "plot":
            sub.add_argument("--scene")
    args = cli.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
