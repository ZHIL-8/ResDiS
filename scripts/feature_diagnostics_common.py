"""Shared utilities for RGB-NIR feature diagnostics."""

import json
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def summarize_values(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "count": 0, "mean": None, "std": None, "min": None, "max": None,
            "median": None, "p10": None, "p90": None, "p95": None, "p99": None,
        }
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def feature_summary(feature):
    value = feature.detach().float().cpu()
    finite = torch.isfinite(value)
    safe = value[finite]
    channel_mean = value.mean(dim=(0, 2, 3))
    channel_std = value.std(dim=(0, 2, 3), unbiased=False)
    channel_var = channel_std.square()
    ranking = torch.argsort(channel_var, descending=True)
    norms = torch.linalg.vector_norm(value, dim=1)
    return {
        "shape": list(value.shape),
        "global": summarize_values(safe.numpy()),
        "channel_mean": [float(v) for v in channel_mean],
        "channel_std": [float(v) for v in channel_std],
        "l2_norm": summarize_values(norms.numpy()),
        "l2_norm_max_abs_deviation_from_1": float((norms - 1).abs().max()),
        "zero_ratio": float((value == 0).float().mean()),
        "nan_count": int(torch.isnan(value).sum()),
        "inf_count": int(torch.isinf(value).sum()),
        "channel_variance_ranking": [
            {"channel": int(index), "variance": float(channel_var[index])}
            for index in ranking
        ],
    }


class FeatureStatsAccumulator:
    """Streaming exact moments plus bounded samples for distribution quantiles."""

    def __init__(self, max_distribution_samples=200000):
        self.max_distribution_samples = max_distribution_samples
        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.minimum = float("inf")
        self.maximum = float("-inf")
        self.zero_count = 0
        self.nan_count = 0
        self.inf_count = 0
        self.channel_count = 0
        self.channel_sum = None
        self.channel_sum_sq = None
        self.norm_count = 0
        self.norm_sum = 0.0
        self.norm_sum_sq = 0.0
        self.norm_min = float("inf")
        self.norm_max = float("-inf")
        self.norm_max_deviation = 0.0
        self.value_samples = []
        self.norm_samples = []
        self.shape_tail = None
        self.batches = 0

    def _append_sample(self, target, values):
        remaining = self.max_distribution_samples - sum(len(item) for item in target)
        if remaining <= 0:
            return
        flat = values.reshape(-1)
        stride = max(1, flat.numel() // remaining)
        target.append(flat[::stride][:remaining].cpu().numpy())

    def update(self, feature):
        value = feature.detach().float().cpu()
        self.batches += value.shape[0]
        self.shape_tail = list(value.shape[1:])
        self.nan_count += int(torch.isnan(value).sum())
        self.inf_count += int(torch.isinf(value).sum())
        finite = value[torch.isfinite(value)]
        if finite.numel():
            self.count += finite.numel()
            self.total += float(finite.double().sum())
            self.total_sq += float(finite.double().square().sum())
            self.minimum = min(self.minimum, float(finite.min()))
            self.maximum = max(self.maximum, float(finite.max()))
            self.zero_count += int((finite == 0).sum())
            self._append_sample(self.value_samples, finite)
        channel_flat = value.permute(1, 0, 2, 3).reshape(value.shape[1], -1).double()
        if self.channel_sum is None:
            self.channel_sum = torch.zeros(value.shape[1], dtype=torch.float64)
            self.channel_sum_sq = torch.zeros(value.shape[1], dtype=torch.float64)
        self.channel_sum += channel_flat.sum(dim=1)
        self.channel_sum_sq += channel_flat.square().sum(dim=1)
        self.channel_count += channel_flat.shape[1]
        norms = torch.linalg.vector_norm(value, dim=1).double()
        self.norm_count += norms.numel()
        self.norm_sum += float(norms.sum())
        self.norm_sum_sq += float(norms.square().sum())
        self.norm_min = min(self.norm_min, float(norms.min()))
        self.norm_max = max(self.norm_max, float(norms.max()))
        self.norm_max_deviation = max(
            self.norm_max_deviation, float((norms - 1).abs().max())
        )
        self._append_sample(self.norm_samples, norms)

    @staticmethod
    def _moment_summary(count, total, total_sq, minimum, maximum, samples):
        if count == 0:
            return summarize_values([])
        sample = np.concatenate(samples) if samples else np.array([])
        result = summarize_values(sample)
        mean = total / count
        result.update({
            "count": int(count),
            "mean": float(mean),
            "std": float(np.sqrt(max(total_sq / count - mean * mean, 0.0))),
            "min": float(minimum),
            "max": float(maximum),
            "quantiles_from_bounded_sample_count": int(sample.size),
        })
        return result

    def summary(self):
        channel_mean = self.channel_sum / self.channel_count
        channel_var = self.channel_sum_sq / self.channel_count - channel_mean.square()
        channel_std = torch.sqrt(torch.clamp(channel_var, min=0))
        ranking = torch.argsort(channel_var, descending=True)
        return {
            "shape": [self.batches] + self.shape_tail,
            "global": self._moment_summary(
                self.count, self.total, self.total_sq, self.minimum, self.maximum,
                self.value_samples,
            ),
            "channel_mean": [float(value) for value in channel_mean],
            "channel_std": [float(value) for value in channel_std],
            "l2_norm": self._moment_summary(
                self.norm_count, self.norm_sum, self.norm_sum_sq,
                self.norm_min, self.norm_max, self.norm_samples,
            ),
            "l2_norm_max_abs_deviation_from_1": self.norm_max_deviation,
            "zero_ratio": float(self.zero_count / max(self.count, 1)),
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "channel_variance_ranking": [
                {"channel": int(index), "variance": float(channel_var[index])}
                for index in ranking
            ],
        }


def _sample_at_x(feature, batch_index, y_index, x_coordinate):
    _, _, height, width = feature.shape
    x_norm = 2.0 * x_coordinate / max(width - 1, 1) - 1.0
    y_norm = 2.0 * y_index.float() / max(height - 1, 1) - 1.0
    grid = torch.stack([x_norm, y_norm], dim=-1).view(-1, 1, 1, 2)
    selected = feature[batch_index]
    sampled = F.grid_sample(
        selected, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return sampled[:, :, 0, 0]


def gather_correspondence_similarities(
    feature_left, feature_right, disparity_low, valid_low, wrong_offsets
):
    """Gather positive and wrong-disparity cosine similarities."""
    batch, _, height, width = feature_left.shape
    yy = torch.arange(height, device=feature_left.device).view(1, height, 1)
    xx = torch.arange(width, device=feature_left.device).view(1, 1, width)
    yy = yy.expand(batch, height, width)
    xx = xx.expand(batch, height, width)
    x_pos = xx.float() - disparity_low
    x_neg = xx.float() - disparity_low - wrong_offsets
    usable = valid_low & (wrong_offsets != 0) & (x_pos >= 0) & (x_pos <= width - 1)
    usable &= (x_neg >= 0) & (x_neg <= width - 1)
    b, y, x = torch.where(usable)
    if b.numel() == 0:
        empty = np.array([], dtype=np.float32)
        return {
            "sim_pos": empty, "sim_neg": empty, "margin": empty,
            "batch": empty.astype(np.int64), "y": empty.astype(np.int64),
            "x_left": empty.astype(np.int64), "x_right_pos": empty,
            "x_right_neg": empty, "disp_low": empty,
        }
    left_vec = feature_left[b, :, y, x]
    pos_vec = _sample_at_x(feature_right, b, y, x_pos[b, y, x])
    neg_vec = _sample_at_x(feature_right, b, y, x_neg[b, y, x])
    sim_pos = F.cosine_similarity(left_vec, pos_vec, dim=1)
    sim_neg = F.cosine_similarity(left_vec, neg_vec, dim=1)
    to_np = lambda item: item.detach().cpu().numpy()
    return {
        "sim_pos": to_np(sim_pos),
        "sim_neg": to_np(sim_neg),
        "margin": to_np(sim_pos - sim_neg),
        "batch": to_np(b),
        "y": to_np(y),
        "x_left": to_np(x),
        "x_right_pos": to_np(x_pos[b, y, x]),
        "x_right_neg": to_np(x_neg[b, y, x]),
        "disp_low": to_np(disparity_low[b, y, x]),
    }


def make_wrong_offsets(disparity_low, valid_low, min_offset=2, max_offset=12, seed=42):
    """Create signed wrong-disparity offsets with a valid negative correspondence."""
    rng = random.Random(seed)
    offsets = torch.zeros_like(disparity_low)
    _, height, width = disparity_low.shape
    for b, y, x in torch.nonzero(valid_low, as_tuple=False).tolist():
        disparity = float(disparity_low[b, y, x])
        candidates = []
        for magnitude in range(min_offset, max_offset + 1):
            for sign in (-1, 1):
                offset = sign * magnitude
                x_negative = x - disparity - offset
                if 0 <= x_negative <= width - 1:
                    candidates.append(float(offset))
        if candidates:
            offsets[b, y, x] = rng.choice(candidates)
    return offsets


def separability_summary(sim_pos, sim_neg):
    sim_pos = np.asarray(sim_pos)
    sim_neg = np.asarray(sim_neg)
    margin = sim_pos - sim_neg
    pooled_std = np.sqrt((sim_pos.var() + sim_neg.var()) / 2.0) if sim_pos.size else 0
    return {
        "sim_pos": summarize_values(sim_pos),
        "sim_neg": summarize_values(sim_neg),
        "margin": summarize_values(margin),
        "positive_gt_negative_ratio": (
            float((sim_pos > sim_neg).mean()) if sim_pos.size else None
        ),
        "paired_auc": float(
            ((sim_pos > sim_neg) + 0.5 * (sim_pos == sim_neg)).mean()
        ) if sim_pos.size else None,
        "separability_score_cohen_d": (
            float((sim_pos.mean() - sim_neg.mean()) / pooled_std)
            if pooled_std > 0 else None
        ),
    }


def load_context(config_path, checkpoint_path, split, num_samples=0, seed=42):
    from data.build_dataloader import _load_manifest_lookup, _load_split_file
    from data.dataset import StereoDataset
    from model.build_model import build_stereo_baseline
    from scripts.diagnose_gt_correspondence import load_config, load_manifest
    from utils.checkpoint import load_model_weights_only
    from utils.config import build_config
    from utils.diagnostic_dataset import build_diagnostic_dataset

    plain_cfg, _ = load_config(config_path)
    manifest_rows = load_manifest(plain_cfg["dataset"]["manifest_file"])
    scenes = sorted({sample_id.split("/")[0] for sample_id in manifest_rows})
    cfg = build_config(config_path, cli_args=["--dataset.scenes", ",".join(scenes)])
    if split == "diagnostic_all":
        cfg, dataset, ids, _, _ = build_diagnostic_dataset(
            config_path, split=split, use_all_available=True,
            max_samples=num_samples, crop_mode="center",
        )
    else:
        manifest = _load_manifest_lookup(cfg.dataset.manifest_file)
        ids = _load_split_file(cfg.dataset.split_file, split)
        if num_samples > 0:
            ids = ids[:num_samples]
        crop_size = (
            (cfg.dataset.crop_height, cfg.dataset.crop_width)
            if cfg.dataset.get("use_random_crop", True) else None
        )
        dataset = StereoDataset(
            ids=ids, manifest_lookup=manifest, crop_size=crop_size,
            use_random_crop=split == "train", use_center_crop=split != "train",
            max_disp=cfg.geometry.get("max_disp", None),
        )
    random.seed(seed)
    samples = [dataset[index] for index in range(len(dataset))]
    model = build_stereo_baseline(cfg)
    checkpoint = load_model_weights_only(checkpoint_path, model, map_location="cpu")
    model.eval()
    return cfg, samples, ids, model, checkpoint


def save_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def save_histogram(path, series, title, xlabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    for label, values in series.items():
        if len(values):
            plt.hist(values, bins=60, alpha=0.55, density=True, label=label)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def joint_pca_images(feature_left, feature_right):
    left = feature_left[0].detach().cpu().permute(1, 2, 0).numpy()
    right = feature_right[0].detach().cpu().permute(1, 2, 0).numpy()
    height, width, channels = left.shape
    joined = np.concatenate([left.reshape(-1, channels), right.reshape(-1, channels)])
    joined = joined - joined.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(joined[::max(1, len(joined) // 20000)], full_matrices=False)
    projected = joined @ vh[:3].T
    lo = np.percentile(projected, 1, axis=0)
    hi = np.percentile(projected, 99, axis=0)
    projected = np.clip((projected - lo) / (hi - lo + 1e-8), 0, 1)
    left_image = (projected[:height * width].reshape(height, width, 3) * 255).astype(np.uint8)
    right_image = (projected[height * width:].reshape(height, width, 3) * 255).astype(np.uint8)
    return left_image, right_image


def gradient_magnitude(array):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3:
        gx = np.stack([cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=3) for channel in array])
        gy = np.stack([cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=3) for channel in array])
        return np.sqrt((gx * gx + gy * gy).sum(axis=0))
    gx = cv2.Sobel(array, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(array, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def save_scalar_image(path, array):
    array = np.asarray(array, dtype=np.float32)
    lo, hi = np.percentile(array, [1, 99])
    scaled = np.clip((array - lo) / max(hi - lo, 1e-8), 0, 1)
    cv2.imwrite(path, (scaled * 255).astype(np.uint8))


def grouped_separability(records, key):
    grouped = defaultdict(lambda: {"pos": [], "neg": []})
    for record in records:
        grouped[record[key]]["pos"].extend(record["sim_pos"])
        grouped[record[key]]["neg"].extend(record["sim_neg"])
    return {
        name: separability_summary(values["pos"], values["neg"])
        for name, values in grouped.items()
    }
