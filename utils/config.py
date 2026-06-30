"""Unified configuration system for RGB–NIR Stereo Matching.

Supports:
    - YAML loading with default + experiment merge.
    - Command-line override (e.g. --train.batch_size 4).
    - Dot-access via ConfigDict.
    - Validation with clear error messages.
    - Saving the final merged config.

Usage:
    from utils.config import build_config

    cfg = build_config("config/baseline_hourglass.yaml")
    # or with CLI overrides:
    cfg = build_config("config/baseline_hourglass.yaml",
                       cli_args=["--train.batch_size", "4"])
"""

import os
import sys
import copy
import argparse
from collections.abc import Mapping

import yaml


# ═══════════════════════════════════════════════════════════════════════
# ConfigDict — dict with dot-access
# ═══════════════════════════════════════════════════════════════════════

class ConfigDict(dict):
    """A dict subclass that supports attribute-style (dot) access.

        cfg = ConfigDict({"a": {"b": 1}})
        cfg.a.b  →  1
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in self.items():
            if isinstance(v, dict) and not isinstance(v, ConfigDict):
                self[k] = ConfigDict(v)
            elif isinstance(v, list):
                self[k] = [
                    ConfigDict(item) if isinstance(item, dict) else item
                    for item in v
                ]

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(
                f"ConfigDict has no key '{key}'. "
                f"Available keys: {list(self.keys())}"
            )

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"ConfigDict has no key '{key}'")

    def __deepcopy__(self, memo):
        return ConfigDict(copy.deepcopy(dict(self), memo))


# ═══════════════════════════════════════════════════════════════════════
# YAML loading
# ═══════════════════════════════════════════════════════════════════════

def load_yaml(path):
    """Load a single YAML file.  Returns a plain dict."""
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    return data


# ═══════════════════════════════════════════════════════════════════════
# Deep merge
# ═══════════════════════════════════════════════════════════════════════

def _deep_merge(base, override):
    """Recursively merge override into base.  base is mutated."""
    for key, value in override.items():
        if (key in base and isinstance(base[key], dict)
                and isinstance(value, Mapping)):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


# ═══════════════════════════════════════════════════════════════════════
# CLI override parser
# ═══════════════════════════════════════════════════════════════════════

def _parse_dotted_override(cfg, dotted_key, value_str):
    """Apply --section.subsection.key value to a nested dict.

    Args:
        cfg:        dict (mutated in-place).
        dotted_key: e.g. "train.batch_size".
        value_str:  string value to be cast to the original type.
    """
    keys = dotted_key.split(".")
    # Navigate to the target leaf's parent
    target = cfg
    for k in keys[:-1]:
        if k not in target:
            target[k] = {}
        target = target[k]

    last_key = keys[-1]
    # Cast value to match existing type, or fall back to best-effort
    if last_key in target:
        old_val = target[last_key]
        if old_val is None:
            target[last_key] = _guess_type(value_str)
        elif isinstance(old_val, bool):
            target[last_key] = value_str.lower() in ("true", "1", "yes")
        elif isinstance(old_val, int):
            target[last_key] = int(value_str)
        elif isinstance(old_val, float):
            target[last_key] = float(value_str)
        elif isinstance(old_val, list):
            target[last_key] = _parse_list(value_str)
        else:
            target[last_key] = value_str
    else:
        target[last_key] = _guess_type(value_str)


def _guess_type(s):
    """Best-effort string → Python type."""
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if s.lower() in ("null", "none"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _parse_list(s):
    """Parse comma-separated values like '1,2,3' or 'a,b,c'."""
    items = [item.strip() for item in s.split(",")]
    result = []
    for item in items:
        result.append(_guess_type(item))
    return result


def _apply_cli_overrides(cfg, cli_args):
    """Parse a list of --dotted.key value pairs and apply to cfg."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('overrides', nargs='*', help='Overrides in --key value form')
    # We only need to accept unknown args
    args, unknown = parser.parse_known_args(cli_args)

    # Process pairs: --train.batch_size 4
    remaining = list(cli_args)
    while remaining:
        arg = remaining.pop(0)
        if arg.startswith("--"):
            key = arg[2:]  # strip --
            if remaining and not remaining[0].startswith("--"):
                value = remaining.pop(0)
                _parse_dotted_override(cfg, key, value)
            else:
                # Flag-style: --experiment.debug  (no value → True)
                _parse_dotted_override(cfg, key, "true")


# ═══════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════

class ConfigError(Exception):
    """Raised when config validation fails."""
    pass


def validate_config(cfg):
    """Validate the merged configuration.  Raises ConfigError on failure."""
    errors = []
    g = cfg.get("geometry", {})
    d = cfg.get("dataset", {})
    c = cfg.get("cost_volume", {})
    f = cfg.get("feature", {})
    a = cfg.get("aggregation", {})
    l = cfg.get("loss", {})
    cc = cfg.get("cost_context", {})
    rt = cfg.get("residual_target", {})
    de = cfg.get("diffusion_encoder", {})
    dn = cfg.get("denoiser", {})
    df = cfg.get("diffusion", {})

    # ── Geometry ──
    fs = g.get("feature_scale", 4)
    md = g.get("max_disp", 192)

    if md <= 0:
        errors.append("geometry.max_disp must be > 0")
    if fs <= 0:
        errors.append("geometry.feature_scale must be > 0")
    if md % fs != 0:
        errors.append(
            f"geometry.max_disp ({md}) must be divisible by "
            f"geometry.feature_scale ({fs})"
        )
    if g.get("disparity_direction", "") != "left_minus_right":
        errors.append(
            "geometry.disparity_direction must be 'left_minus_right'"
        )

    # ── Dataset ──
    ch = d.get("crop_height", 256)
    cw = d.get("crop_width", 512)
    if ch % fs != 0:
        errors.append(
            f"dataset.crop_height ({ch}) must be divisible by "
            f"feature_scale ({fs})"
        )
    if cw % fs != 0:
        errors.append(
            f"dataset.crop_width ({cw}) must be divisible by "
            f"feature_scale ({fs})"
        )

    root = d.get("root", "datasets")
    if not os.path.isdir(root):
        errors.append(f"dataset.root '{root}' does not exist")

    # Check at least one scene has labels
    sync_sub = d.get("sync_subdir", "sync_data")
    proj_sub = d.get("proj_subdir", "proj_data")
    left_rel = d.get("left_relpath", "rgb/img_left").replace("\\", "/")
    right_rel = d.get("right_relpath", "nir/img_right").replace("\\", "/")
    label_rel = d.get("label_relpath", "rgb/label_rect_npz").replace("\\", "/")

    def _split_path(p):
        return p.split("/")

    scenes = d.get("scenes", [])
    if scenes:
        all_ok = True
        for scene in scenes:
            left_dir = os.path.join(root, sync_sub, scene, *_split_path(left_rel))
            right_dir = os.path.join(root, sync_sub, scene, *_split_path(right_rel))
            label_dir = os.path.join(root, proj_sub, scene, *_split_path(label_rel))
            if not os.path.isdir(label_dir):
                print(f"[WARNING] Label dir missing: {label_dir}")
                all_ok = False
            if not os.path.isdir(left_dir):
                print(f"[WARNING] Left image dir missing: {left_dir}")
                all_ok = False
            if not os.path.isdir(right_dir):
                print(f"[WARNING] Right image dir missing: {right_dir}")
                all_ok = False

    # ── Dataset: split-file mode ──
    manifest_file = d.get("manifest_file", None)
    split_file = d.get("split_file", None)
    if manifest_file:
        if not os.path.exists(manifest_file):
            errors.append(f"dataset.manifest_file not found: {manifest_file}")
    if split_file:
        if not os.path.exists(split_file):
            print(f"[WARNING] dataset.split_file not found: {split_file}")
        else:
            import json as _json
            try:
                with open(split_file, "r") as _f:
                    _split_data = _json.load(_f)
                train_key = d.get("train_split", "train")
                val_key = d.get("val_split", "val")
                if train_key not in _split_data:
                    print(
                        f"[WARNING] split_file missing train key '{train_key}'. "
                        f"Available: {list(_split_data.keys())}"
                    )
                if val_key not in _split_data:
                    print(
                        f"[WARNING] split_file missing val key '{val_key}'. "
                        f"Available: {list(_split_data.keys())}"
                    )
            except Exception as e:
                errors.append(f"Failed to read split_file: {e}")

    # ── Split ──
    sp = cfg.get("split", {})
    gap = sp.get("gap_frames", 64)
    if gap < 0:
        errors.append(f"split.gap_frames must be >= 0, got {gap}")
    vr = sp.get("val_ratio", 0.10)
    if vr <= 0 or vr >= 1:
        errors.append(f"split.val_ratio must be in (0, 1), got {vr}")

    # ── Augmentation ──
    aug = cfg.get("augmentation", {})
    # crop is validated through dataset.crop_height / crop_width (already done)

    # ── Cost Volume ──
    fc = f.get("feature_channels", 64)
    ng = c.get("num_groups", 8)
    if fc % ng != 0:
        errors.append(
            f"feature.feature_channels ({fc}) must be divisible by "
            f"cost_volume.num_groups ({ng})"
        )

    # ── Aggregation ──
    norm = a.get("norm_type", "gn")
    if norm not in ("bn", "gn"):
        errors.append(
            f"aggregation.norm_type must be 'bn' or 'gn', got '{norm}'"
        )
    bc = a.get("base_channels", 16)
    if bc <= 0:
        errors.append("aggregation.base_channels must be > 0")
    # in_channels must match num_groups
    agg_in = a.get("in_channels", 8)
    if agg_in != ng:
        errors.append(
            f"aggregation.in_channels ({agg_in}) must equal "
            f"cost_volume.num_groups ({ng})"
        )

    # ── Regression ──
    r_fs = cfg.get("regression", {}).get("feature_scale", 4)
    if r_fs != fs:
        errors.append(
            f"regression.feature_scale ({r_fs}) must equal "
            f"geometry.feature_scale ({fs})"
        )

    # ── Loss ──
    ls = l.get("lambda_single", 0.1)
    if ls < 0:
        errors.append("loss.lambda_single must be >= 0")

    # ── Cost Context ──
    if cc.get("enabled", True):
        fcc = cc.get("feature_context_channels", 16)
        if fcc <= 0:
            errors.append("cost_context.feature_context_channels must be > 0")
        cc_norm = cc.get("norm_type", "gn")
        if cc_norm not in ("bn", "gn"):
            errors.append(
                f"cost_context.norm_type must be 'bn' or 'gn', got '{cc_norm}'"
            )

    # ── Residual Target ──
    rcr = rt.get("residual_clip_range", 8.0)
    if rcr <= 0:
        errors.append("residual_target.residual_clip_range must be > 0")
    mvr = rt.get("min_valid_ratio", 0.25)
    if mvr < 0 or mvr > 1:
        errors.append("residual_target.min_valid_ratio must be in [0, 1]")
    rt_fs = rt.get("feature_scale", 4)
    if rt_fs != fs:
        errors.append(
            f"residual_target.feature_scale ({rt_fs}) must equal "
            f"geometry.feature_scale ({fs})"
        )

    # ── Diffusion Encoder ──
    de_nt = de.get("num_timesteps", 1000)
    if de_nt <= 0:
        errors.append("diffusion_encoder.num_timesteps must be > 0")
    de_bs = de.get("beta_schedule", "cosine")
    if de_bs not in ("linear", "cosine"):
        errors.append(
            f"diffusion_encoder.beta_schedule must be 'linear' or 'cosine', "
            f"got '{de_bs}'"
        )
    de_ba = de.get("beta_start", 1e-4)
    de_bb = de.get("beta_end", 0.02)
    if de_ba <= 0:
        errors.append("diffusion_encoder.beta_start must be > 0")
    if de_bb <= de_ba:
        errors.append(
            f"diffusion_encoder.beta_end ({de_bb}) must be > "
            f"beta_start ({de_ba})"
        )
    de_pt = de.get("prediction_type", "epsilon")
    if de_pt not in ("epsilon", "sample"):
        errors.append(
            f"diffusion_encoder.prediction_type must be 'epsilon' or 'sample', "
            f"got '{de_pt}'"
        )

    # ── Denoiser ──
    dn_type = dn.get("type", "unet")
    if dn_type not in ("unet", "swin_transformer"):
        errors.append(f"denoiser.type must be 'unet' or 'swin_transformer', got '{dn_type}'")
    if dn.get("base_channels", 64) <= 0:
        errors.append("denoiser.base_channels must be > 0")
    cm = dn.get("channel_mults", [1, 2, 4, 4])
    if len(cm) < 2:
        errors.append("denoiser.channel_mults must have length >= 2")
    if dn.get("num_res_blocks", 2) < 1:
        errors.append("denoiser.num_res_blocks must be >= 1")
    al = dn.get("attention_levels", [2, 3])
    if any(lvl < 0 or lvl >= len(cm) for lvl in al):
        errors.append(
            f"denoiser.attention_levels ({al}) out of range "
            f"(channel_mults length = {len(cm)})"
        )
    if dn.get("time_embed_dim", 128) <= 0:
        errors.append("denoiser.time_embed_dim must be > 0")
    if dn.get("time_hidden_dim", 256) <= 0:
        errors.append("denoiser.time_hidden_dim must be > 0")
    if dn.get("norm_groups", 8) <= 0:
        errors.append("denoiser.norm_groups must be > 0")

    # ── Diffusion (if enabled) ──
    if df.get("enabled", False):
        rcr = df.get("residual_clip_range", 8)
        if rcr <= 0:
            errors.append("diffusion.residual_clip_range must be > 0")
        pt = df.get("prediction_type", "epsilon")
        if pt not in ("epsilon", "x0", "sample"):
            errors.append(
                f"diffusion.prediction_type must be 'epsilon', 'x0', or 'sample', "
                f"got '{pt}'"
            )

    # ── Refiner — cross-section consistency ──
    rf = cfg.get("refiner", {})
    rfr = rf.get("residual_clip_range")
    if rfr is not None:
        rtr = rt.get("residual_clip_range")
        if rtr is not None and rfr != rtr:
            errors.append(
                f"refiner.residual_clip_range ({rfr}) must equal "
                f"residual_target.residual_clip_range ({rtr})"
            )
    rffs = rf.get("feature_scale")
    if rffs is not None and rffs != fs:
        errors.append(
            f"refiner.feature_scale ({rffs}) must equal "
            f"geometry.feature_scale ({fs})"
        )
    rfmd = rf.get("max_disp")
    if rfmd is not None and rfmd != md:
        errors.append(
            f"refiner.max_disp ({rfmd}) must equal "
            f"geometry.max_disp ({md})"
        )

    # ── ResidualDiffusionStereo ──
    rds = cfg.get("residual_diffusion_stereo", {})
    rds_stage = rds.get("stage", "baseline")
    if rds_stage not in ("baseline", "diffusion_frozen", "joint"):
        errors.append(
            f"residual_diffusion_stereo.stage must be 'baseline', "
            f"'diffusion_frozen', or 'joint', got '{rds_stage}'"
        )

    # ── ResDiSLoss — weight sanity ──
    rdl = cfg.get("resdis_loss", {})
    wb = rdl.get("w_base", 1.0)
    wd = rdl.get("w_diff", 1.0)
    wf = rdl.get("w_final", 1.0)
    if wb < 0:
        errors.append(f"resdis_loss.w_base must be >= 0, got {wb}")
    if wd < 0:
        errors.append(f"resdis_loss.w_diff must be >= 0, got {wd}")
    if wf < 0:
        errors.append(f"resdis_loss.w_final must be >= 0, got {wf}")
    if wb <= 0 and wd <= 0 and wf <= 0:
        errors.append(
            "resdis_loss: at least one of w_base, w_diff, w_final "
            "must be > 0 (otherwise total_loss = 0)"
        )

    # ── Training — stage / optimizer / dataloader sanity ──
    tr = cfg.get("train", {})
    train_stage = tr.get("stage", "baseline")
    if train_stage not in ("baseline", "diffusion_frozen", "joint"):
        errors.append(
            f"train.stage must be 'baseline', 'diffusion_frozen', "
            f"or 'joint', got '{train_stage}'"
        )

    if tr.get("epochs", 1) <= 0:
        errors.append("train.epochs must be > 0")
    if tr.get("grad_accum_steps", 1) < 1:
        errors.append("train.grad_accum_steps must be >= 1")

    # Optimizer
    opt = cfg.get("optimizer", {})
    opt_type = opt.get("type", "adamw")
    if opt_type not in ("adam", "adamw", "sgd"):
        errors.append(f"optimizer.type must be 'adam', 'adamw', or 'sgd', "
                      f"got '{opt_type}'")
    if opt.get("weight_decay", 0) < 0:
        errors.append("optimizer.weight_decay must be >= 0")

    # Stage-specific LR >= 0
    for stage_key in ("baseline", "diffusion_frozen", "joint"):
        stage_opt = opt.get(stage_key, {})
        for lr_key, lr_val in stage_opt.items():
            if lr_val < 0:
                errors.append(
                    f"optimizer.{stage_key}.{lr_key} must be >= 0, got {lr_val}"
                )

    # Stage-specific checkpoint requirements
    debug = cfg.get("experiment", {}).get("debug", False)
    if not debug:
        if train_stage == "diffusion_frozen":
            lbp = tr.get("load_baseline_path", None)
            if lbp and not os.path.exists(lbp):
                print(f"[WARNING] train.load_baseline_path not found: {lbp} "
                      f"(training will fail unless overridden at CLI)")
        if train_stage == "joint":
            lrp = tr.get("load_resdis_path", None)
            if lrp and not os.path.exists(lrp):
                print(f"[WARNING] train.load_resdis_path not found: {lrp} "
                      f"(training will fail unless overridden at CLI)")

    # Scheduler
    sched = tr.get("scheduler", "cosine")
    if sched not in ("cosine", "plateau", "none"):
        errors.append(
            f"train.scheduler must be 'cosine', 'plateau', or 'none', "
            f"got '{sched}'"
        )

    # Dataloader
    dl = cfg.get("dataloader", {})
    if dl.get("train_batch_size", 1) < 1:
        errors.append("dataloader.train_batch_size must be >= 1")
    if dl.get("val_batch_size", 1) < 1:
        errors.append("dataloader.val_batch_size must be >= 1")

    if errors:
        msg = "Config validation failed:\n  - " + "\n  - ".join(errors)
        raise ConfigError(msg)

    return True


# ═══════════════════════════════════════════════════════════════════════
# Build & Save
# ═══════════════════════════════════════════════════════════════════════

def build_config(experiment_config_path, cli_args=None,
                 default_path=None):
    """Build a complete validated config.

    1. Load default.yaml (from same dir as experiment_config, or explicit).
    2. Deep-merge experiment config on top.
    3. Apply CLI overrides (if provided).
    4. Validate.
    5. Wrap in ConfigDict (dot-access).

    Args:
        experiment_config_path: path to e.g. config/baseline_hourglass.yaml.
        cli_args:               optional list of CLI strings,
                                e.g. ["--train.batch_size", "4"].
        default_path:           optional explicit path to default.yaml.
                                Default: same dir as experiment config.

    Returns:
        ConfigDict
    """
    exp_dir = os.path.dirname(os.path.abspath(experiment_config_path))
    if default_path is None:
        default_path = os.path.join(exp_dir, "default.yaml")
        if not os.path.exists(default_path):
            project_default = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config", "default.yaml",
            )
            if os.path.exists(project_default):
                default_path = project_default

    # 1. Load default
    if os.path.exists(default_path):
        base = load_yaml(default_path)
    else:
        print(f"[WARNING] default.yaml not found at {default_path}, "
              f"using empty base")
        base = {}

    # 2. Load experiment
    if os.path.exists(experiment_config_path):
        exp = load_yaml(experiment_config_path)
    else:
        raise FileNotFoundError(
            f"Experiment config not found: {experiment_config_path}"
        )

    # 3. Deep merge
    merged = _deep_merge(base, exp)

    # 4. CLI overrides
    if cli_args:
        _apply_cli_overrides(merged, cli_args)

    # 5. Wrap
    cfg = ConfigDict(merged)

    # 6. Validate
    validate_config(cfg)

    return cfg


def save_config(cfg, path):
    """Save a ConfigDict to a YAML file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def _to_plain(d):
        if isinstance(d, ConfigDict):
            return {k: _to_plain(v) for k, v in d.items()}
        elif isinstance(d, list):
            return [_to_plain(item) for item in d]
        return d

    plain = _to_plain(cfg)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(plain, f, default_flow_style=False, allow_unicode=True,
                  sort_keys=False)


def print_config(cfg, indent=0):
    """Pretty-print a ConfigDict."""
    prefix = "  " * indent
    for key, value in cfg.items():
        if isinstance(value, ConfigDict):
            print(f"{prefix}{key}:")
            print_config(value, indent + 1)
        elif isinstance(value, list):
            if value and isinstance(value[0], ConfigDict):
                print(f"{prefix}{key}:")
                for item in value:
                    print(f"{prefix}  -")
                    print_config(item, indent + 2)
            else:
                print(f"{prefix}{key}: {value}")
        else:
            print(f"{prefix}{key}: {value}")


# ═══════════════════════════════════════════════════════════════════════
# Quick self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys

    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _proj_root not in sys.path:
        sys.path.insert(0, _proj_root)

    print("=" * 55)
    print("Config System — Self Test")
    print("=" * 55)

    cfg_path = os.path.join(_proj_root, "config", "baseline_hourglass.yaml")

    # 1. Basic load + validate
    print(f"\n[1] Loading: {cfg_path}")
    cfg = build_config(cfg_path)
    print("  Loaded and validated OK.")

    # 2. Dot access
    print(f"\n[2] Dot access:")
    print(f"  experiment.name      = {cfg.experiment.name}")
    print(f"  geometry.max_disp    = {cfg.geometry.max_disp}")
    print(f"  aggregation.norm_type = {cfg.aggregation.norm_type}")
    print(f"  dataset.scenes       = {cfg.dataset.scenes}")

    # 3. CLI override test
    print(f"\n[3] CLI override test:")
    cfg2 = build_config(cfg_path, cli_args=[
        "--train.batch_size", "8",
        "--experiment.name", "cli_test",
    ])
    print(f"  train.batch_size  = {cfg2.train.batch_size}  (should be 8)")
    print(f"  experiment.name   = {cfg2.experiment.name}  (should be cli_test)")

    # 4. Save
    out_dir = os.path.join(_proj_root, "outputs", "config_test")
    save_path = os.path.join(out_dir, "config_used.yaml")
    print(f"\n[4] Saving merged config to: {save_path}")
    save_config(cfg, save_path)
    print(f"  Saved OK.")

    # 5. Print
    print(f"\n[5] Full config:")
    print_config(cfg)

    print(f"\n{'=' * 55}")
    print("Self test passed.")
    print("=" * 55)
