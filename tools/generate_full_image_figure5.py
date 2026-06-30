from __future__ import annotations

import gc
import os
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.build_model import build_residual_diffusion_stereo
from training.utils import move_batch_to_device
from utils.config import build_config
from utils.stereo_geometry import build_stereo_valid_mask
from visual_test.common_visual_infer import _load_checkpoint


PAPER_IMAGE_DIR = ROOT / "paper_writing" / "resdis_iclr_chinese_v1" / "image"
OUT_DIR = PAPER_IMAGE_DIR / "image5_1_full"
SAMPLE_ID = "_2021-08-06-11-23-45/004650"
SAMPLE_SAFE = "_2021-08-06-11-23-45__004650"

DATA_ROOT = Path(os.environ.get("RESDIS_DATA_ROOT", ROOT / "datasets"))
LEFT_PATH = DATA_ROOT / "sync_data" / "_2021-08-06-11-23-45" / "rgb" / "img_left" / "004650.png"
RIGHT_PATH = DATA_ROOT / "sync_data" / "_2021-08-06-11-23-45" / "nir" / "img_right" / "004650.png"
LABEL_PATH = DATA_ROOT / "proj_data" / "_2021-08-06-11-23-45" / "rgb" / "label_rect_npz" / "004650_label.npz"

STAGES = [
    (
        "baseline",
        "Baseline prediction",
        ROOT / "config" / "baseline_cross_modal_resnet34_fpn.yaml",
        ROOT / "outputs" / "train_baseline_cross_modal_resnet34_fpn" / "checkpoints" / "baseline_best_final.pt",
        (37, 99, 235),
    ),
    (
        "diffusion",
        "Diffusion prediction",
        ROOT / "config" / "diffusion_refiner.yaml",
        ROOT / "outputs" / "train_diffusion_sample_t500_bs32_lr75e5_20260624" / "checkpoints" / "diffusion_best_final.pt",
        (16, 150, 110),
    ),
    (
        "joint",
        "Joint prediction",
        ROOT / "config" / "joint.yaml",
        ROOT / "outputs" / "train_joint_sample_t500_fp32_bs16_lr25e6_20260624" / "checkpoints" / "joint_final.pt",
        (220, 38, 38),
    ),
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts/timesbd.ttf" if bold else "C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default(size=size)


def load_full_batch(device: torch.device) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    left_rgb = np.asarray(Image.open(LEFT_PATH).convert("RGB"))
    right_gray = np.asarray(Image.open(RIGHT_PATH).convert("L"))
    label = np.load(LABEL_PATH)
    disp = label["disp_filtered_rect"].astype(np.float32)
    valid_raw = label["valid_filtered_mask"].astype(bool)
    valid = build_stereo_valid_mask(
        torch.from_numpy(disp),
        torch.from_numpy(valid_raw),
        max_disp=192,
        width=right_gray.shape[1],
        scale=1.0,
        min_disp=0.0,
    ).numpy().astype(bool)

    left = torch.from_numpy(left_rgb).float().permute(2, 0, 1) / 255.0
    right = torch.from_numpy(right_gray).float().unsqueeze(0) / 255.0
    disp_t = torch.from_numpy(disp).float()
    valid_t = torch.from_numpy(valid).bool()
    batch = {
        "left_rgb": left.unsqueeze(0),
        "right_nir": right.unsqueeze(0),
        "disp_filtered": disp_t.unsqueeze(0),
        "valid_filtered": valid_t.unsqueeze(0),
        "sample_id": [SAMPLE_ID],
    }
    return move_batch_to_device(batch, device), left_rgb, right_gray, disp, valid


def pad_batch(batch: dict, multiple: int = 32) -> tuple[dict, tuple[int, int]]:
    left = batch["left_rgb"]
    _, _, h, w = left.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return batch, (0, 0)
    padded = dict(batch)
    padded["left_rgb"] = F.pad(batch["left_rgb"], (0, pad_w, 0, pad_h), mode="replicate")
    padded["right_nir"] = F.pad(batch["right_nir"], (0, pad_w, 0, pad_h), mode="replicate")
    return padded, (pad_h, pad_w)


def unpad_disp(disp: torch.Tensor, pad: tuple[int, int]) -> torch.Tensor:
    pad_h, pad_w = pad
    if pad_h == 0 and pad_w == 0:
        return disp
    h, w = disp.shape[-2:]
    return disp[..., : h - pad_h, : w - pad_w]


def predict_stage(stage: str, cfg_path: Path, ckpt_path: Path, batch: dict, device: torch.device) -> np.ndarray:
    cfg = build_config(str(cfg_path))
    if stage == "baseline":
        cfg.train.stage = "baseline"
        cfg.residual_diffusion_stereo.stage = "baseline"
    elif stage == "diffusion":
        cfg.train.stage = "diffusion_frozen"
        cfg.residual_diffusion_stereo.stage = "diffusion_frozen"
        cfg.refiner.sampling_steps = int(cfg.refiner.get("sampling_steps", 50))
    else:
        cfg.train.stage = "joint"
        cfg.residual_diffusion_stereo.stage = "joint"
        cfg.refiner.sampling_steps = int(cfg.refiner.get("sampling_steps", 50))

    model = build_residual_diffusion_stereo(cfg)
    _load_checkpoint(model, stage, str(ckpt_path))
    model.to(device)
    model.eval()
    model.set_stage("baseline" if stage == "baseline" else "infer")

    padded_batch, pad = pad_batch(batch, multiple=32)
    with torch.no_grad():
        if stage == "baseline":
            out = model(padded_batch, mode="baseline")
            disp = out["d0"]
        else:
            out = model(padded_batch, mode="infer")
            disp = out["d_final"]
    disp = unpad_disp(disp.detach().cpu()[0], pad).numpy().astype(np.float32)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return disp


def compute_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict:
    mask = valid.astype(bool)
    err = np.abs(pred - gt)
    valid_err = err[mask]
    return {
        "epe_filtered": float(valid_err.mean()) if valid_err.size else float("nan"),
        "bad1_filtered": float((valid_err > 1.0).mean() * 100.0) if valid_err.size else float("nan"),
        "bad2_filtered": float((valid_err > 2.0).mean() * 100.0) if valid_err.size else float("nan"),
        "bad3_filtered": float((valid_err > 3.0).mean() * 100.0) if valid_err.size else float("nan"),
        "valid_ratio": float(mask.mean()),
        "pred_min": float(np.nanmin(pred)),
        "pred_max": float(np.nanmax(pred)),
        "gt_min": float(np.nanmin(gt[mask])) if mask.any() else float("nan"),
        "gt_max": float(np.nanmax(gt[mask])) if mask.any() else float("nan"),
    }


def turbo_rgb(normed: np.ndarray) -> np.ndarray:
    # Google Turbo colormap polynomial approximation, input in [0, 1].
    x = np.clip(normed, 0.0, 1.0)
    r = (
        0.13572138
        + 4.61539260 * x
        - 42.66032258 * x**2
        + 132.13108234 * x**3
        - 152.94239396 * x**4
        + 59.28637943 * x**5
    )
    g = (
        0.09140261
        + 2.19418839 * x
        + 4.84296658 * x**2
        - 14.18503333 * x**3
        + 4.27729857 * x**4
        + 2.82956604 * x**5
    )
    b = (
        0.10667330
        + 12.64194608 * x
        - 60.58204836 * x**2
        + 110.36276771 * x**3
        - 89.90310912 * x**4
        + 27.34824973 * x**5
    )
    return (np.stack([r, g, b], axis=-1).clip(0, 1) * 255).astype(np.uint8)


def heatmap(arr: np.ndarray, vmin: float, vmax: float, valid: np.ndarray | None = None) -> np.ndarray:
    normed = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    rgb = turbo_rgb(normed)
    if valid is not None:
        rgb = rgb.copy()
        rgb[~valid.astype(bool)] = 0
    return rgb


def mask_to_rgb(valid: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*valid.shape, 3), dtype=np.uint8)
    rgb[valid.astype(bool)] = (34, 197, 94)
    return rgb


def save_rgb(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8)).save(path)


def fit_image(path: Path, size: tuple[int, int]) -> Image.Image:
    return Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS)


def add_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    image: Image.Image | None,
    x: int,
    y: int,
    w: int,
    h: int,
    label: str,
    label_font: ImageFont.ImageFont,
    border: tuple[int, int, int] = (198, 207, 216),
) -> None:
    label_h = 62
    draw.text((x + 10, y + 10), label, font=label_font, fill=(24, 30, 38))
    if image is not None:
        canvas.paste(image, (x, y + label_h))
    draw.rounded_rectangle([x, y + label_h, x + w, y + label_h + h], radius=8, outline=border, width=3)


def draw_centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill=(30, 36, 45)) -> None:
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=8, align="center")
    x = left + (right - left - (bbox[2] - bbox[0])) / 2
    y = top + (bottom - top - (bbox[3] - bbox[1])) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=8, align="center")


def build_figure(metrics: dict[str, dict]) -> Path:
    panel_w, panel_h = 960, 302
    label_h = 62
    gap_x, gap_y = 36, 36
    margin_x, margin_y = 70, 56
    title_h = 54
    cols, rows = 4, 3
    width = margin_x * 2 + cols * panel_w + (cols - 1) * gap_x
    height = margin_y * 2 + title_h + rows * (panel_h + label_h) + (rows - 1) * gap_y
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    label_font = load_font(37, bold=True)
    small_font = load_font(30)
    note_font = load_font(31)
    table_font = load_font(34, bold=True)

    draw.text((margin_x, margin_y), f"Full-image inference sample: {SAMPLE_ID}", font=small_font, fill=(85, 96, 110))

    row_y = [margin_y + title_h + i * (panel_h + label_h + gap_y) for i in range(rows)]
    col_x = [margin_x + i * (panel_w + gap_x) for i in range(cols)]

    top_panels = [
        ("Left RGB", OUT_DIR / "left_rgb.png"),
        ("Right NIR", OUT_DIR / "right_nir.png"),
        ("GT disparity", OUT_DIR / "disp_gt.png"),
        ("Valid mask", OUT_DIR / "valid_mask.png"),
    ]
    for i, (label, path) in enumerate(top_panels):
        add_panel(canvas, draw, fit_image(path, (panel_w, panel_h)), col_x[i], row_y[0], panel_w, panel_h, label, label_font)

    for i, (stage, label, _, _, color) in enumerate(STAGES):
        m = metrics[stage]
        full_label = f"{label}  |  EPE {m['epe_filtered']:.3f}px, bad1 {m['bad1_filtered']:.2f}%"
        add_panel(canvas, draw, fit_image(OUT_DIR / stage / "disp_pred.png", (panel_w, panel_h)), col_x[i], row_y[1], panel_w, panel_h, full_label, label_font, color)

    metric_x, metric_y = col_x[3], row_y[1]
    draw.rounded_rectangle([metric_x, metric_y + label_h, metric_x + panel_w, metric_y + label_h + panel_h], radius=12, fill=(248, 250, 252), outline=(198, 207, 216), width=3)
    draw.text((metric_x + 10, metric_y + 10), "Full-image metrics", font=label_font, fill=(24, 30, 38))
    table_y = metric_y + label_h + 45
    swatch_x, stage_x, epe_x, bad1_x = metric_x + 56, metric_x + 116, metric_x + 430, metric_x + 668
    draw.text((swatch_x, table_y), "Stage", font=table_font, fill=(30, 41, 59))
    draw.text((epe_x, table_y), "EPE", font=table_font, fill=(30, 41, 59))
    draw.text((bad1_x, table_y), "bad1", font=table_font, fill=(30, 41, 59))
    draw.line([metric_x + 44, table_y + 54, metric_x + panel_w - 44, table_y + 54], fill=(203, 213, 225), width=3)
    for j, (stage, label, _, _, color) in enumerate(STAGES):
        y = table_y + 70 + j * 60
        draw.rounded_rectangle([swatch_x, y + 6, swatch_x + 34, y + 40], radius=7, fill=color)
        draw.text((stage_x, y), label.split()[0], font=note_font, fill=(30, 41, 59))
        draw.text((epe_x, y), f"{metrics[stage]['epe_filtered']:.3f}", font=note_font, fill=(30, 41, 59))
        draw.text((bad1_x, y), f"{metrics[stage]['bad1_filtered']:.2f}%", font=note_font, fill=(30, 41, 59))
    for i, (stage, label, _, _, color) in enumerate(STAGES):
        m = metrics[stage]
        err_label = f"{label.split()[0]} abs error  |  valid EPE {m['epe_filtered']:.3f}px"
        add_panel(canvas, draw, fit_image(OUT_DIR / stage / "abs_error_valid.png", (panel_w, panel_h)), col_x[i], row_y[2], panel_w, panel_h, err_label, label_font, color)

    legend_x, legend_y = col_x[3], row_y[2]
    draw.rounded_rectangle([legend_x, legend_y + label_h, legend_x + panel_w, legend_y + label_h + panel_h], radius=12, fill=(250, 250, 250), outline=(198, 207, 216), width=3)
    draw.text((legend_x + 10, legend_y + 10), "Map legend", font=label_font, fill=(24, 30, 38))
    legend_items = [
        ("Sparse valid pixels only", (59, 130, 246)),
        ("Black = invalid / unsupervised", (15, 23, 42)),
        ("Warmer error = larger error", (239, 68, 68)),
    ]
    for j, (text, color) in enumerate(legend_items):
        y = legend_y + label_h + 72 + j * 68
        draw.rounded_rectangle([legend_x + 116, y + 4, legend_x + 160, y + 48], radius=8, fill=color)
        draw.text((legend_x + 198, y), text, font=note_font, fill=(51, 65, 85))

    out = PAPER_IMAGE_DIR / "fig5_1.png"
    canvas.save(out, dpi=(600, 600), optimize=True)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    batch, left_rgb, right_gray, gt, valid = load_full_batch(device)
    disp_vmax = 24.0
    err_vmax = 3.0

    save_rgb(OUT_DIR / "left_rgb.png", left_rgb)
    save_rgb(OUT_DIR / "right_nir.png", np.repeat(right_gray[..., None], 3, axis=2))
    save_rgb(OUT_DIR / "disp_gt.png", heatmap(gt, 0, disp_vmax, valid))
    save_rgb(OUT_DIR / "valid_mask.png", mask_to_rgb(valid))

    all_metrics = {}
    for stage, label, cfg_path, ckpt_path, _ in STAGES:
        print(f"[infer] {stage}: {ckpt_path}")
        stage_dir = OUT_DIR / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        pred = predict_stage(stage, cfg_path, ckpt_path, batch, device)
        metrics = compute_metrics(pred, gt, valid)
        all_metrics[stage] = metrics
        np.save(stage_dir / "disp_pred.npy", pred)
        save_rgb(stage_dir / "disp_pred.png", heatmap(pred, 0, disp_vmax, None))
        err = np.abs(pred - gt)
        save_rgb(stage_dir / "abs_error_valid.png", heatmap(err, 0, err_vmax, valid))
        with (stage_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump({"stage": stage, "sample_id": SAMPLE_ID, "metrics": metrics}, f, indent=2)
        print(json.dumps(metrics, indent=2))

    with (OUT_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump({"sample_id": SAMPLE_ID, "full_image": True, "metrics": all_metrics}, f, indent=2)
    out = build_figure(all_metrics)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()

