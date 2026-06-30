from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PAPER_IMAGE_DIR = ROOT / "paper_writing" / "resdis_iclr_chinese_v1" / "image"
VIS_SAMPLE = ROOT / "visual_test" / "results"
SAMPLE_DIRNAME = "_2021-08-06-11-23-45__004650"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts/timesbd.ttf" if bold else "C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default(size=size)


def fit_image(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return image.resize(size, Image.Resampling.LANCZOS)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int] = (30, 36, 45),
) -> None:
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=10, align="center")
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    x = left + (right - left - width) / 2
    y = top + (bottom - top - height) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=10, align="center")


def wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> str:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
                line = candidate
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return "\n".join(lines)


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
    label_h = 74
    if image is not None:
        canvas.paste(image, (x, y + label_h))
    draw.rounded_rectangle(
        [x, y + label_h, x + w, y + label_h + h],
        radius=10,
        outline=border,
        width=3,
    )
    draw.text((x + 10, y + 12), label, font=label_font, fill=(24, 30, 38))


def build_figure5() -> Path:
    PAPER_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    panel_w, panel_h = 960, 480
    label_h = 74
    gap_x, gap_y = 36, 42
    margin_x, margin_y = 70, 64
    title_h = 64
    cols, rows = 4, 3

    width = margin_x * 2 + cols * panel_w + (cols - 1) * gap_x
    height = margin_y * 2 + title_h + rows * (panel_h + label_h) + (rows - 1) * gap_y
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    label_font = load_font(42, bold=True)
    note_font = load_font(34, bold=False)
    small_font = load_font(32, bold=False)
    table_font = load_font(36, bold=True)

    sample_text = "Validation sample: _2021-08-06-11-23-45/004650"
    draw.text((margin_x, margin_y), sample_text, font=small_font, fill=(85, 96, 110))

    paths = {
        "baseline": VIS_SAMPLE / "baseline" / SAMPLE_DIRNAME,
        "diffusion": VIS_SAMPLE / "diffusion" / SAMPLE_DIRNAME,
        "joint": VIS_SAMPLE / "joint" / SAMPLE_DIRNAME,
    }
    meta = {stage: read_json(path / "metadata.json")["metrics"] for stage, path in paths.items()}

    row_y = [
        margin_y + title_h,
        margin_y + title_h + (panel_h + label_h) + gap_y,
        margin_y + title_h + 2 * (panel_h + label_h) + 2 * gap_y,
    ]
    col_x = [margin_x + i * (panel_w + gap_x) for i in range(cols)]

    top_panels = [
        ("Left RGB", paths["baseline"] / "left_rgb.png"),
        ("Right NIR", paths["baseline"] / "right_nir.png"),
        ("GT disparity", paths["baseline"] / "disp_gt.png"),
        ("Valid mask", paths["baseline"] / "valid_mask.png"),
    ]
    for i, (label, path) in enumerate(top_panels):
        add_panel(canvas, draw, fit_image(path, (panel_w, panel_h)), col_x[i], row_y[0], panel_w, panel_h, label, label_font)

    stages = [
        ("Baseline prediction", "baseline", (37, 99, 235)),
        ("Diffusion prediction", "diffusion", (16, 150, 110)),
        ("Joint prediction", "joint", (220, 38, 38)),
    ]
    for i, (label, stage, color) in enumerate(stages):
        m = meta[stage]
        full_label = f"{label}  |  EPE {m['epe_filtered']:.3f}px, bad1 {m['bad1_filtered']:.2f}%"
        add_panel(
            canvas,
            draw,
            fit_image(paths[stage] / "disp_pred.png", (panel_w, panel_h)),
            col_x[i],
            row_y[1],
            panel_w,
            panel_h,
            full_label,
            label_font,
            border=color,
        )

    metric_x, metric_y = col_x[3], row_y[1]
    draw.rounded_rectangle(
        [metric_x, metric_y + label_h, metric_x + panel_w, metric_y + label_h + panel_h],
        radius=14,
        fill=(248, 250, 252),
        outline=(198, 207, 216),
        width=3,
    )
    draw.text((metric_x + 10, metric_y + 12), "Per-sample metrics", font=label_font, fill=(24, 30, 38))
    table_y = metric_y + label_h + 54
    stage_x, epe_x, bad1_x = metric_x + 116, metric_x + 430, metric_x + 668
    swatch_x = metric_x + 56
    draw.text((swatch_x, table_y), "Stage", font=table_font, fill=(30, 41, 59))
    draw.text((epe_x, table_y), "EPE", font=table_font, fill=(30, 41, 59))
    draw.text((bad1_x, table_y), "bad1", font=table_font, fill=(30, 41, 59))
    draw.line([metric_x + 44, table_y + 58, metric_x + panel_w - 44, table_y + 58], fill=(203, 213, 225), width=3)
    for j, (name, stage, color) in enumerate(stages):
        y = table_y + 78 + j * 78
        draw.rounded_rectangle([swatch_x, y + 7, swatch_x + 36, y + 43], radius=7, fill=color)
        draw.text((stage_x, y), name.split()[0], font=note_font, fill=(30, 41, 59))
        draw.text((epe_x, y), f"{meta[stage]['epe_filtered']:.3f}", font=note_font, fill=(30, 41, 59))
        draw.text((bad1_x, y), f"{meta[stage]['bad1_filtered']:.2f}%", font=note_font, fill=(30, 41, 59))
    draw_centered_text(
        draw,
        (metric_x + 58, metric_y + label_h + panel_h - 82, metric_x + panel_w - 58, metric_y + label_h + panel_h - 30),
        "Lower EPE and bad1 are better.",
        small_font,
        fill=(71, 85, 105),
    )

    for i, (label, stage, color) in enumerate(stages):
        m = meta[stage]
        full_label = f"{label.split()[0]} abs error  |  valid EPE {m['epe_filtered']:.3f}px"
        add_panel(
            canvas,
            draw,
            fit_image(paths[stage] / "abs_error_valid.png", (panel_w, panel_h)),
            col_x[i],
            row_y[2],
            panel_w,
            panel_h,
            full_label,
            label_font,
            border=color,
        )

    legend_x, legend_y = col_x[3], row_y[2]
    draw.rounded_rectangle(
        [legend_x, legend_y + label_h, legend_x + panel_w, legend_y + label_h + panel_h],
        radius=14,
        fill=(250, 250, 250),
        outline=(198, 207, 216),
        width=3,
    )
    draw.text((legend_x + 10, legend_y + 12), "Map legend", font=label_font, fill=(24, 30, 38))
    legend_items = [
        ("Sparse valid pixels only", (59, 130, 246)),
        ("Black = invalid / unsupervised", (15, 23, 42)),
        ("Warmer error = larger error", (239, 68, 68)),
    ]
    for j, (text, color) in enumerate(legend_items):
        y = legend_y + label_h + 104 + j * 104
        draw.rounded_rectangle([legend_x + 116, y + 2, legend_x + 162, y + 48], radius=8, fill=color)
        draw.text((legend_x + 200, y), text, font=note_font, fill=(51, 65, 85))

    out = PAPER_IMAGE_DIR / "image5.png"
    canvas.save(out, dpi=(600, 600), optimize=True)
    return out


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def series(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)) and np.isfinite(value):
            xs.append(row["epoch"])
            ys.append(value)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def mark_best(ax, x: np.ndarray, y: np.ndarray, color: str) -> tuple[int, float, float]:
    idx = int(np.argmin(y))
    ax.scatter([x[idx]], [y[idx]], s=24, color=color, edgecolor="white", linewidth=0.8, zorder=5)
    return int(x[idx]), float(y[idx]), float(x[idx])


def build_figure6() -> Path:
    PAPER_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    baseline = load_jsonl(ROOT / "outputs/train_baseline_cross_modal_resnet34_fpn/logs/baseline_val_log.jsonl")
    diffusion = load_jsonl(ROOT / "outputs/train_diffusion_sample_t500_bs32_lr75e5_20260624/logs/diffusion_val_log.jsonl")
    joint = load_jsonl(ROOT / "outputs/train_joint_sample_t500_fp32_bs16_lr25e6_20260624/logs/joint_val_log.jsonl")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 6.8,
            "axes.titlesize": 7.6,
            "axes.labelsize": 6.8,
            "legend.fontsize": 5.8,
            "xtick.labelsize": 5.9,
            "ytick.labelsize": 5.9,
            "axes.linewidth": 0.7,
            "figure.dpi": 600,
            "savefig.dpi": 600,
        }
    )

    colors = {
        "baseline": "#2563eb",
        "diff_sampled": "#059669",
        "diff_teacher": "#10b981",
        "joint_sampled": "#dc2626",
        "joint_teacher": "#f97316",
        "ref": "#64748b",
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.27, top=0.74, wspace=0.34)

    xb, yb = series(baseline, "base_epe_filtered")
    ax = axes[0]
    ax.plot(xb, yb, color=colors["baseline"], lw=1.45, label="Baseline val EPE")
    best_epoch, best_epe, _ = mark_best(ax, xb, yb, colors["baseline"])
    ax.text(
        0.5,
        -0.36,
        f"best {best_epe:.3f} @ epoch {best_epoch}",
        transform=ax.transAxes,
        fontsize=5.9,
        ha="center",
        va="top",
        color=colors["baseline"],
    )
    ax.set_title("(a) Baseline convergence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Filtered EPE (px)")
    ax.grid(True, color="#e2e8f0", lw=0.55)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=1, handlelength=2.0)
    ax.set_ylim(0.42, max(1.36, float(np.nanmax(yb)) + 0.04))

    xd_s, yd_s = series(diffusion, "infer_final_epe_filtered")
    xd_t, yd_t = series(diffusion, "teacher_forced_final_epe_filtered")
    base_ref = float(np.min(yb))
    ax = axes[1]
    ax.plot(xd_s, yd_s, color=colors["diff_sampled"], lw=1.45, label="Sampled inference")
    ax.plot(xd_t, yd_t, color=colors["diff_teacher"], lw=1.35, ls="--", label="Teacher-forced")
    ax.axhline(base_ref, color=colors["ref"], lw=0.9, ls=":", label=f"Baseline best {base_ref:.3f}")
    diff_s_epoch, diff_s_epe, _ = mark_best(ax, xd_s, yd_s, colors["diff_sampled"])
    diff_t_epoch, diff_t_epe, _ = mark_best(ax, xd_t, yd_t, colors["diff_teacher"])
    ax.text(
        0.5,
        -0.36,
        f"sampled best {diff_s_epe:.3f} @ {diff_s_epoch}\nteacher best {diff_t_epe:.3f} @ {diff_t_epoch}",
        transform=ax.transAxes,
        fontsize=5.8,
        ha="center",
        va="top",
        color=colors["diff_sampled"],
    )
    ax.set_title("(b) Frozen diffusion refiner")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Filtered EPE (px)")
    ax.grid(True, color="#e2e8f0", lw=0.55)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=1, handlelength=2.0)
    diff_top = max(float(np.nanmax(yd_s)), float(np.nanmax(yd_t)), base_ref) + 0.08
    ax.set_ylim(0.39, max(1.02, diff_top))

    xj_s, yj_s = series(joint, "infer_final_epe_filtered")
    xj_t, yj_t = series(joint, "teacher_forced_final_epe_filtered")
    ax = axes[2]
    ax.plot(xj_s, yj_s, color=colors["joint_sampled"], lw=1.45, label="Sampled inference")
    ax.plot(xj_t, yj_t, color=colors["joint_teacher"], lw=1.35, ls="--", label="Teacher-forced")
    ax.axhline(base_ref, color=colors["ref"], lw=0.9, ls=":", label=f"Baseline best {base_ref:.3f}")
    joint_s_epoch, joint_s_epe, _ = mark_best(ax, xj_s, yj_s, colors["joint_sampled"])
    joint_t_epoch, joint_t_epe, _ = mark_best(ax, xj_t, yj_t, colors["joint_teacher"])
    ax.text(
        0.5,
        -0.36,
        f"sampled best {joint_s_epe:.3f} @ {joint_s_epoch}\nteacher best {joint_t_epe:.3f} @ {joint_t_epoch}",
        transform=ax.transAxes,
        fontsize=5.8,
        ha="center",
        va="top",
        color=colors["joint_sampled"],
    )
    ax.set_title("(c) Joint fine-tuning mismatch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Filtered EPE (px)")
    ax.grid(True, color="#e2e8f0", lw=0.55)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=1, handlelength=2.0)
    joint_top = max(float(np.nanmax(yj_s)), float(np.nanmax(yj_t)), base_ref) + 0.08
    ax.set_ylim(0.39, max(1.02, joint_top))

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)

    out = PAPER_IMAGE_DIR / "image6.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    image5 = build_figure5()
    image6 = build_figure6()
    for path in (image5, image6):
        with Image.open(path) as im:
            print(f"{path.relative_to(ROOT)} {im.size} dpi={im.info.get('dpi')}")


if __name__ == "__main__":
    main()
