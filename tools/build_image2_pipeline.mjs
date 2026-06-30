import fs from "node:fs/promises";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const repoRoot = process.argv[2] || process.cwd();
const outDir = path.join(
  repoRoot,
  "paper_writing",
  "resdis_iclr_chinese_v1",
  "image",
  "image2",
);
const assetDir = path.join(outDir, "assets");

const W = 2200;
const H = 1080;
const FONT = "Times New Roman";

const colors = {
  ink: "#172033",
  muted: "#4b5563",
  soft: "#f8fafc",
  line: "#c9d3e2",
  data: "#2f6b2f",
  dataSoft: "#eef7eb",
  dataLine: "#7fa66d",
  base: "#1556a6",
  baseSoft: "#edf4ff",
  baseLine: "#73a6df",
  diff: "#c95016",
  diffSoft: "#fff4ec",
  diffLine: "#ef9c6d",
  graySoft: "#f5f7fb",
};

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

async function imageBlob(fileName) {
  const filePath = path.join(assetDir, fileName);
  const bytes = await fs.readFile(filePath);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

async function ensureFormulaAssets() {
  const formulaDir = path.join(outDir, "formula_src");
  await fs.mkdir(formulaDir, { recursive: true });
  const formulas = {
    condition: String.raw`c=\left[s(p),\, d_{0,\mathrm{low}},\, F_L\right]`,
    trainResidual: String.raw`x_0=\mathrm{clip}\!\left(\frac{d^{gt}_{\mathrm{low}}-d_{0,\mathrm{low}}}{R},-1,1\right)`,
    finalDisp: String.raw`d_{\mathrm{final}}=d_0+R\hat{x}_0`,
    gwcShape: String.raw`V_{\mathrm{gwc}}\in\mathbb{R}^{G\times D\times H_f\times W_f}`,
  };

  for (const [name, tex] of Object.entries(formulas)) {
    const texPath = path.join(formulaDir, `${name}.tex`);
    const svgPath = path.join(assetDir, `${name}.svg`);
    const document = String.raw`\documentclass[border=1pt]{standalone}
\usepackage{amsmath,amssymb}
\usepackage{newtxtext,newtxmath}
\begin{document}
\(\displaystyle ${tex}\)
\end{document}
`;
    await fs.writeFile(texPath, document, "utf8");
    const latex = spawnSync("latex", ["-interaction=nonstopmode", "-halt-on-error", `${name}.tex`], {
      cwd: formulaDir,
      encoding: "utf8",
    });
    if (latex.status !== 0) {
      throw new Error(`latex failed for ${name}:\n${latex.stdout}\n${latex.stderr}`);
    }
    const dvisvgm = spawnSync(
      "dvisvgm",
      ["--no-fonts", "--exact", "--bbox=min", `--output=${svgPath}`, `${name}.dvi`],
      { cwd: formulaDir, encoding: "utf8" },
    );
    if (dvisvgm.status !== 0) {
      throw new Error(`dvisvgm failed for ${name}:\n${dvisvgm.stdout}\n${dvisvgm.stderr}`);
    }
  }
}

async function addFormula(slide, fileName, pos, alt = "formula") {
  slide.images.add({
    blob: await imageBlob(fileName),
    contentType: "image/svg+xml",
    alt,
    fit: "contain",
    geometry: "rect",
    position: pos,
  });
}

function addText(slide, text, pos, opts = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: pos,
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
    name: opts.name,
  });
  shape.text = text;
  shape.text.style = {
    typeface: FONT,
    fontSize: opts.size ?? 26,
    bold: opts.bold ?? false,
    italic: opts.italic ?? false,
    color: opts.color ?? colors.ink,
    alignment: opts.align ?? "left",
    verticalAlignment: opts.valign ?? "top",
    autoFit: opts.autoFit ?? "shrinkText",
    insets: opts.insets ?? { top: 2, right: 4, bottom: 2, left: 4 },
  };
  return shape;
}

function addBox(slide, text, pos, opts = {}) {
  const geometry = opts.geometry ?? "roundRect";
  const canRound = geometry === "rect" || geometry === "textbox" || geometry === "roundRect";
  const shape = slide.shapes.add({
    geometry,
    position: pos,
    fill: opts.fill ?? "white",
    line: {
      style: opts.lineStyle ?? "solid",
      fill: opts.line ?? colors.line,
      width: opts.lineWidth ?? 1.6,
    },
    ...(canRound ? { borderRadius: opts.radius ?? 10 } : {}),
    shadow: opts.shadow ?? "shadow-none",
    name: opts.name,
  });
  if (text) {
    shape.text = text;
    shape.text.style = {
      typeface: FONT,
      fontSize: opts.size ?? 24,
      bold: opts.bold ?? true,
      color: opts.color ?? colors.ink,
      alignment: opts.align ?? "center",
      verticalAlignment: "middle",
      autoFit: "shrinkText",
      insets: opts.insets ?? { top: 8, right: 10, bottom: 8, left: 10 },
    };
  }
  return shape;
}

async function addImageCard(slide, fileName, label, pos, opts = {}) {
  const frame = addBox(slide, "", pos, {
    fill: "white",
    line: opts.line ?? colors.line,
    lineWidth: opts.lineWidth ?? 1.4,
    radius: opts.radius ?? 8,
    shadow: "shadow-sm",
    name: opts.name,
  });
  const labelH = opts.labelH ?? 26;
  slide.images.add({
    blob: await imageBlob(fileName),
    contentType: "image/png",
    alt: label,
    fit: opts.fit ?? "cover",
    geometry: "rect",
    position: {
      left: pos.left + 6,
      top: pos.top + 6,
      width: pos.width - 12,
      height: pos.height - labelH - 10,
    },
  });
  addText(
    slide,
    label,
    {
      left: pos.left + 4,
      top: pos.top + pos.height - labelH + 1,
      width: pos.width - 8,
      height: labelH - 2,
    },
    { size: opts.labelSize ?? 19, bold: true, align: "center", color: opts.labelColor ?? colors.ink },
  );
  return frame;
}

function connect(slide, from, to, opts = {}) {
  const connector = slide.shapes.connect(from, to, {
    kind: opts.kind ?? "straight",
    fromSide: opts.fromSide ?? "right",
    toSide: opts.toSide ?? "left",
    line: {
      style: opts.style ?? "solid",
      fill: opts.color ?? "#465365",
      width: opts.width ?? 2.2,
    },
    tail: { type: opts.head ?? "triangle", width: "sm", length: "sm" },
  });
  connector.bringToFront();
  return connector;
}

function addStage(slide, title, pos, palette) {
  addBox(slide, "", pos, {
    fill: "white",
    line: palette.line,
    lineWidth: 2,
    radius: 18,
    shadow: "shadow-sm",
  });
  addBox(
    slide,
    title,
    { left: pos.left, top: pos.top, width: pos.width, height: 54 },
    {
      fill: palette.soft,
      line: palette.line,
      lineWidth: 2,
      radius: 10,
      color: palette.color,
      size: 27,
      bold: true,
    },
  );
}

function addTinyFeatureMap(slide, x, y, w, h, color, label) {
  const base = addBox(slide, "", { left: x, top: y, width: w, height: h }, {
    fill: "white",
    line: color,
    lineWidth: 1.2,
    radius: 6,
  });
  const stripes = 5;
  for (let i = 0; i < stripes; i += 1) {
    slide.shapes.add({
      geometry: "rect",
      position: { left: x + 11 + i * 19, top: y + 12, width: 10, height: h - 34 },
      fill: `${color}22`,
      line: { style: "solid", fill: "none", width: 0 },
    });
  }
  addText(slide, label, { left: x + 4, top: y + h - 24, width: w - 8, height: 22 }, {
    size: 15,
    bold: true,
    align: "center",
    color,
  });
  return base;
}

function addGwcVolume(slide, x, y) {
  const w = 178;
  const h = 126;
  const depth = 34;
  const edge = colors.base;
  const fill = "#f8fbff";

  for (let i = 5; i >= 0; i -= 1) {
    const dx = i * 6;
    const dy = -i * 5;
    slide.shapes.add({
      geometry: "rect",
      position: { left: x + dx, top: y + dy, width: w, height: h },
      fill: i === 0 ? fill : "#eaf3ff",
      line: { style: "solid", fill: "#8ab6e8", width: 1 },
    });
  }

  for (let i = 1; i < 8; i += 1) {
    slide.shapes.add({
      geometry: "line",
      position: { left: x + (w * i) / 8, top: y, width: 0, height: h },
      fill: "none",
      line: { style: "solid", fill: "#b7c8dc", width: 0.8 },
    });
  }
  for (let j = 1; j < 5; j += 1) {
    slide.shapes.add({
      geometry: "line",
      position: { left: x, top: y + (h * j) / 5, width: w, height: 0 },
      fill: "none",
      line: { style: "solid", fill: "#b7c8dc", width: 0.8 },
    });
  }

  slide.shapes.add({
    geometry: "line",
    position: { left: x + w, top: y, width: depth, height: -depth * 0.85 },
    fill: "none",
    line: { style: "solid", fill: edge, width: 1.5 },
  });
  slide.shapes.add({
    geometry: "line",
    position: { left: x + w, top: y + h, width: depth, height: -depth * 0.85 },
    fill: "none",
    line: { style: "solid", fill: edge, width: 1.5 },
  });
  slide.shapes.add({
    geometry: "line",
    position: { left: x, top: y + h, width: depth, height: -depth * 0.85 },
    fill: "none",
    line: { style: "solid", fill: edge, width: 1.5 },
  });

  addText(slide, "GWC cost volume", { left: x - 10, top: y - 62, width: 230, height: 30 }, {
    size: 24,
    bold: true,
    align: "center",
    color: colors.base,
  });
  addText(slide, "[G=8, D=48, H_f, W_f]", { left: x - 16, top: y - 34, width: 250, height: 30 }, {
    size: 20,
    align: "center",
    color: colors.muted,
  });
  addText(slide, "W_f", { left: x + 64, top: y + h + 8, width: 54, height: 22 }, {
    size: 18,
    italic: true,
    align: "center",
    color: colors.muted,
  });
  addText(slide, "H_f", { left: x - 42, top: y + 46, width: 38, height: 28 }, {
    size: 18,
    italic: true,
    align: "center",
    color: colors.muted,
  });
  addText(slide, "D", { left: x + w + depth + 2, top: y - 26, width: 28, height: 24 }, {
    size: 18,
    italic: true,
    align: "center",
    color: colors.muted,
  });
  addText(slide, "x_R = x_L - d", { left: x - 24, top: y + h + 35, width: 240, height: 26 }, {
    size: 18,
    align: "center",
    color: colors.muted,
  });

  return addBox(slide, "", { left: x - 24, top: y - 74, width: 260, height: 232 }, {
    fill: "none",
    line: "none",
    lineWidth: 0,
  });
}

function addHourglass(slide, x, y) {
  const frame = addBox(slide, "", { left: x, top: y, width: 160, height: 132 }, {
    fill: "#f8fbff",
    line: colors.baseLine,
    lineWidth: 1.6,
    radius: 10,
  });
  addText(slide, "3D hourglass", { left: x + 6, top: y - 34, width: 148, height: 30 }, {
    size: 23,
    bold: true,
    align: "center",
    color: colors.base,
  });
  const levels = [
    { left: x + 18, top: y + 18, width: 124, height: 20 },
    { left: x + 38, top: y + 48, width: 84, height: 20 },
    { left: x + 58, top: y + 78, width: 44, height: 20 },
    { left: x + 38, top: y + 102, width: 84, height: 12 },
  ];
  for (const level of levels) {
    slide.shapes.add({
      geometry: "roundRect",
      position: level,
      fill: "#dbeafe",
      line: { style: "solid", fill: "#7aa9df", width: 1 },
      borderRadius: 4,
    });
  }
  return frame;
}

function addDenoiser(slide, x, y) {
  const frame = addBox(slide, "", { left: x, top: y, width: 178, height: 148 }, {
    fill: "white",
    line: colors.diffLine,
    lineWidth: 1.8,
    radius: 12,
  });
  addText(slide, "Denoiser", { left: x + 20, top: y + 11, width: 138, height: 30 }, {
    size: 24,
    bold: true,
    align: "center",
    color: colors.diff,
  });
  addText(slide, "predicts clean\nresidual sample", { left: x + 22, top: y + 46, width: 134, height: 52 }, {
    size: 18,
    align: "center",
    color: colors.ink,
  });
  for (let i = 0; i < 4; i += 1) {
    slide.shapes.add({
      geometry: "rect",
      position: { left: x + 24 + i * 28, top: y + 102 - i * 5, width: 16, height: 32 + i * 5 },
      fill: "#fff1e8",
      line: { style: "solid", fill: colors.diffLine, width: 1 },
    });
    slide.shapes.add({
      geometry: "rect",
      position: { left: x + 138 - i * 28, top: y + 102 - i * 5, width: 16, height: 32 + i * 5 },
      fill: "#eef7eb",
      line: { style: "solid", fill: colors.dataLine, width: 1 },
    });
  }
  return frame;
}

async function buildV2() {
  await fs.mkdir(outDir, { recursive: true });
  await ensureFormulaAssets();

  const presentation = Presentation.create({ slideSize: { width: W, height: H } });
  const slide = presentation.slides.add();
  slide.background.fill = "white";

  addText(slide, "ResDiS Pipeline", { left: 26, top: 22, width: 300, height: 34 }, {
    size: 28,
    bold: true,
    italic: true,
    color: colors.ink,
  });

  const dataStage = { left: 28, top: 70, width: 520, height: 826 };
  const baseStage = { left: 580, top: 70, width: 960, height: 826 };
  const diffStage = { left: 1576, top: 70, width: 596, height: 826 };

  addStage(slide, "1. Data and Geometry Preparation", dataStage, {
    soft: colors.dataSoft,
    line: colors.dataLine,
    color: colors.data,
  });
  addStage(slide, "2. Cross-modal Stereo Baseline", baseStage, {
    soft: colors.baseSoft,
    line: colors.baseLine,
    color: colors.base,
  });
  addStage(slide, "3. Residual Diffusion Refiner", diffStage, {
    soft: colors.dataSoft,
    line: colors.dataLine,
    color: colors.data,
  });

  const rawRgb = await addImageCard(slide, "raw_left_rgb.png", "Raw left RGB", {
    left: 56,
    top: 142,
    width: 178,
    height: 124,
  }, { labelSize: 17 });
  const rawNir = await addImageCard(slide, "raw_right_nir.png", "Raw right NIR", {
    left: 56,
    top: 306,
    width: 178,
    height: 124,
  }, { labelSize: 17 });
  const calib = addBox(slide, "Depth + calibration\nR, T", {
    left: 56,
    top: 470,
    width: 178,
    height: 82,
  }, { fill: "#fbfdf9", line: colors.dataLine, size: 22, color: colors.data });
  const rectifier = addBox(slide, "RGB-NIR\nRectification", {
    left: 244,
    top: 294,
    width: 150,
    height: 122,
  }, { fill: "white", line: colors.dataLine, size: 16, color: colors.ink });
  const rectRgb = await addImageCard(slide, "rect_left_rgb.png", "Rectified left RGB", {
    left: 414,
    top: 128,
    width: 108,
    height: 88,
  }, { labelSize: 13 });
  const rectNir = await addImageCard(slide, "rect_right_nir.png", "Rectified right NIR", {
    left: 414,
    top: 248,
    width: 108,
    height: 88,
  }, { labelSize: 13 });
  const sparse = await addImageCard(slide, "sparse_disp_gt.png", "Sparse disparity", {
    left: 414,
    top: 394,
    width: 108,
    height: 88,
  }, { labelSize: 13, line: colors.diffLine, labelColor: colors.diff });
  const mask = await addImageCard(slide, "valid_mask.png", "Valid mask", {
    left: 414,
    top: 554,
    width: 108,
    height: 88,
  }, { labelSize: 13, line: colors.dataLine, labelColor: colors.data });
  connect(slide, rawRgb, rectifier, { color: colors.data, fromSide: "right", toSide: "left" });
  connect(slide, rawNir, rectifier, { color: colors.data, fromSide: "right", toSide: "left" });
  connect(slide, calib, rectifier, { color: colors.data, fromSide: "right", toSide: "left", style: "dashed" });
  connect(slide, rectifier, rectRgb, { color: colors.data });
  connect(slide, rectifier, rectNir, { color: colors.data });
  connect(slide, rectifier, sparse, { color: colors.diff, style: "dashed", kind: "elbow" });
  connect(slide, rectifier, mask, { color: colors.data, style: "dashed", kind: "elbow" });
  addText(slide, "Sparse labels and valid pixels are carried only for training supervision.", {
    left: 66,
    top: 690,
    width: 420,
    height: 58,
  }, { size: 20, color: colors.muted, align: "center" });

  const rgbStem = addBox(slide, "RGB\nstem", { left: 610, top: 142, width: 98, height: 70 }, {
    fill: "white",
    line: colors.baseLine,
    color: colors.base,
    size: 22,
  });
  const nirStem = addBox(slide, "NIR\nstem", { left: 610, top: 266, width: 98, height: 70 }, {
    fill: "white",
    line: colors.baseLine,
    color: colors.base,
    size: 22,
  });
  connect(slide, rectRgb, rgbStem, { color: colors.base, fromSide: "right", toSide: "left" });
  connect(slide, rectNir, nirStem, { color: colors.base, fromSide: "right", toSide: "left" });

  const backbone = addBox(slide, "Shared ResNet34\n+ DualBN", {
    left: 748,
    top: 190,
    width: 156,
    height: 104,
  }, { fill: "#f8fbff", line: colors.baseLine, color: colors.ink, size: 22 });
  const fpn = addBox(slide, "FPN\nmulti-scale fusion", {
    left: 940,
    top: 190,
    width: 144,
    height: 104,
  }, { fill: "white", line: colors.baseLine, color: colors.ink, size: 21 });
  const align = addBox(slide, "Feature\nalignment", {
    left: 1120,
    top: 190,
    width: 132,
    height: 104,
  }, { fill: "white", line: colors.baseLine, color: colors.ink, size: 21 });
  const pair = addBox(slide, "", {
    left: 1282,
    top: 164,
    width: 194,
    height: 156,
  }, { fill: "#fbfdff", line: colors.baseLine, lineWidth: 1.5, radius: 10 });
  addText(slide, "Aligned feature pair", { left: 1290, top: 174, width: 178, height: 26 }, {
    size: 18,
    bold: true,
    align: "center",
    color: colors.base,
  });
  addTinyFeatureMap(slide, 1300, 206, 72, 82, colors.base, "F_L");
  addTinyFeatureMap(slide, 1384, 206, 72, 82, colors.base, "F_R");
  addText(slide, "L2 norm + gates", { left: 1294, top: 290, width: 174, height: 24 }, {
    size: 16,
    align: "center",
    color: colors.muted,
  });
  connect(slide, rgbStem, backbone, { color: colors.base });
  connect(slide, nirStem, backbone, { color: colors.base });
  connect(slide, backbone, fpn, { color: colors.base });
  connect(slide, fpn, align, { color: colors.base });
  connect(slide, align, pair, { color: colors.base });

  const gwc = addGwcVolume(slide, 848, 516);
  const hourglass = addHourglass(slide, 1118, 506);
  const softarg = addBox(slide, "Soft-argmin\nregression", {
    left: 1316,
    top: 530,
    width: 150,
    height: 76,
  }, { fill: "white", line: colors.baseLine, color: colors.ink, size: 20 });
  const baseDisp = await addImageCard(slide, "baseline_disp.png", "Baseline disparity d0", {
    left: 1218,
    top: 730,
    width: 240,
    height: 108,
  }, { labelSize: 16, line: colors.baseLine, labelColor: colors.base });
  connect(slide, pair, gwc, { color: colors.base, kind: "elbow", fromSide: "bottom", toSide: "top" });
  connect(slide, gwc, hourglass, { color: colors.base });
  connect(slide, hourglass, softarg, { color: colors.base });
  connect(slide, softarg, baseDisp, { color: colors.base, kind: "elbow", fromSide: "bottom", toSide: "top" });

  const stats = addBox(slide, "cost probability\nstatistics", {
    left: 1636,
    top: 142,
    width: 126,
    height: 76,
  }, { fill: "white", line: colors.dataLine, color: colors.ink, size: 17 });
  const d0low = addBox(slide, "normalized\nd0_low", {
    left: 1798,
    top: 142,
    width: 126,
    height: 76,
  }, { fill: "white", line: colors.dataLine, color: colors.ink, size: 17 });
  const fl = addBox(slide, "left\nfeature", {
    left: 1960,
    top: 142,
    width: 126,
    height: 76,
  }, { fill: "white", line: colors.dataLine, color: colors.ink, size: 18 });
  const cond = addBox(slide, "", {
    left: 1706,
    top: 262,
    width: 316,
    height: 54,
  }, { fill: colors.dataSoft, line: colors.dataLine, color: colors.data, size: 20 });
  await addFormula(slide, "condition.svg", { left: 1724, top: 274, width: 280, height: 30 }, "condition formula");
  connect(slide, stats, cond, { color: colors.data, fromSide: "bottom", toSide: "top" });
  connect(slide, d0low, cond, { color: colors.data, fromSide: "bottom", toSide: "top" });
  connect(slide, fl, cond, { color: colors.data, fromSide: "bottom", toSide: "top" });

  const noisy = addBox(slide, "Noisy residual\nx_t", {
    left: 1638,
    top: 414,
    width: 126,
    height: 104,
  }, { fill: colors.diffSoft, line: colors.diffLine, color: colors.diff, size: 20 });
  const denoiser = addDenoiser(slide, 1820, 390);
  const clean = addBox(slide, "Clean residual\nx0", {
    left: 2032,
    top: 414,
    width: 126,
    height: 104,
  }, { fill: colors.diffSoft, line: colors.diffLine, color: colors.diff, size: 20 });
  const ddim = addBox(slide, "DDIM\nsampling", {
    left: 1830,
    top: 590,
    width: 156,
    height: 64,
  }, { fill: colors.dataSoft, line: colors.dataLine, color: colors.data, size: 20 });
  connect(slide, cond, denoiser, { color: colors.data, kind: "elbow", fromSide: "bottom", toSide: "top" });
  connect(slide, noisy, denoiser, { color: colors.diff, fromSide: "right", toSide: "left" });
  connect(slide, denoiser, clean, { color: colors.diff, fromSide: "right", toSide: "left" });
  connect(slide, denoiser, ddim, { color: colors.data, style: "dashed", fromSide: "bottom", toSide: "top" });
  connect(slide, ddim, noisy, { color: colors.data, style: "dashed", kind: "elbow", fromSide: "left", toSide: "bottom" });

  const plus = addBox(slide, "+", {
    left: 1848,
    top: 694,
    width: 50,
    height: 50,
  }, { geometry: "ellipse", fill: "white", line: "#65758a", color: colors.ink, size: 28 });
  const finalDisp = await addImageCard(slide, "diffusion_disp.png", "Final disparity", {
    left: 1768,
    top: 778,
    width: 252,
    height: 104,
  }, { labelSize: 16, line: colors.dataLine, labelColor: colors.data });
  connect(slide, baseDisp, plus, { color: "#65758a", kind: "elbow", fromSide: "right", toSide: "left" });
  connect(slide, clean, plus, { color: colors.diff, kind: "elbow", fromSide: "bottom", toSide: "right" });
  connect(slide, plus, finalDisp, { color: colors.data, fromSide: "bottom", toSide: "top" });
  addBox(slide, "", { left: 1888, top: 736, width: 238, height: 38 }, {
    fill: "white",
    line: "none",
    lineWidth: 0,
    radius: 4,
  });
  await addFormula(slide, "finalDisp.svg", { left: 1898, top: 742, width: 218, height: 28 }, "final disparity formula");
  const trainBand = addBox(slide, "", {
    left: 180,
    top: 930,
    width: 1840,
    height: 104,
  }, { fill: colors.graySoft, line: "#b8c2d1", radius: 12 });
  addBox(slide, "Training only", {
    left: 208,
    top: 956,
    width: 190,
    height: 52,
  }, { fill: "white", line: "#9aa8b9", lineStyle: "dashed", color: colors.ink, size: 24, italic: true });
  await addFormula(slide, "trainResidual.svg", { left: 458, top: 957, width: 520, height: 44 }, "training residual formula");
  addText(slide, "masked sample-prediction MSE on valid low-resolution pixels", {
    left: 1044,
    top: 958,
    width: 610,
    height: 48,
  }, { size: 23, color: colors.ink, align: "center" });
  addBox(slide, "GT residual\nnot used at inference", {
    left: 1746,
    top: 950,
    width: 226,
    height: 64,
  }, { fill: "white", line: "#9aa8b9", lineStyle: "dashed", color: colors.ink, size: 19 });
  const png = await presentation.export({ slide, format: "png", scale: 2 });
  await writeBlob(path.join(outDir, "image2.png"), png);

  const layout = await slide.export({ format: "layout" });
  await fs.writeFile(path.join(outDir, "image2.layout.json"), await layout.text());

  const pptx = await PresentationFile.exportPptx(presentation);
  try {
    await pptx.save(path.join(outDir, "image2_pipeline.pptx"));
  } catch (error) {
    if (error?.code !== "EBUSY") throw error;
    await pptx.save(path.join(outDir, "image2_pipeline_v2.pptx"));
  }
}

async function main() {
  await buildV2();
  return;

  await fs.mkdir(outDir, { recursive: true });

  const presentation = Presentation.create({ slideSize: { width: W, height: H } });
  const slide = presentation.slides.add();
  slide.background.fill = "white";

  addText(slide, "ResDiS Pipeline", { left: 26, top: 22, width: 300, height: 34 }, {
    size: 28,
    bold: true,
    italic: true,
    color: colors.ink,
  });

  const dataStage = { left: 28, top: 70, width: 500, height: 826 };
  const baseStage = { left: 560, top: 70, width: 1000, height: 826 };
  const diffStage = { left: 1592, top: 70, width: 580, height: 826 };

  addStage(slide, "1. Data and Geometry Preparation", dataStage, {
    soft: colors.dataSoft,
    line: colors.dataLine,
    color: colors.data,
  });
  addStage(slide, "2. Cross-modal Stereo Baseline", baseStage, {
    soft: colors.baseSoft,
    line: colors.baseLine,
    color: colors.base,
  });
  addStage(slide, "3. Residual Diffusion Refiner", diffStage, {
    soft: colors.dataSoft,
    line: colors.dataLine,
    color: colors.data,
  });

  const rawRgb = await addImageCard(slide, "raw_left_rgb.png", "Raw left RGB", {
    left: 54,
    top: 146,
    width: 176,
    height: 128,
  }, { labelSize: 17 });
  const rawNir = await addImageCard(slide, "raw_right_nir.png", "Raw right NIR", {
    left: 54,
    top: 296,
    width: 176,
    height: 128,
  }, { labelSize: 17 });
  const calib = addBox(slide, "Depth +\ncalibration\nR, T", {
    left: 54,
    top: 446,
    width: 176,
    height: 92,
  }, { fill: "#fbfdf9", line: colors.dataLine, size: 21, color: colors.data });

  const rectifier = addBox(slide, "RGB-NIR\nRectification", {
    left: 228,
    top: 286,
    width: 150,
    height: 114,
  }, { fill: "white", line: colors.dataLine, size: 18, color: colors.ink });
  connect(slide, rawRgb, rectifier, { color: colors.data, fromSide: "right", toSide: "left" });
  connect(slide, rawNir, rectifier, { color: colors.data, fromSide: "right", toSide: "left" });
  connect(slide, calib, rectifier, { color: colors.data, fromSide: "right", toSide: "left", style: "dashed" });

  const rectRgb = await addImageCard(slide, "rect_left_rgb.png", "Rectified left RGB", {
    left: 394,
    top: 128,
    width: 112,
    height: 94,
  }, { labelSize: 14 });
  const rectNir = await addImageCard(slide, "rect_right_nir.png", "Rectified right NIR", {
    left: 394,
    top: 238,
    width: 112,
    height: 94,
  }, { labelSize: 14 });
  const sparse = await addImageCard(slide, "sparse_disp_gt.png", "Sparse label", {
    left: 394,
    top: 370,
    width: 112,
    height: 94,
  }, { labelSize: 14, line: colors.diffLine, labelColor: colors.diff });
  const mask = await addImageCard(slide, "valid_mask.png", "Valid mask", {
    left: 394,
    top: 480,
    width: 112,
    height: 94,
  }, { labelSize: 14, line: colors.dataLine, labelColor: colors.data });
  connect(slide, rectifier, rectRgb, { color: colors.data });
  connect(slide, rectifier, rectNir, { color: colors.data });
  connect(slide, rectifier, sparse, { color: colors.diff, style: "dashed" });
  connect(slide, rectifier, mask, { color: colors.data, style: "dashed" });

  addText(slide, "Sparse supervision is used only on valid rectified pixels.", {
    left: 58,
    top: 608,
    width: 430,
    height: 52,
  }, { size: 20, color: colors.muted, align: "center" });

  const rgbStem = addBox(slide, "RGB stem", { left: 594, top: 144, width: 104, height: 70 }, {
    fill: "white",
    line: colors.baseLine,
    color: colors.base,
    size: 21,
  });
  const nirStem = addBox(slide, "NIR stem", { left: 594, top: 268, width: 104, height: 70 }, {
    fill: "white",
    line: colors.baseLine,
    color: colors.base,
    size: 21,
  });
  connect(slide, rectRgb, rgbStem, { color: colors.base });
  connect(slide, rectNir, nirStem, { color: colors.base });

  const backbone = addBox(slide, "Shared ResNet34\n+ modality DualBN", {
    left: 742,
    top: 184,
    width: 176,
    height: 120,
  }, { fill: "#f8fbff", line: colors.baseLine, color: colors.ink, size: 22 });
  connect(slide, rgbStem, backbone, { color: colors.base });
  connect(slide, nirStem, backbone, { color: colors.base });

  const fpn = addBox(slide, "FPN multi-scale\nfusion", {
    left: 954,
    top: 184,
    width: 146,
    height: 120,
  }, { fill: "white", line: colors.baseLine, color: colors.ink, size: 22 });
  const align = addBox(slide, "Feature\nalignment", {
    left: 1130,
    top: 184,
    width: 132,
    height: 120,
  }, { fill: "white", line: colors.baseLine, color: colors.ink, size: 22 });
  connect(slide, backbone, fpn, { color: colors.base });
  connect(slide, fpn, align, { color: colors.base });

  addTinyFeatureMap(slide, 744, 342, 116, 88, colors.base, "F_L @ 1/4");
  addTinyFeatureMap(slide, 884, 342, 116, 88, colors.base, "F_R @ 1/4");
  addText(slide, "L2 normalization + channel/spatial gates", {
    left: 1018,
    top: 362,
    width: 226,
    height: 46,
  }, { size: 20, align: "center", color: colors.muted });

  const gwc = addGwcVolume(slide, 1068, 516);
  connect(slide, align, gwc, { color: colors.base, kind: "elbow", fromSide: "bottom", toSide: "top" });
  const hourglass = addHourglass(slide, 1354, 502);
  connect(slide, gwc, hourglass, { color: colors.base });
  const softarg = addBox(slide, "Soft-argmin\nregression", {
    left: 1354,
    top: 692,
    width: 160,
    height: 72,
  }, { fill: "white", line: colors.baseLine, color: colors.ink, size: 20 });
  connect(slide, hourglass, softarg, { color: colors.base, fromSide: "bottom", toSide: "top" });

  const baseDisp = await addImageCard(slide, "baseline_disp.png", "Baseline disparity d0", {
    left: 1262,
    top: 772,
    width: 236,
    height: 96,
  }, { labelSize: 16, line: colors.baseLine, labelColor: colors.base });
  connect(slide, softarg, baseDisp, { color: colors.base, fromSide: "bottom", toSide: "top" });

  const stats = addBox(slide, "cost probability\nstatistics", {
    left: 1626,
    top: 154,
    width: 124,
    height: 74,
  }, { fill: "white", line: colors.dataLine, color: colors.ink, size: 18 });
  const d0low = addBox(slide, "norm.\nd0_low", {
    left: 1772,
    top: 154,
    width: 118,
    height: 74,
  }, { fill: "white", line: colors.dataLine, color: colors.ink, size: 18 });
  const fl = addBox(slide, "left\nfeature", {
    left: 1910,
    top: 154,
    width: 112,
    height: 74,
  }, { fill: "white", line: colors.dataLine, color: colors.ink, size: 18 });
  const cond = addBox(slide, "Condition c = [stats(p), d0_low, F_L]", {
    left: 1680,
    top: 256,
    width: 300,
    height: 48,
  }, { fill: colors.dataSoft, line: colors.dataLine, color: colors.data, size: 20 });
  connect(slide, stats, cond, { color: colors.data, fromSide: "bottom", toSide: "top" });
  connect(slide, d0low, cond, { color: colors.data, fromSide: "bottom", toSide: "top" });
  connect(slide, fl, cond, { color: colors.data, fromSide: "bottom", toSide: "top" });

  const noisy = addBox(slide, "Noisy residual\nx_t", {
    left: 1626,
    top: 384,
    width: 124,
    height: 102,
  }, { fill: colors.diffSoft, line: colors.diffLine, color: colors.diff, size: 19 });
  const denoiser = addDenoiser(slide, 1812, 366);
  const clean = addBox(slide, "clean residual\nx0_hat", {
    left: 2024,
    top: 384,
    width: 124,
    height: 102,
  }, { fill: colors.diffSoft, line: colors.diffLine, color: colors.diff, size: 19 });
  connect(slide, cond, denoiser, { color: colors.data, kind: "elbow", fromSide: "bottom", toSide: "top" });
  connect(slide, noisy, denoiser, { color: colors.diff, fromSide: "right", toSide: "left" });
  connect(slide, denoiser, clean, { color: colors.diff, fromSide: "right", toSide: "left" });

  const ddim = addBox(slide, "DDIM sampling\nsample prediction", {
    left: 1816,
    top: 546,
    width: 170,
    height: 66,
  }, { fill: colors.dataSoft, line: colors.dataLine, color: colors.data, size: 18 });
  connect(slide, denoiser, ddim, { color: colors.data, style: "dashed", fromSide: "bottom", toSide: "top" });
  connect(slide, ddim, noisy, { color: colors.data, style: "dashed", fromSide: "left", toSide: "bottom", kind: "elbow" });

  const plus = addBox(slide, "+", {
    left: 1850,
    top: 668,
    width: 48,
    height: 48,
  }, { geometry: "ellipse", fill: "white", line: "#65758a", color: colors.ink, size: 28 });
  connect(slide, baseDisp, plus, { color: "#65758a", kind: "elbow", fromSide: "right", toSide: "left" });
  connect(slide, clean, plus, { color: colors.diff, kind: "elbow", fromSide: "bottom", toSide: "right" });
  addText(slide, "d_final = d0 + R x0_hat", {
    left: 1902,
    top: 666,
    width: 260,
    height: 46,
  }, { size: 21, bold: true, color: colors.ink, align: "center" });

  const finalDisp = await addImageCard(slide, "diffusion_disp.png", "Final disparity d_final", {
    left: 1854,
    top: 742,
    width: 246,
    height: 108,
  }, { labelSize: 16, line: colors.dataLine, labelColor: colors.data });
  connect(slide, plus, finalDisp, { color: colors.data, fromSide: "bottom", toSide: "top" });

  addText(slide, "Inference starts from a random latent at a capped timestep; no ground-truth residual is used.", {
    left: 1628,
    top: 624,
    width: 450,
    height: 42,
  }, { size: 18, color: colors.muted, align: "center" });

  const trainBand = addBox(slide, "", {
    left: 180,
    top: 930,
    width: 1840,
    height: 104,
  }, { fill: colors.graySoft, line: "#b8c2d1", radius: 12 });
  addBox(slide, "Training only", {
    left: 208,
    top: 956,
    width: 190,
    height: 52,
  }, { fill: "white", line: "#9aa8b9", lineStyle: "dashed", color: colors.ink, size: 24, italic: true });
  addText(slide, "x0 = clip((d_gt_low - d0_low) / R, -1, 1)", {
    left: 430,
    top: 956,
    width: 560,
    height: 48,
  }, { size: 23, color: colors.ink, align: "center" });
  addText(slide, "masked sample-prediction MSE on valid low-resolution pixels", {
    left: 1038,
    top: 956,
    width: 640,
    height: 48,
  }, { size: 23, color: colors.ink, align: "center" });
  addBox(slide, "GT residual\nnot used at inference", {
    left: 1746,
    top: 950,
    width: 226,
    height: 64,
  }, { fill: "white", line: "#9aa8b9", lineStyle: "dashed", color: colors.ink, size: 19 });
  connect(slide, sparse, trainBand, { color: colors.diff, style: "dashed", kind: "elbow", fromSide: "bottom", toSide: "top" });
  connect(slide, mask, trainBand, { color: colors.data, style: "dashed", kind: "elbow", fromSide: "bottom", toSide: "top" });

  const png = await presentation.export({ slide, format: "png", scale: 2 });
  await writeBlob(path.join(outDir, "image2.png"), png);

  const layout = await slide.export({ format: "layout" });
  await fs.writeFile(path.join(outDir, "image2.layout.json"), await layout.text());

  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(path.join(outDir, "image2_pipeline.pptx"));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
