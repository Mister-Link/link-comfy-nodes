import { app } from "../../scripts/app.js";
import { findWidget, runAfter, widgetsBottom } from "./shared.js";

const MIN_SIZE = [350, 550];

// Spirie, the figure in the preview: 5 feet tall and 80 world units high
const SPIRIE = { width: 35, height: 80 };
const INCHES_PER_UNIT = 60 / SPIRIE.height;
const PIXELS_PER_UNIT = 2; // must match PIXELS_PER_UNIT in sprite_scale.py

const silhouette = new Image();
silhouette.src = new URL("spriteScaleSilhouette.svg", import.meta.url);

/** Format inches as feet and inches, like 5'2". */
function formatLength(inches) {
  const total = Math.round(inches);
  const feet = Math.floor(total / 12);
  if (!feet) return `${total}"`;
  return total % 12 ? `${feet}'${total % 12}"` : `${feet}'`;
}

/** Describe the known sides, like 70×160px | 2'2" × 5'. */
function describeSize(width, height) {
  const known = [width, height].filter((units) => units > 0);
  if (!known.length) return "";
  const pixels = known.map((units) => Math.max(1, Math.round(units * PIXELS_PER_UNIT)));
  const lengths = known.map((units) => formatLength(units * INCHES_PER_UNIT));
  return `${pixels.join("×")}px  |  ${lengths.join(" × ")}`;
}

function drawBackground(ctx, { x, y, width, height }) {
  const gradient = ctx.createLinearGradient(0, y, 0, y + height);
  gradient.addColorStop(0, "#2e2b27");
  gradient.addColorStop(1, "#24211e");
  ctx.beginPath();
  ctx.roundRect(x, y, width, height, 14);
  ctx.clip();
  ctx.fillStyle = gradient;
  ctx.fillRect(x, y, width, height);
  ctx.fillStyle = "rgb(20 18 17 / 42%)";
  ctx.fillRect(x + 8, y + 8, width - 16, height - 16);
}

/** Draw the target size as a box. If only one side is known, draw just that as a line. */
function drawTarget(ctx, centerX, groundY, width, height, figureHeight) {
  const cap = 14;
  const left = centerX - width / 2;
  const top = groundY - height;
  ctx.strokeStyle = "#5e93a8";
  ctx.lineWidth = 2;
  ctx.setLineDash([7, 4]);
  ctx.beginPath();
  if (width && height) {
    ctx.rect(left, top, width, height);
    ctx.fillStyle = "rgb(104 149 169 / 18%)";
    ctx.fill();
    ctx.stroke();
    return;
  }

  const middleY = groundY - figureHeight / 2;
  const ends = width
    ? [[left, middleY], [left + width, middleY]]
    : [[centerX, top], [centerX, groundY]];
  for (const [x, y] of ends) {
    ctx.moveTo(x - (width ? 0 : cap), y - (width ? cap : 0));
    ctx.lineTo(x + (width ? 0 : cap), y + (width ? cap : 0));
  }
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(...ends[0]);
  ctx.lineTo(...ends[1]);
  ctx.stroke();
}

/** Draw Spirie and the target size on the same ground, at the same scale. */
function drawPreview(ctx, area, targetWidth, targetHeight) {
  const centerX = area.x + area.width / 2;
  const groundY = area.y + area.height - 28;
  const scale = Math.max(
    0.5,
    Math.min(
      Math.max(80, area.height - 62) / Math.max(SPIRIE.height, targetHeight),
      Math.max(80, area.width - 54) / Math.max(SPIRIE.width, targetWidth),
    ),
  );
  const figureWidth = SPIRIE.width * scale;
  const figureHeight = SPIRIE.height * scale;

  ctx.save();
  drawBackground(ctx, area);
  ctx.strokeStyle = "#7c7266";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(area.x + 18, groundY + 0.5);
  ctx.lineTo(area.x + area.width - 18, groundY + 0.5);
  ctx.stroke();

  if (targetWidth || targetHeight) {
    const width = targetWidth && Math.max(12, targetWidth * scale);
    const height = targetHeight && Math.max(24, targetHeight * scale);
    drawTarget(ctx, centerX, groundY, width, height, figureHeight);
  }
  if (silhouette.naturalWidth) {
    const left = centerX - figureWidth / 2;
    ctx.drawImage(silhouette, left, groundY - figureHeight, figureWidth, figureHeight);
  }
  ctx.fillStyle = "#d0c5b6";
  ctx.font = '12px "Trebuchet MS", "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText(describeSize(targetWidth, targetHeight), centerX, groundY + 18);
  ctx.restore();
}

app.registerExtension({
  name: "LinkComfyNodes.SpriteScaleCalculator",

  nodeCreated(node) {
    if (node.comfyClass !== "Sprite Scale Calculator") return;

    const [preset, width, height] = ["preset", "width", "height"].map((n) => findWidget(node, n));
    node.setSize(MIN_SIZE.map((minimum, axis) => Math.max(minimum, node.size[axis])));
    silhouette.addEventListener("load", () => node.setDirtyCanvas(true, true), { once: true });

    runAfter(preset, "callback", () => {
      if (preset.value !== "Spirie") return;
      width.value = SPIRIE.width;
      height.value = SPIRIE.height;
    });
    for (const widget of [width, height]) {
      runAfter(widget, "callback", () => (preset.value = "Custom"));
    }

    runAfter(node, "onDrawBackground", (ctx) => {
      if (node.flags.collapsed) return;
      const y = widgetsBottom(node) + 12;
      const area = { x: 12, y, width: node.size[0] - 24, height: node.size[1] - y - 12 };
      if (area.height > 0) {
        drawPreview(ctx, area, Math.max(0, width.value), Math.max(0, height.value));
      }
    });
  },
});
