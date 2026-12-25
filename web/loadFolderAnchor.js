import { app } from "../../scripts/app.js";
import { drawInside, FolderPreview } from "./folderPreview.js";
import { findWidget, hideWidget, runAfter, widgetsBottom } from "./shared.js";

const MARGIN = 10;
const PREVIEW_HEIGHT = 220;
const CHECKER_SIZE = 10;
const ANCHOR_COLOR = "#00e0ff";

function drawCheckerboard(ctx, { x, y, width, height }) {
  ctx.fillStyle = "#252525";
  ctx.fillRect(x, y, width, height);
  ctx.fillStyle = "#363636";
  for (let row = 0; row * CHECKER_SIZE < height; row++) {
    for (let column = row % 2; column * CHECKER_SIZE < width; column += 2) {
      const left = column * CHECKER_SIZE;
      const top = row * CHECKER_SIZE;
      ctx.fillRect(
        x + left,
        y + top,
        Math.min(CHECKER_SIZE, width - left),
        Math.min(CHECKER_SIZE, height - top),
      );
    }
  }
  ctx.strokeStyle = "#454545";
  ctx.strokeRect(x, y, width, height);
}

function drawAnchor(ctx, x, y, label) {
  ctx.strokeStyle = ANCHOR_COLOR;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x - 9, y);
  ctx.lineTo(x + 9, y);
  ctx.moveTo(x, y - 9);
  ctx.lineTo(x, y + 9);
  ctx.stroke();
  ctx.fillStyle = ANCHOR_COLOR;
  ctx.fillText(label, x + 8, y - 8);
}

app.registerExtension({
  name: "LinkComfyNodes.LoadFolderAnchor",

  nodeCreated(node) {
    if (node.comfyClass !== "Load Folder with Anchor") return;

    // The anchor is set by clicking on the preview. -1 means it isn't set.
    const anchorX = findWidget(node, "anchor_x");
    const anchorY = findWidget(node, "anchor_y");
    hideWidget(anchorX);
    hideWidget(anchorY);
    node.setSize([380, Math.max(node.size[1], 430)]);

    const preview = new FolderPreview(node, () => node.setDirtyCanvas(true, true));
    let imageArea = null;

    runAfter(node, "onDrawForeground", (ctx) => {
      if (node.flags.collapsed) return;
      const box = {
        x: MARGIN,
        y: widgetsBottom(node) + MARGIN,
        width: node.size[0] - 2 * MARGIN,
        height: PREVIEW_HEIGHT,
      };
      ctx.save();
      ctx.font = "12px sans-serif";
      drawCheckerboard(ctx, box);
      if (preview.image) {
        const { width, height } = preview.image;
        ctx.imageSmoothingEnabled = false;
        imageArea = drawInside(ctx, preview.image, box);
        if (anchorX.value >= 0 && anchorY.value >= 0) {
          drawAnchor(
            ctx,
            imageArea.x + (anchorX.value / width) * imageArea.width,
            imageArea.y + (anchorY.value / height) * imageArea.height,
            `(${anchorX.value}, ${anchorY.value})`,
          );
        }
      } else {
        const isLoading = preview.urls.length > 0;
        const message = isLoading ? "Loading preview..." : "Choose a folder";
        ctx.fillStyle = "#b0b0b0";
        ctx.fillText(preview.failed ? "Could not load preview" : message, box.x + 10, box.y + 24);
      }
      ctx.restore();
    });

    node.onMouseDown = (_event, [x, y]) => {
      if (!preview.image || !imageArea) return false;
      const fractionX = (x - imageArea.x) / imageArea.width;
      const fractionY = (y - imageArea.y) / imageArea.height;
      if (fractionX < 0 || fractionX > 1 || fractionY < 0 || fractionY > 1) return false;
      const { width, height } = preview.image;
      anchorX.value = Math.min(Math.round(fractionX * width), width - 1);
      anchorY.value = Math.min(Math.round(fractionY * height), height - 1);
      node.setDirtyCanvas(true, true);
      return true;
    };

    // A saved workflow sets the widget values after this.
    setTimeout(() => preview.refresh());
  },
});
