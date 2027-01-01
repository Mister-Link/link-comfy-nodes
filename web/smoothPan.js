import { app } from "../../scripts/app.js";

// While panning or zooming, slide one picture of the graph around on the GPU
// instead of redrawing every node on every frame. Redraws normally once it stops.
const SETTLE_MS = 150; // stillness before the normal redraw
const MARGIN = 0.3; // extra area around the view, as a share of its size
const MIN_ZOOM = 0.6; // how far the picture may be scaled before it is redrawn
const MAX_ZOOM = 1.7;

export function installSmoothPan(canvas) {
  if (canvas.hasSmoothPan) return;
  canvas.hasSmoothPan = true;

  const drawNormally = canvas.draw;
  const picture = document.createElement("canvas");
  const pictureCtx = picture.getContext("2d");
  let shot = null; // where the view was when the picture was taken
  let last = null;
  let lastMove = -Infinity;
  let moving = false;

  const busy = () =>
    canvas.isDragging || canvas.resizing_node || canvas.dragging_rectangle || canvas.node_widget ||
    canvas.linkConnector?.isConnecting || canvas.viewport || canvas.pause_rendering ||
    globalThis.LiteGraph?.vueNodesMode;

  function takePicture() {
    const { ds, dpr } = canvas;
    const width = canvas.canvas.width / dpr;
    const height = canvas.canvas.height / dpr;
    const mx = Math.round(width * MARGIN);
    const my = Math.round(height * MARGIN);
    const w = Math.round((width + 2 * mx) * dpr);
    const h = Math.round((height + 2 * my) * dpr);
    if (picture.width !== w || picture.height !== h) Object.assign(picture, { width: w, height: h });

    const [x, y] = ds.offset;
    const scale = ds.scale;
    const swaps = { canvas: picture, bgcanvas: picture, ctx: pictureCtx, bgctx: pictureCtx, show_info: false,
      viewport: [0, 0, w / dpr, h / dpr], onDrawForeground: undefined, onDrawOverlay: undefined };
    const saved = Object.fromEntries(Object.keys(swaps).map((key) => [key, canvas[key]]));
    const onChanged = ds.onChanged;
    try {
      Object.assign(canvas, swaps);
      ds.onChanged = undefined;
      ds.offset[0] = x + mx / scale;
      ds.offset[1] = y + my / scale;
      drawNormally.call(canvas, true, true);
    } finally {
      Object.assign(canvas, saved);
      ds.offset[0] = x;
      ds.offset[1] = y;
      ds.onChanged = onChanged;
    }
    shot = { graph: canvas.graph, x, y, scale, mx, my, width, height, dpr };
  }

  /** Where the picture belongs on screen now, or null if it no longer covers the view. */
  function placement() {
    const { ds, dpr } = canvas;
    if (!shot || shot.graph !== canvas.graph || shot.dpr !== dpr) return null;
    if (shot.width !== canvas.canvas.width / dpr || shot.height !== canvas.canvas.height / dpr) return null;
    const zoom = ds.scale / shot.scale;
    if (zoom < MIN_ZOOM || zoom > MAX_ZOOM) return null;
    const left = (ds.offset[0] - shot.x) * ds.scale - shot.mx * zoom;
    const top = (ds.offset[1] - shot.y) * ds.scale - shot.my * zoom;
    const w = (picture.width / dpr) * zoom;
    const h = (picture.height / dpr) * zoom;
    const covers = left <= 0 && top <= 0 && left + w >= shot.width && top + h >= shot.height;
    return covers ? [left, top, w, h] : null;
  }

  function showPicture() {
    let place = placement();
    if (!place) {
      takePicture();
      place = placement();
    }
    const { ctx, ds, dpr } = canvas;
    ds.computeVisibleArea();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, shot.width, shot.height);
    ctx.drawImage(picture, ...place);
    if (canvas.show_info) canvas.renderInfo(ctx, 0, 0);
    // Text boxes and other page elements on top of nodes follow along through this hook
    ctx.save();
    ds.toCanvasContext(ctx);
    canvas.onDrawForeground?.(ctx, ds.visible_area);
    ctx.restore();
    canvas.dirty_canvas = canvas.dirty_bgcanvas = false;
  }

  canvas.draw = function (...args) {
    const { scale, offset } = this.ds;
    const moved = last && (last.scale !== scale || last.x !== offset[0] || last.y !== offset[1]);
    last = { scale, x: offset[0], y: offset[1] };
    const now = performance.now();
    if (moved) lastMove = now;

    if (now - lastMove < SETTLE_MS && !busy() && this.graph) {
      if (!moving) shot = null; // always start a move from a fresh picture
      moving = true;
      if (moved) showPicture();
      return;
    }
    if (moving) {
      moving = false;
      return drawNormally.call(this, true, true);
    }
    return drawNormally.apply(this, args);
  };
}

app.registerExtension({
  name: "LinkComfyNodes.SmoothPan",
  setup: () => installSmoothPan(app.canvas),
});
