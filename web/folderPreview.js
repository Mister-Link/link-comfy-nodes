import { api } from "../../scripts/api.js";
import { findWidget, runAfter } from "./shared.js";

const FRAMES_PER_SECOND = 12;
const PARALLEL_LOADS = 8;

export const PAGING_WIDGETS = ["image_load_cap", "skip_first_images", "select_every_nth"];

function viewUrl({ filename, subfolder, type }) {
  return api.apiURL(`/view?${new URLSearchParams({ filename, subfolder, type })}`);
}

/** Loads and loops the frames that a Load Folder node has selected. */
export class FolderPreview {
  /** onChange runs whenever there is something new to show. */
  constructor(node, onChange) {
    this.node = node;
    this.onChange = onChange;
    this.urls = [];
    this.total = 0; // all frames in the folder, including those that aren't selected
    this.image = null; // the frame to show, once all have loaded
    this.loading = false;
    this.loaded = 0; // frames loaded so far
    this.failed = false;

    for (const name of ["directory", ...PAGING_WIDGETS]) {
      runAfter(findWidget(node, name), "callback", () => this.refresh());
    }
    runAfter(node, "onExecuted", ({ fast_images }) => this.play(fast_images ?? []));
    runAfter(node, "onRemoved", () => this.stop());
  }

  /** Ask the server which frames are selected now. */
  async refresh() {
    const query = new URLSearchParams();
    for (const name of ["directory", ...PAGING_WIDGETS]) {
      query.set(name, findWidget(this.node, name).value ?? "");
    }
    const request = (this.request = Symbol());
    try {
      const response = await api.fetchApi(`/link_comfy/load_folder_preview?${query}`);
      if (!response.ok) throw new Error(response.statusText);
      const { frames, total_frames } = await response.json();
      if (request !== this.request) return; // a newer request replaced this one
      this.failed = false;
      this.total = total_frames ?? 0;
      this.play(frames);
    } catch (error) {
      if (request !== this.request) return;
      console.warn("[Load Folder] Preview failed:", error);
      this.failed = true;
      this.onChange();
    }
  }

  play(frames) {
    const urls = frames.map(viewUrl);
    this.total = Math.max(this.total, urls.length);
    const nothingLoaded = !this.loading && !this.image;
    if (urls.join() !== this.urls.join() || nothingLoaded) this.load(urls);
    this.onChange();
  }

  /** Load every frame before showing any, so the first loop doesn't flicker. */
  async load(urls) {
    this.stop();
    this.urls = urls;
    this.loading = urls.length > 0;
    const images = [];
    let next = 0;
    const loadNext = async () => {
      while (next < urls.length && urls === this.urls) {
        const index = next++;
        const image = new Image();
        image.src = urls[index];
        try {
          await image.decode();
          images[index] = image;
        } catch {
          // Leave out a frame that can't be shown.
        }
        if (urls !== this.urls) return; // other frames were selected meanwhile
        this.loaded++;
        this.onChange();
      }
    };
    await Promise.all(Array.from({ length: PARALLEL_LOADS }, loadNext));
    if (urls !== this.urls) return;

    this.loading = false;
    const playable = images.filter(Boolean);
    this.failed = urls.length > 0 && !playable.length;
    let index = 0;
    const show = () => {
      this.image = playable[index++ % playable.length] ?? null;
      this.onChange();
    };
    show();
    if (playable.length > 1) this.timer = setInterval(show, 1000 / FRAMES_PER_SECOND);
  }

  stop() {
    clearInterval(this.timer);
    this.urls = [];
    this.image = null;
    this.loading = false;
    this.loaded = 0;
  }
}

/** Draw an image as large as fits into the box, and return where it went. */
export function drawInside(ctx, image, box) {
  const scale = Math.min(box.width / image.width, box.height / image.height);
  const width = image.width * scale;
  const height = image.height * scale;
  const x = box.x + (box.width - width) / 2;
  const y = box.y + (box.height - height) / 2;
  ctx.drawImage(image, x, y, width, height);
  return { x, y, width, height };
}
