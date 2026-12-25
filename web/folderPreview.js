import { api } from "../../scripts/api.js";
import { findWidget, runAfter } from "./shared.js";

const FRAMES_PER_SECOND = 12;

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
    this.image = null; // the frame to show, once it has loaded
    this.failed = false;

    for (const name of ["directory", ...PAGING_WIDGETS]) {
      runAfter(findWidget(node, name), "callback", () => this.refresh());
    }
    runAfter(node, "onExecuted", ({ fast_images }) => this.play(fast_images ?? []));
    runAfter(node, "onRemoved", () => clearInterval(this.timer));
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
    if (urls.join() !== this.urls.join()) {
      clearInterval(this.timer);
      this.urls = urls;
      this.images = [];
      this.image = null;
      if (urls.length) this.show(0);
      if (urls.length > 1) {
        this.timer = setInterval(
          () => this.show((this.index + 1) % urls.length),
          1000 / FRAMES_PER_SECOND,
        );
      }
    }
    this.onChange();
  }

  show(index) {
    this.index = index;
    let image = this.images[index];
    if (!image) {
      image = this.images[index] = new Image();
      image.src = this.urls[index];
    }
    const display = () => {
      if (image !== this.images[this.index]) return; // the preview has moved on
      this.failed = !image.naturalWidth;
      this.image = this.failed ? null : image;
      this.onChange();
    };
    if (image.complete) display();
    else image.onload = image.onerror = display;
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
