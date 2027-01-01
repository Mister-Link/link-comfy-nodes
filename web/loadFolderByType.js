import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { FolderPreview, PAGING_WIDGETS } from "./folderPreview.js";
import { createElement, findWidget, hideWidget, loadStylesheet, runAfter } from "./shared.js";

const MIN_WIDTH = 270;
const MIN_HEIGHT = 330;
const REFRESH_INTERVAL = 3000;

function createField(label, ...content) {
  const field = createElement("label", "lc-folder-field");
  field.append(createElement("span", "", label), ...content);
  return field;
}

/** A select box whose menu can be wider than the node, to show long folder names. */
class Dropdown {
  constructor(label, onPick) {
    this.onPick = onPick;
    this.options = [];
    this.text = createElement("span", "lc-folder-value");
    this.menu = createElement("div", "lc-folder-menu");
    this.field = createField(label, this.text, createElement("span", "", "▾"));
    this.field.addEventListener("click", () => (this.menu.isConnected ? this.close() : this.open()));
  }

  /** Falls back to the first option if the value isn't one of them. */
  setOptions(options, value) {
    this.options = options;
    this.value = options.includes(value) ? value : (options[0] ?? "");
    this.text.textContent = this.value;
  }

  open() {
    const items = this.options.map((option) => {
      const item = createElement("div", option === this.value ? "lc-selected" : "", option);
      item.addEventListener("click", () => {
        this.close();
        this.onPick(option);
      });
      return item;
    });
    this.menu.replaceChildren(...items);
    document.body.append(this.menu);

    const field = this.field.getBoundingClientRect();
    this.menu.style.minWidth = `${field.width * 0.8}px`;
    const { width, height } = this.menu.getBoundingClientRect();
    const left = Math.min(field.left + (field.width - width) / 2, innerWidth - width - 8);
    const below = field.bottom + 2;
    const above = field.top - height - 2;
    this.menu.style.left = `${Math.max(8, left)}px`;
    this.menu.style.top = `${below + height > innerHeight - 8 && above >= 8 ? above : below}px`;

    this.closeOutside = ({ target }) => {
      if (!this.field.contains(target) && !this.menu.contains(target)) this.close();
    };
    document.addEventListener("pointerdown", this.closeOutside, true);
  }

  close() {
    this.menu.remove();
    document.removeEventListener("pointerdown", this.closeOutside, true);
  }
}

/** A number field that applies on Enter or when it loses focus, and cancels on Escape. */
class NumberField {
  constructor(widget) {
    this.widget = widget;
    this.input = createElement("input", "lc-folder-value");
    this.input.type = "number";
    this.input.required = true;
    this.input.min = widget.options.min;
    this.input.title = "Press Enter or click away to apply; Escape to cancel";
    this.field = createField(widget.name, this.input);

    this.input.addEventListener("focus", () => this.input.select());
    this.input.addEventListener("blur", () => this.apply());
    this.input.addEventListener("keydown", ({ key }) => {
      if (key === "Escape") this.show();
      if (key === "Escape" || key === "Enter") this.input.blur();
    });
  }

  show() {
    this.input.value = this.widget.value;
  }

  apply() {
    // The lowest value is also the default: load everything, skip nothing, take every frame.
    const value = Number(this.input.checkValidity() ? this.input.value : this.input.min);
    this.input.value = value;
    if (value !== this.widget.value) setValue(this.widget, value);
  }

  /** Limit the value to what makes sense for the folder. */
  setMax(max) {
    this.input.max = max;
    if (document.activeElement !== this.input) this.apply();
  }
}

function setValue(widget, value) {
  widget.value = value;
  widget.callback(value);
}

/** The part before the first "_", ignoring a marker such as "[O]". Same as in Python. */
function folderType(name) {
  return name.replace(/^\[.*?\]/, "").split("_")[0].toLowerCase();
}

function drawFrame(canvas, image) {
  const { width, height } = image;
  if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(image, 0, 0);
}

/** Zoom the graph even when the pointer is over the fields, which lie on top of the canvas. */
function forwardWheel(event) {
  event.preventDefault();
  event.stopPropagation();
  app.canvas.canvas.dispatchEvent(new WheelEvent("wheel", event));
}

app.registerExtension({
  name: "LinkComfyNodes.LoadFolderByType",

  init: () => loadStylesheet("loadFolderByType.css"),

  nodeCreated(node) {
    if (node.comfyClass !== "Load Folder by Type") return;

    const typeWidget = findWidget(node, "directory_prefix");
    const folderWidget = findWidget(node, "directory");
    const pagingWidgets = PAGING_WIDGETS.map((name) => findWidget(node, name));
    // The anchor is set by clicking on the preview. -1 means it isn't set.
    const anchorWidgets = ["anchor_x", "anchor_y"].map((name) => findWidget(node, name));
    [typeWidget, folderWidget, ...pagingWidgets, ...anchorWidgets].forEach(hideWidget);
    for (const { name } of anchorWidgets) {
      const socket = node.inputs.findIndex((input) => input.name === name);
      if (socket >= 0) node.removeInput(socket);
    }

    let allFolders = folderWidget.options.values;
    const types = new Dropdown("type", (type) => {
      typeWidget.value = type;
      types.setOptions(types.options, type);
      showFolders();
      setValue(folderWidget, folders.options[0] ?? ""); // the newest
      showFolders();
    });
    const folders = new Dropdown("folder", (folder) => {
      setValue(folderWidget, folder);
      showFolders();
    });
    const [loadCap, skipFirst, everyNth] = pagingWidgets.map((widget) => new NumberField(widget));

    function showFolders() {
      const type = typeWidget.value;
      const matching = allFolders.filter((name) => type === "all" || folderType(name) === type);
      folders.setOptions(matching, folderWidget.value);
    }

    async function refreshFolders() {
      const response = await api.fetchApi("/link_comfy/load_folder_filtered_directories");
      if (!response.ok) return;
      const { directories, prefixes } = await response.json();
      allFolders = directories;
      types.setOptions(["all", ...prefixes], typeWidget.value);
      typeWidget.value = types.value;
      showFolders();
      if (folders.value !== folderWidget.value) setValue(folderWidget, folders.value);
      else if (preview.failed) preview.refresh();
    }

    const canvas = createElement("canvas", "");
    canvas.hidden = true;
    const imageArea = createElement("div", "lc-folder-preview");
    const marker = createElement("div", "lc-folder-anchor");
    const coordinates = createElement("span", "");
    marker.append(coordinates);
    marker.title = "Right-click to remove the anchor";
    imageArea.append(canvas, marker);
    const status = createElement("div", "lc-folder-status", "0 frames");
    const preview = new FolderPreview(node, () => {
      const { total, image } = preview;
      const selected = preview.urls.length;
      const size = image ? `, ${image.width} x ${image.height}` : "";
      status.textContent = preview.loading
        ? `Loading ${preview.loaded} of ${selected} frames`
        : `${total > selected ? `${selected} of ${total}` : total} frames${size}`;
      canvas.hidden = !image;
      if (image) drawFrame(canvas, image);
      showAnchor();
      if (total > 0) {
        loadCap.setMax(total);
        skipFirst.setMax(total - 1);
        everyNth.setMax(total);
      }
    });

    function showAnchor() {
      const [x, y] = anchorWidgets.map((widget) => widget.value);
      marker.hidden = x < 0 || y < 0 || !preview.image;
      if (marker.hidden) return;
      const { width, height } = preview.image;
      coordinates.textContent = `(${x}, ${y})`;
      marker.classList.toggle("lc-label-left", x > width / 2);
      marker.classList.toggle("lc-label-below", y < height / 2);
      marker.style.left = `${canvas.offsetLeft + (x / width) * canvas.offsetWidth}px`;
      marker.style.top = `${canvas.offsetTop + (y / height) * canvas.offsetHeight}px`;
    }

    function setAnchor(...point) {
      anchorWidgets.forEach((widget, index) => setValue(widget, point[index]));
      showAnchor();
    }

    canvas.title = "Click to set the anchor";
    // The cross lies on top of the canvas, so listen to both.
    imageArea.addEventListener("click", ({ clientX, clientY }) => {
      if (!preview.image) return;
      const box = canvas.getBoundingClientRect();
      const fractionX = (clientX - box.x) / box.width;
      const fractionY = (clientY - box.y) / box.height;
      if (fractionX < 0 || fractionX > 1 || fractionY < 0 || fractionY > 1) return;
      const { width, height } = preview.image;
      setAnchor(
        Math.min(Math.round(fractionX * width), width - 1),
        Math.min(Math.round(fractionY * height), height - 1),
      );
    });
    imageArea.addEventListener("contextmenu", (event) => {
      if (marker.hidden) return;
      const { x, y, width, height } = marker.getBoundingClientRect();
      const distance = Math.hypot(event.clientX - x - width / 2, event.clientY - y - height / 2);
      // Not near the cross or its coordinates: show the usual menu.
      if (distance > width && !marker.contains(event.target)) return;
      event.preventDefault();
      event.stopPropagation();
      setAnchor(-1, -1);
    });
    new ResizeObserver(showAnchor).observe(canvas);

    const root = createElement("div", "lc-folder");
    const fields = [types, folders, loadCap, skipFirst, everyNth].map(({ field }) => field);
    root.append(...fields, imageArea, status);
    root.addEventListener("wheel", forwardWheel);
    const rootWidget = node.addDOMWidget("folder_selector", "customSelect", root, {
      serialize: false,
      hideOnZoom: false,
      getMinHeight: () => MIN_HEIGHT,
    });
    // Saved workflows list the widget values in this order.
    node.widgets = [rootWidget, ...node.widgets.filter((widget) => widget !== rootWidget)];
    const computeSize = node.computeSize;
    node.computeSize = (...args) => {
      const [width, height] = computeSize.apply(node, args);
      return [Math.max(width, MIN_WIDTH), height];
    };
    node.setSize(node.computeSize());

    function refresh() {
      refreshFolders().catch((error) => console.warn("[Load Folder by Type]", error));
    }
    const timer = setInterval(refresh, REFRESH_INTERVAL);
    runAfter(node, "onRemoved", () => {
      clearInterval(timer);
      types.close();
      folders.close();
    });

    // A saved workflow sets the widget values after this.
    setTimeout(() => {
      [loadCap, skipFirst, everyNth].forEach((field) => field.show());
      types.setOptions(typeWidget.options.values, typeWidget.value);
      showFolders();
      showAnchor();
      refresh();
      preview.refresh();
    });
  },
});
