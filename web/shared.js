/** Helpers shared by the node scripts. ComfyUI also loads this file by itself, so it only exports. */

export function findWidget(node, name) {
  return node.widgets.find((widget) => widget.name === name);
}

/** Hide a widget for good. Its value is still saved and sent. */
export function hideWidget(widget) {
  widget.hidden = true;
  widget.computeSize = () => [0, -4];
}

/** Move widgets below all others. */
export function moveToEnd(node, ...widgets) {
  node.widgets = [...node.widgets.filter((widget) => !widgets.includes(widget)), ...widgets];
}

/** Call `after` with the same arguments each time object[method] has run. */
export function runAfter(object, method, after) {
  const original = object[method];
  object[method] = function (...args) {
    const result = original?.apply(this, args);
    after(...args);
    return result;
  };
}

/** The y position below a node's visible widgets, where a preview can be drawn. */
export function widgetsBottom(node) {
  const positions = node.widgets.filter((widget) => !widget.hidden).map((widget) => widget.y);
  return Math.max(...positions) + LiteGraph.NODE_WIDGET_HEIGHT;
}

export function createElement(tag, className, textContent = "") {
  return Object.assign(document.createElement(tag), { className, textContent });
}

/** Load a stylesheet from this folder. Resolves once it applies. */
export function loadStylesheet(file) {
  return new Promise((resolve) => {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = new URL(file, import.meta.url);
    link.onload = link.onerror = resolve;
    document.head.append(link);
  });
}

export function downloadFile(url, filename) {
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
}
