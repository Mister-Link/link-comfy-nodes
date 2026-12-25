import { app } from "../../scripts/app.js";
import { drawInside, FolderPreview } from "./folderPreview.js";
import { runAfter, widgetsBottom } from "./shared.js";

const MARGIN = 8;

app.registerExtension({
  name: "LinkComfyNodes.LoadFolder",

  nodeCreated(node) {
    if (node.comfyClass !== "Load Folder") return;

    const preview = new FolderPreview(node, () => node.setDirtyCanvas(true, true));

    runAfter(node, "onDrawBackground", (ctx) => {
      if (!preview.image || node.flags.collapsed) return;
      const y = widgetsBottom(node) + 10;
      const width = node.size[0] - 2 * MARGIN;
      const height = node.size[1] - y - MARGIN;
      if (height > 0) drawInside(ctx, preview.image, { x: MARGIN, y, width, height });
    });

    // A saved workflow sets the widget values after this.
    setTimeout(() => preview.refresh());
  },
});
