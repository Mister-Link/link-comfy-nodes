import { app } from "../../scripts/app.js";
import { addDownloadButton } from "./downloadButton.js";

app.registerExtension({
  name: "LinkComfyNodes.BatchImageSave",

  nodeCreated(node) {
    if (node.comfyClass === "BatchImageSave") addDownloadButton(node, () => "Download ZIP");
  },
});
