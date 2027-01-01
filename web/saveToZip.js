import { app } from "../../scripts/app.js";
import { addDownloadButton } from "./downloadButton.js";
import { findWidget, moveToEnd, runAfter } from "./shared.js";

const INPUTS = Array.from({ length: 8 }, (_, index) => `input${index + 1}`);

/** Offer one free input after the last connected one, and a name prefix for each connected one. */
function updateInputs(node, button, savedPrefixes) {
  const findSlot = (name) => node.inputs.findIndex((input) => input.name === name);
  const isConnected = (name) => findSlot(name) >= 0 && node.isInputConnected(findSlot(name));
  const connected = INPUTS.findLastIndex(isConnected) + 1;

  INPUTS.forEach((name, index) => {
    const slot = findSlot(name);
    if (index <= connected && slot < 0) node.addInput(name, "*");
    if (index > connected && slot >= 0) node.removeInput(slot);

    const prefix = findWidget(node, `${name}_prefix`);
    if (index < connected && !prefix) {
      node.addWidget("text", `${name}_prefix`, savedPrefixes[index] ?? name);
    }
    if (index >= connected && prefix) node.widgets = node.widgets.filter((w) => w !== prefix);
  });
  moveToEnd(node, button);
  node.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "LinkComfyNodes.SaveToZip",

  nodeCreated(node) {
    if (node.comfyClass !== "Save To Zip") return;

    // The prefixes from the node definition only appear once their input is connected.
    for (const slot of node.inputs.filter(({ name }) => name.endsWith("_prefix"))) {
      node.removeInput(node.inputs.indexOf(slot));
    }
    const button = addDownloadButton(node, (filename) => `💾 ${filename}`);
    let savedPrefixes = [];
    updateInputs(node, button, savedPrefixes);

    // Older workflows have no zip_path slot, so their last prefix only appears after the saved
    // values were handed out. Keep those values for it.
    runAfter(node, "onConfigure", ({ widgets_values: values }) => {
      savedPrefixes = Array.from(values ?? []).slice(1);
    });
    runAfter(node, "onConnectionsChange", (slotType, _index, isConnected, link, slot) => {
      if (slotType === LiteGraph.INPUT && INPUTS.includes(slot?.name)) {
        slot.type = isConnected && link ? link.type : "*";
      }
      updateInputs(node, button, savedPrefixes);
    });
  },
});
