import { app } from "../../scripts/app.js";

// Align Subject & Pose: subject_image / pose_image are always shown; one more
// empty socket of each kind appears after the last connected one (up to 8).
const NODE_NAME = "Align Subject & Pose";
const MAX = 8;
const PREFIXES = ["subject_image", "pose_image"];

const extraName = (prefix, i) => `${prefix}_${i}`;
const findInput = (node, name) => node.inputs?.find((input) => input.name === name);

const removeInput = (node, name) => {
  const index = node.inputs?.findIndex((input) => input.name === name);
  if (index != null && index >= 0) node.removeInput(index);
};

const sync = (node) => {
  for (const prefix of PREFIXES) {
    // index 1 = the required base socket
    let lastConnected = findInput(node, prefix)?.link != null ? 1 : 0;
    for (let i = 2; i <= MAX; i += 1) {
      if (findInput(node, extraName(prefix, i))?.link != null) lastConnected = i;
    }
    const visible = Math.min(MAX, Math.max(1, lastConnected) + 1);
    for (let i = 2; i <= visible; i += 1) {
      if (!findInput(node, extraName(prefix, i))) node.addInput(extraName(prefix, i), "IMAGE");
    }
    for (let i = visible + 1; i <= MAX; i += 1) removeInput(node, extraName(prefix, i));
  }
  node.setSize?.(node.computeSize());
  node.setDirtyCanvas?.(true, true);
};

app.registerExtension({
  name: "LinkComfyNodes.AlignSubjectPose.DynamicInputs",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      for (const prefix of PREFIXES) {
        for (let i = 2; i <= MAX; i += 1) removeInput(this, extraName(prefix, i));
      }
      sync(this);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = onConfigure?.apply(this, arguments);
      sync(this);
      return result;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const result = onConnectionsChange?.apply(this, arguments);
      sync(this);
      return result;
    };
  },
});
