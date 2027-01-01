import { app } from "../../scripts/app.js";
import { findWidget, runAfter } from "./shared.js";

const NODE_NAME = "Global Seed";
const MAX_RANDOM_SEED = 2 ** 32 - 1; // the highest that NumPy takes
const MAX_SEED = 2 ** 64 - 2048; // the highest number JavaScript has below ComfyUI's limit
const SEED_WIDGETS = ["seed", "noise_seed", "seed_num"];
const MUTED = 2;
const BYPASSED = 4;
const ROW_HEIGHT = 24;
const PADDING = 6;

let runStarting = false; // from pressing Run until the prompt is built

const randomSeed = () => Math.floor(Math.random() * (MAX_RANDOM_SEED + 1));

function nextSeed(seed, action) {
  if (action.startsWith("increment")) return seed < Number.MAX_SAFE_INTEGER ? seed + 1 : 0;
  if (action.startsWith("decrement")) return seed > 0 ? Math.min(seed, Number.MAX_SAFE_INTEGER) - 1 : MAX_RANDOM_SEED;
  if (action.startsWith("randomize")) return randomSeed();
  return seed;
}

/** Some nodes only take smaller seeds, and ComfyUI won't run with one above a node's limit. */
function fitSeed(seed, { options }) {
  const max = options?.max ?? MAX_SEED;
  return seed > max ? seed % (max + 1) : seed;
}

/** All nodes that take part in a run, also those inside subgraphs. */
function activeNodes(graph) {
  return graph.nodes
    .filter((node) => node.mode !== MUTED && node.mode !== BYPASSED)
    .flatMap((node) => (node.subgraph ? [node, ...activeNodes(node.subgraph)] : [node]));
}

/** The node's seed widgets, without those that get their value from a link. */
function seedWidgets(node) {
  const linked = (node.inputs ?? []).filter((input) => input.link != null);
  return (node.widgets ?? []).filter(
    ({ name, value }) =>
      SEED_WIDGETS.includes(name) &&
      typeof value === "number" &&
      !linked.some((input) => input.widget?.name === name),
  );
}

function setGlobalSeed(node, seed) {
  const value = findWidget(node, "value");
  if (seed === value.value) return;
  findWidget(node, "last_seed").value = String(value.value);
  value.value = seed;
}

/** Roll the global seed and copy it to every other node. */
function applyGlobalSeed(graph) {
  const nodes = activeNodes(graph);
  const globalSeed = nodes.findLast((node) => node.comfyClass === NODE_NAME);
  if (!globalSeed) return;

  const action = findWidget(globalSeed, "action").value;
  let seed = nextSeed(findWidget(globalSeed, "value").value, action);
  setGlobalSeed(globalSeed, seed);
  for (const widget of nodes.flatMap(seedWidgets)) {
    widget.value = fitSeed(seed, widget);
    if (action.endsWith("for each node")) seed = nextSeed(seed, action);
  }
}

app.registerExtension({
  name: "LinkComfyNodes.GlobalSeed",

  setup() {
    // ComfyUI builds the prompt right after the nodes' own seed controls ran, so these seeds win.
    const { graphToPrompt } = app;
    app.graphToPrompt = function (graph = app.rootGraph, ...args) {
      if (runStarting) applyGlobalSeed(graph);
      runStarting = false;
      return graphToPrompt.call(this, graph, ...args);
    };
  },

  nodeCreated(node) {
    if (node.comfyClass !== NODE_NAME) return;

    const value = findWidget(node, "value");
    value.options.max = MAX_SEED;
    value.beforeQueued = () => {
      runStarting = true;
    };
    const button = node.addWidget("button", "🎲 Random Seed", null, () => {
      findWidget(node, "action").value = "fixed";
      setGlobalSeed(node, randomSeed());
      app.queuePrompt(0, 1);
    });
    button.serialize = false;

    // ComfyUI leaves room for inputs and outputs, which this node doesn't have.
    const height = node.widgets.length * ROW_HEIGHT + PADDING;
    const { computeSize } = node;
    node.computeSize = (...args) => [computeSize.apply(node, args)[0], height];
    runAfter(node, "onResize", (size) => {
      size[1] = height;
    });
    node.setSize([node.size[0], height]);
  },
});
