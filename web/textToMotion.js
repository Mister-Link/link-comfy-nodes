import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { downloadFile, findWidget, moveToEnd, runAfter } from "./shared.js";

const TEXT_HEIGHT = 58;

// The widgets each model uses. The others are hidden.
const MODEL_WIDGETS = {
  Kimodo: ["duration", "path_shape", "path_length", "text_guidance"],
  HybridMaMoMask: [
    "duration_seconds",
    "timesteps",
    "cond_scale",
    "res_cond_scale",
    "temperature",
    "topk_filter_thres",
    "gsample",
  ],
  "CAR-T2M": ["car_path_shape", "car_path_length", "path_amplitude", "temperature"],
  MotionStreamer: ["duration", "cond_scale", "temperature", "negative_text"],
};

/** Add the 3D preview and return a function that plays a motion in it. */
function addViewer(node) {
  const iframe = document.createElement("iframe");
  iframe.src = new URL("motionViewer.html", import.meta.url);
  iframe.style.border = "none";
  const widget = node.addDOMWidget("preview", "TEXT_TO_MOTION_PREVIEW", iframe, {
    getValue: () => "",
    setValue() {},
    getMinHeight: () => 320,
    getHeight: () => 512,
  });

  let motion = null;
  const send = () => {
    if (motion) iframe.contentWindow?.postMessage(motion, location.origin);
  };
  // The page also loads again when ComfyUI moves the preview, for example to another tab.
  iframe.addEventListener("load", send);
  const play = (newMotion) => {
    motion = newMotion;
    send();
  };
  return { widget, play };
}

async function saveFbx(token) {
  const response = await api.fetchApi("/text_to_motion/export_fbx", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token, tz_offset: new Date().getTimezoneOffset() }),
  });
  if (!response.ok) {
    const { error } = await response.json().catch(() => ({}));
    throw new Error(error ?? `Export failed (${response.status})`);
  }
  const disposition = response.headers.get("Content-Disposition");
  const url = URL.createObjectURL(await response.blob());
  downloadFile(url, disposition.match(/filename="(.+)"/)[1]);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function addSaveButton(node) {
  let token = null;
  const button = node.addWidget("button", "💾 Save FBX", null, async () => {
    button.disabled = true;
    button.label = "⏳ Exporting FBX…";
    try {
      await saveFbx(token);
    } catch (error) {
      console.error("[Text to Motion] FBX export failed:", error);
      alert(error.message);
    }
    button.disabled = false;
    button.label = "💾 Save FBX";
  });
  button.serialize = false;
  button.disabled = true;
  runAfter(node, "onExecuted", ({ t2m_export_token }) => {
    [token] = t2m_export_token;
    button.disabled = false;
  });
  return button;
}

app.registerExtension({
  name: "LinkComfyNodes.TextToMotion",

  nodeCreated(node) {
    if (node.comfyClass !== "Text to Motion (T2M)") return;

    const model = findWidget(node, "model_type");
    const text = findWidget(node, "text");
    text.computeSize = (width) => [width, TEXT_HEIGHT];
    text.element.placeholder = "Motion description";
    const viewer = addViewer(node);
    const saveButton = addSaveButton(node);
    runAfter(node, "onExecuted", ({ motion_data }) => viewer.play(JSON.parse(motion_data[0])));

    function updateLayout() {
      for (const name of new Set(Object.values(MODEL_WIDGETS).flat())) {
        const hidden = !MODEL_WIDGETS[model.value].includes(name);
        findWidget(node, name).hidden = hidden;
        const input = node.inputs.find((item) => item.name === name);
        if (input) input.hidden = hidden;
      }
      // ComfyUI adds its seed control after this node was created.
      moveToEnd(node, viewer.widget, saveButton);
      node.setSize([node.size[0], node.computeSize()[1]]);
      node.setDirtyCanvas(true, true);
    }

    node.setSize([512, node.size[1]]);
    runAfter(model, "callback", updateLayout);
    // A saved workflow sets the widget values after this.
    setTimeout(updateLayout);
  },
});
