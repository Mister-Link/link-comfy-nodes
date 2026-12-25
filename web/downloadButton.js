import { api } from "../../scripts/api.js";
import { downloadFile, runAfter } from "./shared.js";

/**
 * Add a button that downloads the file the node saved last.
 * The node sends it as an HTML link, see download_link() in nodes/save/output_files.py.
 */
export function addDownloadButton(node, getLabel) {
  let url = "";
  let filename = "";
  const button = node.addWidget("button", "No File", null, () => downloadFile(url, filename));
  button.serialize = false;
  button.disabled = true;

  runAfter(node, "onExecuted", ({ text = [] }) => {
    const page = new DOMParser().parseFromString(text.join(""), "text/html");
    const link = page.querySelector("a");
    if (link) {
      url = api.apiURL(link.getAttribute("href"));
      filename = link.textContent.replace("Download: ", "");
    }
    button.disabled = !link;
    button.label = link ? getLabel(filename) : "No File";
    button.tooltip = link ? `Download ${filename}` : "";
  });
  return button;
}
