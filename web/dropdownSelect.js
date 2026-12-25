import { app } from "../../scripts/app.js";
import { createElement, findWidget, hideWidget, loadStylesheet, runAfter } from "./shared.js";

const MIN_WIDTH = 260;
const ROW_HEIGHT = 30;
const ADD_BUTTON_HEIGHT = 40;

/** Read the options widget: a JSON list, or comma-separated text. Same as in Python. */
function parseOptions(text) {
  let options = text.split(",");
  try {
    const parsed = JSON.parse(text);
    if (Array.isArray(parsed)) options = parsed;
  } catch {
    // It's comma-separated.
  }
  return options.map((option) => String(option).trim()).filter(Boolean);
}

app.registerExtension({
  name: "LinkComfyNodes.DropdownSelect",

  init: () => loadStylesheet("dropdownSelect.css"),

  nodeCreated(node) {
    if (node.comfyClass !== "Dropdown Select") return;

    const optionsWidget = findWidget(node, "options");
    const selectedWidget = findWidget(node, "selected");
    hideWidget(optionsWidget);
    hideWidget(selectedWidget);

    let options = [];
    const rows = createElement("div", "lc-options-rows");
    const addButton = createElement("button", "lc-options-add", "+ Add Option");
    const root = createElement("div", "lc-options");
    root.append(rows, addButton);
    node.addDOMWidget("dropdown_select_ui", "dropdown_select", root, {
      serialize: false,
      hideOnZoom: false,
      getMinHeight: () => options.length * ROW_HEIGHT + ADD_BUTTON_HEIGHT,
    });

    function select(option) {
      selectedWidget.value = option;
      [...rows.children].forEach((row, index) => {
        row.classList.toggle("lc-selected", options[index] === option);
      });
    }

    function setOptions(newOptions, selected) {
      options = newOptions;
      optionsWidget.value = JSON.stringify(options);
      rows.replaceChildren(...options.map(createRow));
      select(options.includes(selected) ? selected : (options[0] ?? ""));
      node.setSize([Math.max(node.size[0], MIN_WIDTH), node.computeSize()[1]]);
      node.setDirtyCanvas(true, true);
    }

    function createRow(option, index) {
      const label = createElement("div", "lc-options-field", option);
      label.title = "Double-click to rename";
      label.addEventListener("dblclick", () => rename(label, option, index));
      const removeButton = createElement("button", "lc-options-remove", "×");
      removeButton.addEventListener("click", (event) => {
        event.stopPropagation();
        setOptions(options.toSpliced(index, 1), selectedWidget.value);
      });
      const row = createElement("div", "lc-options-row");
      row.append(label, removeButton);
      row.addEventListener("click", () => select(option));
      return row;
    }

    function rename(label, option, index) {
      const input = createElement("input", "lc-options-field");
      input.value = option;
      input.addEventListener("keydown", ({ key }) => {
        if (key === "Escape") input.value = option;
        if (key === "Escape" || key === "Enter") input.blur();
      });
      input.addEventListener("blur", () => {
        const name = input.value.trim() || option;
        const selected = selectedWidget.value === option ? name : selectedWidget.value;
        setOptions(options.with(index, name), selected);
      });
      label.replaceWith(input);
      input.select();
    }

    addButton.addEventListener("click", () => {
      let number = options.length + 1;
      while (options.includes(`Option ${number}`)) number++;
      setOptions([...options, `Option ${number}`], selectedWidget.value);
    });

    const readWidgets = () => setOptions(parseOptions(optionsWidget.value), selectedWidget.value);
    readWidgets();
    runAfter(node, "onConfigure", readWidgets);
  },
});
