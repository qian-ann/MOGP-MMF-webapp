"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("prediction");
const input = byId("sequence");
const run = byId("run");
const example = byId("use-example");
const output = byId("output");
const chain = byId("chain");
const featureSpace = byId("feature-space");
const settings = byId("settings");
const settingsForm = byId("settings-form");
const resourceNames = ["prott5", "saprot", "hmm", "pssm"];
const sourceLabels = { HMM: "HMM", PSSM: "PSSM", T5: "ProtT5", Sa: "SaProt" };
const stateLabels = {
  H: "α helix", G: "3₁₀ helix", I: "π helix", B: "β bridge",
  E: "β strand", S: "Bend", T: "Turn", C: "Coil"
};
const captions = {
  low_complexity: "Lowest program complexity",
  balanced: "Accuracy–complexity compromise",
  high_performance: "Highest validation Q8"
};
let config, current;
let resourceDefaults = {};

function status(message, isError = false, id = "status") {
  const node = byId(id);
  node.textContent = message;
  node.classList.toggle("error", isError);
}

function showResourcePaths(data) {
  resourceDefaults = data.defaults;
  for (const name of resourceNames) {
    byId("path-" + name).value = data.paths[name] ?? data.defaults[name] ?? "";
    byId("default-" + name).textContent = "Default: " + data.defaults[name];
  }
  const tools = Object.entries(data.tools).map(([name, path]) => {
    const item = document.createElement("li");
    item.textContent = name + ": " + (path ?? "Unavailable");
    return item;
  });
  byId("search-tools").replaceChildren(...tools);
}

function setSettingsEditable(editable) {
  byId("resource-fields").disabled = !editable;
  byId("save-settings").disabled = !editable;
  byId("reset-settings").disabled = !editable;
}

byId("open-settings").addEventListener("click", async () => {
  setSettingsEditable(false);
  status("Loading resource paths…", false, "settings-status");
  settings.showModal();
  try {
    showResourcePaths(await readJson("/api/resources"));
    setSettingsEditable(true);
    status("", false, "settings-status");
  } catch (error) {
    status(error.message, true, "settings-status");
  }
});
byId("close-settings").addEventListener("click", () => settings.close());
async function saveResourcePaths(paths, successMessage) {
  if (byId("save-settings").disabled) return;
  setSettingsEditable(false);
  status("Saving resource paths…", false, "settings-status");
  try {
    const data = await readJson("/api/resources", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(paths)
    });
    showResourcePaths(data);
    status(successMessage, false, "settings-status");
  } catch (error) {
    status(error.message, true, "settings-status");
  } finally {
    setSettingsEditable(true);
  }
}

settingsForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  await saveResourcePaths(Object.fromEntries(new FormData(settingsForm)),
    "Paths saved. They apply to the next prediction.");
});
byId("reset-settings").addEventListener("click", () => {
  for (const name of resourceNames) {
    byId("path-" + name).value = resourceDefaults[name] ?? "";
  }
  status("Default paths filled in. Click Save paths to apply them.", false, "settings-status");
});

async function readJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function renderModes() {
  const modes = byId("modes");
  const selected = new FormData(form).get("mode") || "balanced";
  modes.replaceChildren();
  for (const [key, mode] of Object.entries(config.profiles[featureSpace.value].modes)) {
    const card = document.createElement("label");
    card.className = "mode";
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "mode";
    radio.value = key;
    radio.checked = key === selected;
    const body = document.createElement("span");
    const title = document.createElement("strong");
    title.textContent = mode.label;
    const caption = document.createElement("span");
    caption.textContent = captions[key];
    const details = document.createElement("span");
    details.textContent = (100 * mode.validation_q8).toFixed(2) + "% validation Q8 · " + mode.L + " nodes";
    const sources = document.createElement("span");
    sources.textContent = mode.sources.map((source) => sourceLabels[source]).join(" · ");
    body.append(title, caption, details, sources);
    card.append(radio, body);
    modes.append(card);
  }
}

function renderTrack() {
  const item = current.results[Number(chain.value)];
  const region = byId("residues");
  const cells = document.createDocumentFragment();
  for (let i = 0; i < item.states.length; i++) {
    const state = item.states[i];
    const element = document.createElement("span");
    element.className = "residue";
    element.title = String(i + 1) + " · " + item.sequence[i] + " · " + stateLabels[state];
    const marker = document.createElement("b");
    marker.className = state;
    marker.textContent = state;
    element.append(item.sequence[i], marker);
    cells.append(element);
  }
  region.replaceChildren(cells);
  byId("result-details").textContent = item.id + " · " + item.sequence.length + " residues · " +
    config.profiles[current.profile].modes[current.mode].label + " · " +
    current.sources.map((source) => sourceLabels[source]).join(" + ") + " · " +
    current.elapsed_seconds.toFixed(2) + " s inference";
}

function renderOutput() {
  chain.replaceChildren();
  current.results.forEach((item, index) => chain.add(new Option(item.id, String(index))));
  byId("chain-control").hidden = current.results.length < 2;
  byId("expression").textContent = config.profiles[current.profile].modes[current.mode].expression;
  renderTrack();
  output.hidden = false;
}

example.addEventListener("click", () => {
  input.value = config.example;
  input.focus();
});
byId("upload").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 10000) {
    status("Use a FASTA file under 10 KB.", true);
  } else {
    try {
      input.value = await file.text();
      status("");
    } catch {
      status("Unable to read the FASTA file.", true);
    }
  }
  event.target.value = "";
});
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (run.disabled) return;
  const mode = new FormData(form).get("mode");
  const profile = featureSpace.value;
  const sources = config.profiles[profile].modes[mode].sources;
  run.disabled = true;
  output.hidden = true;
  status(sources.some((source) => source === "HMM" || source === "PSSM")
    ? "Searching sequence databases and running prediction. Database searches can take several minutes per chain."
    : "Running prediction. The first request may load the model onto the GPU.");
  try {
    current = await readJson("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ profile, mode, fasta: input.value })
    });
    renderOutput();
    status("Prediction complete.");
  } catch (error) {
    status(error.message, true);
  } finally {
    run.disabled = false;
  }
});
featureSpace.addEventListener("change", renderModes);
chain.addEventListener("change", renderTrack);
byId("download").addEventListener("click", () => {
  const rows = ["id\tposition\tamino_acid\tq8_state"];
  for (const item of current.results) {
    for (let i = 0; i < item.states.length; i++) {
      rows.push([item.id, i + 1, item.sequence[i], item.states[i]].join("\t"));
    }
  }
  const url = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/tab-separated-values" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "mogp-mmf-annotation.tsv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

for (const [state, label] of Object.entries(stateLabels)) {
  const item = document.createElement("li");
  const marker = document.createElement("span");
  marker.className = "marker " + state;
  marker.textContent = state;
  item.append(marker, label);
  byId("legend").append(item);
}
readJson("/api/config").then((value) => {
  config = value;
  byId("limits").textContent = "Up to " + config.max_sequences + " chains, " + config.sequence_limit + " residues per chain.";
  for (const [key, profile] of Object.entries(config.profiles)) {
    featureSpace.add(new Option(profile.label, key));
  }
  featureSpace.value = "mmf";
  renderModes();
  byId("open-settings").hidden = !config.can_configure;
  featureSpace.disabled = false;
  example.disabled = false;
  run.disabled = false;
}).catch(() => status("The model catalogue could not be loaded.", true));
