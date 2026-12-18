(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const elements = {
    providerChip: $("provider-chip"),
    providerText: $("provider-text"),
    versionChip: $("version-chip"),
    modelSelect: $("model-select"),
    modelsHint: $("models-hint"),
    refreshModels: $("refresh-models"),
    modelInfo: $("model-info"),
    taskSelect: $("task-select"),
    taskHint: $("task-hint"),
    paramsInput: $("params-input"),
    manifestInput: $("manifest-input"),
    dropzone: $("dropzone"),
    dropzoneEmpty: $("dropzone-empty"),
    fileInput: $("file-input"),
    inputPreview: $("input-preview"),
    inputMeta: $("input-meta"),
    resultChip: $("result-chip"),
    resultEmpty: $("result-empty"),
    resultImage: $("result-image"),
    runBtn: $("run-btn"),
    downloadImage: $("download-image"),
    status: $("status"),
    report: $("report"),
    copyReport: $("copy-report"),
    downloadReport: $("download-report"),
  };

  const state = {
    adapters: [],
    models: [],
    providers: [],
    inspector: null,
    image: null, // { dataUrl, name, size, width, height }
    report: null,
    running: false,
  };

  function setStatus(message, kind = "") {
    elements.status.textContent = message || "";
    elements.status.className = "status" + (kind ? " " + kind : "");
  }

  function showReport(data) {
    state.report = data;
    if (data === null || data === undefined) {
      elements.report.innerHTML = '<span class="report-placeholder">The JSON report will appear here.</span>';
      elements.copyReport.disabled = true;
      elements.downloadReport.disabled = true;
      return;
    }
    elements.report.textContent = JSON.stringify(data, null, 2);
    elements.copyReport.disabled = false;
    elements.downloadReport.disabled = false;
  }

  function formatBytes(size) {
    if (typeof size !== "number") return "";
    if (size < 1024) return `${size} B`;
    if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
    return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  }

  function parseJsonField(raw, label) {
    const text = raw.trim();
    if (!text) return null;
    try {
      const value = JSON.parse(text);
      if (value === null || typeof value !== "object" || Array.isArray(value)) {
        throw new Error(`${label} must be a JSON object.`);
      }
      return value;
    } catch (error) {
      throw new Error(`${label}: ${error.message}`);
    }
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      throw new Error(`Server returned ${response.status}.`);
    }
    if (!response.ok || payload.ok === false) {
      throw new Error(payload.error || `Request failed (${response.status}).`);
    }
    return payload;
  }

  function updateRunButton() {
    elements.runBtn.disabled = state.running || !state.image || !elements.modelSelect.value;
  }

  function renderTaskOptions() {
    elements.taskSelect.innerHTML = "";
    const auto = document.createElement("option");
    auto.value = "auto";
    auto.textContent = "Auto (manifest / metadata / shape)";
    elements.taskSelect.appendChild(auto);
    for (const adapter of state.adapters) {
      const option = document.createElement("option");
      option.value = adapter.name;
      option.textContent = adapter.name;
      elements.taskSelect.appendChild(option);
    }
    elements.taskSelect.value = "auto";
  }

  function adapterByName(name) {
    return state.adapters.find((item) => item.name === name) || null;
  }

  function resolvedAdapterName() {
    const chosen = elements.taskSelect.value;
    if (chosen && chosen !== "auto") return chosen;
    if (state.inspector && state.inspector.adapter) return state.inspector.adapter;
    return null;
  }

  function refreshDefaultHint() {
    const name = resolvedAdapterName();
    const adapter = name ? adapterByName(name) : null;
    if (adapter && adapter.default_params) {
      elements.paramsInput.placeholder = JSON.stringify(adapter.default_params, null, 2);
    } else {
      elements.paramsInput.placeholder = "{}";
    }
    if (elements.taskSelect.value === "auto" && state.inspector && state.inspector.auto_task) {
      elements.taskHint.textContent = `Auto resolves to "${state.inspector.adapter}" (shape guess: ${state.inspector.auto_task}).`;
    } else if (elements.taskSelect.value === "auto") {
      elements.taskHint.textContent = "Auto uses the manifest task, model metadata, then a conservative shape heuristic.";
    } else {
      const chosen = adapterByName(elements.taskSelect.value);
      elements.taskHint.textContent = chosen && chosen.description ? chosen.description : "Selected adapter will be used for this run.";
    }
  }

  function metaRow(key, valueNode) {
    const row = document.createElement("div");
    row.className = "meta-row";
    const keyEl = document.createElement("div");
    keyEl.className = "meta-key";
    keyEl.textContent = key;
    const valueEl = document.createElement("div");
    valueEl.className = "meta-val";
    if (typeof valueNode === "string") {
      valueEl.textContent = valueNode;
    } else {
      valueEl.appendChild(valueNode);
    }
    row.append(keyEl, valueEl);
    return row;
  }

  function renderModelInfo(info) {
    const container = elements.modelInfo;
    container.innerHTML = "";
    container.hidden = false;
    const inputText = (info.inputs || [])
      .map((item) => `${item.name} [${(item.shape || []).join(", ")}] ${item.type}`)
      .join(" · ");
    const outputText = (info.outputs || [])
      .map((item) => `${item.name} [${(item.shape || []).join(", ")}] ${item.type}`)
      .join(" · ");
    const adapterName = info.adapter || "";
    const adapterTag = document.createElement("span");
    adapterTag.className = "tag tag-accent";
    adapterTag.textContent = adapterName;
    const taskSource = document.createElement("span");
    taskSource.textContent = info.task_source === "manifest" ? " (manifest)" : " (auto)";
    const adapterValue = document.createElement("span");
    adapterValue.append(adapterTag, taskSource);

    container.appendChild(metaRow("adapter", adapterValue));
    container.appendChild(metaRow("provider", (info.providers || []).join(", ") || "unknown"));
    container.appendChild(metaRow("input", inputText || "none"));
    container.appendChild(metaRow("output", outputText || "none"));
    if (info.manifest_path) {
      const fileName = info.manifest_path.split(/[\\/]/).pop();
      container.appendChild(metaRow("manifest", fileName));
    }
    const autoTask = info.auto_task ? `shape guess: ${info.auto_task}` : "";
    if (info.spec && info.spec.name) {
      container.appendChild(metaRow("model", `${info.spec.name}${autoTask ? " · " + autoTask : ""}`));
    } else if (autoTask) {
      container.appendChild(metaRow("shape", autoTask));
    }
  }

  async function inspectSelectedModel() {
    const model = elements.modelSelect.value;
    state.inspector = null;
    elements.modelInfo.hidden = true;
    elements.resultChip.hidden = true;
    refreshDefaultHint();
    if (!model) {
      updateRunButton();
      return;
    }
    elements.modelsHint.textContent = "Loading model metadata…";
    try {
      const payload = await api("/api/inspect", { method: "POST", body: JSON.stringify({ model }) });
      state.inspector = payload.model;
      elements.modelsHint.textContent = elements.modelsHint.dataset.staticHint || "";
      renderModelInfo(payload.model);
      refreshDefaultHint();
    } catch (error) {
      elements.modelsHint.textContent = error.message;
      elements.modelsHint.style.color = "var(--danger)";
      state.inspector = null;
    } finally {
      elements.modelsHint.style.color = "";
      updateRunButton();
    }
  }

  function renderModels(preferred) {
    const select = elements.modelSelect;
    const previous = preferred || select.value;
    select.innerHTML = "";
    if (!state.models.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "No .onnx models found";
      select.appendChild(option);
      select.disabled = true;
      elements.modelsHint.dataset.staticHint = `Put .onnx files in the models directory and refresh. Directory: ${elements.modelsHint.dataset.modelsDir || "models"}`;
      elements.modelsHint.textContent = elements.modelsHint.dataset.staticHint;
      elements.runBtn.disabled = true;
      return;
    }
    for (const model of state.models) {
      const option = document.createElement("option");
      option.value = model.name;
      const manifest = model.manifest ? ` · ${model.manifest}` : "";
      option.textContent = `${model.name}${manifest}`;
      option.title = `${formatBytes(model.size_bytes)}${model.manifest ? " · manifest: " + model.manifest : ""}`;
      select.appendChild(option);
    }
    select.disabled = false;
    if (previous && state.models.some((item) => item.name === previous)) {
      select.value = previous;
    }
    const dir = elements.modelsHint.dataset.modelsDir || "models";
    const sidecarHint = state.models.some((item) => item.manifest) ? " · sidecar manifests detected" : "";
    elements.modelsHint.dataset.staticHint = `Directory: ${dir}${sidecarHint}`;
    elements.modelsHint.textContent = elements.modelsHint.dataset.staticHint;
    inspectSelectedModel();
  }

  async function loadState() {
    try {
      const payload = await api("/api/state");
      state.adapters = payload.adapters || [];
      state.providers = payload.providers || [];
      state.models = payload.models || [];
      elements.versionChip.textContent = `v${payload.version}`;
      const preferredProviders = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "ROCMExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
      ];
      const provider =
        preferredProviders.find((name) => state.providers.includes(name)) ||
        state.providers[0] ||
        "no provider";
      elements.providerText.textContent = provider.replace("ExecutionProvider", "") || "unknown";
      elements.providerChip.title = (state.providers || []).join(", ");
      elements.providerChip.classList.toggle("warn", !state.providers.length);
      elements.modelsHint.dataset.modelsDir = payload.models_dir || "models";
      renderTaskOptions();
      renderModels();
      refreshDefaultHint();
    } catch (error) {
      elements.providerText.textContent = "offline";
      elements.providerChip.classList.add("warn");
      elements.modelsHint.textContent = error.message;
      elements.modelsHint.style.color = "var(--danger)";
      setStatus("Could not reach the local server.", "error");
    }
  }

  async function refreshModels() {
    try {
      const payload = await api("/api/models");
      state.models = payload.models || [];
      elements.modelsHint.dataset.modelsDir = payload.models_dir || elements.modelsHint.dataset.modelsDir;
      renderModels(elements.modelSelect.value);
    } catch (error) {
      elements.modelsHint.textContent = error.message;
    }
  }

  function setImage(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setStatus("Please choose an image file.", "error");
      return;
    }
    if (file.size > 24 * 1024 * 1024) {
      setStatus("Image is too large (max 24 MB).", "error");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      const probe = new Image();
      probe.onload = () => {
        state.image = {
          dataUrl,
          name: file.name,
          size: file.size,
          width: probe.naturalWidth,
          height: probe.naturalHeight,
        };
        elements.inputPreview.src = dataUrl;
        elements.inputPreview.hidden = false;
        elements.dropzoneEmpty.hidden = true;
        elements.inputMeta.textContent = `${file.name} · ${probe.naturalWidth}×${probe.naturalHeight} · ${formatBytes(file.size)}`;
        elements.resultImage.hidden = true;
        elements.resultEmpty.hidden = false;
        elements.resultChip.hidden = true;
        elements.downloadImage.hidden = true;
        showReport(null);
        setStatus("");
        updateRunButton();
      };
      probe.onerror = () => setStatus("That file could not be decoded as an image.", "error");
      probe.src = dataUrl;
    };
    reader.onerror = () => setStatus("Could not read the selected file.", "error");
    reader.readAsDataURL(file);
  }

  async function runInference() {
    if (!state.image || !elements.modelSelect.value || state.running) return;
    let params = {};
    let manifest = null;
    try {
      params = parseJsonField(elements.paramsInput.value, "Adapter params") || {};
      manifest = parseJsonField(elements.manifestInput.value, "Manifest override");
    } catch (error) {
      setStatus(error.message, "error");
      return;
    }
    state.running = true;
    elements.runBtn.classList.add("loading");
    updateRunButton();
    setStatus("Running inference…");
    elements.resultChip.hidden = true;
    try {
      const payload = await api("/api/run", {
        method: "POST",
        body: JSON.stringify({
          model: elements.modelSelect.value,
          image: state.image.dataUrl,
          filename: state.image.name,
          task: elements.taskSelect.value,
          params,
          manifest,
        }),
      });
      elements.resultImage.src = payload.annotated_image;
      elements.resultImage.hidden = false;
      elements.resultEmpty.hidden = true;
      elements.resultChip.textContent = payload.adapter;
      elements.resultChip.className = "chip chip-accent";
      elements.resultChip.hidden = false;
      elements.downloadImage.href = payload.annotated_image;
      const stem = (state.image.name || "result").replace(/\.[^.]+$/, "");
      elements.downloadImage.download = `${stem}.${payload.adapter}.annotated.png`;
      elements.downloadImage.hidden = false;
      showReport(payload.report);
      const total = payload.report && payload.report.timings_ms ? payload.report.timings_ms.total : null;
      setStatus(total !== null ? `Done in ${Number(total).toFixed(1)} ms` : "Done.", "ok");
      const names = payload.array_names || [];
      if (names.length) setStatus(`Done in ${total !== null ? Number(total).toFixed(1) + " ms" : "—"} · arrays: ${names.join(", ")}`, "ok");
    } catch (error) {
      setStatus(error.message, "error");
      elements.resultChip.hidden = true;
    } finally {
      state.running = false;
      elements.runBtn.classList.remove("loading");
      updateRunButton();
    }
  }

  function openFilePicker() {
    elements.fileInput.click();
  }

  elements.dropzone.addEventListener("click", openFilePicker);
  elements.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openFilePicker();
    }
  });
  elements.fileInput.addEventListener("change", () => {
    setImage(elements.fileInput.files && elements.fileInput.files[0]);
    elements.fileInput.value = "";
  });
  ["dragenter", "dragover"].forEach((name) => {
    elements.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      elements.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    elements.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      elements.dropzone.classList.remove("dragover");
    });
  });
  elements.dropzone.addEventListener("drop", (event) => {
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length) setImage(files[0]);
  });
  elements.modelSelect.addEventListener("change", inspectSelectedModel);
  elements.refreshModels.addEventListener("click", refreshModels);
  elements.taskSelect.addEventListener("change", refreshDefaultHint);
  elements.runBtn.addEventListener("click", runInference);
  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      runInference();
    }
  });
  elements.copyReport.addEventListener("click", async () => {
    if (!state.report) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(state.report, null, 2));
      setStatus("Report copied to clipboard.", "ok");
    } catch {
      setStatus("Clipboard is unavailable in this browser.", "error");
    }
  });
  elements.downloadReport.addEventListener("click", () => {
    if (!state.report) return;
    const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "ovk-report.json";
    link.click();
    URL.revokeObjectURL(url);
  });

  loadState();
})();
