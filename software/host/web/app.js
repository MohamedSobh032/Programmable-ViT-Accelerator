const els = {
  backendStatus: document.getElementById("backendStatus"),
  refreshStatus: document.getElementById("refreshStatus"),
  form: document.getElementById("classifyForm"),
  profileSelect: document.getElementById("profileSelect"),
  topkInput: document.getElementById("topkInput"),
  uploadPane: document.getElementById("uploadPane"),
  pathPane: document.getElementById("pathPane"),
  imageFile: document.getElementById("imageFile"),
  imagePath: document.getElementById("imagePath"),
  backendSelect: document.getElementById("backendSelect"),
  portInput: document.getElementById("portInput"),
  keepPayloads: document.getElementById("keepPayloads"),
  previewImage: document.getElementById("previewImage"),
  previewBox: document.querySelector(".preview-box"),
  runButton: document.getElementById("runButton"),
  runState: document.getElementById("runState"),
  runStateText: document.getElementById("runStateText"),
  predictedLabel: document.getElementById("predictedLabel"),
  predictedMeta: document.getElementById("predictedMeta"),
  resultSummary: document.getElementById("resultSummary"),
  topkList: document.getElementById("topkList"),
  timingGrid: document.getElementById("timingGrid"),
  messageLog: document.getElementById("messageLog"),
  progressContainer: document.getElementById("progressContainer"),
  progressBar: document.getElementById("progressBar"),
  progressText: document.getElementById("progressText"),
};

let objectUrl = null;

function logMessage(text) {
  els.messageLog.textContent = text;
}

function setRunState(kind, text) {
  els.runState.classList.remove("is-running", "is-ok", "is-error");
  if (kind) {
    els.runState.classList.add(`is-${kind}`);
  }
  els.runStateText.textContent = text;
}

function setPreviewFromFile(file) {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  if (!file) {
    els.previewBox.classList.remove("has-image");
    els.previewImage.removeAttribute("src");
    return;
  }
  objectUrl = URL.createObjectURL(file);
  els.previewImage.src = objectUrl;
  els.previewBox.classList.add("has-image");
}

function selectedSourceMode() {
  const checked = document.querySelector('input[name="sourceMode"]:checked');
  return checked ? checked.value : "upload";
}

function updateSourceMode() {
  const mode = selectedSourceMode();
  els.uploadPane.classList.toggle("is-hidden", mode !== "upload");
  els.pathPane.classList.toggle("is-hidden", mode !== "path");
}

function percent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function seconds(value) {
  return `${Number(value || 0).toFixed(2)}s`;
}

function renderTopk(items) {
  els.topkList.innerHTML = "";
  if (!items || !items.length) {
    els.topkList.textContent = "No ranks yet.";
    return;
  }
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "topk-row";

    const rank = document.createElement("div");
    rank.className = "rank";
    rank.textContent = `#${item.rank}`;

    const labelWrap = document.createElement("div");
    const label = document.createElement("div");
    label.textContent = `${item.label} (${item.class_index})`;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = percent(item.probability);
    track.appendChild(fill);
    labelWrap.append(label, track);

    const prob = document.createElement("div");
    prob.className = "probability";
    prob.textContent = percent(item.probability);

    row.append(rank, labelWrap, prob);
    els.topkList.appendChild(row);
  }
}

function renderTimings(timings) {
  els.timingGrid.innerHTML = "";
  const rows = [
    ["Preprocess", timings.preprocess_s],
    ["Orchestrate", timings.orchestrate_s],
    ["Classify", timings.classify_s],
    ["Total", timings.total_s],
  ];
  for (const [name, value] of rows) {
    const row = document.createElement("div");
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = seconds(value);
    row.append(dt, dd);
    els.timingGrid.appendChild(row);
  }
}

function renderResult(result) {
  const classification = result.classification;
  els.resultSummary.classList.remove("is-empty");
  els.predictedLabel.textContent = classification.predicted_label;
  const top1 = classification.topk && classification.topk[0];
  els.predictedMeta.textContent = top1
    ? `class ${classification.predicted_class}, probability ${percent(top1.probability)}`
    : `class ${classification.predicted_class}`;
  renderTopk(classification.topk || []);
  renderTimings(result.timings || {});
  const warnings = result.warnings && result.warnings.length
    ? `\nWarnings:\n${result.warnings.join("\n")}`
    : "";
  logMessage(`Completed with backend=${result.backend}, profile=${result.profile.name}.${warnings}`);
}

async function loadStatus() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || response.statusText);
    }
    const port = data.board_port ? `, ${data.board_port}` : "";
    els.backendStatus.textContent = `Backend ready: ${data.backend}${port}`;
  } catch (error) {
    els.backendStatus.textContent = `Backend unavailable: ${error.message}`;
  }
}

async function loadProfiles() {
  const response = await fetch("/api/profiles");
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || response.statusText);
  }
  els.profileSelect.innerHTML = "";
  for (const profile of data.profiles) {
    const option = document.createElement("option");
    option.value = profile.name;
    option.textContent = profile.display_name;
    els.profileSelect.appendChild(option);
  }
}

function buildRequestBody() {
  const mode = selectedSourceMode();
  const profile = els.profileSelect.value;
  const topk = els.topkInput.value || "5";
  const backend = els.backendSelect.value;
  const port = els.portInput.value.trim();
  const keep = els.keepPayloads.checked ? "true" : "";

  if (mode === "upload") {
    const file = els.imageFile.files[0];
    if (!file) {
      throw new Error("Choose an image file first.");
    }
    const body = new FormData();
    body.set("image", file);
    body.set("profile", profile);
    body.set("topk", topk);
    if (backend) body.set("backend", backend);
    if (port) body.set("port", port);
    if (keep) body.set("keep_board_payloads", keep);
    return { body };
  }

  const imagePath = els.imagePath.value.trim();
  if (!imagePath) {
    throw new Error("Enter an image path first.");
  }
  const payload = {
    image_path: imagePath,
    profile,
    topk: Number(topk),
  };
  if (backend) payload.backend = backend;
  if (port) payload.port = port;
  if (keep) payload.keep_board_payloads = true;
  return {
    body: JSON.stringify(payload),
    headers: { "Content-Type": "application/json" },
  };
}

async function submitRun(event) {
  event.preventDefault();
  setRunState("running", "Submitting job...");
  els.runButton.disabled = true;
  els.progressContainer.classList.add("is-hidden");
  logMessage("Job submitted. FPGA UART runs can take a while.");

  try {
    const request = buildRequestBody();
    const response = await fetch("/api/classify/jobs", {
      method: "POST",
      ...request,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || response.statusText);
    }
    
    pollJob(data.job_id);
  } catch (error) {
    setRunState("error", "Failed");
    logMessage(error.message);
    els.runButton.disabled = false;
  }
}

async function pollJob(jobId) {
  try {
    const response = await fetch(`/api/jobs/${jobId}`);
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || response.statusText);
    }
    
    if (data.status === "queued") {
      setRunState("running", `Queued (Position: ${data.position})`);
      setTimeout(() => pollJob(jobId), 1000);
    } else if (data.status === "running") {
      setRunState("running", "Running inference");
      els.progressContainer.classList.remove("is-hidden");
      els.progressBar.style.width = `${data.progress_percent}%`;
      if (data.progress) {
        const p = data.progress;
        els.progressText.textContent = `Stage ${p.stage} Block ${p.block} - Window ${p.window}/${p.last_window} (${p.elapsed.toFixed(1)}s)`;
      }
      setTimeout(() => pollJob(jobId), 1000);
    } else if (data.status === "completed") {
      els.progressContainer.classList.add("is-hidden");
      renderResult(data.result);
      setRunState("ok", "Complete");
      els.runButton.disabled = false;
    } else if (data.status === "error") {
      throw new Error(data.error || "Unknown job error");
    }
  } catch (error) {
    els.progressContainer.classList.add("is-hidden");
    setRunState("error", "Failed");
    logMessage(error.message);
    els.runButton.disabled = false;
  }
}

for (const input of document.querySelectorAll('input[name="sourceMode"]')) {
  input.addEventListener("change", updateSourceMode);
}

els.imageFile.addEventListener("change", () => {
  setPreviewFromFile(els.imageFile.files[0]);
});
els.refreshStatus.addEventListener("click", loadStatus);
els.form.addEventListener("submit", submitRun);

updateSourceMode();
loadStatus();
loadProfiles().catch((error) => {
  logMessage(`Could not load profiles: ${error.message}`);
});
