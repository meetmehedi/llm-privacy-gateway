// LLM Privacy Gateway — Popup Controller

const elEnabled = document.getElementById("opt-enabled");
const elAuto = document.getElementById("opt-auto");
const elEgress = document.getElementById("opt-egress");
const elUrl = document.getElementById("gateway-url");
const elHealthPill = document.getElementById("health-pill");
const elHealthText = document.getElementById("health-text");

const elStatPrompts = document.getElementById("stat-prompts");
const elStatEntities = document.getElementById("stat-entities");
const elStatEgress = document.getElementById("stat-egress");

const elSandboxIn = document.getElementById("sandbox-in");
const elSandboxOut = document.getElementById("sandbox-out");
const elSandboxMeta = document.getElementById("sandbox-meta");

let currentSettings = {
  enabled: true,
  autoSanitize: true,
  blockEgressImages: true,
  gatewayUrl: "http://127.0.0.1:8000",
  userId: "chrome_user"
};

function renderStats(stats) {
  elStatPrompts.textContent = stats.promptsProtected || 0;
  elStatEntities.textContent = stats.entitiesRedacted || 0;
  elStatEgress.textContent = stats.egressBlocked || 0;
}

async function refreshHealth(urlOverride) {
  elHealthText.textContent = "Checking...";
  const res = await chrome.runtime.sendMessage({
    type: "CHECK_HEALTH",
    gatewayUrl: urlOverride || currentSettings.gatewayUrl
  });
  if (res && res.online) {
    elHealthPill.className = "pill online";
    const engine = res.data.neural_model_loaded ? "DistilBERT" : res.data.mode;
    elHealthText.textContent = `Gateway (${engine})`;
  } else {
    elHealthPill.className = "pill offline";
    elHealthText.textContent = "Offline Guard";
  }
}

async function saveSettings() {
  currentSettings = {
    ...currentSettings,
    enabled: elEnabled.checked,
    autoSanitize: elAuto.checked,
    blockEgressImages: elEgress.checked,
    gatewayUrl: (elUrl.value || "http://127.0.0.1:8000").trim().replace(/\/+$/, "")
  };
  await chrome.storage.local.set({ settings: currentSettings });
}

async function loadState() {
  const res = await chrome.runtime.sendMessage({ type: "GET_STATE" });
  if (res && res.settings) {
    currentSettings = res.settings;
    elEnabled.checked = currentSettings.enabled;
    elAuto.checked = currentSettings.autoSanitize;
    elEgress.checked = currentSettings.blockEgressImages;
    elUrl.value = currentSettings.gatewayUrl;
  }
  if (res && res.stats) {
    renderStats(res.stats);
  }
  await refreshHealth();
}

elEnabled.addEventListener("change", saveSettings);
elAuto.addEventListener("change", saveSettings);
elEgress.addEventListener("change", saveSettings);

document.getElementById("save-url").addEventListener("click", async () => {
  await saveSettings();
  await refreshHealth(currentSettings.gatewayUrl);
});

const SAMPLE_TEXT = "Amar phone 01711223344, NID ১৯৯৫১২৩৪৫৬, email mehedi@diu.ac, key sk-proj-abc1234567890XYZ";

document.getElementById("btn-sanitize").addEventListener("click", async () => {
  let text = elSandboxIn.value.trim();
  if (!text) {
    text = SAMPLE_TEXT;
    elSandboxIn.value = text;
  }
  const res = await chrome.runtime.sendMessage({
    type: "SANITIZE_PROMPT",
    prompt: text,
    sessionId: "popup_sandbox",
    countInStats: true
  });
  elSandboxOut.style.display = "block";
  elSandboxOut.textContent = res.sanitized_prompt || text;
  const src = res.source === "gateway" ? "Hybrid DistilBERT+Regex" : "Offline Regex Fallback";
  const neuralTxt = typeof res.neural_score === "number" ? ` · DistilBERT ${Math.round(res.neural_score * 100)}% (${res.policy_action || "allow"})` : "";
  elSandboxMeta.textContent = `${src} · ${res.entity_count || 0} PII masked${neuralTxt} · ${res.latency_ms || 0} ms`;
  const state = await chrome.runtime.sendMessage({ type: "GET_STATE" });
  if (state && state.stats) renderStats(state.stats);
});

document.getElementById("btn-copy").addEventListener("click", async () => {
  const out = elSandboxOut.textContent;
  if (!out) return;
  await navigator.clipboard.writeText(out);
  elSandboxMeta.textContent = "Copied sanitized text to clipboard.";
});

document.getElementById("open-dashboard").addEventListener("click", () => {
  chrome.tabs.create({ url: currentSettings.gatewayUrl || "http://127.0.0.1:8000" });
});

document.getElementById("reset-stats").addEventListener("click", async () => {
  const zero = { promptsProtected: 0, entitiesRedacted: 0, egressBlocked: 0 };
  await chrome.storage.local.set({ stats: zero });
  renderStats(zero);
});

loadState();
