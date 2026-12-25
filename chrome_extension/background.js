// LLM Privacy Gateway — MV3 Background Service Worker
// Routes API calls to the self-hosted FastAPI gateway (bypassing page CSP)
// and provides a deterministic offline multilingual fallback when disconnected.

const DEFAULT_SETTINGS = {
  enabled: true,
  autoSanitize: true,
  blockEgressImages: true,
  gatewayUrl: "http://127.0.0.1:8000",
  userId: "chrome_user"
};

const DEFAULT_STATS = {
  promptsProtected: 0,
  entitiesRedacted: 0,
  egressBlocked: 0
};

chrome.runtime.onInstalled.addListener(async () => {
  const existing = await chrome.storage.local.get(["settings", "stats"]);
  if (!existing.settings) {
    await chrome.storage.local.set({ settings: DEFAULT_SETTINGS });
  }
  if (!existing.stats) {
    await chrome.storage.local.set({ stats: DEFAULT_STATS });
  }
});

async function getSettings() {
  const { settings } = await chrome.storage.local.get("settings");
  return { ...DEFAULT_SETTINGS, ...(settings || {}) };
}

async function incrementStats(delta) {
  const { stats } = await chrome.storage.local.get("stats");
  const current = { ...DEFAULT_STATS, ...(stats || {}) };
  const updated = {
    promptsProtected: current.promptsProtected + (delta.promptsProtected || 0),
    entitiesRedacted: current.entitiesRedacted + (delta.entitiesRedacted || 0),
    egressBlocked: current.egressBlocked + (delta.egressBlocked || 0)
  };
  await chrome.storage.local.set({ stats: updated });
  return updated;
}

// Offline multilingual (EN / BN / Banglish) structured-PII fallback pseudonymizer
function offlineSanitize(text) {
  const t0 = performance.now();
  const patterns = [
    { type: "API_KEY", regex: /\b(?:sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b/g },
    { type: "EMAIL", regex: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g },
    { type: "PHONE_NUMBER", regex: /(?:\+?880|880|\+?0)1[3-9]\d{2}[-\s]?\d{6}\b/g },
    { type: "PHONE_NUMBER", regex: /(?:\+?৮৮০|৮৮০|\+?০)১[৩-৯][০-৯]{2}[-\s]?[০-৯]{6}/g },
    { type: "NID", regex: /\b(?:\d{10}|\d{13}|\d{17})\b/g },
    { type: "NID", regex: /(?:[০-৯]{10}|[০-৯]{13}|[০-৯]{17})/g },
    { type: "NID", regex: /(?<=(?:\b(?:nid|national\s+id)|(?:এনআইডি))\s*(?:is|no\.?|number|:|-)\s*)(?:\d{6,17}|[০-৯]{6,17})/gi },
    { type: "CREDIT_CARD", regex: /\b(?:\d{4}[- ]?){3}\d{4}\b/g },
    { type: "IP_ADDRESS", regex: /\b(?:\d{1,3}\.){3}\d{1,3}\b/g }
  ];

  // Skip already-masked [TOKEN_N] placeholders
  let sanitized = text;
  const counters = {};
  const entityTypes = [];
  let entityCount = 0;

  for (const { type, regex } of patterns) {
    sanitized = sanitized.replace(regex, (match, offset, fullStr) => {
      const before = fullStr.slice(Math.max(0, offset - 1), offset);
      if (before === "[" || (match.startsWith("[") && match.endsWith("]"))) return match;
      counters[type] = (counters[type] || 0) + 1;
      entityCount += 1;
      entityTypes.push(type);
      return `[${type}_${counters[type]}]`;
    });
  }

  return {
    source: "offline_fallback",
    mode: "active",
    is_sensitive: entityCount > 0,
    entity_count: entityCount,
    entity_types: entityTypes,
    sanitized_prompt: sanitized,
    latency_ms: Math.round((performance.now() - t0) * 1000) / 1000
  };
}

function getCandidateUrls(baseUrl) {
  const clean = baseUrl.replace(/\/+$/, "");
  if (clean.includes("127.0.0.1")) {
    return [clean, clean.replace("127.0.0.1", "localhost")];
  }
  if (clean.includes("localhost")) {
    return [clean, clean.replace("localhost", "127.0.0.1")];
  }
  return [clean];
}

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timeout);
  }
}

async function checkGatewayHealth(urlOverride) {
  const settings = await getSettings();
  const candidates = getCandidateUrls(urlOverride || settings.gatewayUrl || DEFAULT_SETTINGS.gatewayUrl);

  for (const baseUrl of candidates) {
    try {
      const res = await fetchWithTimeout(`${baseUrl}/health`, { method: "GET" }, 3000);
      if (res.ok) {
        const data = await res.json();
        return { online: true, data, gatewayUrl: baseUrl };
      }
    } catch (_) {
      // try next loopback candidate
    }
  }
  return { online: false, error: "Gateway unreachable", gatewayUrl: candidates[0] };
}

async function sanitizePrompt(prompt, sessionId, countInStats = true, options = {}) {
  const settings = await getSettings();
  const candidates = getCandidateUrls(settings.gatewayUrl || DEFAULT_SETTINGS.gatewayUrl);
  const body = JSON.stringify({
    user_id: settings.userId || "chrome_user",
    session_id: sessionId || "chrome_sess",
    prompt,
    include_explanation: false,
    block_injections: options.blockInjections !== false,
    redact_contextual: Boolean(options.redactContextual)
  });

  for (const baseUrl of candidates) {
    try {
      const res = await fetchWithTimeout(
        `${baseUrl}/v1/inbound`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body
        },
        6000
      );
      if (!res.ok) continue;
      const data = await res.json();
      const result = { ...data, source: "gateway" };

      if (countInStats && result.policy_action === "block") {
        await incrementStats({ promptsProtected: 1, egressBlocked: 1 });
      } else if (countInStats && result.is_sensitive) {
        await incrementStats({
          promptsProtected: 1,
          entitiesRedacted: result.entity_count || 1
        });
      }
      return result;
    } catch (_) {
      // try next candidate
    }
  }

  const fallback = offlineSanitize(prompt);
  if (countInStats && fallback.is_sensitive) {
    await incrementStats({
      promptsProtected: 1,
      entitiesRedacted: fallback.entity_count || 1
    });
  }
  return fallback;
}

async function inspectOutbound(text, sessionId) {
  const settings = await getSettings();
  const candidates = getCandidateUrls(settings.gatewayUrl || DEFAULT_SETTINGS.gatewayUrl);
  const body = JSON.stringify({
    user_id: settings.userId || "chrome_user",
    session_id: sessionId || "chrome_sess",
    raw_llm_response: text
  });

  for (const baseUrl of candidates) {
    try {
      const res = await fetchWithTimeout(
        `${baseUrl}/v1/outbound`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body
        },
        5000
      );
      if (res.ok) {
        return { ...(await res.json()), source: "gateway" };
      }
    } catch (_) {
      // try next candidate
    }
  }
  return { source: "offline_fallback", action: "allow", blocked_reasons: [] };
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    try {
      if (message.type === "CHECK_HEALTH") {
        sendResponse(await checkGatewayHealth(message.gatewayUrl));
      } else if (message.type === "SANITIZE_PROMPT") {
        sendResponse(
          await sanitizePrompt(
            message.prompt || "",
            message.sessionId || "chrome_sess",
            message.countInStats !== false,
            {
              blockInjections: message.blockInjections !== false,
              redactContextual: Boolean(message.redactContextual)
            }
          )
        );
      } else if (message.type === "INSPECT_OUTBOUND") {
        sendResponse(await inspectOutbound(message.text || "", message.sessionId || "chrome_sess"));
      } else if (message.type === "RECORD_EGRESS_BLOCK") {
        const stats = await incrementStats({ egressBlocked: message.count || 1 });
        sendResponse({ ok: true, stats });
      } else if (message.type === "GET_STATE") {
        const settings = await getSettings();
        const { stats } = await chrome.storage.local.get("stats");
        sendResponse({ settings, stats: { ...DEFAULT_STATS, ...(stats || {}) } });
      } else {
        sendResponse({ error: "Unknown message type" });
      }
    } catch (err) {
      sendResponse({ error: err.message || "Unexpected error" });
    }
  })();
  return true; // keep async message channel open
});
