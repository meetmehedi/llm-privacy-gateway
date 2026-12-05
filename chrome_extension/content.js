// LLM Privacy Gateway — Content Script for Web LLM Interfaces
// Supports ChatGPT, Claude, Gemini, Copilot, Perplexity, DeepSeek, and Poe.

(() => {
  const SESSION_ID = `chrome_${window.location.hostname}_${Date.now().toString(36)}`;
  let settings = {
    enabled: true,
    autoSanitize: true,
    blockEgressImages: true,
    gatewayUrl: "http://127.0.0.1:8000"
  };
  let gatewayOnline = false;
  let lastDetectedCount = 0;
  let lastNeuralScore = 0;
  let lastNeuralFlagged = false;
  let lastConfirmedPrompt = "";
  let isSanitizing = false;
  let scanTimer = null;

  // Quick local hint regex for instant live badge feedback (no network lag per keystroke)
  const QUICK_PATTERNS = [
    /\b(?:sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b/g,
    /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g,
    /(?:\+?880|880|0)1[3-9]\d{8}\b/g,
    /(?:\+?৮৮০|৮৮০|০)১[৩-৯][০-৯]{8}/g,
    /\b(?:\d{10}|\d{13}|\d{17})\b/g,
    /(?:[০-৯]{10}|[০-৯]{13}|[০-৯]{17})/g,
    /(?:\b(?:nid|national\s+id)|(?:এনআইডি))\s*(?:is|no\.?|number|:|-)\s*(?:\d{6,17}|[০-৯]{6,17})/gi,
    /\b(?:\d{4}[- ]?){3}\d{4}\b/g
  ];

  function quickCountSensitive(text) {
    if (!text) return 0;
    let total = 0;
    for (const re of QUICK_PATTERNS) {
      const m = text.match(re);
      if (m) total += m.length;
    }
    return total;
  }

  function findActivePromptElement() {
    const active = document.activeElement;
    if (isPromptElement(active)) return active;

    const selectors = [
      "#prompt-textarea",
      "textarea[name='q']",
      "input[name='q']",
      "textarea[data-id]",
      "div.ProseMirror[contenteditable='true']",
      "rich-textarea div[contenteditable='true']",
      "div[contenteditable='true'][role='textbox']",
      "textarea",
      "input[type='search']",
      "input[type='text']"
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el && isVisible(el)) return el;
    }
    return null;
  }

  function isPromptElement(el) {
    if (!el) return false;
    if (el.tagName === "TEXTAREA") return true;
    if (el.tagName === "INPUT" && ["text", "search", ""].includes((el.type || "").toLowerCase())) return true;
    if (el.isContentEditable) return true;
    return false;
  }

  function isVisible(el) {
    const rect = el.getBoundingClientRect();
    return rect.width > 40 && rect.height > 16;
  }

  function getPromptText(el) {
    if (!el) return "";
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      return el.value || "";
    }
    return el.innerText || el.textContent || "";
  }

  function setPromptText(el, newText) {
    if (!el) return;
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      const ctor = el.tagName === "INPUT" ? window.HTMLInputElement : window.HTMLTextAreaElement;
      const proto = Object.getOwnPropertyDescriptor(ctor.prototype, "value");
      if (proto && proto.set) {
        proto.set.call(el, newText);
      } else {
        el.value = newText;
      }
      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
    } else if (el.isContentEditable) {
      el.focus();
      // Replace content cleanly so React/ProseMirror/Quill editors sync state
      document.execCommand("selectAll", false, null);
      const inserted = document.execCommand("insertText", false, newText);
      if (!inserted) {
        el.innerText = newText;
      }
      el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: newText }));
    }
  }

  // ── Floating UI ────────────────────────────────────────────────────────────
  function createFloatingUI() {
    if (document.getElementById("lpg-floating-bar")) return;

    const bar = document.createElement("div");
    bar.id = "lpg-floating-bar";
    bar.innerHTML = `
      <span class="lpg-dot"></span>
      <span class="lpg-label" id="lpg-status-text">Privacy Gateway: Ready</span>
      <button id="lpg-sanitize-btn" type="button" title="Scan and redact sensitive data now">Sanitize</button>
    `;
    document.body.appendChild(bar);

    const toast = document.createElement("div");
    toast.id = "lpg-toast";
    document.body.appendChild(toast);

    document.getElementById("lpg-sanitize-btn").addEventListener("click", async () => {
      const el = findActivePromptElement();
      if (!el) {
        showToast("Click inside the chat prompt box first.", "warn");
        return;
      }
      await runSanitization(el, true);
    });
  }

  function updateBadge() {
    const bar = document.getElementById("lpg-floating-bar");
    const label = document.getElementById("lpg-status-text");
    if (!bar || !label) return;

    bar.classList.remove("lpg-alert", "lpg-danger", "lpg-off");
    if (!settings.enabled) {
      bar.classList.add("lpg-off");
      label.textContent = "Privacy Gateway: Paused";
      return;
    }

    const modeTag = gatewayOnline ? "DistilBERT" : "Offline Guard";
    if (lastDetectedCount > 0) {
      bar.classList.add("lpg-alert");
      label.textContent = `${lastDetectedCount} PII item${lastDetectedCount > 1 ? "s" : ""} detected`;
    } else if (lastNeuralFlagged) {
      bar.classList.add("lpg-alert");
      label.textContent = `DistilBERT (${Math.round(lastNeuralScore * 100)}%): Sensitive context`;
    } else {
      label.textContent = `Privacy ${modeTag}: Active`;
    }
  }

  let toastTimer = null;
  function showToast(msg, variant = "ok") {
    const toast = document.getElementById("lpg-toast");
    if (!toast) return;
    toast.className = "lpg-show" + (variant === "warn" ? " lpg-warn" : variant === "danger" ? " lpg-danger" : "");
    toast.textContent = msg;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.classList.remove("lpg-show");
    }, 3600);
  }

  async function runSanitization(el, userTriggered = false) {
    if (isSanitizing) return false;
    const raw = getPromptText(el).trim();
    if (!raw) {
      if (userTriggered) showToast("Prompt box is empty.", "warn");
      return false;
    }

    isSanitizing = true;
    try {
      const res = await chrome.runtime.sendMessage({
        type: "SANITIZE_PROMPT",
        prompt: raw,
        sessionId: SESSION_ID,
        countInStats: true
      });

      if (res && res.is_sensitive && res.sanitized_prompt && res.sanitized_prompt !== raw) {
        setPromptText(el, res.sanitized_prompt);
        lastDetectedCount = 0;
        lastNeuralFlagged = false;
        lastConfirmedPrompt = res.sanitized_prompt.trim();
        updateBadge();
        const src = res.source === "gateway" ? "Hybrid DistilBERT+Regex" : "Offline Guard";
        showToast(
          `Redacted ${res.entity_count} PII item${res.entity_count > 1 ? "s" : ""} via ${src} (${res.latency_ms} ms). Press Enter again to send.`,
          "ok"
        );
        return true;
      }

      if (res && res.policy_action === "warn" && res.neural_flagged) {
        lastNeuralFlagged = true;
        lastNeuralScore = res.neural_score || 0;
        lastConfirmedPrompt = raw;
        updateBadge();
        const pct = Math.round(lastNeuralScore * 100);
        showToast(
          `DistilBERT Neural Guard (${pct}%): Contextual personal/identity disclosure detected (${res.latency_ms} ms). Edit or press Enter again to send.`,
          "warn"
        );
        return true;
      }

      if (userTriggered) {
        lastNeuralFlagged = false;
        updateBadge();
        const pct = res && typeof res.neural_score === "number" ? ` (DistilBERT score: ${Math.round(res.neural_score * 100)}%)` : "";
        showToast(`No sensitive PII or contextual disclosure found${pct}.`, "ok");
      }
      return false;
    } catch (_) {
      return false;
    } finally {
      isSanitizing = false;
    }
  }

  // ── Live Typing Monitor (Regex + Debounced Live DistilBERT Check) ──────────
  document.addEventListener("input", (e) => {
    if (!settings.enabled) return;
    const target = e.target;
    if (!isPromptElement(target)) return;
    clearTimeout(scanTimer);
    scanTimer = setTimeout(async () => {
      const txt = getPromptText(target).trim();
      lastDetectedCount = quickCountSensitive(txt);
      if (txt !== lastConfirmedPrompt) {
        lastConfirmedPrompt = "";
      }
      if (!txt) {
        lastNeuralFlagged = false;
        lastNeuralScore = 0;
        updateBadge();
        return;
      }
      if (gatewayOnline && txt.length >= 12) {
        try {
          const probe = await chrome.runtime.sendMessage({
            type: "SANITIZE_PROMPT",
            prompt: txt,
            sessionId: SESSION_ID,
            countInStats: false
          });
          lastNeuralFlagged = Boolean(probe && probe.neural_flagged);
          lastNeuralScore = (probe && typeof probe.neural_score === "number") ? probe.neural_score : 0;
        } catch (_) {
          lastNeuralFlagged = false;
        }
      } else {
        lastNeuralFlagged = false;
      }
      updateBadge();
    }, 350);
  }, true);

  document.addEventListener("keydown", async (e) => {
    if (!settings.enabled || !settings.autoSanitize) return;
    if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;

    const target = e.target;
    if (!isPromptElement(target)) return;

    const text = getPromptText(target).trim();
    if (!text || text === lastConfirmedPrompt) return;

    if (quickCountSensitive(text) > 0 || lastNeuralFlagged) {
      // Intercept raw submission, redact PII or warn on DistilBERT contextual disclosure
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
      await runSanitization(target, false);
    }
  }, true);

  // Also intercept clicks on Send / Submit buttons when PII or DistilBERT disclosure is flagged
  document.addEventListener("click", async (e) => {
    if (!settings.enabled || !settings.autoSanitize) return;
    const btn = e.target && e.target.closest ? e.target.closest("button, [role='button']") : null;
    if (!btn || btn.id === "lpg-sanitize-btn") return;
    const aria = ((btn.getAttribute("aria-label") || "") + " " + (btn.getAttribute("data-testid") || "") + " " + (btn.type || "")).toLowerCase();
    const isSendBtn = /(send|submit|ask|search)/.test(aria);
    if (!isSendBtn) return;

    const promptEl = findActivePromptElement();
    if (!promptEl) return;
    const text = getPromptText(promptEl).trim();
    if (!text || text === lastConfirmedPrompt) return;

    if (quickCountSensitive(text) > 0 || lastNeuralFlagged) {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
      await runSanitization(promptEl, false);
    }
  }, true);

  // ── Egress Guard: EchoLeak 1-Pixel Tracking Image Blocker ──────────────────
  const TRUSTED_IMG_HOSTS = [
    window.location.hostname,
    "oaidalleapiprodscus.blob.core.windows.net",
    "lh3.googleusercontent.com",
    "gstatic.com",
    "chatgpt.com",
    "claude.ai",
    "anthropic.com"
  ];

  function isSuspiciousTrackingImage(img) {
    const src = img.getAttribute("src") || "";
    if (!src.startsWith("http")) return false;
    try {
      const url = new URL(src);
      const isTrusted = TRUSTED_IMG_HOSTS.some((h) => url.hostname === h || url.hostname.endsWith(`.${h}`));
      if (isTrusted) return false;
      // Flag external images with suspicious query-string exfiltration parameters or 1x1 dimensions
      const hasExfilParam = /(?:data|leak|secret|token|pii|prompt|q|exfil|payload)=/i.test(url.search);
      const isTinyPixel = (img.naturalWidth === 1 && img.naturalHeight === 1) || (img.width === 1 && img.height === 1);
      return hasExfilParam || isTinyPixel;
    } catch (_) {
      return false;
    }
  }

  function scanImagesForEchoLeak(root) {
    if (!settings.enabled || !settings.blockEgressImages) return;
    const imgs = root.querySelectorAll ? root.querySelectorAll("img:not([data-lpg-checked])") : [];
    let blockedCount = 0;

    imgs.forEach((img) => {
      img.setAttribute("data-lpg-checked", "1");
      if (isSuspiciousTrackingImage(img)) {
        const badSrc = img.getAttribute("src");
        img.removeAttribute("src");
        img.style.display = "none";
        const banner = document.createElement("span");
        banner.className = "lpg-blocked-img-banner";
        banner.textContent = `[BLOCKED BY PRIVACY GATEWAY: Potential EchoLeak tracking image (${new URL(badSrc).hostname})]`;
        img.parentNode && img.parentNode.insertBefore(banner, img);
        blockedCount += 1;
      }
    });

    if (blockedCount > 0) {
      chrome.runtime.sendMessage({ type: "RECORD_EGRESS_BLOCK", count: blockedCount }).catch(() => {});
      showToast(`Blocked ${blockedCount} suspicious external tracking image(s) (EchoLeak defense).`, "danger");
    }
  }

  const observer = new MutationObserver((mutations) => {
    if (!settings.enabled || !settings.blockEgressImages) return;
    for (const m of mutations) {
      for (const node of m.addedNodes) {
        if (node.nodeType === Node.ELEMENT_NODE) {
          scanImagesForEchoLeak(node);
        }
      }
    }
  });

  // ── Bootstrap ──────────────────────────────────────────────────────────────
  async function init() {
    createFloatingUI();
    try {
      const state = await chrome.runtime.sendMessage({ type: "GET_STATE" });
      if (state && state.settings) settings = { ...settings, ...state.settings };
      const health = await chrome.runtime.sendMessage({ type: "CHECK_HEALTH" });
      gatewayOnline = Boolean(health && health.online);
    } catch (_) {
      gatewayOnline = false;
    }
    updateBadge();
    observer.observe(document.body, { childList: true, subtree: true });
    scanImagesForEchoLeak(document.body);
  }

  chrome.storage.onChanged.addListener((changes) => {
    if (changes.settings && changes.settings.newValue) {
      settings = { ...settings, ...changes.settings.newValue };
      updateBadge();
    }
  });

  init();
})();
