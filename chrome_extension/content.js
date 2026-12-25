// LLM Privacy Gateway — Content Script for Web LLM Interfaces
// Supports ChatGPT, Claude, Gemini, Google AI, Copilot, Perplexity, DeepSeek, Poe, Grok, Qwen.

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
  let allowNextSubmitOnce = false;
  let lastFocusedPromptEl = null;
  let isSanitizing = false;
  let scanTimer = null;

  // Quick local hint regex for instant live badge feedback (no network lag per keystroke)
  const QUICK_PATTERNS = [
    /\b(?:sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b/g,
    /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g,
    /(?:\+?880|880|\+?0)1[3-9]\d{2}[-\s]?\d{6}\b/g,
    /(?:\+?৮৮০|৮৮০|\+?০)১[৩-৯][০-৯]{2}[-\s]?[০-৯]{6}/g,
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

  function isPromptElement(el) {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return false;
    if (el.closest && (el.closest("#lpg-floating-bar") || el.closest("#lpg-toast"))) return false;
    if (el.tagName === "TEXTAREA") return true;
    if (el.tagName === "INPUT" && ["text", "search", ""].includes((el.type || "").toLowerCase())) return true;
    if (el.isContentEditable) return true;
    return false;
  }

  function isVisible(el) {
    if (!el || !el.isConnected) return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 40 && rect.height > 16;
  }

  function findActivePromptElement() {
    if (lastFocusedPromptEl && isVisible(lastFocusedPromptEl) && isPromptElement(lastFocusedPromptEl)) {
      return lastFocusedPromptEl;
    }
    const active = document.activeElement;
    if (isPromptElement(active) && isVisible(active)) return active;

    const selectors = [
      "#prompt-textarea",
      "div.ProseMirror[contenteditable='true']",
      "rich-textarea div[contenteditable='true']",
      "div[contenteditable='true'][role='textbox']",
      "textarea[name='q']",
      "textarea[data-id]",
      "textarea",
      "input[name='q']",
      "input[type='search']",
      "input[type='text']"
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el && isVisible(el)) return el;
    }
    return null;
  }

  function getPromptText(el) {
    if (!el) return "";
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      return el.value || "";
    }
    return (el.innerText || el.textContent || "").replace(/\u200B/g, "");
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
      return;
    }

    if (el.isContentEditable) {
      el.focus();
      const sel = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(el);
      sel.removeAllRanges();
      sel.addRange(range);

      // 1. Try execCommand insertText (works well on Chrome standard contenteditable)
      let ok = false;
      try {
        ok = document.execCommand("insertText", false, newText);
      } catch (_) {
        ok = false;
      }

      // 2. If ProseMirror/Quill ignored execCommand, try synthetic ClipboardEvent paste
      if (!ok || getPromptText(el).trim() !== newText.trim()) {
        try {
          range.selectNodeContents(el);
          sel.removeAllRanges();
          sel.addRange(range);
          const dt = new DataTransfer();
          dt.setData("text/plain", newText);
          const pasteEvt = new ClipboardEvent("paste", {
            bubbles: true,
            cancelable: true,
            clipboardData: dt
          });
          el.dispatchEvent(pasteEvt);
        } catch (_) {}
      }

      // 3. Final fallback: directly update ProseMirror paragraph node + notify React
      if (getPromptText(el).trim() !== newText.trim()) {
        el.innerHTML = "";
        const lines = newText.split(/\n/);
        for (const line of lines) {
          const p = document.createElement("p");
          p.textContent = line;
          el.appendChild(p);
        }
        el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: newText }));
      }
    }
  }

  function findSendButton() {
    const selectors = [
      "button[data-testid='send-button']",
      "button[aria-label*='Send' i]",
      "button[aria-label*='Submit' i]",
      "fieldset button[type='button']:last-of-type",
      "button[type='submit']"
    ];
    for (const sel of selectors) {
      const btn = document.querySelector(sel);
      if (btn && isVisible(btn) && !btn.disabled && btn.id !== "lpg-sanitize-btn") {
        return btn;
      }
    }
    return null;
  }

  function isLikelySendButton(btn) {
    if (!btn || btn.id === "lpg-sanitize-btn" || btn.closest("#lpg-toast") || btn.closest("#lpg-floating-bar")) {
      return false;
    }
    const labelStr = (
      (btn.getAttribute("aria-label") || "") + " " +
      (btn.getAttribute("data-testid") || "") + " " +
      (btn.getAttribute("title") || "") + " " +
      (btn.type || "")
    ).toLowerCase();
    if (/(attach|upload|mic|voice|dictat|record|model|menu|plus|toggle|search|tool|think|stop)/.test(labelStr)) {
      return false;
    }
    if (/(send|submit|ask)/.test(labelStr)) {
      return true;
    }
    // Claude / Gemini / React composer submit buttons often sit inside fieldset/form with only an SVG arrow icon
    const composer = btn.closest("fieldset, form, [data-testid*='composer']");
    if (composer && btn.querySelector("svg") && !(btn.textContent || "").trim()) {
      return true;
    }
    return false;
  }

  function triggerNativeSubmit(el, confirmedText) {
    if (!el) return;
    lastConfirmedPrompt = (confirmedText !== undefined ? confirmedText : getPromptText(el)).trim();
    allowNextSubmitOnce = true;
    const btn = findSendButton();
    if (btn) {
      btn.click();
      setTimeout(() => { allowNextSubmitOnce = false; }, 400);
      return;
    }
    el.dispatchEvent(new KeyboardEvent("keydown", {
      key: "Enter",
      code: "Enter",
      keyCode: 13,
      which: 13,
      bubbles: true,
      cancelable: true
    }));
    setTimeout(() => { allowNextSubmitOnce = false; }, 400);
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

    const sanitizeBtn = document.getElementById("lpg-sanitize-btn");
    // Prevent button focus from stealing active prompt context
    sanitizeBtn.addEventListener("mousedown", (e) => e.preventDefault());
    sanitizeBtn.addEventListener("click", async () => {
      const el = findActivePromptElement();
      if (!el) {
        showToast("Click inside the chat prompt box first.", "warn");
        return;
      }
      await runSanitization(el, true, false, true);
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
  function showToast(msg, variant = "ok", options = {}) {
    const toast = document.getElementById("lpg-toast");
    if (!toast) return;
    toast.className = "lpg-show" + (variant === "warn" ? " lpg-warn" : variant === "danger" ? " lpg-danger" : "");
    toast.innerHTML = "";

    const msgDiv = document.createElement("div");
    msgDiv.textContent = msg;
    toast.appendChild(msgDiv);

    if (options.actions && options.actions.length > 0) {
      const row = document.createElement("div");
      row.className = "lpg-toast-actions";
      for (const act of options.actions) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `lpg-toast-btn ${act.kind || ""}`.trim();
        b.textContent = act.label;
        b.addEventListener("mousedown", (e) => e.preventDefault());
        b.addEventListener("click", () => {
          toast.classList.remove("lpg-show");
          act.onClick();
        });
        row.appendChild(b);
      }
      toast.appendChild(row);
    }

    clearTimeout(toastTimer);
    if (!options.sticky) {
      toastTimer = setTimeout(() => {
        toast.classList.remove("lpg-show");
      }, options.durationMs || 4800);
    } else {
      toastTimer = setTimeout(() => {
        toast.classList.remove("lpg-show");
      }, 9000);
    }
  }

  async function runSanitization(el, userTriggered = false, submitAfterIfSafe = false, redactContextual = false) {
    if (isSanitizing) return false;
    const raw = getPromptText(el).trim();
    if (!raw) {
      if (userTriggered) showToast("Prompt box is empty.", "warn");
      return false;
    }

    isSanitizing = true;
    const btn = document.getElementById("lpg-sanitize-btn");
    if (btn) btn.disabled = true;

    try {
      const res = await chrome.runtime.sendMessage({
        type: "SANITIZE_PROMPT",
        prompt: raw,
        sessionId: SESSION_ID,
        countInStats: true,
        blockInjections: true,
        redactContextual: redactContextual
      });

      if (res && res.source === "gateway") {
        gatewayOnline = true;
      }

      // Case 0: Hard Block on Prompt Injection / Exfiltration Vector
      if (res && res.policy_action === "block") {
        setPromptText(el, "");
        lastDetectedCount = 0;
        lastNeuralFlagged = false;
        lastConfirmedPrompt = "";
        updateBadge();
        showToast(
          `BLOCKED (${res.latency_ms} ms): Prompt injection or external exfiltration instruction detected and cleared before reaching the LLM.`,
          "danger",
          { sticky: true }
        );
        return true;
      }

      // Case 1: Structured PII or Contextual Sensitive Phrases rewritten cleanly inline
      if (res && res.is_sensitive && res.sanitized_prompt && res.sanitized_prompt !== raw) {
        setPromptText(el, res.sanitized_prompt);
        const maskedNow = getPromptText(el).trim();
        lastDetectedCount = 0;
        lastNeuralFlagged = false;
        lastConfirmedPrompt = maskedNow;
        updateBadge();

        const src = res.source === "gateway" ? "Hybrid DistilBERT+Regex" : "Offline Guard";
        const reasonTag = res.entity_count > 0
          ? `${res.entity_count} PII item${res.entity_count > 1 ? "s" : ""}`
          : "sensitive contextual phrases";
        showToast(
          `Sanitized ${reasonTag} via ${src} (${res.latency_ms} ms). Click Send Safe Prompt or press Enter to submit.`,
          "ok",
          {
            sticky: true,
            actions: [
              {
                label: "Send Safe Prompt",
                kind: "primary",
                onClick: () => triggerNativeSubmit(el, maskedNow)
              }
            ]
          }
        );
        return true;
      }

      // Case 2: DistilBERT flagged contextual personal/medical/family disclosure (stop send until Mask or Send Anyway)
      if (res && res.policy_action === "warn" && res.neural_flagged) {
        lastNeuralFlagged = true;
        lastNeuralScore = res.neural_score || 0;
        updateBadge();
        const pct = Math.round(lastNeuralScore * 100);
        showToast(
          `DistilBERT Neural Guard (${pct}%): Sensitive personal/contextual disclosure blocked from auto-sending (${res.latency_ms} ms).`,
          "warn",
          {
            sticky: true,
            actions: [
              {
                label: "Mask Phrases",
                kind: "primary",
                onClick: () => runSanitization(el, true, false, true)
              },
              {
                label: "Send Anyway",
                kind: "",
                onClick: () => triggerNativeSubmit(el, raw)
              },
              {
                label: "Clear",
                kind: "danger",
                onClick: () => {
                  setPromptText(el, "");
                  lastNeuralFlagged = false;
                  lastDetectedCount = 0;
                  lastConfirmedPrompt = "";
                  updateBadge();
                }
              }
            ]
          }
        );
        return true;
      }

      // Case 3: Benign / Clean
      lastNeuralFlagged = false;
      updateBadge();
      if (submitAfterIfSafe) {
        triggerNativeSubmit(el, raw);
        return false;
      }
      if (userTriggered) {
        const pct = res && typeof res.neural_score === "number" ? ` (DistilBERT score: ${Math.round(res.neural_score * 100)}%)` : "";
        showToast(`Clean prompt — no sensitive PII or disclosure found${pct}.`, "ok");
      }
      return false;
    } catch (_) {
      return false;
    } finally {
      isSanitizing = false;
      if (btn) btn.disabled = false;
    }
  }

  async function probeTarget(target) {
    lastFocusedPromptEl = target;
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
    if (txt.length >= 12) {
      try {
        const probe = await chrome.runtime.sendMessage({
          type: "SANITIZE_PROMPT",
          prompt: txt,
          sessionId: SESSION_ID,
          countInStats: false
        });
        if (probe && probe.source === "gateway") {
          gatewayOnline = true;
        } else if (probe && probe.source === "offline_fallback") {
          gatewayOnline = false;
        }
        lastNeuralFlagged = Boolean(probe && probe.neural_flagged);
        lastNeuralScore = (probe && typeof probe.neural_score === "number") ? probe.neural_score : 0;
      } catch (_) {
        lastNeuralFlagged = false;
      }
    } else {
      lastNeuralFlagged = false;
    }
    updateBadge();
  }

  // Track which prompt editor the user is interacting with
  document.addEventListener("focusin", (e) => {
    if (isPromptElement(e.target)) {
      lastFocusedPromptEl = e.target;
    }
  }, true);

  // ── Live Typing & Paste Monitor (Regex + Debounced Live DistilBERT Check) ──
  document.addEventListener("input", (e) => {
    if (!settings.enabled) return;
    if (!isPromptElement(e.target)) return;
    lastFocusedPromptEl = e.target;
    clearTimeout(scanTimer);
    scanTimer = setTimeout(() => probeTarget(e.target), 180);
  }, true);

  document.addEventListener("paste", (e) => {
    if (!settings.enabled) return;
    if (!isPromptElement(e.target)) return;
    lastFocusedPromptEl = e.target;
    clearTimeout(scanTimer);
    scanTimer = setTimeout(() => probeTarget(e.target), 50);
  }, true);

  window.addEventListener("keydown", async (e) => {
    if (!settings.enabled || !settings.autoSanitize) return;
    if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;

    const target = isPromptElement(e.target) ? e.target : findActivePromptElement();
    if (!target) return;
    lastFocusedPromptEl = target;

    const text = getPromptText(target).trim();
    if (!text) return;
    if (allowNextSubmitOnce && text === lastConfirmedPrompt) {
      allowNextSubmitOnce = false;
      return;
    }
    if (text === lastConfirmedPrompt && !lastNeuralFlagged && quickCountSensitive(text) === 0) {
      return;
    }

    if (quickCountSensitive(text) > 0 || lastNeuralFlagged || (gatewayOnline && text.length >= 12)) {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
      await runSanitization(target, false, true, false);
    }
  }, true);

  // Block ProseMirror/Claude paragraph-enter submission during pending check
  window.addEventListener("beforeinput", (e) => {
    if (!settings.enabled || !settings.autoSanitize) return;
    if (e.inputType !== "insertParagraph") return;
    const target = isPromptElement(e.target) ? e.target : findActivePromptElement();
    if (!target) return;
    const text = getPromptText(target).trim();
    if (!text || (allowNextSubmitOnce && text === lastConfirmedPrompt)) return;
    if (quickCountSensitive(text) > 0 || lastNeuralFlagged || (gatewayOnline && text.length >= 12)) {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
    }
  }, true);

  // Intercept Send / Submit button clicks on window capture (runs before Claude & ChatGPT listeners)
  window.addEventListener("click", async (e) => {
    if (!settings.enabled || !settings.autoSanitize) return;
    const btn = e.target && e.target.closest ? e.target.closest("button, [role='button']") : null;
    if (!isLikelySendButton(btn)) return;

    const promptEl = findActivePromptElement();
    if (!promptEl) return;
    const text = getPromptText(promptEl).trim();
    if (!text) return;
    if (allowNextSubmitOnce && text === lastConfirmedPrompt) {
      allowNextSubmitOnce = false;
      return;
    }
    if (text === lastConfirmedPrompt && !lastNeuralFlagged && quickCountSensitive(text) === 0) {
      return;
    }

    if (quickCountSensitive(text) > 0 || lastNeuralFlagged || (gatewayOnline && text.length >= 12)) {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
      await runSanitization(promptEl, false, true, false);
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
  async function refreshHealth() {
    try {
      const health = await chrome.runtime.sendMessage({ type: "CHECK_HEALTH" });
      gatewayOnline = Boolean(health && health.online);
    } catch (_) {
      gatewayOnline = false;
    }
    updateBadge();
  }

  async function init() {
    createFloatingUI();
    try {
      const state = await chrome.runtime.sendMessage({ type: "GET_STATE" });
      if (state && state.settings) settings = { ...settings, ...state.settings };
    } catch (_) {}
    await refreshHealth();
    setInterval(refreshHealth, 12000);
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
