# LLM Privacy Gateway — Chrome Extension (Manifest V3)

Protects users in real time on **ChatGPT**, **Claude**, **Gemini**, **Copilot**, **Perplexity**, **DeepSeek**, and **Poe** by routing prompts through your self-hosted FastAPI Privacy Gateway (with an automatic offline multilingual fallback if the local server is stopped).

## Features
- **Live Multilingual Detection (EN / BN / Banglish):** Flags BD mobile numbers (English & Bangla digits), 10/13/17-digit NIDs, emails, API keys (`sk-proj-...`, `ghp_...`, `AKIA...`), credit cards, and IPs as you type.
- **Auto-Sanitize on Enter:** Intercepts raw sensitive prompts before submission and replaces PII with vault tokens (`[PHONE_NUMBER_1]`, `[NID_1]`, `[API_KEY_1]`).
- **EchoLeak Egress Guard:** Scans rendered LLM responses for suspicious 1x1 tracking pixels or external images carrying query-string exfiltration parameters and blocks them inline.
- **Popup Sandbox & Stats:** Test redaction on any text, monitor live Gateway health, or point to a self-hosted LAN/Docker gateway URL.

## Install in Chrome (30 Seconds)
1. Start the local Privacy Gateway (optional — offline fallback works even without it):
   ```bash
   ./start_demo.sh
   ```
2. Open Chrome and navigate to `chrome://extensions/`.
3. Enable **Developer mode** (top-right toggle).
4. Click **Load unpacked** and select this `chrome_extension/` folder.
5. Open `https://chatgpt.com` or `https://gemini.google.com` and type a test prompt like:
   `Amar phone 01711223344, NID ১৯৯৫১২৩৪৫৬, key sk-proj-abc1234567890XYZ`
   Press **Enter** — the extension redacts it in `<1 ms` before anything leaves your browser.
