// Settings > OpenRouter API key: save, view (masked) and remove the OpenRouter API key
// used by the OpenRouter Image / Video (my key) nodes.
// The key is stored server-side in a private file (chmod 600). The browser never
// receives it back, only a masked form like "sk-or-v1-a2b…17f".
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const PATH = "/openrouter_byok/key";

// Styles built on ComfyUI's own design tokens (same as its Button/Input components),
// so the panel follows the active theme.
const STYLE_ID = "openrouter-byok-style";
function injectStyle() {
  if (document.getElementById(STYLE_ID)) return;
  const css = `
.orbyok { display:flex; flex-direction:column; gap:8px; align-items:stretch; width:min(440px, 100%);
  font-family: var(--font-inter, Inter, system-ui, sans-serif); color: var(--foreground, #fff); }
.orbyok-row { display:flex; align-items:center; gap:8px; }
.orbyok-current { justify-content:space-between; min-height:32px; }
.orbyok-key { display:inline-flex; align-items:center; gap:8px; min-width:0; }
.orbyok-chip { font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, monospace); font-size:0.75rem;
  padding:4px 8px; border-radius:0.375rem; background: var(--secondary, #2b2b2c); color: var(--foreground, #fff);
  white-space:nowrap; }
.orbyok-chip.is-empty { color: var(--muted-foreground, #a1a1aa); font-family: inherit; }
.orbyok-state { font-size:0.75rem; color: var(--muted-foreground, #a1a1aa); display:inline-flex; align-items:center;
  gap:6px; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.orbyok-dot { width:6px; height:6px; border-radius:9999px; background: currentColor; flex:none; }
.orbyok-state.is-ok .orbyok-dot { color: var(--color-success, #00cd72); }
.orbyok-state.is-bad { color: var(--destructive, #e5484d); }
.orbyok-input { flex:1; min-width:0; height:32px; padding:0 12px; border:none; outline:none; border-radius:0.5rem;
  background: var(--secondary, #2b2b2c); color: var(--foreground, #fff); font: inherit; font-size:0.875rem;
  transition: box-shadow .15s, background-color .15s; }
.orbyok-input::placeholder { color: var(--muted-foreground, #a1a1aa); }
.orbyok-input:hover { background: var(--accent, #3a3a3c); }
.orbyok-input:focus-visible { box-shadow: 0 0 0 1px var(--ring, #a1a1aa); }
.orbyok-btn { position:relative; display:inline-flex; align-items:center; justify-content:center; gap:6px; height:32px;
  padding:0 12px; border:none; border-radius:0.5rem; cursor:pointer; font: inherit; font-size:0.75rem; font-weight:500;
  white-space:nowrap; transition: background-color .15s, opacity .15s, color .15s; }
.orbyok-btn:focus-visible { outline:none; box-shadow: 0 0 0 1px var(--ring, #a1a1aa); }
.orbyok-btn:disabled { opacity:.5; pointer-events:none; }
.orbyok-btn.is-primary { background: var(--primary, #0b8ce9); color: var(--foreground, #fff); }
.orbyok-btn.is-primary:hover { background: color-mix(in srgb, var(--primary, #0b8ce9) 90%, transparent); }
.orbyok-btn.is-destructive-text { background: transparent; color: var(--destructive, #e5484d); padding:0 8px; }
.orbyok-btn.is-destructive-text:hover { background: color-mix(in srgb, var(--destructive, #e5484d) 10%, transparent); }
.orbyok-hint { font-size:0.75rem; color: var(--muted-foreground, #a1a1aa); }
.orbyok-hint.is-bad { color: var(--destructive, #e5484d); }
`;
  document.head.append(Object.assign(document.createElement("style"), { id: STYLE_ID, textContent: css }));
}

function toast(severity, summary, detail) {
  const t = app.extensionManager?.toast;
  if (t?.add) t.add({ severity, summary, detail, life: 5000 });
}

async function call(method, body) {
  const res = await api.fetchApi(method === "GET" ? `${PATH}?check=1` : PATH, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  let data = {};
  try {
    data = await res.json();
  } catch {}
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function usageText(check) {
  if (!check || !check.valid) return "";
  const parts = [];
  if (typeof check.usage_usd === "number") parts.push(`$${check.usage_usd.toFixed(2)} used`);
  if (typeof check.limit_remaining_usd === "number") parts.push(`$${check.limit_remaining_usd.toFixed(2)} left`);
  return parts.length ? ` (${parts.join(", ")})` : "";
}

function el(tag, className = "", props = {}) {
  const node = Object.assign(document.createElement(tag), props);
  if (className) node.className = className;
  return node;
}

function renderKeyManager() {
  injectStyle();
  const root = el("div", "orbyok");

  const current = el("div", "orbyok-row orbyok-current");
  const keyWrap = el("div", "orbyok-key");
  const chip = el("code", "orbyok-chip");
  const state = el("span", "orbyok-state");
  keyWrap.append(chip, state);
  const remove = el("button", "orbyok-btn is-destructive-text", { type: "button", title: "Remove the saved key" });
  remove.append(el("i", "pi pi-trash"), document.createTextNode("Remove"));
  current.append(keyWrap, remove);

  const row = el("div", "orbyok-row");
  const input = el("input", "orbyok-input", {
    type: "password", placeholder: "Paste a new key (sk-or-v1-…)", autocomplete: "off", spellcheck: false,
  });
  const save = el("button", "orbyok-btn is-primary", { type: "button", textContent: "Save" });
  row.append(input, save);

  const hint = el("div", "orbyok-hint");

  function setState(text, kind) {
    state.className = "orbyok-state" + (kind === "ok" ? " is-ok" : kind === "bad" ? " is-bad" : "");
    state.replaceChildren();
    if (!text) return;
    if (kind) state.append(el("span", "orbyok-dot"));
    state.append(document.createTextNode(text));
    state.title = text;
  }

  function busy(on) {
    for (const b of [save, remove, input]) b.disabled = on;
  }

  function show(info) {
    const saved = info.saved;
    chip.textContent = saved ? info.saved_masked : "No key saved";
    chip.classList.toggle("is-empty", !saved);
    remove.style.display = saved ? "" : "none";
    const check = info.check;
    if (!info.configured || !check) setState("", null);
    else if (check.valid) setState(`Works${usageText(check)}`, "ok");
    else setState(check.error || "Doesn't work", "bad");
    hint.classList.remove("is-bad");
    hint.textContent = info.source === "env"
      ? `The OPENROUTER_API_KEY environment variable (${info.masked}) is used instead of the saved key.`
      : "Stored privately on this computer, never in workflows or output files.";
    save.textContent = saved ? "Replace" : "Save";
  }

  async function refresh() {
    setState("Checking…", null);
    try {
      show(await call("GET"));
    } catch (e) {
      setState(e.message, "bad");
    }
  }

  async function doSave() {
    const key = input.value.trim();
    if (!key) {
      input.focus();
      return;
    }
    busy(true);
    setState("Checking with OpenRouter…", null);
    try {
      const info = await call("POST", { key });
      input.value = "";
      show(info);
      toast("success", "OpenRouter key saved", `${info.saved_masked} works${usageText(info.check)}.`);
    } catch (e) {
      setState("", null);
      hint.textContent = `Not saved: ${e.message}`;
      hint.classList.add("is-bad");
      toast("error", "OpenRouter key not saved", e.message);
      refresh();
    } finally {
      busy(false);
    }
  }

  async function doRemove() {
    if (!window.confirm("Remove the saved OpenRouter API key from this computer?")) return;
    busy(true);
    try {
      const info = await call("DELETE");
      show(info);
      toast("info", "OpenRouter key removed",
        info.configured ? "The OPENROUTER_API_KEY environment variable is still set and will be used."
                        : "The OpenRouter nodes won't run until you save a key.");
    } catch (e) {
      toast("error", "Couldn't remove the key", e.message);
    } finally {
      busy(false);
    }
  }

  save.onclick = doSave;
  remove.onclick = doRemove;
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") doSave();
  });

  root.append(current, row, hint);
  refresh();
  return root;
}


// ---- prices next to model names in the node dropdowns -------------------------
// The stored value stays the plain model id (so saved workflows never break when a
// price changes); only the label shown in the dropdown gets the price.
const NODE_KINDS = { OpenRouterVideoBYOK: "video", OpenRouterImageBYOK: "image", OpenRouterVoiceBYOK: "voice" };
let pricesPromise = null;

function loadPrices() {
  if (!pricesPromise) {
    pricesPromise = api
      .fetchApi("/openrouter_byok/prices")
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null)
      .then((data) => {
        if (!data) pricesPromise = null; // retry next time
        return data || {};
      });
  }
  return pricesPromise;
}

async function addPriceLabels(node) {
  const kind = NODE_KINDS[node?.comfyClass];
  if (!kind) return;
  const widget = node.widgets?.find((w) => w.name === "model");
  if (!widget) return;
  const prices = (await loadPrices())[kind] || {};
  widget.options = widget.options || {};
  widget.options.getOptionLabel = (value) => {
    const price = prices[value];
    return price ? `${value}   ·   ${price}` : value;
  };
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "OpenRouterBYOK.Settings",
  setup() {
    loadPrices();
  },
  nodeCreated(node) {
    addPriceLabels(node);
  },
  settings: [
    {
      id: "OpenRouterBYOK.Key",
      category: ["OpenRouter API key", "OpenRouter", "Key"],
      name: "API key",
      tooltip: "Used by the OpenRouter Image / Video (my key) nodes. Get a key at openrouter.ai/keys.",
      type: renderKeyManager,
      defaultValue: "",
    },
  ],
});
