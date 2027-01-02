// Copyright (c) 2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Translates the rendered page, so WanGP's own code stays untouched. Anything without an entry stays in English.
(() => {
  const STORAGE_KEY = "wangp-language";
  // What the user typed or generated is data, not interface text.
  const SKIP = "textarea,pre,code,.cm-editor,.message,script,style";
  // aria-label is left alone: WanGP's own scripts read it.
  const ATTRIBUTES = ["title", "placeholder"];
  const {text, patterns, css} = window.wangpPtBr;

  let language = "pt-BR";
  try { language = localStorage.getItem(STORAGE_KEY) || language; } catch {}

  function translate(source) {
    const key = source.trim().replace(/\s+/g, " ");
    let result = Object.hasOwn(text, key) ? text[key] : null;
    if (result === null) {
      const match = patterns.find(([pattern]) => pattern.test(key));
      if (match) result = key.replace(...match);
    }
    return result === null ? source : source.match(/^\s*/)[0] + result + source.match(/\s*$/)[0];
  }

  // A dropdown shows its choice as the value of an input, which no observer sees: translate it as WanGP writes it.
  // The chosen value itself is kept by Gradio, not read back from this text.
  const nativeValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
  function translateDropdown(input) {
    Object.defineProperty(input, "value", {configurable: true, get: nativeValue.get,
      set(value) { nativeValue.set.call(this, translate(String(value))); }});
    input.value = input.value;
  }

  function apply(node) {
    if (node.nodeType === Node.TEXT_NODE) {
      if (node.parentElement?.closest(SKIP)) return;
      const next = translate(node.data);
      if (next !== node.data) node.data = next;
    } else if (node.nodeType === Node.ELEMENT_NODE) {
      for (const name of ATTRIBUTES) {
        const value = node.getAttribute(name);
        if (value === null) continue;
        const next = translate(value);
        if (next !== value) node.setAttribute(name, next);
      }
      // The status line wraps each word in its own element: translate the sentence as a whole.
      if (node.matches(".progress-model")) {
        const next = translate(node.textContent);
        if (next !== node.textContent) node.textContent = next;
      }
      if (node.matches("input[role=listbox]")) translateDropdown(node);
      node.childNodes.forEach(apply);
    }
  }

  // Reloading is the simplest way back to the English source.
  const picker = document.createElement("select");
  picker.setAttribute("aria-label", "Language / Idioma");
  picker.style.cssText = "position:fixed;top:8px;right:12px;z-index:1000;width:auto;padding:4px 8px;border-radius:6px;" +
    "border:1px solid var(--border-color-primary);background:var(--background-fill-secondary);color:var(--body-text-color);font-size:12px";
  picker.append(new Option("English", "en"), new Option("Português (PT-BR)", "pt-BR"));
  picker.value = language;
  picker.addEventListener("change", () => {
    try { localStorage.setItem(STORAGE_KEY, picker.value); } catch {}
    location.reload();
  });
  document.body.append(picker);

  if (language !== "pt-BR") return;
  document.documentElement.lang = language;
  document.head.append(Object.assign(document.createElement("style"), {textContent: css}));
  new MutationObserver(records => {
    for (const {type, target, addedNodes} of records) {
      if (type === "childList") addedNodes.forEach(apply);
      else apply(target);
    }
  }).observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRIBUTES});
  apply(document.body);
})();
