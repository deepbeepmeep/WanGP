// Copyright (c) 2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Translates the rendered page, so the English source strings stay untouched.
// Locales register themselves in window.wangpLocales; anything without an entry stays in English.
(() => {
  const STORAGE_KEY = "wangp-manager-language";
  // Console output, paths and text fetched from GitHub are data, not interface text.
  const SKIP = "pre,code,textarea,script,style,.path,.commit-message,.release-notes li";
  const ATTRIBUTES = ["title", "aria-label", "placeholder"];
  const locales = window.wangpLocales ?? {};
  const languages = [["en", "English"], ...Object.entries(locales).map(([code, locale]) => [code, locale.name])];

  let language = "en";
  try { language = localStorage.getItem(STORAGE_KEY) || language; } catch {}

  function translate(source) {
    const {text, patterns} = locales[language];
    const key = source.trim().replace(/\s+/g, " ");
    let result = Object.hasOwn(text, key) ? text[key] : null;
    if (result === null) {
      const match = patterns.find(([pattern]) => pattern.test(key));
      if (match) result = key.replace(...match);
    }
    // Keep the surrounding spaces of the original.
    return result === null ? source : source.match(/^\s*/)[0] + result + source.match(/\s*$/)[0];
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
      node.childNodes.forEach(apply);
    }
  }

  new MutationObserver(records => {
    if (!locales[language]) return;
    for (const {type, target, addedNodes} of records) {
      if (type === "childList") addedNodes.forEach(apply);
      else apply(target);
    }
  }).observe(document.documentElement, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRIBUTES});

  document.documentElement.lang = language;

  window.wangpI18n = {
    select: () => '<div class="language-picker"><label for="language">Language</label><select id="language">' +
      languages.map(([code, name]) => '<option value="' + code + '"' + (code === language ? " selected" : "") + ">" + name + "</option>").join("") +
      "</select></div>",
    // The caller re-renders afterwards, which rebuilds the page from the English source.
    set(code) {
      language = document.documentElement.lang = code;
      try { localStorage.setItem(STORAGE_KEY, code); } catch {}
    },
  };
})();
