/* Display-language support for index.html. Presentation only: nothing here changes
   what is sent to, or calculated by, the server.

   Each language is a file, i18n/<code>.js, mapping "English text" to its
   translation. It is downloaded only when chosen. English is the key, so a missing
   entry simply shows in English. To add a language: add its file, list it in
   LANGUAGES below and in LANGUAGE_CODES in cropmosaic/__init__.py. */
(() => {
  "use strict";
  // Western digits everywhere, matching the numbers farmers type in.
  const language_ = (code, name) => ({ code, name, locale: [`${code}-IN-u-nu-latn`, "en-IN"] });
  const LANGUAGES = [
    { code: "en", name: "English", locale: undefined },
    language_("hi", "हिन्दी"), language_("mr", "मराठी"), language_("kn", "ಕನ್ನಡ"),
    language_("te", "తెలుగు"), language_("ta", "தமிழ்"), language_("ml", "മലയാളം"),
    language_("gu", "ગુજરાતી"), language_("pa", "ਪੰਜਾਬੀ"), language_("bn", "বাংলা"),
    language_("or", "ଓଡ଼ିଆ"), language_("as", "অসমীয়া")
  ];
  const tables = {};

  // Server messages with numbers in them: [pattern, dictionary key, names of the groups].
  const SERVER_PATTERNS = [
    [/^(.+?) = (\S+) is outside the range the model learned from \((\S+) to (\S+)\)\. Treat the yields with caution\.$/,
      "{field} = {value} is outside the range the model learned from ({low} to {high}). Treat the yields with caution.", ["field", "value", "low", "high"]],
    [/^Rainfall must be the total for a year\. (\S+) mm is very low for that; check it is not a monthly figure\.$/,
      "Rainfall must be the total for a year. {value} mm is very low for that; check it is not a monthly figure.", ["value"]],
    [/^Must be between (\S+) and (\S+)\.$/, "Must be between {low} and {high}.", ["low", "high"]],
    [/^Must be text of at most (\d+) characters\.$/, "Must be text of at most {max} characters.", ["max"]],
    [/^Use (\d+) to (\d+) characters\.$/, "Use {low} to {high} characters.", ["low", "high"]]
  ];
  // API field names, shown in front of validation errors.
  const FIELDS = {
    "conditions.fertilizer_n_kg_per_ha": "Fertilizer N applied",
    "conditions.fertilizer_p2o5_kg_per_ha": "Fertilizer P₂O₅ applied",
    "conditions.fertilizer_k2o_kg_per_ha": "Fertilizer K₂O applied",
    "conditions.mean_annual_temperature_c": "Mean annual temperature",
    "conditions.mean_annual_humidity_pct": "Mean annual humidity",
    "conditions.annual_rainfall_mm": "Rainfall",
    "conditions.soil_ph": "Soil pH",
    "resources.area_ha": "Total land area",
    "resources.water_m3": "Available water",
    "resources.budget_inr": "Available budget",
    "name": "Farm name", "state": "State", "district": "District",
    "email": "Email", "password": "Password"
  };

  const STORE_KEY = "cropmosaic.language";
  const find = code => LANGUAGES.find(item => item.code === code);
  function preferredLanguage() {
    try {
      const saved = localStorage.getItem(STORE_KEY);
      if (find(saved)) return saved;
    } catch (error) { console.warn(error); }
    const wanted = (navigator.languages || [navigator.language || "en"]).map(tag => tag.slice(0, 2).toLowerCase());
    return wanted.find(find) || "en";
  }
  let language = "en"; // until the chosen language's file has arrived
  const has = key => Object.prototype.hasOwnProperty.call(tables[language] || {}, key);

  function t(key, params) {
    let text = has(key) ? tables[language][key] : key;
    for (const [name, value] of Object.entries(params || {})) text = text.split(`{${name}}`).join(String(value));
    return text;
  }
  // A message from the server. Anything not recognised is shown as it arrived.
  function server(message) {
    const text = String(message == null ? "" : message);
    if (language === "en" || has(text)) return t(text);
    for (const [pattern, key, names] of SERVER_PATTERNS) {
      const match = pattern.exec(text);
      if (match) return t(key, Object.fromEntries(names.map((name, i) => [name, match[i + 1]])));
    }
    return text;
  }
  const field = name => language !== "en" && FIELDS[name] ? t(FIELDS[name]) : name;

  // Static markup: remember the English once, then swap it on every language change.
  const ATTRIBUTES = ["aria-label", "placeholder"];
  const originals = new WeakMap();
  const nodes = new Set();
  function translateNode(node) {
    const saved = originals.get(node);
    if (node.nodeType === Node.TEXT_NODE) {
      const next = saved.before + t(saved.key) + saved.after;
      if (node.nodeValue !== next) node.nodeValue = next;
    } else {
      for (const [name, value] of Object.entries(saved)) node.setAttribute(name, t(value));
    }
  }
  function register(node) {
    if (originals.has(node)) return;
    if (node.nodeType === Node.TEXT_NODE) {
      const [, before, key, after] = /^(\s*)([\s\S]*?)(\s*)$/.exec(node.nodeValue);
      // &nbsp; counts as a space in the dictionary key.
      const exact = key.replace(/\u00a0/g, " ");
      if (!/[A-Za-z]/.test(exact)) return;
      originals.set(node, { before, key: exact, after });
    } else {
      const saved = {};
      for (const name of ATTRIBUTES) {
        const value = node.getAttribute(name);
        if (value && /[A-Za-z]/.test(value)) saved[name] = value;
      }
      if (!Object.keys(saved).length) return;
      originals.set(node, saved);
    }
    nodes.add(node);
  }
  function scan(root) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
      acceptNode: node => ["SCRIPT", "STYLE"].includes(node.nodeName) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT
    });
    for (let node = root; node; node = walker.nextNode()) register(node);
  }
  // Pass only markup written in index.html, never anything holding user-entered
  // data. With no argument, just redraws what has been registered.
  function apply(root) {
    if (root) scan(root);
    for (const node of nodes) {
      if (node.isConnected) translateNode(node);
      else nodes.delete(node);
    }
  }
  function load(code) {
    if (code === "en" || tables[code]) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `/i18n/${code}.js`;
      const failed = () => { script.remove(); reject(new Error(`Could not load the ${code} translation.`)); };
      script.onload = () => tables[code] ? resolve() : failed();
      script.onerror = failed;
      document.head.append(script);
    });
  }
  let latest = 0;
  // Resolves once `code` is in use. A later call wins over an earlier, slower one.
  async function setLanguage(code) {
    if (!find(code)) return;
    const mine = ++latest;
    await load(code);
    if (mine !== latest) return;
    language = code;
    try { localStorage.setItem(STORE_KEY, code); } catch (error) { console.warn(error); }
  }

  window.I18N = {
    languages: LANGUAGES, preferred: preferredLanguage(), t, server, field, apply, setLanguage,
    add(code, table) { tables[code] = table; },
    get language() { return language; },
    get locale() { return find(language).locale; }
  };
})();
