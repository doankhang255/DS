// Ô tìm mã / tên công ty có gợi ý (combobox ARIA, phím lên xuống, Enter, Esc).

import { api, isAbort, latest } from "./api.js";
import { debounce, h, icon } from "./dom.js";
import { companyName, exchangeName, fmtInt } from "./format.js";
import { avatar } from "./list.js";
import { companyUrl } from "./url.js";

let uid = 0;

export function mountSearch(container, {
  placeholder = "Tìm mã hoặc tên công ty", value = "", autofocus = false, label = "Tìm công ty", hint = null,
  onPick = (hit) => { location.href = companyUrl(hit.symbol); },
} = {}) {
  uid += 1;
  const listId = `suggest-${uid}`;
  const input = h("input", {
    type: "search", placeholder, autocomplete: "off", spellcheck: "false", role: "combobox",
    "aria-label": label, "aria-autocomplete": "list", "aria-expanded": "false", "aria-controls": listId,
  });
  input.value = value;
  const list = h("ul", { id: listId, class: "suggest hidden", role: "listbox" });
  const box = h("div", { class: "search-box" }, icon("search"), input,
    hint ? h("kbd", { class: "kbd", "aria-hidden": "true", text: hint }) : null);
  container.classList.add("search");
  container.replaceChildren(box, list);

  let hits = [];
  let active = -1;
  const nextSignal = latest();

  const close = () => {
    list.classList.add("hidden");
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    active = -1;
  };

  const highlight = (index) => {
    active = index;
    [...list.children].forEach((li, i) => li.setAttribute("aria-selected", String(i === index)));
    if (index >= 0 && list.children[index]) {
      input.setAttribute("aria-activedescendant", list.children[index].id);
      list.children[index].scrollIntoView({ block: "nearest" });
    } else {
      input.removeAttribute("aria-activedescendant");
    }
  };

  const pick = (hit) => {
    close();
    input.value = hit.symbol;
    onPick(hit);
  };

  const render = (query) => {
    list.replaceChildren();
    if (!hits.length) {
      list.append(h("li", { class: "empty", role: "option", "aria-disabled": "true",
        text: `Không thấy công ty nào khớp "${query}".` }));
    }
    hits.forEach((hit, i) => {
      const extra = [hit.matched_name, exchangeName(hit.exchange), hit.status !== "listed" ? "đã huỷ niêm yết" : null]
        .filter(Boolean).join(" · ");
      list.append(h("li", {
        id: `${listId}-${i}`, role: "option", "aria-selected": "false",
        onmousedown: (e) => { e.preventDefault(); pick(hit); },
        onmousemove: () => { if (active !== i) highlight(i); },
      },
      avatar(hit.symbol),
      h("span", { class: "name" }, h("b", { text: `${hit.symbol} · ${companyName(hit)}` }),
        h("span", { text: extra || hit.organ_name })),
      h("span", { class: "ex", text: `${fmtInt(hit.n_articles)} tin` })));
    });
    list.classList.remove("hidden");
    input.setAttribute("aria-expanded", "true");
    highlight(hits.length ? 0 : -1);
  };

  const lookup = debounce(async () => {
    const query = input.value.trim();
    if (!query) { hits = []; close(); return; }
    try {
      const data = await api("/companies", { q: query, limit: 8 }, { signal: nextSignal(), retries: 1 });
      if (input.value.trim() !== query) return;
      hits = data.items;
      render(query);
    } catch (err) {
      if (!isAbort(err)) { hits = []; close(); }
    }
  }, 160);

  input.addEventListener("input", lookup);
  input.addEventListener("focus", () => { if (hits.length && input.value.trim()) render(input.value.trim()); });
  input.addEventListener("blur", () => setTimeout(close, 120));
  input.addEventListener("keydown", (e) => {
    const open = !list.classList.contains("hidden");
    if (e.key === "ArrowDown" && open) { e.preventDefault(); highlight(Math.min(active + 1, hits.length - 1)); }
    else if (e.key === "ArrowUp" && open) { e.preventDefault(); highlight(Math.max(active - 1, 0)); }
    else if (e.key === "Escape") { close(); }
    else if (e.key === "Enter") {
      e.preventDefault();
      if (open && active >= 0 && hits[active]) pick(hits[active]);
      else if (/^[A-Za-z0-9]{3,5}$/.test(input.value.trim())) pick({ symbol: input.value.trim().toUpperCase() });
    }
  });
  if (autofocus) input.focus();
  return { input, setValue: (v) => { input.value = v; hits = []; } };
}
