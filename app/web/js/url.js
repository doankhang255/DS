// Trạng thái trang nằm trong URL: chia sẻ link được, nút Back quay lại bộ lọc trước.

/** schema: { tên: { default, type: "string" | "int" | "bool" } } */
export function readState(schema) {
  const qs = new URLSearchParams(location.search);
  const state = {};
  for (const [key, spec] of Object.entries(schema)) {
    const raw = qs.get(key);
    if (raw === null || raw === "") { state[key] = spec.default; continue; }
    if (spec.type === "int") {
      const n = Number.parseInt(raw, 10);
      state[key] = Number.isFinite(n) ? n : spec.default;
    } else if (spec.type === "bool") {
      state[key] = raw === "1" || raw === "true";
    } else {
      state[key] = raw;
    }
  }
  return state;
}

export function stateToQuery(state, schema) {
  const qs = new URLSearchParams();
  for (const [key, spec] of Object.entries(schema)) {
    const value = state[key];
    if (value === null || value === undefined || value === "" || value === spec.default) continue;
    qs.set(key, spec.type === "bool" ? (value ? "1" : "0") : String(value));
  }
  return qs.toString();
}

export function writeState(state, schema, { replace = false } = {}) {
  const query = stateToQuery(state, schema);
  const url = `${location.pathname}${query ? `?${query}` : ""}`;
  if (url === `${location.pathname}${location.search}`) return;
  history[replace ? "replaceState" : "pushState"](null, "", url);
}

export function companyUrl(symbol, extra = {}) {
  const qs = new URLSearchParams({ symbol, ...extra });
  return `company.html?${qs}`;
}
