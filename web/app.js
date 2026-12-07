/* NYC Eviction Risk — frontend. Plain JS, talks to the FastAPI backend under /api. */
(() => {
  "use strict";
  const API = (window.API_BASE || "") + "/api";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n, d = 0) => (n == null ? "—" : Number(n).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
  const pct = (x, d = 0) => (x == null ? "—" : (x * 100).toFixed(d) + "%");
  const ord = (n) => { n = Math.round(n); const s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };
  const title = (s) => String(s || "").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(/\b(Llc|Nyc|Lp|Hdfc|Ny|Nycha)\b/g, (w) => w.toUpperCase());
  const BAND = { high: "High risk", medium: "Medium risk", low: "Lower risk" };
  const SIZE = { small: "3–10 unit", medium: "11–50 unit", large: "51+ unit" };
  const BORO = { 1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island" };
  const COLORS = { high: "#C0264E", medium: "#E9A23B" };
  const badge = (band, text) => `<span class="badge ${esc(band)}"><i class="dot ${esc(band)}"></i>${esc(text ?? BAND[band])}</span>`;

  async function get(path) {
    const r = await fetch(API + path);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }
  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.hidden = false;
    clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), 2200);
  }

  /* ---------------------------------------------------------------- map */
  let map, layer, selected, stats, points = [];
  const bands = new Set(["high", "medium"]);

  function initMap() {
    map = L.map("map", { preferCanvas: true, zoomControl: true, minZoom: 10 }).setView([40.72, -73.93], window.innerWidth <= 760 ? 10 : 11);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);
    layer = L.layerGroup().addTo(map);
    map.on("moveend", () => { if (!currentBbl()) renderInView(); });
    $$(".map-filters .chip").forEach((c) => c.addEventListener("click", () => {
      const b = c.dataset.band;
      if (bands.has(b) && bands.size === 1) return toast("Keep at least one risk level on");
      bands.has(b) ? bands.delete(b) : bands.add(b);
      c.classList.toggle("on", bands.has(b)); c.setAttribute("aria-pressed", bands.has(b));
      drawPoints();
    }));
    ["map-boro", "map-size"].forEach((id) => $("#" + id).addEventListener("change", loadPoints));
    loadPoints();
  }

  async function loadPoints() {
    const p = new URLSearchParams({ min_band: "medium" });
    if ($("#map-boro").value) p.set("borough", $("#map-boro").value);
    if ($("#map-size").value) p.set("size", $("#map-size").value);
    $("#map-count").textContent = "Loading…";
    const data = await get("/map?" + p);
    points = data.points.map(([bbl, lat, lon, score, band, address, units, boro]) => ({ bbl, lat, lon, score, band, address, units, boro }));
    drawPoints();
    const boro = $("#map-boro").value;
    if (boro && points.length) map.fitBounds(L.latLngBounds(points.map((d) => [d.lat, d.lon])), { padding: [30, 30] });
  }

  function drawPoints() {
    layer.clearLayers();
    const shown = points.filter((d) => bands.has(d.band)).sort((a, b) => a.score - b.score); // high on top
    for (const d of shown) {
      const hi = d.band === "high";
      L.circleMarker([d.lat, d.lon], {
        radius: hi ? 6 : 4.5, weight: 1.5, color: "#fff",
        fillColor: COLORS[d.band], fillOpacity: hi ? 0.95 : 0.85,
      })
        .bindTooltip(`${esc(title(d.address))}<br><span class="t-sub">${BAND[d.band]} · ${fmt(d.score, 1)} · ${fmt(d.units)} units</span>`,
          { className: "map-tip", direction: "top", offset: [0, -6] })
        .on("click", () => (location.hash = "#/b/" + d.bbl))
        .addTo(layer);
    }
    $("#map-count").textContent = `${fmt(shown.length)} buildings shown`;
    if (!currentBbl()) renderInView();
  }

  function focusBuilding(b) {
    if (selected) map.removeLayer(selected);
    if (b.lat == null) return;
    selected = L.circleMarker([b.lat, b.lon], { radius: 12, color: "#111827", weight: 3, fill: false, interactive: false }).addTo(map);
    map.setView([b.lat, b.lon], Math.max(map.getZoom(), 16), { animate: true });
  }

  /* ------------------------------------------------------------- sidebar */
  const currentBbl = () => (location.hash.match(/^#\/b\/(\d{10})/) || [])[1];

  function renderOverview() {
    if (selected) { map.removeLayer(selected); selected = null; }
    if (!stats) { $("#panel-body").innerHTML = skeleton(); return; }
    $("#panel-body").innerHTML = `
      <div class="side-head">
        <p class="eyebrow">Next six months · scored ${esc(stats.as_of_quarter)}</p>
        <h2>Which buildings are most likely to see an eviction?</h2>
        <p>Every residential building in NYC with 3+ units gets a score from public records: housing complaints, violations, past evictions, the owner and the neighborhood. Search an address or pick a building on the map.</p>
      </div>
      <div class="stats">
        <div class="stat"><b>${fmt(stats.high)}</b><span><i class="dot high"></i>High risk · top 2%</span></div>
        <div class="stat"><b>${fmt(stats.medium)}</b><span><i class="dot medium"></i>Medium · next 8%</span></div>
      </div>
      <div class="section-title"><h3>Highest risk in view</h3><small id="iv-note"></small></div>
      <ul class="in-view" id="in-view"></ul>
      <p class="note">On a held-out year, about 90 of the 100 buildings ranked highest each quarter saw an eviction within six months (base rate 2.5%). Scores describe buildings, not people. <a href="#/about">How it works</a></p>`;
    renderInView();
  }

  function renderInView() {
    const ul = $("#in-view"); if (!ul || !map) return;
    const bounds = map.getBounds();
    const inView = points.filter((d) => bands.has(d.band) && bounds.contains([d.lat, d.lon]))
      .sort((a, b) => b.score - a.score);
    $("#iv-note").textContent = inView.length ? `${fmt(inView.length)} in view` : "";
    ul.innerHTML = inView.slice(0, 8).map((d) => `<li><a href="#/b/${d.bbl}">
        <span class="a">${esc(title(d.address))}</span>
        <span class="m">${esc(BORO[d.boro] || "")} · ${fmt(d.units)} units</span>
        ${badge(d.band, fmt(d.score, 1))}</a></li>`).join("")
      || `<li class="muted" style="font-size:14px">No higher-risk buildings in this area. Zoom out or change the filters.</li>`;
  }

  function skeleton() {
    return `<div class="sk" style="height:14px;width:40%"></div>
      <div class="sk" style="height:26px;width:85%;margin-top:12px"></div>
      <div class="sk" style="height:14px;width:60%;margin-top:10px"></div>
      <div class="sk" style="height:110px;margin-top:18px"></div>
      <div class="sk" style="height:44px;margin-top:14px"></div>
      <div class="sk" style="height:44px;margin-top:8px"></div>
      <div class="sk" style="height:44px;margin-top:8px"></div>`;
  }

  async function renderBuilding(bbl) {
    $("#panel-body").innerHTML = skeleton();
    let b;
    try { b = await get("/buildings/" + bbl); }
    catch (e) {
      $("#panel-body").innerHTML = `<a class="btn btn-ghost back" href="#/">← All buildings</a><p>${esc(e.message)}</p>`;
      return;
    }
    focusBuilding(b);
    document.title = `${title(b.address)} · NYC Eviction Risk`;
    const reasons = (b.reasons || []).map((r) => `<li>${esc(r.text)}</li>`).join("")
      || "<li>No single factor stands out; the score reflects the overall pattern.</li>";
    const hist = b.prior_evictions_8q ? `${b.prior_evictions_8q} eviction${b.prior_evictions_8q === 1 ? "" : "s"} in the last 2 years` : "No eviction in the last 2 years";
    $("#panel-body").innerHTML = `
      <a class="btn btn-ghost back" href="#/">← All buildings</a>
      <h2 class="bld-addr">${esc(title(b.address))}</h2>
      <p class="bld-sub">${esc(b.borough)} ${esc(b.zipcode)} · ${fmt(b.units)} units · BBL ${esc(b.bbl)}</p>

      <div class="score-card ${esc(b.risk_band)}">
        <div class="score-row">
          <div>
            <div class="score-num">${fmt(b.risk_score, 1)}<small>%</small></div>
            <p class="score-label">chance of an eviction in the next 6 months</p>
          </div>
          ${badge(b.risk_band)}
        </div>
        <div class="gauge" role="img" aria-label="${ord(b.risk_percentile)} percentile citywide"><i style="left:calc(${Math.min(99.6, b.risk_percentile)}% - 2px)"></i></div>
        <div class="gauge-scale"><span>Lower</span><span>${ord(b.risk_percentile)} percentile citywide</span><span>Higher</span></div>
      </div>

      <div class="section-title"><h3>Why this score</h3></div>
      <ul class="reasons">${reasons}</ul>

      <div class="section-title"><h3>What if…</h3><span class="ai-tag" title="Re-scored live by the trained model">Model re-scores live</span></div>
      <div class="whatif" id="whatif"><div class="sk" style="height:120px"></div></div>

      <div class="section-title"><h3>Building</h3></div>
      <div class="facts">
        <div class="fact"><span>Among ${esc(SIZE[b.size_band] || "similar")} buildings</span><b>${b.size_band_percentile == null ? "—" : ord(b.size_band_percentile) + " pct."}</b></div>
        <div class="fact"><span>Per 100 apartments</span><b>${b.per_unit_rate == null ? "—" : fmt(b.per_unit_rate, 2) + " expected"}</b></div>
        <div class="fact"><span>Eviction history</span><b>${esc(hist)}</b></div>
        <div class="fact"><span>Owner's NYC buildings</span><b>${b.owner_portfolio_size ? fmt(b.owner_portfolio_size) : "—"}</b></div>
        <div class="fact wide"><span>Owner of record</span><b>${esc(title(b.owner) || "—")}</b></div>
      </div>

      <div class="actions">
        <button class="btn" id="copy-link">Copy link</button>
        <a class="btn" href="https://whoownswhat.justfix.org/bbl/${esc(b.bbl)}" target="_blank" rel="noopener">Who Owns What ↗</a>
        <a class="btn" href="https://propertyinformationportal.nyc.gov/parcels/parcel/${esc(b.bbl)}" target="_blank" rel="noopener">Property portal ↗</a>
        <a class="btn" href="https://hpdonline.nyc.gov/hpdonline/" target="_blank" rel="noopener">HPD Online ↗</a>
      </div>
      <div class="section-title"><h3>Similar buildings</h3><span class="ai-tag" title="Nearest neighbours in the model's feature space">Closest profiles</span></div>
      <ul class="in-view similar" id="similar"><li><div class="sk" style="height:40px"></div></li></ul>

      <p class="note">Scored ${esc(b.as_of_quarter)}. The score is the model's probability that a marshal executes at least one residential eviction in this building in the next two quarters. Reasons are the factors that pushed this building's score up the most (SHAP values), written with its own numbers.</p>`;
    $("#copy-link").addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(location.href); toast("Link copied"); } catch { toast("Copy the address bar to share"); }
    });
    if (window.innerWidth <= 760) $("#panel").scrollIntoView({ behavior: "smooth", block: "start" });
    initWhatIf(b);
    loadSimilar(b);
  }

  /* ------------------------------------------------- what-if (AI feature) */
  async function initWhatIf(b) {
    const box = $("#whatif"); if (!box) return;
    let data;
    try { data = await get(`/buildings/${b.bbl}/whatif`); } catch { box.innerHTML = `<p class="muted">Not available right now.</p>`; return; }
    if (currentBbl() !== b.bbl) return;
    const opts = data.scenarios.map((sc) => `<label class="toggle ${sc.available ? "" : "off"}">
        <input type="checkbox" value="${sc.id}" ${sc.available ? "" : "disabled"}>
        <span class="sw" aria-hidden="true"></span>
        <span>${esc(sc.label)}${sc.available ? "" : ` <em>(none on record)</em>`}</span></label>`).join("");
    box.innerHTML = `<p class="wi-intro">Change this building's own records and the model re-scores it. Useful for seeing which problems matter most if they were fixed.</p>
      <div class="toggles">${opts}</div>
      <div class="wi-result" id="wi-result" aria-live="polite"></div>`;
    const run = async () => {
      const ch = $$("#whatif input:checked").map((i) => i.value);
      const out = $("#wi-result");
      if (!ch.length) { out.innerHTML = `<p class="muted wi-hint">Pick a change above to see the new score.</p>`; return; }
      out.classList.add("busy");
      const r = await get(`/buildings/${b.bbl}/whatif?change=${ch.join(",")}`);
      out.classList.remove("busy");
      const s0 = r.base.risk_score, s1 = r.scenario.risk_score, d = r.change_points;
      const max = Math.max(s0, s1, 1);
      out.innerHTML = `
        <div class="wi-bars">
          <div class="wi-row"><span class="wi-lab">Now</span><span class="wi-track"><i class="${r.base.risk_band}" style="width:${(100 * s0 / max).toFixed(1)}%"></i></span><b>${fmt(s0, 1)}%</b></div>
          <div class="wi-row"><span class="wi-lab">What if</span><span class="wi-track"><i class="${r.scenario.risk_band}" style="width:${(100 * s1 / max).toFixed(1)}%"></i></span><b>${fmt(s1, 1)}%</b></div>
        </div>
        <p class="wi-sum"><b class="${d < 0 ? "down" : "up"}">${d < 0 ? "↓" : "↑"} ${fmt(Math.abs(d), 1)} points</b> · ${BAND[r.scenario.risk_band]}, ${ord(r.scenario.risk_percentile)} percentile citywide</p>
        ${r.scenario.reasons.length ? `<p class="wi-then">Then the main drivers would be: ${r.scenario.reasons.slice(0, 3).map((x) => esc(x.text)).join(" · ")}</p>` : ""}
        <p class="wi-note">${esc(r.note)}</p>`;
    };
    $$("#whatif input").forEach((i) => i.addEventListener("change", run));
    run();
  }

  /* --------------------------------------------- similar buildings (AI) */
  async function loadSimilar(b) {
    const ul = $("#similar"); if (!ul) return;
    let rows;
    try { rows = await get(`/buildings/${b.bbl}/similar?k=5`); } catch { ul.innerHTML = `<li class="muted">Not available right now.</li>`; return; }
    if (currentBbl() !== b.bbl) return;
    ul.innerHTML = rows.map((d) => `<li><a href="#/b/${d.bbl}">
        <span class="a">${esc(title(d.address))}</span>
        <span class="m">${esc(d.borough)} · ${fmt(d.units)} units${(() => { const r = (d.reasons || []).find((x) => !/building \(|units$/.test(x.text)); return r ? " · " + esc(r.text) : ""; })()}</span>
        ${badge(d.risk_band, fmt(d.risk_score, 1))}</a></li>`).join("");
  }

  /* -------------------------------------------------------------- search */
  function initSearch() {
    const input = $("#q"), list = $("#results");
    let timer, items = [], active = -1, seq = 0;
    const close = () => { list.hidden = true; active = -1; input.setAttribute("aria-expanded", "false"); };
    const choose = (i) => { if (items[i]) { location.hash = "#/b/" + items[i].bbl; input.value = title(items[i].address); close(); input.blur(); } };
    const paint = () => $$("li", list).forEach((li, i) => li.setAttribute("aria-selected", i === active));
    const norm = (q) => q.replace(/\bave?\b\.?/i, "AVENUE").replace(/\bst\b\.?/i, "STREET").replace(/\bblvd\b\.?/i, "BOULEVARD").replace(/\bpl\b\.?/i, "PLACE").replace(/\brd\b\.?/i, "ROAD");
    input.addEventListener("input", () => {
      clearTimeout(timer);
      const q = input.value.trim();
      if (q.length < 3) return close();
      timer = setTimeout(async () => {
        const my = ++seq;
        let res = await get("/search?limit=8&q=" + encodeURIComponent(norm(q)));
        if (!res.length) res = await get("/search?limit=8&q=" + encodeURIComponent(q));
        if (my !== seq) return; // a newer query already answered
        items = res;
        list.innerHTML = items.length ? items.map((b, i) =>
          `<li role="option" id="opt-${i}" data-i="${i}"><span><span class="r-addr">${esc(title(b.address))}</span><br><span class="r-meta">${esc(b.borough)} ${esc(b.zipcode)} · ${fmt(b.units)} units</span></span>${badge(b.risk_band, fmt(b.risk_score, 1))}</li>`).join("")
          : `<li class="empty">No 3+ unit residential building matches “${esc(q)}”.</li>`;
        list.hidden = false; active = -1; input.setAttribute("aria-expanded", "true");
      }, 180);
    });
    list.addEventListener("mousedown", (e) => { const li = e.target.closest("li[data-i]"); if (li) choose(+li.dataset.i); });
    input.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { close(); return; }
      if (list.hidden) return;
      if (e.key === "ArrowDown") { active = Math.min(items.length - 1, active + 1); paint(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { active = Math.max(0, active - 1); paint(); e.preventDefault(); }
      else if (e.key === "Enter") { choose(active < 0 ? 0 : active); e.preventDefault(); }
      input.setAttribute("aria-activedescendant", active >= 0 ? "opt-" + active : "");
    });
    input.addEventListener("blur", () => setTimeout(close, 150));
    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); input.focus(); }
    });
  }

  /* ---------------------------------------------------------------- list */
  let rankBy = "risk";
  function listParams() {
    const p = new URLSearchParams({ rank_by: rankBy, limit: $("#l-limit").value });
    if ($("#l-boro").value) p.set("borough", $("#l-boro").value);
    if (/^\d{5}$/.test($("#l-zip").value)) p.set("zipcode", $("#l-zip").value);
    if ($("#l-size").value) p.set("size", $("#l-size").value);
    return p;
  }
  async function loadList() {
    const p = listParams();
    $("#l-csv").href = API + "/top.csv?" + new URLSearchParams({ ...Object.fromEntries(p), limit: Math.max(200, +p.get("limit")) });
    $("#rank-hint").textContent = rankBy === "risk"
      ? "Ranked by the chance of at least one eviction in the building. Large buildings rank high because more households means more chances; use the size filter to compare similar buildings."
      : "Ranked by expected evictions per apartment (a separate per-unit model). Mostly small buildings: fewer hits per building, but about 4× more evictions per apartment visited, which suits door-knocking.";
    const body = $("#l-body");
    body.innerHTML = Array.from({ length: 6 }, () => `<tr><td colspan="6"><div class="sk" style="height:18px"></div></td></tr>`).join("");
    const rows = await get("/top?" + p);
    body.innerHTML = rows.map((b, i) => `<tr data-bbl="${b.bbl}">
        <td class="num muted">${i + 1}</td>
        <td class="addr"><a href="#/b/${b.bbl}">${esc(title(b.address))}</a><small>${esc(b.borough)} ${esc(b.zipcode)}</small></td>
        <td class="num">${fmt(b.units)}</td>
        <td>${badge(b.risk_band, `${BAND[b.risk_band].replace(" risk", "")} · ${fmt(b.risk_score, 1)}`)}</td>
        <td class="num">${b.per_unit_rate == null ? "—" : fmt(b.per_unit_rate, 1)}</td>
        <td class="why">${esc((b.reasons || []).slice(0, 2).map((r) => r.text).join(" · "))}</td>
      </tr>`).join("") || `<tr><td colspan="6" class="muted" style="padding:28px;text-align:center">No buildings match these filters.</td></tr>`;
  }
  function initList() {
    ["l-boro", "l-size", "l-limit"].forEach((id) => $("#" + id).addEventListener("change", loadList));
    $("#l-zip").addEventListener("input", (e) => { if (!e.target.value || /^\d{5}$/.test(e.target.value)) loadList(); });
    $$(".segmented button").forEach((btn) => btn.addEventListener("click", () => {
      rankBy = btn.dataset.rank;
      $$(".segmented button").forEach((b) => b.setAttribute("aria-checked", b === btn));
      loadList();
    }));
    $("#l-body").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-bbl]");
      if (tr && !e.target.closest("a")) location.hash = "#/b/" + tr.dataset.bbl;
    });
  }

  /* --------------------------------------------------------------- about */
  async function renderAbout() {
    const el = $("#about");
    if (el.dataset.ready) return;
    el.innerHTML = skeleton();
    const m = await get("/model");
    const t = m.final ? m.final.models : null;
    const rows = t ? [
      ["Size only (rank by units)", t["size only"]], ["Hand rule (past evictions, violations, heat)", t["hand rule"]],
      ["Logistic regression", t["logistic regression"]], ["Neural net (PyTorch MLP)", t["mlp (pytorch)"]],
      ["XGBoost (used in this app)", t["xgboost"], true],
    ] : [];
    const tr = rows.map(([n, r, best]) => `<tr class="${best ? "best" : ""}"><td>${n}</td><td>${r.auc_roc.toFixed(3)}</td><td>${pct(r.precision_at_100)}</td><td>${pct(r.precision_at_500)}</td></tr>`).join("");
    const a = m.analysis || {};
    const prof = m.final && m.final.top500_profile;
    const small = a.precision_at_200_by_size && a.precision_at_200_by_size["3-10 units"];
    el.innerHTML = `<div class="about">
      <p class="eyebrow">How it works</p>
      <h1>A model trained on the past, tested on the most recent year</h1>
      <p class="lede">Eviction risk builds up in public records before a marshal ever shows up. This tool joins those records for every multi-unit building in the city and asks one question each quarter: will this building see an eviction in the next six months?</p>
      <div class="kpis">
        <div class="kpi"><b>${t ? pct(t.xgboost.precision_at_100) : "90%"}</b><span>of the top 100 flagged buildings saw an eviction (test year)</span></div>
        <div class="kpi"><b>2.5%</b><span>chance for a building picked at random</span></div>
        <div class="kpi"><b>${a.cold_start_share_of_positives ? pct(a.cold_start_share_of_positives) : "47%"}</b><span>of evictions hit buildings with no eviction in the prior two years</span></div>
      </div>
      <h2>Data</h2>
      <p>All public, from NYC Open Data, joined on each building's BBL: marshal-executed residential evictions (what the model predicts), 311 housing complaints to HPD with heat and hot water split out, HPD housing-code violations by hazard class, and MapPLUTO for each building's size, age, assessed value and owner. One row per building per quarter, 2018–2026.</p>
      <h2>Results on the held-out test year (${esc(m.splits.test.join("–"))})</h2>
      <p>Precision@k is the share of the k highest-ranked buildings that really saw an eviction, computed per quarter: what an outreach team visiting its top-k list would experience.</p>
      <div style="overflow-x:auto;margin-top:12px"><table class="metric-table"><thead><tr><th>Model</th><th>AUC-ROC</th><th>Precision@100</th><th>Precision@500</th></tr></thead><tbody>${tr}</tbody></table></div>
      <h2>Is it more than big buildings with past evictions?</h2>
      <div class="two-col">
        <div class="card"><h3>New buildings on the radar</h3><p>Among buildings with no recent eviction, the model's top-500 list is about ${a.cold_start ? (a.cold_start["xgboost (full)"].precision_at_500 / a.cold_start["size only (units)"].precision_at_500).toFixed(1) : "2"}× as precise as ranking by size, and about 16× the base rate there.</p></div>
        <div class="card"><h3>Small buildings count too</h3><p>Within 3–10 unit buildings the model is still about ${small ? Math.round(small["xgboost (full)"] / small.base_rate) : 13}× the base rate. Ranked per apartment, the list reaches ${prof ? (prof["xgboost per-unit rate"].evictions_per_1000_units / prof["xgboost (any eviction)"].evictions_per_1000_units).toFixed(0) : 4}× more evictions per apartment visited.</p></div>
      </div>
      <h2>Reading a score</h2>
      <p>The score is the model's probability of at least one executed eviction in the building in the next two quarters. Levels are relative: <b>high</b> is the top 2% of buildings citywide, <b>medium</b> the next 8%. Reasons come from SHAP values: the features that pushed that building's score up the most.</p>
      <h2>What if, and similar buildings</h2>
      <p>On a building page, <b>What if…</b> changes that building's own records (for example, no heat complaints in the last year) and the same XGBoost model scores it again, with new reasons. It shows which problems drive the risk most, though it is a model estimate, not a promise of what would happen. <b>Similar buildings</b> finds the five buildings closest to it in the model's feature space: size, age, value, owner, complaints, violations, eviction history and neighborhood.</p>
      <h2>Limits and responsible use</h2>
      <ul>
        <li>It predicts executed evictions, not court filings, which are far more common but not public.</li>
        <li>Buildings with one or two units (about 23% of evictions) are out of scope.</li>
        <li>Ownership sales, building permits and Census rent burden are not in the model yet.</li>
        <li>Scores describe buildings, not people. They are for directing outreach and legal help to tenants, never for screening tenants or setting rents.</li>
      </ul>
      <p class="note">Built by Sofiia Matsyhin · <a href="https://github.com/sofiiamatsyhin/nyc-eviction-risk">Code on GitHub</a> · <a href="/docs">API docs</a></p>
    </div>`;
    el.dataset.ready = 1;
  }

  /* -------------------------------------------------------------- router */
  function route() {
    const h = location.hash || "#/";
    const view = h.startsWith("#/list") ? "list" : h.startsWith("#/about") ? "about" : "map";
    for (const v of ["map", "list", "about"]) $("#view-" + v).hidden = v !== view;
    $$(".tabs a").forEach((a) => {
      const on = a.dataset.view === view;
      a.classList.toggle("active", on); on ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
    });
    document.title = view === "list" ? "Outreach list · NYC Eviction Risk" : view === "about" ? "How it works · NYC Eviction Risk" : "NYC Eviction Risk";
    if (view === "map") {
      setTimeout(() => map.invalidateSize(), 0);
      const bbl = currentBbl();
      bbl ? renderBuilding(bbl) : renderOverview();
    } else if (view === "list") loadList();
    else renderAbout();
  }

  async function boot() {
    initMap();
    initSearch();
    initList();
    window.addEventListener("hashchange", route);
    route();
    try {
      stats = await get("/stats");
      $("#asof").textContent = `${fmt(stats.buildings)} buildings · scored ${stats.as_of_quarter}`;
      if (!currentBbl() && !location.hash.startsWith("#/list") && !location.hash.startsWith("#/about")) renderOverview();
    } catch (e) { $("#asof").textContent = "Data unavailable — try again in a minute"; }
  }
  boot();
})();
