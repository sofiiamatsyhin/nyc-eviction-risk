/* NYC Eviction Risk — frontend. Plain JS, talks to the FastAPI backend under /api. */
(() => {
  "use strict";
  const API = (window.API_BASE || "") + "/api";
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n, d = 0) => (n == null ? "—" : Number(n).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
  const pct = (x, d = 1) => (x == null ? "—" : (x * 100).toFixed(d) + "%");
  const title = (s) => String(s || "").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(/\b(Llc|Nyc|Lp|Hdfc|Ny|Nycha|Inc)\b/g, (w) => (w === "Inc" ? w : w.toUpperCase()));
  const BAND_LABEL = { high: "High", medium: "Medium", low: "Low" };
  const SIZE_LABEL = { small: "3–10 units", medium: "11–50 units", large: "51+ units" };

  async function get(path) {
    const r = await fetch(API + path);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }

  /* ---------------------------------------------------------------- map */
  let map, layer, selected, stats;
  function initMap() {
    map = L.map("map", { preferCanvas: true, zoomControl: false }).setView([40.73, -73.93], 11);
    L.control.zoom({ position: "topleft" }).addTo(map);
    L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
      maxZoom: 19, subdomains: "abcd",
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
    }).addTo(map);
    layer = L.layerGroup().addTo(map);
    ["map-boro", "map-band", "map-size"].forEach((id) => $("#" + id).addEventListener("change", loadPoints));
    loadPoints();
  }

  async function loadPoints() {
    const p = new URLSearchParams({ min_band: $("#map-band").value });
    if ($("#map-boro").value) p.set("borough", $("#map-boro").value);
    if ($("#map-size").value) p.set("size", $("#map-size").value);
    $("#map-count").textContent = "loading…";
    const data = await get("/map?" + p);
    layer.clearLayers();
    const pts = data.points.slice().sort((a, b) => a[3] - b[3]); // high risk drawn on top
    for (const [bbl, lat, lon, score, band] of pts) {
      L.circleMarker([lat, lon], {
        radius: band === "high" ? 5 : 3.5, weight: band === "high" ? 1 : 0, color: "#fff",
        fillColor: band === "high" ? "#c1612e" : "#d99a3d", fillOpacity: band === "high" ? 0.9 : 0.6,
      }).on("click", () => (location.hash = "#/b/" + bbl)).addTo(layer);
    }
    $("#map-count").textContent = fmt(pts.length) + " buildings shown";
  }

  function focusBuilding(b) {
    if (selected) map.removeLayer(selected);
    if (b.lat == null) return;
    selected = L.circleMarker([b.lat, b.lon], { radius: 10, color: "#1b2a41", weight: 3, fill: false }).addTo(map);
    const pad = window.innerWidth > 900 ? [0, -190] : [0, 0];
    map.setView([b.lat, b.lon], Math.max(map.getZoom(), 16));
    if (pad[1]) map.panBy([-pad[1], 0], { animate: false });
  }

  /* -------------------------------------------------------------- panel */
  function renderOverview() {
    if (selected) { map.removeLayer(selected); selected = null; }
    if (!stats) return;
    const rows = stats.by_borough.map((b) =>
      `<tr><td>${esc(b.borough)}</td><td class="num">${fmt(b.buildings)}</td><td class="num">${fmt(b.high)}</td><td class="num">${fmt(b.medium)}</td></tr>`).join("");
    $("#panel-body").innerHTML = `
      <p class="eyebrow">Next six months · scored ${esc(stats.as_of_quarter)}</p>
      <h2>Which buildings are most likely to see an eviction?</h2>
      <p class="muted">Each of the city's ${fmt(stats.buildings)} residential buildings with three or more units gets a risk score from public data: 311 housing complaints, HPD violations, past evictions, the building and its owner, and the neighborhood. Click a dot or search an address to see the score and the reasons behind it.</p>
      <div class="stat-grid">
        <div class="stat"><b>${fmt(stats.high)}</b><span>high-risk buildings (top 2%)</span></div>
        <div class="stat"><b>${fmt(stats.medium)}</b><span>medium-risk buildings (next 8%)</span></div>
      </div>
      <table class="boro-table"><thead><tr><th>Borough</th><th class="num">Buildings</th><th class="num">High</th><th class="num">Medium</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="note">On the held-out test year, about 90 of the 100 buildings the model ranks highest each quarter saw an eviction within six months, against a 2.5% citywide base rate. Scores point outreach to the right door sooner; they are not a judgment about any tenant. <a href="#/about">How it works</a></p>`;
  }

  function meter(pctile) {
    return `<div class="meter" aria-hidden="true"><i style="left:calc(${Math.min(99.5, pctile)}% - 2px)"></i></div>
      <div class="meter-scale"><span>Lower risk</span><span>${fmt(pctile, 1)}th percentile citywide</span><span>Higher</span></div>`;
  }

  async function renderBuilding(bbl) {
    $("#panel-body").innerHTML = `<p class="muted">Loading…</p>`;
    let b;
    try { b = await get("/buildings/" + bbl); }
    catch (e) { $("#panel-body").innerHTML = `<button class="back" onclick="location.hash='#/'">← Overview</button><p>${esc(e.message)}</p>`; return; }
    focusBuilding(b);
    if (window.innerWidth <= 900) $("#panel").scrollIntoView({ behavior: "smooth", block: "start" });
    const reasons = (b.reasons || []).map((r) => `<li>${esc(r.text)}</li>`).join("") || "<li>No single factor stands out; the score reflects the overall pattern.</li>";
    const hist = b.prior_evictions_8q ? `${b.prior_evictions_8q} eviction(s) in the last 2 years` : "no eviction in the last 2 years";
    $("#panel-body").innerHTML = `
      <button class="back" onclick="location.hash='#/'">← Overview</button>
      <div class="bld-head">
        <div>
          <div class="bld-addr">${esc(title(b.address))}</div>
          <div class="bld-sub">${esc(b.borough)} ${esc(b.zipcode)} · ${fmt(b.units)} units · ${esc(hist)}</div>
        </div>
        <span class="pill ${esc(b.risk_band)}">${BAND_LABEL[b.risk_band]} · ${fmt(b.risk_score, 1)}</span>
      </div>
      ${meter(b.risk_percentile)}
      <h3 style="margin-top:18px">Why this score</h3>
      <ul class="reasons">${reasons}</ul>
      <dl class="kv">
        <dt>Chance of an eviction</dt><dd>${fmt(b.risk_score, 1)}% in the next 6 months</dd>
        <dt>Among ${esc(SIZE_LABEL[b.size_band] || "similar")} buildings</dt><dd>${fmt(b.size_band_percentile, 1)}th percentile</dd>
        <dt>Per unit</dt><dd>${b.per_unit_rate == null ? "—" : fmt(b.per_unit_rate, 2) + " expected evictions per 100 units"} ${b.per_unit_percentile == null ? "" : "(" + fmt(b.per_unit_percentile, 0) + "th pct.)"}</dd>
        <dt>Owner</dt><dd>${esc(title(b.owner) || "—")}${b.owner_portfolio_size > 1 ? ` · ${fmt(b.owner_portfolio_size)} buildings in NYC` : ""}</dd>
        <dt>BBL</dt><dd>${esc(b.bbl)}</dd>
      </dl>
      <p class="links" style="margin-top:14px">
        <a href="https://hpdonline.nyc.gov/hpdonline/" target="_blank" rel="noopener">HPD Online</a>
        <a href="https://propertyinformationportal.nyc.gov/parcels/parcel/${esc(b.bbl)}" target="_blank" rel="noopener">Property portal</a>
        <a href="https://whoownswhat.justfix.org/bbl/${esc(b.bbl)}" target="_blank" rel="noopener">Who Owns What</a>
      </p>
      <p class="note">The score is the model's probability that a marshal executes at least one residential eviction in this building in the next two quarters (as of ${esc(b.as_of_quarter)}). Reasons are the factors that pushed this building's score up the most (SHAP values from the model), written with the building's own numbers.</p>`;
  }

  /* -------------------------------------------------------------- search */
  function initSearch() {
    const input = $("#q"), list = $("#results");
    let timer, items = [], active = -1;
    const close = () => { list.hidden = true; active = -1; };
    const choose = (i) => { if (items[i]) { location.hash = "#/b/" + items[i].bbl; input.value = title(items[i].address); close(); input.blur(); } };
    const paint = () => [...list.children].forEach((li, i) => li.setAttribute("aria-selected", i === active));
    input.addEventListener("input", () => {
      clearTimeout(timer);
      const q = input.value.trim();
      if (q.length < 3) return close();
      timer = setTimeout(async () => {
        items = await get("/search?limit=8&q=" + encodeURIComponent(q.replace(/\bave\b/i, "AVENUE").replace(/\bst\b/i, "STREET")));
        if (!items.length) items = await get("/search?limit=8&q=" + encodeURIComponent(q));
        list.innerHTML = items.length ? items.map((b, i) =>
          `<li role="option" data-i="${i}"><span class="r-addr">${esc(title(b.address))}</span><span class="r-meta">${esc(b.borough)} · <span class="pill ${b.risk_band}" style="padding:1px 7px;font-size:11px">${BAND_LABEL[b.risk_band]}</span></span></li>`).join("")
          : `<li class="muted">No 3+ unit residential building matches.</li>`;
        list.hidden = false; active = -1;
      }, 200);
    });
    list.addEventListener("mousedown", (e) => { const li = e.target.closest("li[data-i]"); if (li) choose(+li.dataset.i); });
    input.addEventListener("keydown", (e) => {
      if (list.hidden) return;
      if (e.key === "ArrowDown") { active = Math.min(items.length - 1, active + 1); paint(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { active = Math.max(0, active - 1); paint(); e.preventDefault(); }
      else if (e.key === "Enter") { choose(active < 0 ? 0 : active); e.preventDefault(); }
      else if (e.key === "Escape") close();
    });
    input.addEventListener("blur", () => setTimeout(close, 150));
  }

  /* ---------------------------------------------------------------- list */
  function listParams() {
    const p = new URLSearchParams({ rank_by: $("#l-rank").value, limit: $("#l-limit").value });
    if ($("#l-boro").value) p.set("borough", $("#l-boro").value);
    if (/^\d{5}$/.test($("#l-zip").value)) p.set("zipcode", $("#l-zip").value);
    if ($("#l-size").value) p.set("size", $("#l-size").value);
    return p;
  }
  async function loadList() {
    const p = listParams();
    $("#l-csv").href = API + "/top.csv?" + new URLSearchParams({ ...Object.fromEntries(p), limit: Math.max(200, +p.get("limit")) });
    $("#rank-hint").textContent = p.get("rank_by") === "risk"
      ? "Ranked by the chance of at least one eviction in the building. Large buildings rank high because they have more households at risk."
      : "Ranked by expected evictions per unit (a separate per-unit model). Mostly small buildings: fewer hits per building, but about 4× more evictions per apartment visited. Good for door-knocking.";
    $("#l-body").innerHTML = `<tr><td colspan="6" class="muted">Loading…</td></tr>`;
    const rows = await get("/top?" + p);
    $("#l-body").innerHTML = rows.map((b, i) => `<tr>
        <td class="num">${i + 1}</td>
        <td class="addr"><a href="#/b/${b.bbl}">${esc(title(b.address))}</a><small>${esc(b.borough)} ${esc(b.zipcode)}</small></td>
        <td class="num">${fmt(b.units)}</td>
        <td><span class="pill ${b.risk_band}">${fmt(b.risk_score, 1)}</span></td>
        <td class="num">${b.per_unit_rate == null ? "—" : fmt(b.per_unit_rate, 1)}</td>
        <td class="why">${esc((b.reasons || []).slice(0, 2).map((r) => r.text).join("; "))}</td>
      </tr>`).join("") || `<tr><td colspan="6" class="muted">No buildings match these filters.</td></tr>`;
  }
  function initList() {
    ["l-boro", "l-size", "l-rank", "l-limit"].forEach((id) => $("#" + id).addEventListener("change", loadList));
    $("#l-zip").addEventListener("input", (e) => { if (!e.target.value || /^\d{5}$/.test(e.target.value)) loadList(); });
  }

  /* --------------------------------------------------------------- about */
  async function renderAbout() {
    const el = $("#about");
    if (el.dataset.ready) return;
    const m = await get("/model");
    const t = m.final ? m.final.models : null;
    const rows = t ? [
      ["Size only (rank by units)", t["size only"]], ["Hand rule (past evictions, violations, heat)", t["hand rule"]],
      ["Logistic regression", t["logistic regression"]], ["Neural net (PyTorch MLP)", t["mlp (pytorch)"]],
      ["XGBoost (deployed)", t["xgboost"], true],
    ] : [];
    const tr = rows.map(([n, r, best]) => `<tr class="${best ? "best" : ""}"><td>${n}</td><td>${r.auc_roc.toFixed(3)}</td><td>${r.avg_precision.toFixed(3)}</td><td>${pct(r.precision_at_100, 0)}</td><td>${pct(r.precision_at_500, 0)}</td></tr>`).join("");
    const a = m.analysis || {};
    const cold = a.cold_start_share_of_positives;
    const prof = m.final && m.final.top500_profile;
    el.innerHTML = `
      <p class="eyebrow">How it works</p>
      <h1>A model trained on the past, tested on the most recent year</h1>
      <p class="lede">Eviction risk builds up in public records before a marshal ever shows up. This tool joins those records for every multi-unit building in the city and asks one question each quarter: will this building see an eviction in the next six months?</p>
      <div class="callout"><b>${t ? pct(t.xgboost.precision_at_100, 0) : "90%"}</b> of the 100 buildings flagged each quarter saw an eviction within six months on the held-out test year (${esc(m.splits.test.join("–"))}). Picking at random finds 2.5%.</div>
      <h2>Data</h2>
      <p>All public, from NYC Open Data, joined on each building's BBL: marshal-executed residential evictions (the label), 311 housing complaints to HPD (heat and hot water split out), HPD housing-code violations by hazard class, and MapPLUTO for the building universe, size, age, assessed value and owner. One row per building per quarter, 2018–2026, ${m.rows ? fmt(m.rows.train + m.rows.valid + m.rows.test) : "about 3 million"} labeled rows used for modeling.</p>
      <h2>Results on the held-out test year</h2>
      <p>Precision@k is the share of the k highest-ranked buildings that really saw an eviction, computed per quarter and averaged — what an outreach team visiting its top-k list would experience.</p>
      <div class="table-wrap"><table class="metric-table"><thead><tr><th>Model</th><th>AUC-ROC</th><th>Avg precision</th><th>Precision@100</th><th>Precision@500</th></tr></thead><tbody>${tr}</tbody></table></div>
      <div class="cols">
        <div>
          <h3>It finds buildings with no eviction history</h3>
          <p>${cold ? pct(cold, 0) : "Nearly half"} of test-year evictions hit buildings with no eviction in the prior two years. Among those, the model's top-500 list is about ${a.cold_start ? (a.cold_start["xgboost (full)"].precision_at_500 / a.cold_start["size only (units)"].precision_at_500).toFixed(1) : "2"}× as precise as ranking by size.</p>
        </div>
        <div>
          <h3>Small buildings are not crowded out</h3>
          <p>The main model favors big buildings, since more households means more chances of an eviction. Two ways around that: filter the outreach list by size (within 3–10 unit buildings the model's hit rate is still ${a.precision_at_200_by_size ? Math.round(a.precision_at_200_by_size["3-10 units"]["xgboost (full)"] / a.precision_at_200_by_size["3-10 units"].base_rate) : 13}× the base rate), or rank by a second, per-unit model${prof ? `. Ranked per unit, the list is almost all small buildings and reaches about ${(prof["xgboost per-unit rate"].evictions_per_1000_units / prof["xgboost (any eviction)"].evictions_per_1000_units).toFixed(0)}× as many evictions per apartment visited (${prof["xgboost per-unit rate"].evictions_per_1000_units.toFixed(0)} vs ${prof["xgboost (any eviction)"].evictions_per_1000_units.toFixed(0)} per 1,000 units), at the cost of a lower hit rate per building` : ""}.</p>
        </div>
      </div>
      <h2>Reading a score</h2>
      <p>The score is the model's probability of at least one executed eviction in the building in the next two quarters. Bands are relative: <b>high</b> is the top 2% of buildings citywide, <b>medium</b> the next 8%. Reasons come from SHAP values: the features that pushed this building's score up the most.</p>
      <h2>Limits</h2>
      <ul>
        <li>The label is executed evictions, not court filings, which are far more common but not on NYC Open Data.</li>
        <li>Buildings with one or two units (about 23% of evictions) are out of scope; HPD data mainly covers multiple dwellings.</li>
        <li>Scores describe buildings, not people. They are meant to direct outreach and legal help, never to screen tenants or set rents.</li>
        <li>Ownership changes, permits and Census rent burden are not yet in the model.</li>
      </ul>
      <p class="note">CPE 595 Applied Machine Learning · Sofiia Matsyhin · API docs at <a href="/docs">/docs</a></p>`;
    el.dataset.ready = 1;
  }

  /* -------------------------------------------------------------- router */
  function route() {
    const h = location.hash || "#/";
    const view = h.startsWith("#/list") ? "list" : h.startsWith("#/about") ? "about" : "map";
    for (const v of ["map", "list", "about"]) $("#view-" + v).hidden = v !== view;
    document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.view === view));
    if (view === "map") {
      setTimeout(() => map.invalidateSize(), 0);
      const m = h.match(/^#\/b\/(\d{10})/);
      m ? renderBuilding(m[1]) : renderOverview();
    } else if (view === "list") loadList();
    else renderAbout();
  }

  async function boot() {
    initMap();
    initSearch();
    initList();
    try {
      stats = await get("/stats");
      $("#asof").textContent = `${fmt(stats.buildings)} buildings · scored ${stats.as_of_quarter}`;
    } catch (e) { $("#asof").textContent = "API unavailable"; }
    window.addEventListener("hashchange", route);
    route();
  }
  boot();
})();
