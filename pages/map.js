import { Map as MapLibre, NavigationControl, ScaleControl } from "./vendor/maplibre-gl.mjs";

const byId = (id) => document.getElementById(id);
const status = byId("map-status");
const detail = byId("map-detail");
const historySelect = byId("map-history");
const regionSelect = byId("map-region");
const kindSelect = byId("map-kind");
const unsure = byId("map-unsure");
const satellite = byId("map-satellite");
const imageryYear = byId("map-imagery-year");
const bounds = {
  all: [[80.0, 26.3], [88.4, 30.8]],
  langtang: [[84.5, 27.7], [86.4, 29.6]],
  everest: [[85.8, 27.3], [87.7, 29.2]],
};
const empty = { type: "FeatureCollection", features: [] };
const colors = ["match", ["get", "kind"], "lake", "#128b9c", "#7650ae"];
const shape = (id, type, source, paint) => ({ id, type, source, paint });
const resultLayers = ["time-series", "detections", "outlines-fill"];
const format = new Intl.NumberFormat("en", { maximumFractionDigits: 5 });
const files = new Map();
let map;

function element(tag, content) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  return node;
}

async function json(file) {
  const response = await fetch(new URL(file, import.meta.url));
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return response.json();
}

function marker(entry) {
  return {
    type: "Feature",
    geometry: { type: "Point", coordinates: entry.center },
    properties: { id: entry.id, kind: entry.kind, status: entry.status ?? "" },
  };
}

function style() {
  return {
    version: 8,
    sources: {
      borders: { type: "geojson", data: new URL("./map-data/borders.geojson", import.meta.url).href,
        attribution: '<a href="https://www.openstreetmap.org/copyright">© OpenStreetMap contributors</a>' },
      outlines: { type: "geojson", data: empty },
      detections: { type: "geojson", data: empty },
      histories: { type: "geojson", data: empty },
      selection: { type: "geojson", data: empty },
    },
    layers: [
      { id: "background", type: "background", paint: { "background-color": "#e4e9e7" } },
      shape("land", "fill", "borders", { "fill-color": "#f7f7ef" }),
      shape("borders", "line", "borders", { "line-color": "#6a837c", "line-width": 1 }),
      shape("outlines-fill", "fill", "outlines", { "fill-color": colors, "fill-opacity": .12 }),
      shape("outlines-casing", "line", "outlines", { "line-color": "#192927", "line-width": 3.6, "line-opacity": .8 }),
      shape("outlines-line", "line", "outlines", {
        "line-color": ["match", ["get", "kind"], "lake", "#54dce9", "#cdabff"],
        "line-width": 1.6,
      }),
      shape("detections", "circle", "detections", {
        "circle-color": colors, "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 2.5, 14, 5],
        "circle-stroke-width": 1, "circle-stroke-color": "#fff",
      }),
      shape("time-series", "circle", "histories", {
        "circle-color": "#ffc147", "circle-radius": 6, "circle-stroke-width": 1.5,
        "circle-stroke-color": "#493300",
      }),
      shape("selection", "circle", "selection", {
        "circle-color": "transparent", "circle-radius": 9, "circle-stroke-width": 2,
        "circle-stroke-color": "#152e2d",
      }),
    ],
  };
}

function chart(series, comparison, metric) {
  const points = [...series, ...comparison];
  const years = points.map(([year]) => year);
  const values = points.map(([, value]) => value);
  const first = Math.min(...years), last = Math.max(...years);
  const low = Math.min(...values), high = Math.max(...values);
  const padding = (high - low || Math.abs(high) || 1) * .08;
  const canvas = element("canvas");
  canvas.width = 560;
  canvas.height = 250;
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  const left = 70, right = 535, top = 28, bottom = 213;
  const x = (year) => first === last ? (left + right) / 2 : left + (year - first) * (right - left) / (last - first);
  const y = (value) => bottom - (value - low + padding) * (bottom - top) / (high - low + 2 * padding);
  ctx.font = "16px system-ui";
  ctx.fillStyle = "#17312f";
  ctx.fillText(metric, left, 19);
  for (let i = 0; i <= 4; i++) {
    const value = low - padding + (high - low + 2 * padding) * i / 4;
    const row = y(value);
    ctx.strokeStyle = "#d5ded7";
    ctx.beginPath(); ctx.moveTo(left, row); ctx.lineTo(right, row); ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(Number(value.toPrecision(3)).toString(), left - 8, row + 5);
  }
  ctx.textAlign = "center";
  for (let year = first; year <= last; year++) ctx.fillText(year, x(year), 238);
  for (const [data, color] of [[series, "#13756c"], [comparison, "#956116"]]) {
    ctx.fillStyle = ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    data.forEach(([year, value], index) => {
      const [previousYear, previous] = data[index - 1] ?? [];
      if (year - previousYear === 1) {
        ctx.beginPath(); ctx.moveTo(x(previousYear), y(previous)); ctx.lineTo(x(year), y(value)); ctx.stroke();
      }
      ctx.beginPath(); ctx.arc(x(year), y(value), 4, 0, Math.PI * 2); ctx.fill();
    });
  }
  return canvas;
}

function history(entry) {
  const { series = [], comparison = [], metric } = entry;
  if (!series.length && !comparison.length) return element("p", "No yearly measurements are published for this entry.");

  const block = element("section");
  block.className = "measurement-series";
  block.append(element("h4", metric), chart(series, comparison, metric));
  if (comparison.length) block.append(element("p", "Teal: Himal Watch · Brown: Glacial Lake Observatory"));
  const data = element("details");
  data.append(element("summary", "Yearly values"));
  const table = element("table");
  const header = table.createTHead().insertRow();
  for (const label of ["Year", "Himal Watch", ...(comparison.length ? ["Published"] : [])]) {
    const cell = element("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const measured = new Map(series), published = new Map(comparison);
  const years = [...new Set([...measured.keys(), ...published.keys()])].sort((a, b) => a - b);
  const body = table.createTBody();
  for (const year of years) {
    const row = body.insertRow();
    for (const value of [year, measured.get(year), ...(comparison.length ? [published.get(year)] : [])]) {
      row.insertCell().textContent = value === undefined ? "—" : format.format(value);
    }
  }
  data.append(table);
  block.append(data);
  return block;
}

function show(entry, choices) {
  map.getSource("selection").setData(marker(entry));
  detail.replaceChildren(element("h3", entry.title));
  detail.append(element("p", [entry.kind, entry.country, entry.status].filter(Boolean).join(" · ")));
  const measures = element("dl");
  for (const [name, value] of Object.entries(entry.measurements)) {
    measures.append(element("dt", name), element("dd", Number.isFinite(Number(value)) ? format.format(Number(value)) : value));
  }
  if (measures.children.length) detail.append(measures);
  if (entry.note) detail.append(element("p", entry.note));
  detail.append(history(entry));
  const source = element("a", "Download source CSV");
  source.href = new URL(`./results/${entry.source}`, import.meta.url);
  source.download = "";
  detail.append(source);
  if (choices?.length > 1) {
    const other = element("details");
    other.append(element("summary", "Other results at this point"));
    for (const choice of choices.filter((candidate) => candidate.id !== entry.id)) {
      const button = element("button", choice.title);
      button.type = "button";
      button.onclick = () => show(choice, choices);
      other.append(button);
    }
    detail.append(other);
  }
}

function filters() {
  const kind = kindSelect.value;
  const byKind = kind === "lake" ? ["==", ["get", "kind"], "lake"]
    : ["!=", ["get", "kind"], "lake"];
  const forHistory = kind ? byKind : null;
  const forDetection = ["all", ...(kind ? [byKind] : []), ...(unsure.checked ? [] : [["==", ["get", "status"], "accepted"]])];
  for (const layer of ["detections", "outlines-fill", "outlines-casing", "outlines-line"]) map.setFilter(layer, forDetection);
  map.setFilter("time-series", forHistory);
}

async function start() {
  const histories = await json("./map-data/history.json");
  const entries = new Map(histories.map((entry) => [entry.id, entry]));
  map = new MapLibre({ container: "results-map", style: style(), bounds: bounds.all,
    fitBoundsOptions: { padding: 30 }, maxZoom: 16, renderWorldCopies: false });
  map.addControl(new NavigationControl({ showCompass: false }));
  map.addControl(new ScaleControl(), "bottom-left");
  await new Promise((resolve) => map.once("load", resolve));
  map.getSource("histories").setData({ ...empty, features: histories.map(marker) });

  let revision = 0;
  async function showRegion() {
    const current = ++revision;
    const selected = regionSelect.value;
    const regions = selected === "all" ? ["langtang", "everest"] : [selected];
    status.textContent = "Loading regional detections…";
    map.fitBounds(bounds[selected], { padding: 30, duration: 500 });
    try {
      const results = await Promise.all(regions.map((name) => {
        if (!files.has(name)) {
          files.set(name, json(`./map-data/${name}.json`).catch((error) => {
            files.delete(name);
            throw error;
          }));
        }
        return files.get(name);
      }));
      if (current !== revision) return;
      const detections = results.flatMap((data) => data.entries);
      for (const entry of detections) entries.set(entry.id, entry);
      map.getSource("detections").setData({ ...empty, features: detections.map(marker) });
      map.getSource("outlines").setData({ ...empty, features: results.flatMap((data) => data.outlines.features) });
      status.textContent = "Select a marker or outline to see its measurements.";
    } catch (error) {
      if (current === revision) status.textContent = "Regional detections could not load. Choose a region to retry.";
      console.error(error);
    }
  }

  const options = histories.filter((entry) => entry.series.length || entry.comparison?.length);
  options.sort((a, b) => Number(!a.id.startsWith("named-")) - Number(!b.id.startsWith("named-"))
    || a.title.localeCompare(b.title));
  for (const entry of options) historySelect.add(new Option(entry.title, entry.id));
  historySelect.onchange = () => {
    const entry = entries.get(historySelect.value);
    if (!entry) return;
    kindSelect.value = "";
    filters();
    map.easeTo({ center: entry.center, zoom: 12 });
    show(entry);
  };
  regionSelect.onchange = showRegion;
  kindSelect.onchange = unsure.onchange = filters;
  function updateBasemap() {
    if (map.getLayer("satellite")) {
      map.removeLayer("satellite");
      map.removeSource("satellite");
    }
    imageryYear.disabled = !satellite.checked;
    if (!satellite.checked) return;

    const year = imageryYear.value;
    const layer = year === "2016" ? "s2cloudless_3857" : `s2cloudless-${year}_3857`;
    const dataYears = { "2016": "2016 &amp; 2017", "2018": "2017 &amp; 2018" }[year] ?? year;
    map.addSource("satellite", {
      type: "raster",
      tiles: [`https://tiles.maps.eox.at/wmts/1.0.0/${layer}/default/g/{z}/{y}/{x}.jpg`],
      tileSize: 256,
      maxzoom: 14,
      attribution: `<a href="https://cloudless.eox.at/">Sentinel-2 cloudless</a> by EOX IT Services GmbH (Contains modified Copernicus Sentinel data ${dataYears})`,
    });
    map.addLayer({ id: "satellite", type: "raster", source: "satellite" }, "borders");
  }
  satellite.onchange = imageryYear.onchange = updateBasemap;
  updateBasemap();
  for (const input of [regionSelect, kindSelect, unsure, historySelect, satellite]) input.disabled = false;
  filters();
  map.on("click", (event) => {
    const { x, y } = event.point;
    const hits = map.queryRenderedFeatures([[x - 5, y - 5], [x + 5, y + 5]], { layers: resultLayers });
    const choices = [...new Set(hits.map((hit) => hit.properties.id))].map((id) => entries.get(id)).filter(Boolean);
    if (choices.length) {
      historySelect.value = "";
      show(choices[0], choices);
    }
  });
  for (const layer of resultLayers) {
    map.on("mouseenter", layer, () => { map.getCanvas().style.cursor = "pointer"; });
    map.on("mouseleave", layer, () => { map.getCanvas().style.cursor = ""; });
  }
  await showRegion();
}

start().catch((error) => {
  status.textContent = "The map could not start. The figures and downloads below are still available.";
  console.error(error);
});
