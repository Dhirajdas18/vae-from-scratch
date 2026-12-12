import { decodeWeights, decode } from "./decoder.js";

const CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
  "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"];
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const checked = (name) => document.querySelector(`input[name=${name}]:checked`).value;
// file key of the chosen network: ae, vae (beta 1, topic 2's files) or vae-b<beta>
function selectedKey() {
  if (checked("model") !== "vae") return checked("model");
  return checked("beta") === "1" ? "vae" : `vae-b${checked("beta")}`;
}
const nameOf = (k) => ({ ae: "plain autoencoder", cvae: "conditional VAE" })[k]
  ?? `VAE (β ${k === "vae" ? "1" : k.slice(5)})`;
const loaded = {};  // kind -> promise of [decoder weights, map], fetched once on first use
function fetchModel(kind) {
  loaded[kind] ??= Promise.all([`weights/${kind}-s0.json`, `data/map-${kind}.json`].map((u) =>
    fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json(); })))
    .then(([w, m]) => [decodeWeights(w), m])
    .catch((e) => { delete loaded[kind]; throw e; });  // a failed fetch may be retried
  return loaded[kind];
}
const gridPts = fetch("data/grid.json").then((r) => { if (!r.ok) throw new Error(`grid: ${r.status}`); return r.json(); });
let kind = "ae", p, map, x0, x1, y0, y1;
async function useModel(k) {
  const [weights, m] = await fetchModel(k);
  if (selectedKey() !== k) return false;  // switched again meanwhile
  kind = k; p = weights; map = m;
  walkLine = lastWalk = null;
  clearStrip();
  [[x0, x1], [y0, y1]] = map.range;
  z = [...map.z[map.label.indexOf(0)]];  // start on a real T-shirt
  return true;
}
const canvas = $("map"), ctx = canvas.getContext("2d");
const pic = $("pic").getContext("2d"), img = pic.createImageData(28, 28);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
let z;
let show = -1;
let walkLine = null, walkAnim = 0, walking = false, lastWalk = null;
let ask = 0;  // the class the conditional VAE is asked for
// the conditional decoder takes [z1, z2, one-hot class]; the others take [z1, z2]
const decodeAt = (zz) => decode(p, kind === "cvae" ? [...zz, ...CLASSES.map((_, i) => +(i === ask))] : zz);

for (const [i, name] of CLASSES.entries()) {
  $("show").add(new Option(name, i));
  $("ask").add(new Option(name, i));
  $("from").add(new Option(name, i, i === 0, i === 0));
  $("to").add(new Option(name, i, i === 9, i === 9));
}

function size() {
  const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
}
const toPx = ([a, b]) => [(a - x0) / (x1 - x0) * canvas.width, (1 - (b - y0) / (y1 - y0)) * canvas.height];

function drawMap() {
  const dpr = devicePixelRatio || 1, r = 2 * dpr;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const dot = css("--dot"), accent = css("--accent");
  for (const pass of [false, true]) {  // highlighted class on top
    ctx.fillStyle = pass ? accent : dot;
    for (let i = 0; i < map.z.length; i++) {
      if ((map.label[i] === show) !== pass) continue;
      const [x, y] = toPx(map.z[i]);
      ctx.fillRect(x - r / 2, y - r / 2, r, r);
    }
  }
  if (walkLine) {
    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = accent;
    ctx.beginPath(); ctx.moveTo(...toPx(walkLine[0])); ctx.lineTo(...toPx(walkLine[1])); ctx.stroke();
  }
  const [x, y] = toPx(z);
  ctx.lineWidth = 2.5 * dpr;
  ctx.strokeStyle = "#fff";
  ctx.beginPath(); ctx.arc(x, y, 9 * dpr, 0, 2 * Math.PI); ctx.stroke();
  ctx.lineWidth = 2 * dpr;
  ctx.strokeStyle = css("--ink");
  ctx.beginPath(); ctx.arc(x, y, 9 * dpr, 0, 2 * Math.PI); ctx.stroke();
}

function drawPic() {
  const x = decodeAt(z);
  for (let i = 0; i < 784; i++) {
    const v = Math.round(255 * (1 - x[i]));  // dark clothes on white, like the README charts
    img.data.set([v, v, v, 255], 4 * i);
  }
  pic.putImageData(img, 0, 0);
}

const gctx = $("grid").getContext("2d"), gimg = gctx.createImageData(336, 336);
function drawGrid() {
  return paintGrid().catch(() => {
    gctx.clearRect(0, 0, 336, 336);
    $("grid-note").textContent = "Could not load the grid. Reload the page to try again.";
  });
}
async function paintGrid() {
  const g = await gridPts, n = g.n;
  for (let c = 0; c < n * n; c++) {
    const x = decodeAt(g.z[c]), ox = (c % n) * 28, oy = Math.floor(c / n) * 28;
    for (let i = 0; i < 784; i++) {
      const v = Math.round(255 * (1 - x[i])), o = 4 * ((oy + Math.floor(i / 28)) * 336 + ox + (i % 28));
      gimg.data[o] = gimg.data[o + 1] = gimg.data[o + 2] = v;
      gimg.data[o + 3] = 255;
    }
  }
  gctx.putImageData(gimg, 0, 0);
}
$("grid").addEventListener("click", async (ev) => {
  const r = ev.currentTarget.getBoundingClientRect();  // read before await: currentTarget is reset after
  const g = await gridPts.catch(() => null);
  if (!g) return;
  const col = clamp(Math.floor((ev.clientX - r.left) / r.width * g.n), 0, g.n - 1);
  const row = clamp(Math.floor((ev.clientY - r.top) / r.height * g.n), 0, g.n - 1);
  z = [clamp(g.z[row * g.n + col][0], x0, x1), clamp(g.z[row * g.n + col][1], y0, y1)];
  render();
  announce();
});
function normal() {  // one standard normal draw (Box-Muller)
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}
$("dream").addEventListener("click", () => {
  // shortcut: clamped to the drawn map range, so a rare far draw (beyond about 2.5) sits on the edge
  z = [clamp(normal(), x0, x1), clamp(normal(), y0, y1)];
  render();
  announce();
});

const sctx = $("strip").getContext("2d"), simg = sctx.createImageData(336, 28);
function clearStrip() {
  sctx.clearRect(0, 0, 336, 28);
  $("strip").setAttribute("aria-label", "Walk strip: press Walk to fill it.");
}
function drawStrip(a, b, from, to) {
  for (let f = 0; f < 12; f++) {
    const t = f / 11, x = decodeAt([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(255 * (1 - x[i])), o = 4 * (Math.floor(i / 28) * 336 + f * 28 + (i % 28));
      simg.data[o] = simg.data[o + 1] = simg.data[o + 2] = v;
      simg.data[o + 3] = 255;
    }
  }
  sctx.putImageData(simg, 0, 0);
  $("strip").setAttribute("aria-label", `12 pictures on the walk from ${from} to ${to}${asked()}.`);
}
const asked = () => kind === "cvae" ? `, every stop drawn as a ${CLASSES[ask]}` : "";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const easeInOut = (t) => t < 0.5 ? 8 * t ** 4 : 1 - (2 - 2 * t) ** 4 / 2;  // strong in-out (quart)
$("walk").addEventListener("click", () => {
  const ca = Number($("from").value), cb = Number($("to").value);
  // the map file holds the first 200 test pictures of each class in test order: its first of a
  // class is the first test picture of that class, the README walks' rule
  const a = map.z[map.label.indexOf(ca)], b = map.z[map.label.indexOf(cb)];
  walkLine = [a, b];
  lastWalk = [a, b, CLASSES[ca], CLASSES[cb]];
  drawStrip(...lastWalk);
  const done = () => {
    z = [...b];
    render();
    $("readout").textContent = `${nameOf(kind)}: walked from the first ${CLASSES[ca]} to the first ${CLASSES[cb]} in the test set. The strip below shows 12 stops${asked()}.`;
  };
  cancelAnimationFrame(frame);
  cancelAnimationFrame(walkAnim);
  walking = false;
  if (reduceMotion.matches) return done();
  const t0 = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - t0) / 1200), e = easeInOut(t);
    z = [a[0] + e * (b[0] - a[0]), a[1] + e * (b[1] - a[1])];
    paint();
    if (t < 1) walkAnim = requestAnimationFrame(step); else { walking = false; done(); }
  };
  walking = true;
  walkAnim = requestAnimationFrame(step);
});

function nearby(k = 15) {
  const d = map.z.map(([a, b], i) => [((a - z[0]) / (x1 - x0)) ** 2 + ((b - z[1]) / (y1 - y0)) ** 2, i]);
  d.sort((a, b) => a[0] - b[0]);
  const counts = new Array(10).fill(0);
  for (const [, i] of d.slice(0, k)) counts[map.label[i]]++;
  const top = counts.indexOf(Math.max(...counts));
  return `${CLASSES[top]} (${counts[top]} of the ${k} nearest)`;
}

const fmt = (v) => v.toFixed(2).replace("-", "−");
let frame = 0;
function paint() {
  drawMap();
  drawPic();
  $("coords").textContent = `z₁ ${fmt(z[0])}, z₂ ${fmt(z[1])}`;
}
function stopWalk() {
  cancelAnimationFrame(walkAnim);
  walking = false;
}
// redraw without moving the ring: a walk in progress keeps going (its next step repaints)
const redraw = () => { if (!walking) render(); };
function render() {
  stopWalk();  // any move of the ring stops a walk in progress
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(paint);
}
function announce() {
  if (kind === "cvae") {
    $("readout").textContent = `${nameOf(kind)}: drawing a ${CLASSES[ask]} at z₁ ${fmt(z[0])}, z₂ ${fmt(z[1])}.`;
    return;
  }
  $("readout").textContent = `${nameOf(kind)}: at z₁ ${fmt(z[0])}, z₂ ${fmt(z[1])}. Nearby real pictures are mostly ${nearby()}.`;
}

function moveTo(ev) {
  const r = canvas.getBoundingClientRect();
  z = [clamp(x0 + (ev.clientX - r.left) / r.width * (x1 - x0), x0, x1),
    clamp(y1 - (ev.clientY - r.top) / r.height * (y1 - y0), y0, y1)];
  render();
}
canvas.addEventListener("pointerdown", (ev) => { canvas.setPointerCapture(ev.pointerId); moveTo(ev); });
canvas.addEventListener("pointermove", (ev) => { if (canvas.hasPointerCapture(ev.pointerId)) moveTo(ev); });
canvas.addEventListener("pointerup", announce);
canvas.addEventListener("keydown", (ev) => {
  const step = (ev.shiftKey ? 0.1 : 0.02);
  const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[ev.key];
  if (!d) return;
  ev.preventDefault();
  z = [clamp(z[0] + d[0] * step * (x1 - x0), x0, x1), clamp(z[1] + d[1] * step * (y1 - y0), y0, y1)];
  render();
});
canvas.addEventListener("keyup", (ev) => { if (ev.key.startsWith("Arrow")) announce(); });
$("show").addEventListener("change", (ev) => { show = Number(ev.target.value); redraw(); });
$("ask").addEventListener("change", (ev) => {
  ask = Number(ev.target.value);
  drawGrid();
  if (lastWalk) drawStrip(...lastWalk);
  redraw();
  announce();
});
for (const r of document.querySelectorAll("input[name=model], input[name=beta]")) {
  r.addEventListener("change", async () => {
    stopWalk();  // its steps would keep drawing the old network while the new one loads
    setFieldsets();
    const k = selectedKey();
    try {
      if (!(await useModel(k))) return;
      drawGrid();
    } catch {
      $("readout").textContent = `Could not load the ${nameOf(k)}. Check the connection and pick it again.`;
      return;
    }
    render();
    announce();
  });
}
// the browser may restore the last checked radios on reload: start with whichever are checked
function setFieldsets() {
  $("beta-set").disabled = checked("model") !== "vae";
  $("ask-set").disabled = checked("model") !== "cvae";
}
setFieldsets();
ask = Number($("ask").value);  // the browser may restore the last choice
await useModel(selectedKey());
drawGrid();
new ResizeObserver(() => { size(); redraw(); }).observe(canvas);
size();
render();
announce();
