import { decodeWeights, decode } from "./decoder.js";

const CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
  "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"];
const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const [w, map] = await Promise.all(["weights/ae-s0.json", "data/map-ae.json"].map((u) =>
  fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: ${r.status}`); return r.json(); })));
const p = decodeWeights(w);
const [[x0, x1], [y0, y1]] = map.range;
const canvas = $("map"), ctx = canvas.getContext("2d");
const pic = $("pic").getContext("2d"), img = pic.createImageData(28, 28);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const first = map.label.indexOf(0);
let z = [...map.z[first]];  // start on a real T-shirt
let show = -1;

for (const [i, name] of CLASSES.entries()) $("show").add(new Option(name, i));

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
  const [x, y] = toPx(z);
  ctx.lineWidth = 2.5 * dpr;
  ctx.strokeStyle = "#fff";
  ctx.beginPath(); ctx.arc(x, y, 9 * dpr, 0, 2 * Math.PI); ctx.stroke();
  ctx.lineWidth = 2 * dpr;
  ctx.strokeStyle = css("--ink");
  ctx.beginPath(); ctx.arc(x, y, 9 * dpr, 0, 2 * Math.PI); ctx.stroke();
}

function drawPic() {
  const x = decode(p, z);
  for (let i = 0; i < 784; i++) {
    const v = Math.round(255 * (1 - x[i]));  // dark clothes on white, like the README charts
    img.data.set([v, v, v, 255], 4 * i);
  }
  pic.putImageData(img, 0, 0);
}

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
function render() {
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    drawMap();
    drawPic();
    $("coords").textContent = `z₁ ${fmt(z[0])}, z₂ ${fmt(z[1])}`;
  });
}
function announce() {
  $("readout").textContent = `At z₁ ${fmt(z[0])}, z₂ ${fmt(z[1])}. Nearby real pictures are mostly ${nearby()}.`;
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
$("show").addEventListener("change", (ev) => { show = Number(ev.target.value); render(); });
new ResizeObserver(() => { size(); render(); }).observe(canvas);
size();
render();
announce();
