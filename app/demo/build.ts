/* bun app/demo/build.ts <out.html> <trace dir>...
   Bundles demo.ts and inlines recorded traces (each dir: input image + output.txt, e.g.
   bench/out/llamacpp-B-q8/chart) into one self-contained page: the drawing demo. */

import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { basename, join } from "node:path";

const [out, ...dirs] = process.argv.slice(2);
const IMAGES = join(import.meta.dir, "../../bench/eval/images");

/* Python's round(): half to even (ImageOps.pad) */
const pyRound = (x: number) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));

/* the image's box in the 2048 square, as crates/limn-core/src/prepare.rs pads it */
function placedFor(w: number, h: number): [number, number, number, number] {
  const S = 2048;
  if (w / h === 1) return [0, 0, S, S];
  if (w / h > 1) {
    const nh = pyRound((h / w) * S);
    return [0, pyRound((S - nh) * 0.5), S, nh];
  }
  const nw = pyRound((w / h) * S);
  return [pyRound((S - nw) * 0.5), 0, nw, S];
}

const traces = dirs.map((dir) => {
  const name = basename(dir);
  const text = readFileSync(join(dir, "output.txt"), "utf8").replace(/\r\n/g, "\n");
  const png = readFileSync(join(IMAGES, `${name}.png`));
  const image = `data:image/png;base64,${png.toString("base64")}`;
  const placed = placedFor(png.readUInt32BE(16), png.readUInt32BE(20)); // PNG IHDR width, height
  const metricsPath = join(dir, "metrics.json");
  const tokens = existsSync(metricsPath) ? JSON.parse(readFileSync(metricsPath, "utf8")).tokens ?? 0 : 0;
  return { name, image, text, placed, tokens };
});

const bundle = await Bun.build({ entrypoints: [join(import.meta.dir, "demo.ts")], minify: true, target: "browser" });
if (!bundle.success) throw new Error(bundle.logs.join("\n"));
const js = await bundle.outputs[0].text();
const css = readFileSync(join(import.meta.dir, "../src/livetrace.css"), "utf8");

/* ARTIFACT=1: the page body only (a host wraps it in its own document skeleton) */
const artifact = process.env.ARTIFACT === "1";
const head = `<title>Limn Live Drawing</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* layout: a control bar over three panels (image | drawing | code), stacked on narrow screens */
:root { --bg:#0e0e10; --bar:#151518; --fg:#e8e8ec; --muted:#9a9aa3; --line:#2a2a30; --paper:#fbfaf6; --paper-2:#121214; --ink-2:#cfcfd6; --accent:#e8a33d; color-scheme: dark; }
html, body { height:100%; }
body { margin:0; background:var(--bg); color:var(--fg); font:13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
.bar { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; padding-block:10px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); border-bottom:1px solid var(--line); background:var(--bar); }
.bar b { letter-spacing:.16em; font-size:11px; color:var(--accent); }
.bar .what { color:var(--muted); }
.bar select, .bar button { background:var(--bg); color:var(--fg); border:1px solid var(--line); padding:5px 9px; font:inherit; border-radius:2px; }
.bar button:focus-visible, .bar select:focus-visible { outline:2px solid var(--accent); outline-offset:1px; }
#stat { margin-left:auto; font:11px ui-monospace, "Cascadia Code", Consolas, monospace; color:var(--muted); font-variant-numeric:tabular-nums; }
main { padding-block:12px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); height:calc(100% - 58px); box-sizing:border-box; }
.lt-panels { height:100%; }
${css}
.lt-panel { min-width:0; }
@media (max-width: 760px) {
  main { height:auto; }
  .lt-panels { grid-template-columns:1fr; }
  .lt-panel { height:62vw; min-height:240px; }
  #stat { margin-left:0; width:100%; }
}
</style>`;
const bodyHtml = `<div class="bar"><b>LIMN</b><span class="what">a real trace, replayed: the pen draws each element as the model writes it</span>
<label><span class="what">Image</span> <select id="pick"></select></label>
<label><span class="what">Speed</span> <select id="speed"><option value="260" selected>260 tok/s (llama.cpp Q8_0)</option><option value="80">80 tok/s</option><option value="30">30 tok/s</option></select></label>
<label><span class="what">Tool</span> <select id="pen"><option value="pen" selected>pen</option><option value="cursor">mouse pointer</option></select></label>
<button id="again" type="button">Draw again</button><span id="stat"></span></div>
<main><div class="lt-panels">
<div class="lt-panel"><span class="lt-label">Image</span><img id="img" class="lt-image" alt="the input image"></div>
<div class="lt-panel"><span class="lt-label">Drawing</span><div id="draw" class="pd-host"></div></div>
<div class="lt-panel"><span class="lt-label">SVG</span><div id="code" style="position:absolute;inset:0"></div></div>
</div></main>
<script>const TRACES = ${JSON.stringify(traces).replace(/</g, "\\u003c")};</script>
<script type="module">${js}</script>`;
const html = artifact
  ? `${head}\n${bodyHtml}\n`
  : `<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">\n${head}</head><body>\n${bodyHtml}\n</body></html>`;
writeFileSync(out, html);
console.log(`${out}: ${(html.length / 1024).toFixed(0)} KB, ${traces.length} traces`);
