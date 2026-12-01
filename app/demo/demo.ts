/* The live drawing on its own: replays a recorded trace (the window is not needed). Built by
   app/demo/build.ts into one self-contained HTML page. */

import { LiveTrace, replay } from "../src/lib/livetrace";

declare const TRACES: { name: string; image: string; text: string; placed: [number, number, number, number]; tokens: number }[];

const pick = document.getElementById("pick") as HTMLSelectElement;
const speed = document.getElementById("speed") as HTMLSelectElement;
const penSel = document.getElementById("pen") as HTMLSelectElement;
const img = document.getElementById("img") as HTMLImageElement;
const stat = document.getElementById("stat")!;
let stop: (() => void) | null = null;
let live: LiveTrace | null = null;

for (const [i, t] of TRACES.entries()) pick.add(new Option(t.name, String(i)));

function run() {
  stop?.();
  live?.dispose();
  const t = TRACES[Number(pick.value)];
  img.src = t.image;
  live = new LiveTrace(document.getElementById("draw")!, document.getElementById("code")!, { pen: penSel.value as "pen" | "cursor" });
  live.prepared(t.placed);
  const tps = Number(speed.value);
  const t0 = performance.now();
  live.drawer.onProgress = (drawn, total) => {
    const s = (performance.now() - t0) / 1000;
    stat.textContent = `${drawn} / ${total} shapes drawn - ${Math.round((live!.chars / 3.6) | 0)} tokens - ${s.toFixed(1)} s`;
  };
  stop = replay(live, t.text, tps);
}

for (const el of [pick, speed, penSel]) el.addEventListener("change", run);
document.getElementById("again")!.addEventListener("click", run);
run();
