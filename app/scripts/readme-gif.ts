/* The README's animated preview: record the real window tracing one image, from the empty Trace
   page to the finished SVG, as PNG frames with their times (DevTools' screencast: a frame for every
   repaint). Folder paths on screen are cut to file names (no local paths in a published image).
   A first trace of <warm-up image> starts the engine before recording, as a second trace finds it
   warm. Start the window with the test-only DevTools port first:
     bunx tauri dev --config src-tauri/tauri.e2e.conf.json
   then: bun scripts/readme-gif.ts <warm-up image> <image> <out dir> <frames dir> [dark|light]
   and make the GIF: scripts/uv-dev.sh run --no-project --with pillow python -I scripts/frames-to-gif.py
   <frames dir> docs/images/limn-demo.gif */

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [warmup, image, outDir, framesDir, theme = "dark"] = process.argv.slice(2);
if (!warmup || !image || !outDir || !framesDir) {
  throw new Error("usage: bun scripts/readme-gif.ts <warm-up image> <image> <out dir> <frames dir> [dark|light]");
}
mkdirSync(framesDir, { recursive: true });

async function pageTarget(): Promise<string> {
  for (let i = 0; i < 300; i++) {
    try {
      const list = (await (await fetch("http://127.0.0.1:9334/json")).json()) as { type: string; url: string; webSocketDebuggerUrl: string }[];
      const page = list.find((t) => t.type === "page" && t.url.includes("localhost:1431"));
      if (page) return page.webSocketDebuggerUrl;
    } catch {
      /* not up yet */
    }
    await Bun.sleep(1000);
  }
  throw new Error("the window's DevTools port did not answer");
}

const ws = new WebSocket(await pageTarget());
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0;
const pending = new Map<number, (v: any) => void>();
const frames: { file: string; t: number }[] = [];
let lastKept = -1;
ws.addEventListener("message", (m) => {
  const msg = JSON.parse(String(m.data));
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)!(msg);
    pending.delete(msg.id);
  } else if (msg.method === "Page.screencastFrame") {
    const { data, metadata, sessionId } = msg.params;
    send("Page.screencastFrameAck", { sessionId });
    const t = metadata.timestamp as number;
    if (lastKept < 0 || t - lastKept >= 1 / 20) {
      lastKept = t;
      const file = `frame-${String(frames.length).padStart(5, "0")}.png`;
      writeFileSync(join(framesDir, file), Buffer.from(data, "base64"));
      frames.push({ file, t });
    }
  }
});
function send(method: string, params: object = {}) {
  return new Promise<any>((r) => {
    const i = ++id;
    pending.set(i, r);
    ws.send(JSON.stringify({ id: i, method, params }));
  });
}
const evaluate = async (expr: string) =>
  (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
// a fresh page (no store module this script imported before), then the store module the page
// itself runs: after a hot reload Vite serves it as /src/lib/store.ts?t=<time>, even across page
// reloads, and importing plain /src/lib/store.ts would give this script a second store that
// hears no trace events (it waited forever on "starting")
await send("Page.reload", { ignoreCache: true });
await Bun.sleep(5000);
const storeUrl: string = await evaluate(`(() => {
  const urls = performance.getEntriesByType("resource").map((e) => e.name).filter((n) => n.includes("/src/lib/store.ts"));
  const stamp = (u) => Number(new URL(u).searchParams.get("t") ?? 0);
  return urls.sort((a, b) => stamp(a) - stamp(b)).at(-1) ?? "/src/lib/store.ts";
})()`);
console.log(`store: ${storeUrl}`);
const store = `await import(${JSON.stringify(storeUrl)})`;
const waitTrace = async () => {
  for (let i = 0; i < 900; i++) {
    await Bun.sleep(500);
    if (!(await evaluate(`import(${JSON.stringify(storeUrl)}).then((s) => !!s.job()?.running)`))) return;
  }
  throw new Error("the trace did not finish in 7.5 minutes");
};
// the pen has drawn the last shape: the drawer hides it once the trace ended and its queue is empty
const waitPen = async () => {
  for (let i = 0; i < 240; i++) {
    if (await evaluate(`!!document.querySelector(".pd-pen")?.hidden`)) return true;
    await Bun.sleep(250);
  }
  return false;
};
// the theme, and absolute paths cut to their last part wherever they appear on screen
console.log(
  await evaluate(`(async () => {
    document.documentElement.dataset.theme = ${JSON.stringify(theme)};
    const cut = (s) => s.replace(/[A-Za-z]:[\\\\/](?:[^\\\\/\\s·]+[\\\\/])+/g, "");
    const fix = (n) => { if (n.nodeType === 3) { const v = cut(n.data); if (v !== n.data) n.data = v; } else n.childNodes.forEach(fix); };
    fix(document.body);
    new MutationObserver((ms) => ms.forEach((m) => (m.type === "characterData" ? fix(m.target) : m.addedNodes.forEach(fix))))
      .observe(document.body, { subtree: true, childList: true, characterData: true });
    const s = ${store};
    s.setPage("trace");
    return "ready";
  })()`),
);

// warm the engine, then back to the empty page
console.log(await evaluate(`(async () => { const s = ${store}; await s.chooseInput(${JSON.stringify(warmup)}); await new Promise((r) => setTimeout(r, 500)); await s.startTrace("exact", 0, ${JSON.stringify(outDir)}); return s.job() ? "warming up" : "no job: " + s.inputError(); })()`));
await waitTrace();
await evaluate(`(async () => { const s = ${store}; s.setJob(null); s.setInput(null); })()`);
await Bun.sleep(1500);

await send("Page.startScreencast", { format: "png", everyNthFrame: 1 });
await Bun.sleep(1500);
await evaluate(`(async () => { const s = ${store}; await s.chooseInput(${JSON.stringify(image)}); })()`);
await Bun.sleep(1800);
console.log(await evaluate(`(async () => { const s = ${store}; await s.startTrace("exact", 0, ${JSON.stringify(outDir)}); return s.job() ? "tracing" : "no job: " + s.inputError(); })()`));
await waitTrace();
console.log((await waitPen()) ? "pen done" : "the pen was still drawing after 60 s");
await Bun.sleep(2500); // the finished result stays a moment
await send("Page.stopScreencast");
await Bun.sleep(300);

const result = await evaluate(`import(${JSON.stringify(storeUrl)}).then((s) => JSON.stringify({ error: s.job()?.error, outcomes: s.job()?.outcomes?.map((o) => ({ elements: o.elements, tokens: o.tokens, ended: o.ended })) }))`);
writeFileSync(join(framesDir, "frames.json"), JSON.stringify(frames));
console.log(`${frames.length} frames over ${frames.length ? (frames.at(-1)!.t - frames[0].t).toFixed(1) : 0} s; ${result}`);
ws.close();
