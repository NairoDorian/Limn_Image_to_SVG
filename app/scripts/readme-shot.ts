/* The README's screenshot: trace one image through the page's own code (the store, as the Trace
   page does), wait until the pen has drawn the last element, capture the window. Start the window
   with the test-only DevTools port first (see e2e-traces.ts):
     bunx tauri dev --config src-tauri/tauri.e2e.conf.json
   then: bun scripts/readme-shot.ts <image> <out dir> <screenshot.png> */

const [image, outDir, shot] = process.argv.slice(2);
if (!image || !outDir || !shot) throw new Error("usage: bun scripts/readme-shot.ts <image> <out dir> <screenshot.png>");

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
ws.addEventListener("message", (m) => {
  const msg = JSON.parse(String(m.data));
  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)!(msg);
    pending.delete(msg.id);
  }
});
const send = (method: string, params: object = {}) =>
  new Promise<any>((r) => {
    const i = ++id;
    pending.set(i, r);
    ws.send(JSON.stringify({ id: i, method, params }));
  });
const evaluate = async (expr: string) =>
  (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;

// the same module instances the page runs (Vite serves each module once per URL)
await Bun.sleep(3000);
const started = await evaluate(`(async () => {
  const s = await import("/src/lib/store.ts");
  s.setPage("trace");
  await s.chooseInput(${JSON.stringify(image)});
  await new Promise((r) => setTimeout(r, 800));
  await s.startTrace("exact", 0, ${JSON.stringify(outDir)});
  return s.job() ? "started" : "no job: " + s.inputError();
})()`);
console.log(started);
for (let i = 0; i < 600; i++) {
  await Bun.sleep(1000);
  const running = await evaluate(`import("/src/lib/store.ts").then((s) => !!s.job()?.running)`);
  if (!running) break;
}
await Bun.sleep(6000); // the pen finishes its backlog
const res = await send("Page.captureScreenshot", { format: "png" });
await Bun.write(shot, Buffer.from(res.result.data, "base64"));
console.log(await evaluate(`import("/src/lib/store.ts").then((s) => JSON.stringify({ error: s.job()?.error, tokens: s.job()?.tokens }))`));
ws.close();
