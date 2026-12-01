/* End to end, in the real window: several traces in a row through the app's own commands
   (the bug of 2026-12-01: the second trace planned the GPU while our own engine held it and ran
   with a 2,048-token context). Start the window with WebView2's DevTools port first:
     WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port=9334 bunx tauri dev
   then: bun scripts/e2e-traces.ts <out dir> <image>... */

const [outRoot, ...images] = process.argv.slice(2);
if (!outRoot || images.length === 0) throw new Error("usage: bun scripts/e2e-traces.ts <out dir> <image>...");

async function pageTarget(): Promise<string> {
  for (let i = 0; i < 150; i++) {
    try {
      const list = (await (await fetch("http://127.0.0.1:9334/json")).json()) as { type: string; url: string; webSocketDebuggerUrl: string }[];
      const page = list.find((t) => t.type === "page" && t.url.includes("localhost:1431"));
      if (page) return page.webSocketDebuggerUrl;
    } catch {
      /* the window is not up yet */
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
const evaluate = (expr: string) =>
  new Promise<any>((r) => {
    const i = ++id;
    pending.set(i, (msg) => r(msg.result?.result?.value ?? msg.result?.exceptionDetails?.exception?.description));
    ws.send(JSON.stringify({ id: i, method: "Runtime.evaluate", params: { expression: expr, awaitPromise: true, returnByValue: true } }));
  });
const invoke = (cmd: string, args: object) =>
  evaluate(`window.__TAURI_INTERNALS__.invoke(${JSON.stringify(cmd)}, ${JSON.stringify(args)}).then(v => ({ ok: v }), e => ({ err: String(e) }))`);

let failed = 0;
for (const [n, image] of images.entries()) {
  const stem = image.replace(/^.*[\\/]/, "").replace(/\.[^.]+$/, "");
  const out = `${outRoot}/run-${n + 1}`;
  const report = `${out}/${stem}.limn.txt`;
  const t0 = performance.now();
  const started = await invoke("trace_start", { req: { input: image, out_dir: out, preset: "exact", seed: 0 } });
  if (started?.err) {
    console.log(`FAIL ${stem}: trace_start: ${started.err}`);
    failed++;
    continue;
  }
  let text = "";
  for (let i = 0; i < 600 && !text; i++) {
    await Bun.sleep(500);
    const r = await invoke("read_text", { path: report });
    if (r?.ok) text = r.ok;
  }
  const plan = await invoke("gpu_plan", {});
  const ended = /ended: (\w+)/.exec(text)?.[1] ?? "?";
  const tokens = /Trace:\s+(\d+) tokens/.exec(text)?.[1] ?? "?";
  const svg = text.includes("SVG:     none") ? "no SVG" : "SVG written";
  const ok = ended === "end" && svg === "SVG written";
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} trace ${n + 1} ${stem}: ${svg}, ${tokens} tokens, ended: ${ended}, ${((performance.now() - t0) / 1000).toFixed(1)} s; engine plan: ${plan?.ok?.plan?.quant} ${plan?.ok?.plan?.kv} ctx ${plan?.ok?.plan?.ctx}, cap ${plan?.ok?.plan?.max_new_tokens}`);
}
ws.close();
process.exit(failed ? 1 : 0);
