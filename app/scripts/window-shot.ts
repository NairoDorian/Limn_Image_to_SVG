/* A screenshot of the running window's page (WebView2 DevTools on port 9334, see e2e-traces.ts).
   bun scripts/window-shot.ts <out.png> */

const out = process.argv[2] ?? "window.png";
const list = (await (await fetch("http://127.0.0.1:9334/json")).json()) as { type: string; url: string; webSocketDebuggerUrl: string }[];
const page = list.find((t) => t.type === "page" && t.url.includes("localhost:1431"));
if (!page) throw new Error("no window page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
const reply = await new Promise<any>((r) => {
  ws.addEventListener("message", (m) => {
    const msg = JSON.parse(String(m.data));
    if (msg.id === 1) r(msg);
  });
  ws.send(JSON.stringify({ id: 1, method: "Page.captureScreenshot", params: { format: "png" } }));
});
await Bun.write(out, Buffer.from(reply.result.data, "base64"));
ws.close();
console.log(out);
