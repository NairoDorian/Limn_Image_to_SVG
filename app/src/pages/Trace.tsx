import type { JSX } from "@solidjs/web";
import { createSignal, For, onSettled, Show } from "solid-js";
import { Icon } from "../components/Icon";
import { Callout, PageHead, Seg } from "../components/ui";
import { commands } from "../lib/api";
import { LiveTrace } from "../lib/livetrace";
import type { PenStyle } from "../lib/pendraw";
import { DRAWABLE, SvgStream } from "../lib/svgstream";
import { attachLive, cancelTrace, chooseInput, dragging, gpuPlan, input, inputError, job, onImageStart, pasteInput, ready, setPage, startTrace } from "../lib/store";
import "../livetrace.css";

/* The Trace page, as Baidu's demo: the image | the drawing (a pen draws each SVG element as the
   model writes it) | the SVG code. Image in, `<name>.svg` out beside it (or in a chosen folder). */

type Preset = "exact" | "drawing" | "photo";
const PRESETS: { value: Preset; label: string }[] = [
  { value: "exact", label: "Exact" },
  { value: "drawing", label: "Drawing" },
  { value: "photo", label: "Photo" },
];
const PRESET_HELP: Record<Preset, string> = {
  exact: "Greedy, the same result every time: diagrams, charts, logos, CAD (Baidu's default).",
  drawing: "Temperature 0.3: a little freedom for illustrations.",
  photo: "Temperature 0.6, as Baidu advises for natural scenes and photos.",
};

type Backdrop = "paper" | "dark" | "grid";
type ViewMode = "panels" | "compare" | "layers";
interface LayerItem {
  id: string;
  label: string;
  shapes: number;
  el: SVGGElement;
  hidden: boolean;
}

export default function Trace(): JSX.Element {
  const [preset, setPreset] = createSignal<Preset>("exact");
  const [seed, setSeed] = createSignal(0);
  const [pen, setPen] = createSignal<PenStyle>("pen");
  const [backdrop, setBackdrop] = createSignal<Backdrop>("paper");
  const [outDir, setOutDir] = createSignal<string | null>(null);
  const [view, setView] = createSignal<ViewMode>("panels");
  const [split, setSplit] = createSignal(50);
  const [zoom, setZoom] = createSignal(100);
  const [compareSvgUrl, setCompareSvgUrl] = createSignal<string | null>(null);
  const [layers, setLayers] = createSignal<LayerItem[]>([]);
  const [copied, setCopied] = createSignal(false);
  const [aiExport, setAiExport] = createSignal<string | null>(null);
  const [now, setNow] = createSignal(performance.now());
  let drawHost: HTMLDivElement | undefined;
  let codeHost: HTMLDivElement | undefined;
  let layerHost: HTMLDivElement | undefined;
  let live: LiveTrace | null = null;
  let copyTimer: ReturnType<typeof setTimeout> | undefined;
  let aiTimer: ReturnType<typeof setTimeout> | undefined;

  const fresh = () => {
    setView("panels");
    setCompareSvgUrl(null);
    setLayers([]);
    setCopied(false);
    setAiExport(null);
    live?.dispose();
    if (!drawHost || !codeHost) return;
    live = new LiveTrace(drawHost, codeHost, { pen: pen() });
    attachLive(live);
  };

  onSettled(() => {
    onImageStart(() => fresh());
    const t = setInterval(() => {
      if (job()?.running) setNow(performance.now());
    }, 250);
    const onPaste = (e: ClipboardEvent) => {
      if (running()) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      const item = [...(e.clipboardData?.items ?? [])].find((it) => it.type.startsWith("image/"));
      const file = item?.getAsFile();
      if (!file) return;
      e.preventDefault();
      void file.arrayBuffer().then((buf) => pasteInput(Array.from(new Uint8Array(buf))));
    };
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (e.key === "Escape") {
        if (running()) void cancelTrace();
        else if (view() !== "panels") setView("panels");
        return;
      }
      if (mod && e.key.toLowerCase() === "o" && !running()) {
        e.preventDefault();
        void commands.pickImage().then((p) => chooseInput(p));
        return;
      }
      if (mod && e.key === "Enter" && tag !== "TEXTAREA" && !running() && input() && ready()) {
        e.preventDefault();
        go();
      }
    };
    window.addEventListener("paste", onPaste);
    window.addEventListener("keydown", onKeyDown);
    // Solid 2: onSettled returns its cleanup
    return () => {
      clearInterval(t);
      clearTimeout(copyTimer);
      clearTimeout(aiTimer);
      window.removeEventListener("paste", onPaste);
      window.removeEventListener("keydown", onKeyDown);
      onImageStart(null);
      attachLive(null);
      live?.dispose();
    };
  });

  const running = () => !!job()?.running;
  const elapsed = () => {
    const j = job();
    return j ? Math.max(0, ((j.finished ?? now()) - j.started) / 1000) : 0;
  };
  const tokPerSec = () => {
    const j = job();
    if (!j || j.firstToken == null || j.tokens < 8) return null;
    const dt = ((j.finished ?? now()) - j.firstToken) / 1000;
    return dt > 0.1 ? j.tokens / dt : null;
  };
  const capPct = () => {
    const j = job();
    const cap = gpuPlan()?.plan.max_new_tokens ?? 30000;
    if (!j || !j.running || cap <= 0) return 0;
    return Math.min(100, (j.tokens / cap) * 100);
  };
  const last = () => {
    const o = job()?.outcomes ?? [];
    return o.length ? o[o.length - 1] : null;
  };
  const resultSvgPath = () => last()?.svg_path ?? last()?.partial_svg_path ?? null;
  const loadLayers = async (path: string) => {
    const raw = await commands.readText(path);
    const stream = new SvgStream();
    stream.feed(raw);
    stream.svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    stream.svg.classList.add("pd-svg");
    const items: LayerItem[] = [];
    let idx = 0;
    for (const child of Array.from(stream.svg.children)) {
      if (child.localName !== "g") continue;
      idx++;
      const g = child as SVGGElement;
      const id = g.getAttribute("id") || `group-${idx}`;
      const shapes = Array.from(g.querySelectorAll("*")).filter((el) => DRAWABLE.has(el.localName)).length;
      items.push({ id, label: id, shapes, el: g, hidden: false });
    }
    setLayers(items);
    if (layerHost) layerHost.replaceChildren(stream.svg);
  };
  const toggleLayer = (idx: number) => {
    setLayers((list) =>
      list.map((item, i) => {
        if (i !== idx) return item;
        const hidden = !item.hidden;
        item.el.style.display = hidden ? "none" : "";
        return { ...item, hidden };
      }),
    );
  };
  const setAllLayers = (hidden: boolean) => {
    setLayers((list) =>
      list.map((item) => {
        item.el.style.display = hidden ? "none" : "";
        return { ...item, hidden };
      }),
    );
  };
  const highlightLayer = (el: SVGGElement | null) => {
    for (const item of layers()) {
      item.el.style.opacity = el && item.el !== el ? "0.2" : "";
    }
  };
  const switchView = async (next: ViewMode) => {
    if (next === "panels") {
      setView("panels");
      return;
    }
    const path = resultSvgPath();
    if (!path) return;
    setView(next);
    try {
      if (next === "compare") {
        setCompareSvgUrl(await commands.svgDataUrl(path));
      } else {
        await loadLayers(path);
      }
    } catch {
      setView("panels");
    }
  };
  const copySvg = async (path: string) => {
    try {
      const text = await commands.readText(path);
      await navigator.clipboard.writeText(text);
      setCopied(true);
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => setCopied(false), 1800);
    } catch {
      /* ignore clipboard refusal */
    }
  };
  const exportIllustrator = async (path: string) => {
    try {
      const out = await commands.exportIllustratorSvg(path);
      setAiExport(out);
      clearTimeout(aiTimer);
      aiTimer = setTimeout(() => setAiExport(null), 4000);
    } catch {
      /* ignore */
    }
  };
  const stageText = () => {
    const j = job();
    if (!j) return "";
    switch (j.stage) {
      case "starting":
        return "starting the engine";
      case "prepare":
        return "preparing the picture (2048 x 2048, Baidu's recipe)";
      case "read":
        return "reading the image";
      case "trace":
        return "drawing";
      case "write":
        return "writing the SVG";
      default:
        return j.cancelled ? "cancelled" : j.error ? "failed" : "done";
    }
  };

  const go = () => {
    setView("panels");
    setCompareSvgUrl(null);
    setLayers([]);
    setCopied(false);
    setAiExport(null);
    void startTrace(preset(), preset() === "exact" ? 0 : seed(), outDir());
  };

  return (
    <div class={["page trace-page", { "is-dragging": dragging() }]}>
      <Show when={dragging()}>
        <div class="trace-drop" aria-hidden="true">
          <div class="trace-drop-card">Drop an image or folder to trace</div>
        </div>
      </Show>
      <PageHead title="Trace" desc="Image in, editable SVG out, on this computer.">
        <Show when={!running()} fallback={
          <button class="btn danger" onClick={() => void cancelTrace()}>
            <Icon name="stop" size={14} /> Cancel
          </button>
        }>
          <button class="btn primary" disabled={!input() || !ready()} onClick={go}>
            <Icon name="play" size={14} /> Trace
          </button>
        </Show>
      </PageHead>

      <Show when={!ready()}>
        <Callout kind="warn" action={<button class="btn sm" onClick={() => setPage("engine")}>Set up</button>}>
          Choose an engine build and the model files first (Engine and Models pages).
        </Callout>
      </Show>

      <div class="trace-bar">
        <button class="btn sm" disabled={running()} onClick={async () => void chooseInput(await commands.pickImage())}>
          <Icon name="image" size={14} /> Image...
        </button>
        <button class="btn sm" disabled={running()} onClick={async () => void chooseInput(await commands.pickFolder("Choose a folder of images"))}>
          <Icon name="folder" size={14} /> Folder...
        </button>
        <span class="path grow" title={input()?.path}>
          <Show when={input()} fallback={<span class="muted">No image chosen</span>}>
            {(i) => <span>{`${i().is_folder ? `${i().images} images, first: ` : ""}${i().path}  (${i().width} x ${i().height})`}</span>}
          </Show>
        </span>
        <Seg label="Preset" value={preset()} options={PRESETS} onChange={(v) => setPreset(v)} />
        <Show when={preset() !== "exact"}>
          <span class="row seed-ctrl" title="Random seed for Drawing and Photo variations">
            <input
              class="input mono seed-input"
              type="number"
              aria-label="Seed"
              min={0}
              max={999999}
              disabled={running()}
              value={seed()}
              onChange={(e) => {
                const v = Math.max(0, Math.min(999999, Math.round(Number(e.currentTarget.value) || 0)));
                setSeed(v);
              }}
            />
            <button
              class="btn sm icon ghost"
              disabled={running()}
              title="Pick a new random seed"
              aria-label="New seed"
              onClick={() => setSeed(Math.floor(Math.random() * 100000))}
            >
              <Icon name="refresh" size={13} />
            </button>
          </span>
        </Show>
        <Seg label="Drawing tool" value={pen()} options={[{ value: "pen", label: "Pen" }, { value: "cursor", label: "Pointer" }]} onChange={(v) => setPen(v as PenStyle)} />
        <Seg
          label="Canvas backdrop"
          value={backdrop()}
          options={[
            { value: "paper", label: "Paper" },
            { value: "dark", label: "Dark" },
            { value: "grid", label: "Grid" },
          ]}
          onChange={(v) => setBackdrop(v as Backdrop)}
        />
        <button class="btn sm ghost" disabled={running()} title={outDir() ?? "The SVG is written beside the image"} onClick={async () => setOutDir(await commands.pickFolder("Write the SVGs to..."))}>
          <Icon name="download" size={14} /> {outDir() ? "Output folder set" : "Beside the image"}
        </button>
      </div>
      <div class="small muted trace-help">
        {PRESET_HELP[preset()]}
        <Show when={gpuPlan()?.plan}>{(p) => <span>{` This GPU: ${p().quant} model, ${p().kv} KV cache, up to ${p().max_new_tokens.toLocaleString()} tokens.`}</span>}</Show>
      </div>
      <Show when={inputError()}>
        <Callout kind="error">{inputError()}</Callout>
      </Show>

      <div class="trace-status">
        <Show when={job()} fallback={<span class="muted small">Choose, drop, or paste (Ctrl+V) an image, then Trace. The drawing appears as the model writes it.</span>}>
          {(j) => (
            <>
              <span class={["dot", { live: j().running, ok: !j().running && !j().error }]} />
              <span>{stageText()}</span>
              <Show when={j().total > 1}>
                <span class="muted">{`image ${j().index + 1} of ${j().total}`}</span>
              </Show>
              <span class="num">{`${j().tokens.toLocaleString()} tokens`}</span>
              <Show when={tokPerSec()}>{(tps) => <span class="num muted">{`${tps().toFixed(0)} tok/s`}</span>}</Show>
              <span class="num">{`${elapsed().toFixed(1)} s`}</span>
              <Show when={j().quant}>
                <span class="muted">{j().quant}</span>
              </Show>
            </>
          )}
        </Show>
        <Show when={!running() && resultSvgPath() && input()}>
          <span class="spacer" />
          <Show when={view() === "compare"}>
            <Seg
              label="Zoom"
              value={String(zoom())}
              options={[
                { value: "100", label: "Fit" },
                { value: "150", label: "150%" },
                { value: "250", label: "250%" },
              ]}
              onChange={(v) => setZoom(Number(v))}
            />
          </Show>
          <Seg
            label="View mode"
            value={view()}
            options={[
              { value: "panels", label: "Panels" },
              { value: "compare", label: "Compare" },
              { value: "layers", label: "Layers" },
            ]}
            onChange={(v) => void switchView(v as ViewMode)}
          />
        </Show>
      </div>
      <Show when={running()}>
        <div class="trace-progress" aria-hidden="true">
          <i style={{ width: `${capPct()}%` }} />
        </div>
      </Show>

      <Show when={view() === "compare" && compareSvgUrl() && input()}>
        <div class="compare-wrap">
          <div
            class={["compare-stage", `bg-${backdrop()}`]}
            style={{
              "aspect-ratio": `${input()!.width} / ${input()!.height}`,
              transform: zoom() > 100 ? `scale(${zoom() / 100})` : undefined,
            }}
          >
            {/* D10: model SVG is rendered strictly through <img>, never inline */}
            <img class="compare-img" src={compareSvgUrl()!} alt="traced SVG" />
            <img class="compare-img compare-orig" src={input()!.preview} alt="original image" style={{ "clip-path": `inset(0 ${100 - split()}% 0 0)` }} />
            <span class="compare-tag compare-tag-left">Original</span>
            <span class="compare-tag compare-tag-right">SVG</span>
            <div class="compare-divider" style={{ left: `${split()}%` }}>
              <span class="compare-handle" aria-hidden="true">↔</span>
            </div>
            <input
              class="compare-range"
              type="range"
              min="0"
              max="100"
              step="0.5"
              value={split()}
              aria-label="Compare original and SVG"
              onInput={(e) => setSplit(Number(e.currentTarget.value))}
            />
          </div>
        </div>
      </Show>

      <div class="layers-wrap" style={{ display: view() === "layers" ? undefined : "none" }}>
        <div class={["layers-canvas", `bg-${backdrop()}`]} ref={(el) => (layerHost = el)} />
        <aside class="layers-panel">
          <div class="layers-head">
            <span>{`Layers (${layers().length})`}</span>
            <span class="row" style={{ gap: "4px" }}>
              <button class="btn sm ghost" onClick={() => setAllLayers(false)}>All</button>
              <button class="btn sm ghost" onClick={() => setAllLayers(true)}>None</button>
            </span>
          </div>
          <div class="layers-list">
            <Show when={layers().length > 0} fallback={<div class="small muted" style={{ padding: "10px" }}>No named &lt;g&gt; groups in this SVG.</div>}>
              <For each={layers()}>
                {(item, idx) => (
                  <button
                    type="button"
                    class={["layer-row", { hidden: item.hidden }]}
                    onClick={() => toggleLayer(idx())}
                    onMouseEnter={() => highlightLayer(item.el)}
                    onMouseLeave={() => highlightLayer(null)}
                  >
                    <Icon name="eye" size={13} />
                    <span class="layer-name">{item.label}</span>
                    <span class="mono small muted">{item.shapes}</span>
                  </button>
                )}
              </For>
            </Show>
          </div>
        </aside>
      </div>

      <div class="lt-panels trace-panels" style={{ display: view() === "panels" ? undefined : "none" }}>
        <div class="lt-panel">
          <span class="lt-label">Image</span>
          <Show when={input()}>{(i) => <img class="lt-image" src={i().preview} alt="the image being traced" />}</Show>
        </div>
        <div class="lt-panel">
          <span class="lt-label">Drawing</span>
          <div class={["pd-host", `bg-${backdrop()}`]} ref={(el) => (drawHost = el)} />
        </div>
        <div class="lt-panel">
          <span class="lt-label">SVG</span>
          <div style={{ position: "absolute", inset: "0" }} ref={(el) => (codeHost = el)} />
        </div>
      </div>

      <Show when={job()?.error}>
        <Callout kind="error">{job()!.error!}</Callout>
      </Show>
      <Show when={last()}>
        {(o) => {
          const outSvg = () => o().svg_path ?? o().partial_svg_path ?? null;
          return (
            <div class="trace-result">
              <Icon name={o().svg_path ? "check" : "alert"} size={16} />
              <span class="grow">
                <Show
                  when={o().svg_path}
                  fallback={
                    o().partial_svg_path
                      ? `Incomplete SVG (repaired copy saved): ${o().partial_svg_path} · ${o().elements} elements, ${o().texts} text labels · ${o().tokens.toLocaleString()} tokens in ${(o().seconds ?? 0).toFixed(1)} s`
                      : `No SVG: ${o().error ?? "the trace did not finish"}`
                  }
                >
                  {`${o().svg_path} · ${o().elements} elements, ${o().texts} text labels · ${o().tokens.toLocaleString()} tokens in ${(o().seconds ?? 0).toFixed(1)} s`}
                </Show>
                <For each={o().warnings}>{(w) => <div class="small warn-text">{w}</div>}</For>
              </span>
              <Show when={outSvg()}>
                {(p) => (
                  <>
                    <button class="btn sm" onClick={() => void copySvg(p())}>
                      <Icon name={copied() ? "check" : "copy"} size={13} /> {copied() ? "Copied" : "Copy SVG"}
                    </button>
                    <button
                      class="btn sm"
                      title="Save an Adobe Illustrator-compatible copy (0,0 viewBox, xlink:href, explicit text styles)"
                      onClick={() => void exportIllustrator(p())}
                    >
                      <Icon name={aiExport() ? "check" : "download"} size={13} /> {aiExport() ? "Saved .illustrator.svg" : "Illustrator SVG"}
                    </button>
                    <button class="btn sm" onClick={() => void commands.openPath(p())}>
                      <Icon name="open" size={13} /> Open
                    </button>
                    <button class="btn sm" onClick={() => void commands.revealPath(p())}>
                      <Icon name="folder" size={13} /> Show in folder
                    </button>
                  </>
                )}
              </Show>
              <button class="btn sm ghost" onClick={() => void commands.openPath(o().report_path)}>
                <Icon name="report" size={13} /> Report
              </button>
            </div>
          );
        }}
      </Show>
    </div>
  );
}
