import type { JSX } from "@solidjs/web";
import { createEffect, createSignal, For, onCleanup } from "solid-js";
import { Icon } from "../components/Icon";
import { PageHead } from "../components/ui";
import { clearLog, log } from "../lib/store";

/* The session's events, readable. */

export default function Logs(): JSX.Element {
  let box: HTMLDivElement | undefined;
  const [copied, setCopied] = createSignal(false);
  let timer: ReturnType<typeof setTimeout> | undefined;
  onCleanup(() => clearTimeout(timer));
  createEffect(
    () => log().length,
    () => {
      if (box) box.scrollTop = box.scrollHeight;
    },
  );
  const copy = async () => {
    const text = log().join("\n");
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      clearTimeout(timer);
      timer = setTimeout(() => setCopied(false), 1800);
    } catch {
      /* ignore clipboard refusal */
    }
  };
  return (
    <div class="page">
      <PageHead title="Logs" desc="This session's traces and the engine's state.">
        <button class="btn sm" disabled={log().length === 0} onClick={() => void copy()}>
          <Icon name={copied() ? "check" : "copy"} size={13} /> {copied() ? "Copied" : "Copy"}
        </button>
        <button class="btn sm ghost" disabled={log().length === 0} onClick={clearLog}>
          <Icon name="trash" size={13} /> Clear
        </button>
      </PageHead>
      <div class="box log-box" ref={(el) => (box = el)}>
        <For each={log()}>{(line) => <div class="log-line">{line}</div>}</For>
      </div>
    </div>
  );
}
