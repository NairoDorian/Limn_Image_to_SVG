import type { JSX } from "@solidjs/web";
import { Show } from "solid-js";
import { BrandMark } from "../components/Brand";
import { Group, PageHead, Setting } from "../components/ui";
import { appUpdateStatus, engine, setPage } from "../lib/store";

/* What the app is, what runs it, and whose work it is built on. */

export default function About(): JSX.Element {
  const status = () => appUpdateStatus();
  return (
    <div class="page">
      <PageHead title="About" />
      <Group title="Limn">
        <Setting
          title={
            <span style={{ display: "inline-flex", gap: "10px", "align-items": "center" }}>
              <BrandMark size={32} /> {`Limn ${status()?.version ?? ""}`}
              <Show when={status()?.short_commit}>{(sc) => <span class="mono small muted">{sc()}</span>}</Show>
              <Show when={status()?.lane}>{(ln) => <span class="badge" title="The update lane of this build">{ln() === "release" ? "release" : "dev"}</span>}</Show>
            </span>
          }
          desc="Images in, structured and editable SVG out, on this computer. Nothing is sent anywhere while tracing."
        >
          <button class="btn sm" onClick={() => setPage("settings")}>
            Check for updates
          </button>
        </Setting>
        <Setting title="Engine" desc={engine()?.active_version ?? "no engine build yet"} />
        <Show when={status()?.release_key_id}>
          {(id) => (
            <Setting
              title="Release signing key"
              desc={<span>{"Every update is checked against Minisign (Ed25519) key "}<span class="mono">{id()}</span>{" before it is installed."}</span>}
            />
          )}
        </Show>
      </Group>
      <Group title="Credits and licenses">
        <Setting title="Unlimited-SVG" desc="The model, by Baidu's ERNIE multimodal team (MIT), built on DeepSeek-OCR (MIT)." />
        <Setting title="llama.cpp" desc="ggml-org (MIT). The single 2048 view: Xylolabs' patch and pull request ggml-org/llama.cpp#33456." />
        <Setting title="Sift" desc="The app's structure, its engine and model handling, its window and its updater." />
      </Group>
    </div>
  );
}
