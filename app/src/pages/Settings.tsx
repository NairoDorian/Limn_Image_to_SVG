import type { JSX } from "@solidjs/web";
import { createSignal, Show } from "solid-js";
import { Icon } from "../components/Icon";
import { Callout, ConfirmButton, Group, PageHead, Progress, Seg, Setting, Toggle } from "../components/ui";
import type { Settings } from "../lib/api";
import { mb } from "../lib/format";
import {
  appUpdateBlocked,
  appUpdateCheck,
  appUpdateChecking,
  appUpdateDownloading,
  appUpdateError,
  appUpdateInstalling,
  appUpdateOutcome,
  appUpdateProgress,
  appUpdateStaged,
  appUpdateStatus,
  checkAppUpdate,
  dismissUpdateOutcome,
  gpuPlan,
  installAppUpdate,
  oneClickAppUpdate,
  openUrl,
  rollbackAppUpdate,
  saveSettings,
  settings,
} from "../lib/store";

/* The settings file shared with the `limn` command line: one control per key. */

type UpdateLane = "release" | "dev";
const RELEASES = "https://github.com/NairoDorian/Limn_Image_to_SVG/releases";
const TOKEN_CAP_PRESETS = [4000, 8000, 16000, 30000] as const;
const MIN_TOKENS = 512;
const MAX_TOKENS = 30000;

/** What the last check found, or the downloaded update ready to install. */
function UpdateSummary(props: { showNotes: boolean; toggleNotes: () => void }): JSX.Element {
  return (
    <Show
      when={appUpdateStaged()}
      fallback={
        <Show
          when={appUpdateCheck()}
          fallback={
            <span>
              {appUpdateChecking()
                ? "Looking at GitHub releases..."
                : (appUpdateStatus()?.reason ?? "Limn looks for a new version only when you click Check now, or when it opens if that is on below.")}
            </span>
          }
        >
          {(c) => (
            <Show
              when={c().update_available}
              fallback={<span class="ok-text">{`Up to date: ${c().latest_version} is the newest on the ${c().lane === "release" ? "Releases" : "Dev builds"} lane.`}</span>}
            >
              <span>
                <span class="accent-text">{`Limn ${c().latest_version} is available`}</span>
                {`${c().published ? ` · ${c().published}` : ""}${c().download_size > 0 ? ` · ${mb(c().download_size)}` : ""}`}
                <Show when={c().notes}>
                  <span>
                    {" · "}
                    <button class="link" onClick={props.toggleNotes}>
                      {props.showNotes ? "Hide the notes" : "Release notes"}
                    </button>
                  </span>
                </Show>
              </span>
            </Show>
          )}
        </Show>
      }
    >
      {(v) => <span class="ok-text">{`Limn ${v()} is downloaded and checked (SHA-256 and signature). Restarting swaps it in; if it does not start, this version comes back.`}</span>}
    </Show>
  );
}

/** Limn's own updates: the lane, the check, the download and the restart, the rollback. */
function AppUpdates(props: { set: (f: (c: Settings) => void) => void }): JSX.Element {
  const [showNotes, setShowNotes] = createSignal(false);
  const status = () => appUpdateStatus();
  const lane = (): UpdateLane => {
    const ln = settings()?.updates.lane;
    if (ln === "release" || ln === "stable") return "release";
    if (ln === "dev" || ln === "beta") return "dev";
    return status()?.lane === "release" ? "release" : "dev";
  };
  const mode = () => {
    switch (status()?.install_mode) {
      case "dev":
        return "Development build";
      case "portable":
        return "Portable";
      case "installed":
        return "Installed";
      default:
        return "System package";
    }
  };
  const phase = (p: string) => (p === "verifying" ? "Checking the SHA-256 and the signature..." : p === "extracting" ? "Unpacking..." : "Downloading the update");
  const previous = () => {
    const v = status()?.previous_version ?? "";
    return /^\d/.test(v) ? `Limn ${v}` : v;
  };
  return (
    <Group
      title="App updates"
      aside={
        <button class="btn sm" disabled={appUpdateChecking() || appUpdateDownloading() || appUpdateInstalling()} onClick={() => void checkAppUpdate()}>
          <Show when={appUpdateChecking()} fallback={<Icon name="refresh" size={13} />}>
            <span class="spinner" />
          </Show>
          Check now
        </button>
      }
    >
      <Setting
        title={
          <span class="row" style={{ gap: "8px" }}>
            <span>{`Limn ${status()?.version ?? ""}`}</span>
            <Show when={status()?.short_commit}>{(sc) => <span class="mono small muted">{sc()}</span>}</Show>
            <span class="badge">{mode()}</span>
          </span>
        }
        desc={<UpdateSummary showNotes={showNotes()} toggleNotes={() => setShowNotes(!showNotes())} />}
      >
        <Show
          when={appUpdateStaged()}
          fallback={
            <Show when={appUpdateCheck()?.update_available}>
              <Show
                when={appUpdateCheck()?.can_self_update}
                fallback={
                  <button class="btn sm" onClick={() => void openUrl(appUpdateCheck()?.release_url ?? RELEASES)}>
                    <Icon name="external" size={13} /> Open the release
                  </button>
                }
              >
                <button
                  class="btn primary"
                  disabled={appUpdateBlocked() || appUpdateDownloading() || appUpdateInstalling()}
                  title={appUpdateBlocked() ? "Wait for the trace or the download to finish" : undefined}
                  onClick={() => void oneClickAppUpdate()}
                >
                  <Show when={appUpdateDownloading() || appUpdateInstalling()} fallback={<Icon name="download" size={14} />}>
                    <span class="spinner" />
                  </Show>
                  {appUpdateInstalling() ? "Restarting..." : appUpdateDownloading() ? "Downloading..." : "Update and restart"}
                </button>
              </Show>
            </Show>
          }
        >
          {(v) => (
            <button
              class="btn primary"
              disabled={appUpdateBlocked() || appUpdateInstalling()}
              title={appUpdateBlocked() ? "Wait for the trace or the download to finish" : undefined}
              onClick={() => void installAppUpdate()}
            >
              <Show when={appUpdateInstalling()} fallback={<Icon name="refresh" size={14} />}>
                <span class="spinner" />
              </Show>
              {appUpdateInstalling() ? "Restarting..." : `Restart to install ${v()}`}
            </button>
          )}
        </Show>
      </Setting>

      <Show when={appUpdateBlocked() && (appUpdateStaged() || appUpdateCheck()?.update_available)}>
        <div class="setting compact">
          <span class="small warn-text">Restarting waits for the trace or the download to finish.</span>
        </div>
      </Show>

      <Show when={appUpdateProgress()}>
        {(p) => (
          <div class="setting stacked" style={{ display: "flex", "flex-direction": "column", "align-items": "stretch", gap: "6px" }}>
            <div class="row small">
              <span>{phase(p().phase)}</span>
              <span class="spacer" />
              <Show when={p().total > 0}>
                <span class="mono muted">{`${mb(p().done)} / ${mb(p().total)}`}</span>
              </Show>
            </div>
            <Progress value={p().total > 0 && p().phase === "downloading" ? p().done : null} max={p().total > 0 ? p().total : 1} />
          </div>
        )}
      </Show>

      <Show when={showNotes() && appUpdateCheck()?.notes}>
        <div class="setting stacked">
          <pre class="release-notes">{appUpdateCheck()?.notes ?? ""}</pre>
        </div>
      </Show>

      <Show when={appUpdateOutcome()}>
        {(o) => (
          <div class="setting compact">
            <Callout
              kind={o().ok ? "info" : "warn"}
              action={
                <button class="btn sm ghost" onClick={dismissUpdateOutcome}>
                  Dismiss
                </button>
              }
            >
              {o().message}
            </Callout>
          </div>
        )}
      </Show>

      <Show when={appUpdateError()}>
        {(e) => (
          <div class="setting compact">
            <Callout kind="error">{e()}</Callout>
          </div>
        )}
      </Show>

      <Show when={status()?.previous_version && status()?.can_self_update}>
        <Setting
          compact
          title={`Go back to ${previous()}`}
          desc="Restores the version kept in .previous and restarts. Your settings, engine and models stay as they are."
        >
          <ConfirmButton
            label="Roll back"
            confirm="Restart and roll back?"
            icon="rollback"
            tone="default"
            disabled={appUpdateBlocked() || appUpdateInstalling() || appUpdateDownloading()}
            onConfirm={() => void rollbackAppUpdate()}
          />
        </Setting>
      </Show>

      <Setting
        title="Update lane"
        desc={lane() === "release" ? "Numbered releases only (0.1.0, 0.1.1, 0.2.0)." : "Preview builds (0.1.0-dev.2) as well as numbered releases."}
        info="Releases follows the numbered versions. Dev builds also gets the previews published before the next numbered version."
        infoDefault="the lane of the version installed"
      >
        <Seg<UpdateLane>
          label="Update lane"
          value={lane()}
          options={[
            { value: "release", label: "Releases" },
            { value: "dev", label: "Dev builds" },
          ]}
          onChange={(v) => props.set((n) => (n.updates.lane = v))}
        />
      </Setting>
      <Setting title="Look for updates when Limn opens" desc="Reads the GitHub releases list once at startup; the footer shows when a new version is out.">
        <Toggle label="Look for updates when Limn opens" checked={settings()?.updates.check_at_startup ?? false} onChange={(v) => props.set((n) => (n.updates.check_at_startup = v))} />
      </Setting>
      <Setting
        title="Download updates in the background"
        desc={
          status()?.can_self_update
            ? "When the startup check finds a new version, download and check it so the restart is instant. Limn never restarts on its own."
            : "For the Windows portable and per-user installs (not development builds or system packages)."
        }
      >
        <Toggle
          label="Download updates in the background"
          disabled={!status()?.can_self_update}
          checked={settings()?.updates.download_in_background ?? false}
          onChange={(v) => props.set((n) => (n.updates.download_in_background = v))}
        />
      </Setting>
      <Setting title="Reopen where I was after an update" desc="After the restart, open the same page and the same image or folder.">
        <Toggle label="Reopen where I was after an update" checked={settings()?.updates.reopen_after_restart ?? true} onChange={(v) => props.set((n) => (n.updates.reopen_after_restart = v))} />
      </Setting>
    </Group>
  );
}

export default function SettingsPage(): JSX.Element {
  const set = (f: (c: Settings) => void) => {
    const cur = settings();
    if (!cur) return;
    const next = structuredClone(cur);
    f(next);
    void saveSettings(next);
  };
  return (
    <div class="page">
      <PageHead title="Settings" />
      <Show when={settings()}>
        {(c) => (
          <>
            <Group title="Model size">
              <Setting
                title="Decoder"
                desc={`Auto picks Q8_0 when the GPU has room (8 GB cards, 16 GB+ Macs) and Q4_K_M otherwise (6 GB cards, 8 GB Macs). Now: ${gpuPlan()?.plan.quant ?? "?"}.${gpuPlan()?.plan.note ? ` ${gpuPlan()!.plan.note}` : ""}`}
              >
                <Seg
                  label="Decoder"
                  value={c().trace.quant}
                  options={[
                    { value: "auto", label: "Auto" },
                    { value: "q8_0", label: "Q8_0" },
                    { value: "q4_k_m", label: "Q4_K_M" },
                  ]}
                  onChange={(v) => set((n) => (n.trace.quant = v))}
                />
              </Setting>
              <Setting title="KV cache" desc="Auto keeps it exact (f16) and uses 8 bits only when the full 30,000 tokens would not fit otherwise.">
                <Seg
                  label="KV cache"
                  value={c().engine.kv}
                  options={[
                    { value: "auto", label: "Auto" },
                    { value: "f16", label: "f16" },
                    { value: "q8_0", label: "8-bit" },
                  ]}
                  onChange={(v) => set((n) => (n.engine.kv = v))}
                />
              </Setting>
              <Setting
                title="Token cap"
                desc={
                  c().trace.auto_token_cap
                    ? `Auto fits the trace length to this GPU's memory (up to ${c().trace.max_new_tokens.toLocaleString()}). Now: ${gpuPlan()?.plan.max_new_tokens.toLocaleString() ?? "?"} tokens.`
                    : `Manual cap: ${c().trace.max_new_tokens.toLocaleString()} tokens (Baidu's cap is 30,000). A cap larger than this GPU fits can be slow or run out of memory.`
                }
                info="Auto shortens the cap only when GPU memory is too tight for 30,000 tokens. Manual runs with the exact token cap you choose."
                infoDefault="Auto (up to 30,000)"
              >
                <Seg
                  label="Token cap"
                  value={c().trace.auto_token_cap ? "auto" : "manual"}
                  options={[
                    { value: "auto", label: "Auto" },
                    { value: "manual", label: "Manual" },
                  ]}
                  onChange={(v) => set((n) => (n.trace.auto_token_cap = v === "auto"))}
                />
              </Setting>
              <Show when={!c().trace.auto_token_cap}>
                <Setting sub title="Maximum tokens" desc="512 to 30,000 tokens per image. Higher caps reserve more GPU memory for the KV cache.">
                  <Seg
                    label="Token cap presets"
                    value={TOKEN_CAP_PRESETS.includes(c().trace.max_new_tokens as (typeof TOKEN_CAP_PRESETS)[number]) ? String(c().trace.max_new_tokens) : ""}
                    options={TOKEN_CAP_PRESETS.map((n) => ({ value: String(n), label: `${n / 1000}k` }))}
                    onChange={(v) => set((n) => (n.trace.max_new_tokens = Number(v)))}
                  />
                  <input
                    class="input mono"
                    type="number"
                    aria-label="Maximum tokens"
                    min={MIN_TOKENS}
                    max={MAX_TOKENS}
                    step={500}
                    style={{ width: "86px" }}
                    value={c().trace.max_new_tokens}
                    onChange={(e) => {
                      const raw = Number(e.currentTarget.value);
                      if (!Number.isFinite(raw)) return;
                      const clamped = Math.max(MIN_TOKENS, Math.min(MAX_TOKENS, Math.round(raw)));
                      e.currentTarget.value = String(clamped);
                      set((n) => (n.trace.max_new_tokens = clamped));
                    }}
                  />
                </Setting>
              </Show>
            </Group>
            <Group title="Tracing">
              <Setting title="Stop a trace stuck in a loop" desc="When the model keeps repeating the same few tokens (it can on very busy images), stop instead of running to the token cap. Nothing written before changes.">
                <Toggle label="Loop guard" checked={c().trace.loop_guard} onChange={(v) => set((n) => (n.trace.loop_guard = v))} />
              </Setting>
              <Setting title="Keep the square canvas" desc="The model draws on a square with grey bars around the image; by default the SVG is cropped to the image (exact: no shape changes).">
                <Toggle label="Keep the square canvas" checked={c().trace.keep_canvas} onChange={(v) => set((n) => (n.trace.keep_canvas = v))} />
              </Setting>
              <Setting title="Always keep the raw text" desc="Write <name>.raw.txt next to the SVG (it is always written when the SVG is incomplete).">
                <Toggle label="Keep raw text" checked={c().trace.keep_raw} onChange={(v) => set((n) => (n.trace.keep_raw = v))} />
              </Setting>
            </Group>
            <Group title="Engine">
              <Setting title="Stop when idle" desc="Free the GPU and memory after this many minutes without a trace.">
                <Seg
                  label="Idle minutes"
                  value={String(c().engine.idle_minutes)}
                  options={["2", "5", "10", "30"].map((v) => ({ value: v, label: `${v} min` }))}
                  onChange={(v) => set((n) => (n.engine.idle_minutes = Number(v)))}
                />
              </Setting>
            </Group>
            <Group title="Appearance">
              <Setting title="Theme" desc="Follow the operating system, or keep the window light or dark.">
                <Seg
                  label="Theme"
                  value={c().ui?.theme ?? "system"}
                  options={[
                    { value: "system", label: "System" },
                    { value: "light", label: "Light" },
                    { value: "dark", label: "Dark" },
                  ]}
                  onChange={(v) => set((n) => (n.ui = { ...(n.ui ?? { theme: "system" }), theme: v }))}
                />
              </Setting>
            </Group>
            <AppUpdates set={set} />
          </>
        )}
      </Show>
    </div>
  );
}
