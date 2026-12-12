#!/usr/bin/env bun
/* Regular dependency & engine maintenance for Limn (invoked by `bun run update` in app/).
   Updates:
   1. Rust workspace lockfile (`cargo update`)
   2. Frontend packages (`app/package.json` / `app/bun.lock`)
   3. Worker PyTorch nightly lockfile (`worker/uv.lock`, keeping every cache in `runtime/`)
   4. Our `llama.cpp` fork (`references/llama.cpp*`): fetches `ggml-org/llama.cpp` master,
      rebases `unlimited-svg-2048-view` and `limn-engine`, and with `--push-engine` pushes
      them to `fork` (`NairoDorian/llama.cpp`) so GitHub Actions builds a fresh engine release.

   Usage:
     bun scripts/update-deps.ts                 # update deps + rebase local llama.cpp fork
     bun scripts/update-deps.ts --check         # report what is behind, change nothing
     bun scripts/update-deps.ts --push-engine   # also push the rebased llama.cpp fork branches
*/

import { existsSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const args = new Set(process.argv.slice(2));
const checkOnly = args.has("--check") || args.has("--dry-run");
const pushEngine = args.has("--push-engine");
const skipWorker = args.has("--skip-worker");
const skipEngine = args.has("--skip-engine");

function run(cmd: string[], cwd = root, envExtra: Record<string, string> = {}): { ok: boolean; out: string } {
  const proc = Bun.spawnSync(cmd, {
    cwd,
    env: { ...process.env, ...envExtra },
    stdout: "pipe",
    stderr: "pipe",
  });
  const out = `${proc.stdout.toString()}${proc.stderr.toString()}`.trim();
  return { ok: proc.exitCode === 0, out };
}

function step(title: string) {
  console.log(`\n=== ${title} ===`);
}

function must(cmd: string[], cwd = root, envExtra: Record<string, string> = {}): string {
  const r = run(cmd, cwd, envExtra);
  if (!r.ok) {
    console.error(`FAIL: ${cmd.join(" ")}\n${r.out}`);
    process.exit(1);
  }
  return r.out;
}

// 1. Rust workspace
step("Rust workspace (Cargo.lock)");
if (checkOnly) {
  console.log(run(["cargo", "update", "--dry-run"]).out);
} else {
  console.log(must(["cargo", "update"]));
}

// 2. Frontend packages
step("Frontend packages (app/)");
const appDir = resolve(root, "app");
if (checkOnly) {
  console.log(run(["bun", "outdated"], appDir).out || "All frontend packages up to date.");
} else {
  console.log(must(["bun", "update"], appDir));
}

// 3. Worker PyTorch nightly (CUDA 13.5 / CPU on macOS), isolated in runtime/
if (!skipWorker) {
  step("Worker PyTorch nightly (worker/uv.lock)");
  const rt = process.env.LIMN_RUNTIME_DIR || resolve(root, "runtime");
  const uvEnv = {
    UV_PYTHON_INSTALL_DIR: resolve(rt, "python"),
    UV_CACHE_DIR: resolve(rt, "cache", "uv"),
    UV_PYTHON_PREFERENCE: "only-managed",
    UV_NO_CONFIG: "1",
    PYTHONUTF8: "1",
    PYTHONNOUSERSITE: "1",
  };
  const uvArgs = ["uv", "--project", "worker", "lock", "--upgrade-package", "torch", "--upgrade-package", "torchvision", "--upgrade-package", "triton"];
  if (checkOnly) uvArgs.push("--dry-run");
  const r = run(uvArgs, root, uvEnv);
  console.log(r.out);
  if (!r.ok) console.warn("Warning: uv lock failed (is uv installed in PATH?).");
}

// 4. Our llama.cpp fork (references/llama.cpp, llama.cpp-svg, llama.cpp-limn-engine)
if (!skipEngine) {
  step("llama.cpp fork (NairoDorian/llama.cpp)");
  const masterWt = resolve(root, "references", "llama.cpp");
  const prWt = resolve(root, "references", "llama.cpp-svg");
  const engineWt = resolve(root, "references", "llama.cpp-limn-engine");

  if (!existsSync(prWt)) {
    console.log("Skipping llama.cpp fork: references/llama.cpp-svg not present.");
  } else {
    must(["git", "-C", prWt, "fetch", "origin", "master"]);
    const behind = Number(must(["git", "-C", prWt, "rev-list", "--count", "unlimited-svg-2048-view..origin/master"]).trim());
    console.log(`unlimited-svg-2048-view is ${behind} commit(s) behind origin/master.`);

    if (!checkOnly && behind > 0) {
      const oldPrHead = must(["git", "-C", prWt, "rev-parse", "unlimited-svg-2048-view"]).trim();
      if (existsSync(masterWt)) {
        must(["git", "-C", masterWt, "merge", "--ff-only", "origin/master"]);
      }
      must(["git", "-C", prWt, "rebase", "origin/master"]);
      if (existsSync(engineWt)) {
        must(["git", "-C", engineWt, "rebase", "--onto", "unlimited-svg-2048-view", oldPrHead]);
      }
      const newEngineHead = existsSync(engineWt)
        ? must(["git", "-C", engineWt, "rev-parse", "--short=7", "HEAD"]).trim()
        : must(["git", "-C", prWt, "rev-parse", "--short=7", "HEAD"]).trim();
      console.log(`Rebased llama.cpp fork cleanly (limn-engine -> ${newEngineHead}).`);

      if (pushEngine) {
        if (existsSync(masterWt)) must(["git", "-C", masterWt, "push", "fork", "master"]);
        must(["git", "-C", prWt, "push", "fork", "unlimited-svg-2048-view", "--force-with-lease"]);
        if (existsSync(engineWt)) {
          must(["git", "-C", engineWt, "push", "fork", "limn-engine", "--force-with-lease"]);
          console.log(`Pushed limn-engine (${newEngineHead}) to fork: GitHub Actions will publish limn-engine-${newEngineHead}.`);
        }
      } else {
        console.log("Rebased locally. Pass --push-engine to push to NairoDorian/llama.cpp and build a new engine release.");
      }
    }
  }
}

console.log("\nDone.");
