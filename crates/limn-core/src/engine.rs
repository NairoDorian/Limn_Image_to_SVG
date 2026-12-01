//! The engine: llama.cpp builds in the user's engine folder (Sift's `engine.rs` layout).
//!
//! `<engine_dir>/<build>/llama-server(.exe)` + its libraries, `current.txt` naming the active
//! build, `previous.txt` the one before (roll back). Until the faithful 2048 view is merged into
//! official llama.cpp (docs/APP_PLAN.md section 2), the build comes from our fork's releases
//! (`limn-engine-<commit>`, built by the fork's `limn-engine.yml` for every CUDA generation and
//! macOS) or a local build folder (`limn engine add <dir>`); then official builds, as Sift does.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Where engine builds are published, and the tag prefix of Limn's builds there.
pub const REPO: &str = "NairoDorian/llama.cpp";
pub const TAG_PREFIX: &str = "limn-engine-";

#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct Build {
    pub name: String,
    pub path: String,
    pub active: bool,
    pub previous: bool,
    pub bytes: u64,
}

fn read_name(dir: &Path, file: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(file)).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

pub fn list(engine_dir: &Path) -> Result<Vec<Build>> {
    let current = read_name(engine_dir, "current.txt");
    let previous = read_name(engine_dir, "previous.txt");
    let mut builds = Vec::new();
    if !engine_dir.exists() {
        return Ok(builds);
    }
    for entry in std::fs::read_dir(engine_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() || !crate::server::server_exe(&path).exists() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let bytes = std::fs::read_dir(&path)?.filter_map(|e| e.ok()?.metadata().ok()).map(|m| m.len()).sum();
        builds.push(Build {
            active: current.as_deref() == Some(&name),
            previous: previous.as_deref() == Some(&name),
            name,
            path: path.display().to_string(),
            bytes,
        });
    }
    builds.sort_by(|a, b| b.name.cmp(&a.name));
    Ok(builds)
}

/// The active build's folder.
pub fn current(engine_dir: &Path) -> Result<PathBuf> {
    let Some(name) = read_name(engine_dir, "current.txt") else {
        bail!("no engine build chosen in {}. Add one: limn engine add <llama.cpp bin folder>", engine_dir.display())
    };
    let dir = engine_dir.join(&name);
    if !crate::server::server_exe(&dir).exists() {
        bail!("the active engine build {name} has no llama-server; choose another: limn engine use <build>");
    }
    Ok(dir)
}

/// Make `name` the active build (the old one becomes `previous.txt`).
pub fn use_build(engine_dir: &Path, name: &str) -> Result<()> {
    let dir = engine_dir.join(name);
    if !crate::server::server_exe(&dir).exists() {
        bail!("{name} is not a build in {} (no llama-server)", engine_dir.display());
    }
    if let Some(cur) = read_name(engine_dir, "current.txt")
        && cur != name
    {
        std::fs::write(engine_dir.join("previous.txt"), cur)?;
    }
    std::fs::write(engine_dir.join("current.txt"), name)?;
    Ok(())
}

/// Copy a llama.cpp `bin` folder (llama-server and its libraries) into the engine folder as `name`
/// and make it active. Used for our fork's builds until releases exist.
pub fn add_local(engine_dir: &Path, src: &Path, name: &str) -> Result<PathBuf> {
    if !crate::server::server_exe(src).exists() {
        bail!("{} has no llama-server", src.display());
    }
    let dst = engine_dir.join(name);
    std::fs::create_dir_all(&dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            std::fs::copy(&path, dst.join(entry.file_name())).with_context(|| format!("copying {}", path.display()))?;
        }
    }
    use_build(engine_dir, name)?;
    Ok(dst)
}

/// Folders llama-server needs on its library path: the build itself, then a CUDA toolkit's
/// `bin` when one is installed (the build links the CUDA runtime it was compiled with).
pub fn runtime_path_dirs(build_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![build_dir.to_path_buf()];
    if let Some(cuda) = std::env::var_os("CUDA_PATH") {
        let bin = PathBuf::from(cuda).join("bin");
        for sub in [bin.join("x64"), bin] {
            if sub.is_dir() {
                dirs.push(sub);
            }
        }
    }
    dirs
}

/// `llama-server --version` of a build (for the status page and the report).
pub fn version(build_dir: &Path) -> Option<String> {
    let mut cmd = std::process::Command::new(crate::server::server_exe(build_dir));
    cmd.arg("--version");
    #[cfg(windows)]
    {
        let path = std::env::var_os("PATH").unwrap_or_default();
        let mut dirs = runtime_path_dirs(build_dir);
        dirs.extend(std::env::split_paths(&path));
        cmd.env("PATH", std::env::join_paths(dirs).ok()?);
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    text.lines().find(|l| l.starts_with("version:")).map(|l| l.trim_start_matches("version:").trim().to_string())
}

// ---- downloads: the fork's releases ---------------------------------------------------------

/// One published engine build that fits this machine.
#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct Release {
    pub tag: String,
    pub published: String,
    /// `cuda-13.5`, `cuda-12.4`, `cuda-12.8` or `metal`
    pub backend: String,
    /// the folder name it installs as: `<tag>-<backend>`
    pub build_name: String,
    pub asset: String,
    pub url: String,
    /// NVIDIA's CUDA runtime that goes with it (none on macOS)
    pub runtime_url: Option<String>,
    /// bytes to download (build and runtime)
    pub size: f64,
}

fn http(timeout: Option<Duration>) -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .user_agent(concat!("limn/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(20))
        .timeout(timeout)
        .build()
        .expect("http client")
}

fn quiet(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

/// The CUDA version the NVIDIA driver supports (`nvidia-smi`), e.g. (13, 5). Drivers from 2026 on
/// print "CUDA UMD Version: 13.5", older ones "CUDA Version: 12.4".
pub fn driver_cuda() -> Option<(u32, u32)> {
    let out = quiet(&mut Command::new("nvidia-smi")).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let key = ["CUDA UMD Version:", "CUDA Version:"].into_iter().find(|k| text.contains(k))?;
    let at = text.find(key)? + key.len();
    let ver = text[at..].split_whitespace().next()?;
    let (a, b) = ver.split_once('.')?;
    Some((a.parse().ok()?, b.trim_end_matches(|c: char| !c.is_ascii_digit()).parse().ok()?))
}

/// The first GPU's compute capability, e.g. (8, 9) for an RTX 40.
pub fn compute_capability() -> Option<(u32, u32)> {
    let out = quiet(Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"])).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let (a, b) = text.lines().next()?.trim().split_once('.')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// The build that fits this machine. CUDA 13.5 needs a driver for 13.5 (its Turing code is
/// compiled by the driver) and a GTX 16 / RTX 20 or newer; anything older runs the CUDA 12 build,
/// which covers the GTX 900 and GTX 10 series too.
pub fn backend() -> Result<String> {
    if cfg!(target_os = "macos") {
        if std::env::consts::ARCH != "aarch64" {
            bail!("Limn's engine needs a Mac with Apple Silicon");
        }
        return Ok("metal".into());
    }
    let Some(cuda) = driver_cuda() else {
        bail!("no NVIDIA driver found: Limn's engine needs an NVIDIA GPU (GTX 900 series or newer) with its driver installed");
    };
    let cc = compute_capability().unwrap_or((0, 0));
    let old = if cfg!(windows) { (12, 4) } else { (12, 8) };
    if cuda >= (13, 5) && cc >= (7, 5) {
        Ok("cuda-13.5".into())
    } else if cuda >= old {
        Ok(format!("cuda-{}.{}", old.0, old.1))
    } else {
        bail!(
            "the NVIDIA driver supports CUDA {}.{}; Limn's engine needs CUDA {}.{} or newer: update the driver",
            cuda.0,
            cuda.1,
            old.0,
            old.1
        )
    }
}

fn asset_names(tag: &str, backend: &str) -> (String, Option<String>) {
    if backend == "metal" {
        return (format!("llama-{tag}-bin-macos-arm64.tar.gz"), None);
    }
    let ver = backend.trim_start_matches("cuda-");
    if cfg!(windows) {
        (format!("llama-{tag}-bin-win-cuda-{ver}-x64.zip"), Some(format!("cudart-llama-bin-win-cuda-{ver}-x64.zip")))
    } else {
        (
            format!("llama-{tag}-bin-ubuntu-cuda-{ver}-x64.tar.gz"),
            Some(format!("cudart-llama-{tag}-bin-ubuntu-cuda-{ver}-x64.tar.gz")),
        )
    }
}

/// The newest published build for this machine (GitHub's API; one request).
pub fn latest() -> Result<Release> {
    let backend = backend()?;
    let url = format!("https://api.github.com/repos/{REPO}/releases?per_page=30");
    let mut req = http(Some(Duration::from_secs(30))).get(&url).header("Accept", "application/vnd.github+json");
    if let Ok(t) = std::env::var("GITHUB_TOKEN") {
        req = req.bearer_auth(t);
    }
    let r = req.send().context("asking GitHub for engine builds")?;
    if !r.status().is_success() {
        bail!("GitHub answered HTTP {} for the engine builds; try again later", r.status());
    }
    let releases: Value = r.json()?;
    for rel in releases.as_array().into_iter().flatten() {
        let tag = rel["tag_name"].as_str().unwrap_or_default();
        if !tag.starts_with(TAG_PREFIX) || rel["draft"].as_bool() == Some(true) {
            continue;
        }
        let assets = rel["assets"].as_array().cloned().unwrap_or_default();
        let find = |name: &str| {
            assets
                .iter()
                .find(|a| a["name"].as_str() == Some(name))
                .map(|a| (a["browser_download_url"].as_str().unwrap_or_default().to_string(), a["size"].as_f64().unwrap_or(0.0)))
        };
        let (main, runtime) = asset_names(tag, &backend);
        let Some((url, size)) = find(&main) else { continue };
        let rt = match &runtime {
            Some(n) => match find(n) {
                Some(x) => Some(x),
                None => continue,
            },
            None => None,
        };
        return Ok(Release {
            tag: tag.into(),
            published: rel["published_at"].as_str().unwrap_or_default().into(),
            build_name: format!("{tag}-{backend}"),
            backend,
            asset: main,
            url,
            size: size + rt.as_ref().map(|r| r.1).unwrap_or(0.0),
            runtime_url: rt.map(|r| r.0),
        });
    }
    bail!("no engine build for this machine ({backend}) is published at github.com/{REPO}/releases yet")
}

/// Download `url` into `dest` and check it against the `.sha256` published beside it.
fn fetch_checked(url: &str, dest: &Path, cancel: &AtomicBool, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    let want = http(Some(Duration::from_secs(30)))
        .get(format!("{url}.sha256"))
        .send()
        .and_then(|r| r.error_for_status())
        .and_then(|r| r.text())
        .context("reading the build's sha256")?;
    let want = want.split_whitespace().next().unwrap_or_default().to_ascii_lowercase();
    let mut r = http(None).get(url).send().and_then(|r| r.error_for_status()).with_context(|| format!("downloading {url}"))?;
    let total = r.content_length().unwrap_or(0);
    let mut out = std::fs::File::create(dest)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("download stopped");
        }
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        hash.update(&buf[..n]);
        done += n as u64;
        progress(done, total);
    }
    out.flush()?;
    let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if want.len() != 64 || got != want {
        bail!("{} does not match its published sha256; nothing was installed", dest.file_name().unwrap_or_default().to_string_lossy());
    }
    Ok(())
}

/// The system's `tar` (bsdtar on Windows 10 and later reads .zip too; it refuses `..` and
/// absolute paths), by its full path on Windows.
fn extract(archive: &Path, into: &Path) -> Result<()> {
    let tar = if cfg!(windows) {
        PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into())).join("System32").join("tar.exe")
    } else {
        PathBuf::from("tar")
    };
    std::fs::create_dir_all(into)?;
    let st = quiet(Command::new(&tar).arg("-xf").arg(archive).arg("-C").arg(into))
        .status()
        .with_context(|| format!("running {}", tar.display()))?;
    if !st.success() {
        bail!("could not unpack {}", archive.display());
    }
    Ok(())
}

/// The folder in `dir` that holds llama-server: `dir` itself or one of its subfolders.
fn server_root(dir: &Path) -> Option<PathBuf> {
    if crate::server::server_exe(dir).exists() {
        return Some(dir.to_path_buf());
    }
    std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.is_dir() && crate::server::server_exe(p).exists())
}

/// Move every file of `from` (or of its single subfolder, as tarballs have) into `to`.
fn move_files(from: &Path, to: &Path) -> Result<()> {
    let root: Vec<PathBuf> = std::fs::read_dir(from)?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    let src = if root.len() == 1 && root[0].is_dir() { root[0].clone() } else { from.to_path_buf() };
    for e in std::fs::read_dir(&src)? {
        let p = e?.path();
        if p.is_file() {
            std::fs::rename(&p, to.join(p.file_name().unwrap_or_default()))?;
        }
    }
    Ok(())
}

/// Install `rel` into the engine folder (download, check, unpack, test `--version`) and make it
/// the active build. Progress: ("download" | "runtime" | "unpack" | "test", done, total).
pub fn install(engine_dir: &Path, rel: &Release, cancel: &AtomicBool, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<String> {
    std::fs::create_dir_all(engine_dir)?;
    let tmp = engine_dir.join(format!(".tmp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let result = (|| -> Result<String> {
        let archive = tmp.join(&rel.asset);
        fetch_checked(&rel.url, &archive, cancel, &mut |d, t| progress("download", d, t))?;
        let unpacked = tmp.join("build");
        progress("unpack", 0, 1);
        extract(&archive, &unpacked)?;
        let root = server_root(&unpacked).context("the downloaded build has no llama-server")?;
        if let Some(rt) = &rel.runtime_url {
            let name = rt.rsplit('/').next().unwrap_or("cudart.zip");
            let rt_archive = tmp.join(name);
            fetch_checked(rt, &rt_archive, cancel, &mut |d, t| progress("runtime", d, t))?;
            let rt_dir = tmp.join("runtime");
            extract(&rt_archive, &rt_dir)?;
            move_files(&rt_dir, &root)?;
        }
        progress("test", 0, 1);
        let ver = version(&root).context("the downloaded build does not start (llama-server --version failed)")?;
        let dst = engine_dir.join(&rel.build_name);
        let _ = std::fs::remove_dir_all(&dst);
        std::fs::rename(&root, &dst).with_context(|| format!("moving the build into {}", dst.display()))?;
        std::fs::write(dst.join("SOURCE.txt"), format!("{}\n{}\nllama-server {ver}\n", rel.tag, rel.url))?;
        use_build(engine_dir, &rel.build_name)?;
        Ok(rel.build_name.clone())
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    result
}
