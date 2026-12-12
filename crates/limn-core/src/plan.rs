//! Fitting the GPU (the worker's lesson: decide before tracing, never spill into system RAM).
//!
//! llama-server holds, on the GPU: the decoder weights, the vision projector, the KV cache for
//! the whole context (reserved at start), and compute buffers (the decoder's, and the vision
//! encoder's for one 2048 image). The plan picks the decoder quantization, the context and the
//! KV cache type for the GPU's free memory now. Numbers: docs/LEARNINGS.md (track G, app).

use serde::Serialize;

const GIB: f64 = (1u64 << 30) as f64;

/// Bytes on the GPU besides the KV cache, measured per quantization (weights + projector +
/// compute buffers + CUDA context), with the row-block SAM attention of our llama.cpp branch.
fn fixed_gib(quant: &str) -> f64 {
    match quant {
        "q8_0" => 2.91 + 0.81 + 0.95,
        _ => 1.73 + 0.81 + 0.95,
    }
}

/// KV cache per token: 12 layers x (K + V) x 10 heads x 128 dims, f16 = 61,440 bytes; q8_0 ~ 34/64 of it.
fn kv_bytes_per_token(kv: &str) -> f64 {
    if kv == "q8_0" { 61_440.0 * 34.0 / 64.0 } else { 61_440.0 }
}

/// Minimum and maximum token caps per trace (Baidu's cap is 30,000).
pub const MIN_NEW_TOKENS: u32 = 512;
pub const MAX_NEW_TOKENS: u32 = 30_000;
/// Prompt overhead (BOS + 1,057 image tokens + " SVG:" = 1,060, rounded up with margin).
const PROMPT_OVERHEAD: u32 = 1_232;
/// Baidu's 30,000 new tokens + the 1,060-token prompt, rounded up.
pub const FULL_CONTEXT: u32 = MAX_NEW_TOKENS + PROMPT_OVERHEAD;
const MIN_CONTEXT: u32 = 2_048;
const MARGIN_GIB: f64 = 0.35;

#[derive(Clone, Debug, Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct Plan {
    pub quant: String,
    pub kv: String,
    pub ctx: u32,
    pub max_new_tokens: u32,
    pub free_gib: f64,
    pub needed_gib: f64,
    /// a sentence for the user when the plan had to give something up
    pub note: Option<String>,
}

/// Apple Silicon's Metal working-set limit in GiB from total RAM (`hw.memsize`) and an optional
/// `iogpu.wired_limit_mb` override (0 means macOS's default: 2/3 of RAM up to 36 GB, 3/4 above).
pub fn macos_gpu_memory_gib(memsize_bytes: u64, wired_limit_mb: Option<u64>) -> Option<f64> {
    if memsize_bytes == 0 {
        return None;
    }
    let mem_gib = memsize_bytes as f64 / GIB;
    if let Some(mb) = wired_limit_mb.filter(|&v| v > 0) {
        return Some((mb as f64 / 1024.0).min(mem_gib));
    }
    let share = if mem_gib > 36.0 { 0.75 } else { 2.0 / 3.0 };
    Some(mem_gib * share)
}

#[cfg(target_os = "macos")]
fn sysctl_u64(key: &str) -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", key]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok()
}

/// The device's free GPU memory in GiB (Metal's working-set limit on macOS; `nvidia-smi` elsewhere).
#[cfg(target_os = "macos")]
pub fn free_vram_gib() -> Option<f64> {
    let bytes = sysctl_u64("hw.memsize")?;
    let wired_mb = sysctl_u64("iogpu.wired_limit_mb");
    macos_gpu_memory_gib(bytes, wired_mb)
}

/// The device's free GPU memory in GiB (Metal's working-set limit on macOS; `nvidia-smi` elsewhere).
#[cfg(not(target_os = "macos"))]
pub fn free_vram_gib() -> Option<f64> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse::<f64>().ok().map(|mib| mib / 1024.0)
}

fn needed(quant: &str, kv: &str, ctx: u32) -> f64 {
    fixed_gib(quant) + kv_bytes_per_token(kv) * ctx as f64 / GIB
}

/// `quant`/`kv`: "auto" or a forced value; `available`: decoder quantizations on disk.
/// Fits the token cap to `free_gib` (up to `max_new_tokens`).
pub fn plan(free_gib: Option<f64>, quant: &str, kv: &str, available: &[String], max_new_tokens: u32) -> Plan {
    plan_with_cap(free_gib, quant, kv, available, max_new_tokens, true)
}

/// Like [`plan`], with `auto_cap = false` keeping the user's `max_new_tokens` cap even when
/// GPU memory looks short (or could not be read), with a warning in `note`.
pub fn plan_with_cap(
    free_gib: Option<f64>,
    quant: &str,
    kv: &str,
    available: &[String],
    max_new_tokens: u32,
    auto_cap: bool,
) -> Plan {
    let requested = max_new_tokens.clamp(MIN_NEW_TOKENS, MAX_NEW_TOKENS);
    let wanted_ctx = requested.saturating_add(PROMPT_OVERHEAD).clamp(MIN_CONTEXT, FULL_CONTEXT);
    let quants: Vec<&str> = match quant {
        "auto" => {
            let present: Vec<&str> = ["q8_0", "q4_k_m"].into_iter().filter(|q| available.iter().any(|a| a == q)).collect();
            // before any model is downloaded, plan against the catalog's sizes so the UI and
            // "Download for this GPU" show what this machine actually runs
            if present.is_empty() { vec!["q8_0", "q4_k_m"] } else { present }
        }
        q => vec![q],
    };
    let kvs: Vec<&str> = match kv {
        "auto" => vec!["f16", "q8_0"],
        k => vec![k],
    };
    // best first: higher precision weights, then exact (f16) KV, at the wanted context
    if let Some(free) = free_gib {
        for q in &quants {
            for k in &kvs {
                let need = needed(q, k, wanted_ctx) + MARGIN_GIB;
                if need <= free {
                    let note = (*k == "q8_0" && kv == "auto").then(|| {
                        if requested == MAX_NEW_TOKENS {
                            "The KV cache is stored in 8 bits to fit the full 30,000 tokens on this GPU.".to_string()
                        } else {
                            format!("The KV cache is stored in 8 bits to fit {requested} tokens on this GPU.")
                        }
                    });
                    return Plan {
                        quant: (*q).to_string(),
                        kv: (*k).to_string(),
                        ctx: wanted_ctx,
                        max_new_tokens: requested,
                        free_gib: free,
                        needed_gib: need,
                        note,
                    };
                }
            }
        }
    }
    // nothing fits the wanted context: pick the smallest weights and KV
    let q = quants.last().copied().unwrap_or("q4_k_m");
    let k = kvs.last().copied().unwrap_or("q8_0");
    let free = free_gib.unwrap_or(0.0);
    if !auto_cap {
        let need = needed(q, k, wanted_ctx) + MARGIN_GIB;
        let note = match free_gib {
            Some(f) => Some(format!(
                "Manual token cap ({requested}): needs about {need:.1} GB, while {f:.1} GB of GPU memory looks free. The trace may be slow or run out of memory."
            )),
            None => Some(format!("GPU memory could not be read: running with your manual {requested}-token cap.")),
        };
        return Plan {
            quant: q.into(),
            kv: k.into(),
            ctx: wanted_ctx,
            max_new_tokens: requested,
            free_gib: free,
            needed_gib: need,
            note,
        };
    }
    let room = (free - MARGIN_GIB - fixed_gib(q)).max(0.0);
    let ctx = ((room * GIB / kv_bytes_per_token(k)) as u32).clamp(MIN_CONTEXT, wanted_ctx);
    let max_new = ctx.saturating_sub(PROMPT_OVERHEAD).clamp(MIN_NEW_TOKENS, requested);
    let note = match free_gib {
        Some(f) => Some(format!(
            "Only {f:.1} GB of GPU memory is free: traces stop after {max_new} tokens (Baidu's cap is 30,000). Close other GPU apps for longer traces, or set a manual token cap in Settings."
        )),
        None => Some(format!(
            "GPU memory could not be read: traces stop after {max_new} tokens (Baidu's cap is 30,000). Set a manual token cap in Settings if your GPU has room."
        )),
    };
    Plan {
        quant: q.into(),
        kv: k.into(),
        ctx,
        max_new_tokens: max_new,
        free_gib: free,
        needed_gib: needed(q, k, ctx) + MARGIN_GIB,
        note,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn both() -> Vec<String> {
        vec!["q8_0".into(), "q4_k_m".into()]
    }

    #[test]
    fn an_8_gb_card_gets_q8_0() {
        let p = plan(Some(7.2), "auto", "auto", &both(), 30_000);
        assert_eq!((p.quant.as_str(), p.ctx), ("q8_0", 31_232), "{p:?}");
    }

    #[test]
    fn a_6_gb_card_gets_q4_k_m_full_context() {
        let p = plan(Some(5.3), "auto", "auto", &both(), 30_000);
        assert_eq!(p.quant, "q4_k_m", "{p:?}");
        assert_eq!(p.max_new_tokens, 30_000);
    }

    #[test]
    fn a_small_card_gets_a_shorter_cap_and_a_note() {
        let p = plan(Some(3.6), "auto", "auto", &both(), 30_000);
        assert!(p.max_new_tokens < 30_000 && p.note.is_some(), "{p:?}");
    }

    #[test]
    fn macos_unified_memory_tiers_plan_without_clamping_to_816() {
        let m_8gb = macos_gpu_memory_gib(8 * (1u64 << 30), None);
        let p8 = plan(m_8gb, "auto", "auto", &both(), 30_000);
        assert_eq!((p8.quant.as_str(), p8.kv.as_str(), p8.max_new_tokens), ("q4_k_m", "q8_0", 30_000), "{p8:?}");

        let m_24gb = macos_gpu_memory_gib(24 * (1u64 << 30), None);
        let p24 = plan(m_24gb, "auto", "auto", &both(), 30_000);
        assert_eq!((p24.quant.as_str(), p24.kv.as_str(), p24.max_new_tokens), ("q8_0", "f16", 30_000), "{p24:?}");
        assert!(p24.note.is_none(), "{p24:?}");

        let m_64gb = macos_gpu_memory_gib(64 * (1u64 << 30), Some(0)).unwrap();
        assert!((m_64gb - 48.0).abs() < 1e-6, "64 GB Mac defaults to 3/4 wired limit: {m_64gb}");

        let custom = macos_gpu_memory_gib(8 * (1u64 << 30), Some(6144)).unwrap();
        assert!((custom - 6.0).abs() < 1e-6, "iogpu.wired_limit_mb override: {custom}");
    }

    #[test]
    fn empty_available_still_recommends_for_the_gpu() {
        let p = plan(Some(16.0), "auto", "auto", &[], 30_000);
        assert_eq!((p.quant.as_str(), p.kv.as_str(), p.max_new_tokens), ("q8_0", "f16", 30_000), "{p:?}");
        assert!(p.note.is_none(), "{p:?}");
    }

    #[test]
    fn small_manual_or_auto_cap_never_panics() {
        let p = plan(Some(3.6), "auto", "auto", &both(), 500);
        assert_eq!(p.max_new_tokens, MIN_NEW_TOKENS, "{p:?}");
        assert_eq!(p.ctx, MIN_CONTEXT, "{p:?}");
    }

    #[test]
    fn manual_token_cap_overrides_auto_clamping_with_warning() {
        let p = plan_with_cap(Some(3.6), "auto", "auto", &both(), 16_000, false);
        assert_eq!(p.max_new_tokens, 16_000, "{p:?}");
        assert_eq!(p.ctx, 16_000 + PROMPT_OVERHEAD, "{p:?}");
        assert!(p.note.as_deref().unwrap_or_default().contains("Manual token cap"), "{p:?}");

        let p_none = plan_with_cap(None, "auto", "auto", &both(), 20_000, false);
        assert_eq!(p_none.max_new_tokens, 20_000, "{p_none:?}");
        assert!(p_none.note.as_deref().unwrap_or_default().contains("could not be read"), "{p_none:?}");
    }

    #[test]
    fn unreadable_gpu_memory_says_so_honestly() {
        let p = plan(None, "auto", "auto", &both(), 30_000);
        assert_eq!(p.max_new_tokens, 816, "{p:?}");
        let note = p.note.as_deref().unwrap_or_default();
        assert!(note.contains("could not be read"), "{note}");
        assert!(!note.contains("0.0 GB"), "{note}");
    }
}
