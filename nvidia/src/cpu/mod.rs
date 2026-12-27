pub mod fitq2_k5;
pub mod fitq2_k6;
pub mod iq1s_shadow;
pub mod moe;
pub mod pool;
pub mod qdot;
pub mod t16k;

/// `DSX_WAVE18A` words (read once; default `1` = the winning subset below; `0` = the pre-Wave-18A behaviour, the A/B baseline):
/// * `r2t` (default): the multi-token IQ1_S R2 kernel `rows_iq1_s_r2` for T = 5..8 (two rows at a time, bit-identical);
/// * `merge1` (opt-in, not in the default): the CPU worker's immediate and deferred (`DSX_DEFER`) expert sets in one
///   `CpuMoe::forward_sets` pass over the same x (bit-identical; gates `handoff.rs` and `cpu::moe::forward_sets`). It
///   cuts CPU busy 7 to 15% but raises the `CPU` flag only after the deferred set too, serializing the deferred work with
///   the GPU: +10 to +20% ms/step on the rig (A-B-B-A), so it is not default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave18a {
    pub r2t: bool,
    pub merge1: bool,
}

/// The winning subset (`DSX_WAVE18A` unset or `1` / `all`): `r2t` only.
pub const WAVE18A_DEFAULT: Wave18a = Wave18a { r2t: true, merge1: false };

/// `DSX_WAVE18A` read once.
pub fn wave18a() -> Wave18a {
    static ON: std::sync::OnceLock<Wave18a> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave18a_parse(std::env::var("DSX_WAVE18A").ok().as_deref()))
}

/// `DSX_WAVE18A` word to its switches: `0` none, unset or `1` / `all` / `on` / `true` = `WAVE18A_DEFAULT`, else the listed
/// words (`r2t`, `merge1`; `1` / `all` inside a list is the default as well).
fn wave18a_parse(v: Option<&str>) -> Wave18a {
    let off = Wave18a::default();
    match v {
        None => WAVE18A_DEFAULT,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => off,
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => WAVE18A_DEFAULT,
        Some(w) => {
            let mut r = off;
            for part in w.split(',') {
                match part.trim() {
                    "1" | "all" | "on" | "true" => return WAVE18A_DEFAULT,
                    "r2t" => r.r2t = true,
                    "merge1" => r.merge1 = true,
                    _ => {}
                }
            }
            r
        }
    }
}

/// `DSX_WAVE19A` words (read once; default `1` = the winning subset below; `0` = the pre-Wave-19A behaviour, the A/B baseline):
/// * `r2t24`: the row-pair `rows_iq1_s_r2` kernel for T = 2..4 too (Wave 18A `r2t` covers T = 5..8), bit-identical;
/// * `midflag`: `CpuMoe::forward_sets` schedules the immediate (`DSX_DEFER` rank < R) experts first in one pool pass and
///   raises the `CPU` flag from the pool worker that finishes the last immediate down unit while the workers continue
///   into the deferred experts (no pool teardown, one x quantization, shared experts' gate/up read once), bit-identical;
///   implies the `forward_sets` handoff of Wave 18A `merge1` without its serialized deferred tail (a handoff with PCIe
///   lane results to join, or with no CPU work, keeps the two-pass path).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave19a {
    pub r2t24: bool,
    pub midflag: bool,
}

/// The winning subset (`DSX_WAVE19A` unset or `1` / `all`): both words, from the rig screening in `logs/wave19a-hw`
/// (`r2t24`: in-cache gains at T = 2..4, neutral-or-better on the pool and in situ; `midflag`: Wave 18A `merge1`'s CPU-busy
/// cut with the CPU flag raised as soon as the immediate set is done). `0` is the A/B baseline.
pub const WAVE19A_DEFAULT: Wave19a = Wave19a { r2t24: true, midflag: true };

/// `DSX_WAVE19A` read once.
pub fn wave19a() -> Wave19a {
    static ON: std::sync::OnceLock<Wave19a> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave19a_parse(std::env::var("DSX_WAVE19A").ok().as_deref()))
}

/// `DSX_WAVE19A` word to its switches: `0` none, unset or `1` / `all` / `on` / `true` = `WAVE19A_DEFAULT`, else the listed
/// words (`r2t24`, `midflag`; `1` / `all` inside a list is the default as well).
fn wave19a_parse(v: Option<&str>) -> Wave19a {
    let off = Wave19a::default();
    match v {
        None => WAVE19A_DEFAULT,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => off,
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => WAVE19A_DEFAULT,
        Some(w) => {
            let mut r = off;
            for part in w.split(',') {
                match part.trim() {
                    "1" | "all" | "on" | "true" => return WAVE19A_DEFAULT,
                    "r2t24" => r.r2t24 = true,
                    "midflag" => r.midflag = true,
                    _ => {}
                }
            }
            r
        }
    }
}

/// `DSX_WAVE17` words (read once; default `1` = the winning subset below; `0` = the d8e921f behaviour, the A/B baseline):
/// * `cpu`: the CPU expert pool's finer work units (`UNIT_ROUNDS_W17` units per worker in `cpu::moe`), bit-identical;
/// * `gate`: `gemv_bf16_sk`'s two rows per 256-thread block (`gemv_bf16_sk_p2` / `gemv_bf16_sk1_p2`: a 128-thread group
///   per row sharing x in L1), bit-identical;
/// * `eng`: `gemv_q8_imma75`'s 128-bit weight and `xq` loads (`gemv_q8_imma75_u4`), bit-identical (opt-in: slower on the rig,
///   not in the default).
///
/// The gate lives here (`cpu` is built without the `cuda` feature) so that the CPU and GPU words are parsed by the same fn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wave17 {
    pub cpu: bool,
    pub gate: bool,
    pub eng: bool,
}

/// The winning subset (`DSX_WAVE17` unset or `1` / `all`): the finer CPU units and the two-row `gemv_bf16_sk` pairs.
pub const WAVE17_DEFAULT: Wave17 = Wave17 { cpu: true, gate: true, eng: false };

/// `DSX_WAVE17` read once.
pub fn wave17() -> Wave17 {
    static ON: std::sync::OnceLock<Wave17> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave17_parse(std::env::var("DSX_WAVE17").ok().as_deref()))
}

/// `DSX_WAVE17` word to its switches: `0` none, unset or `1` / `all` / `on` / `true` = `WAVE17_DEFAULT`, else the listed
/// words (`cpu`, `gate`, `eng`; `1` / `all` inside a list is the default as well).
fn wave17_parse(v: Option<&str>) -> Wave17 {
    let off = Wave17::default();
    match v {
        None => WAVE17_DEFAULT,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => off,
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => WAVE17_DEFAULT,
        Some(w) => {
            let mut r = off;
            for part in w.split(',') {
                match part.trim() {
                    "1" | "all" | "on" | "true" => return WAVE17_DEFAULT,
                    "cpu" => r.cpu = true,
                    "gate" => r.gate = true,
                    "eng" => r.eng = true,
                    _ => {}
                }
            }
            r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `DSX_WAVE18A` words: `0` none, unset / `1` / `all` the winning subset, else the listed words.
    #[test]
    fn wave18a_parse_words() {
        let off = Wave18a::default();
        assert_eq!(wave18a_parse(None), WAVE18A_DEFAULT);
        assert_eq!(wave18a_parse(Some("1")), WAVE18A_DEFAULT);
        assert_eq!(wave18a_parse(Some("all")), WAVE18A_DEFAULT);
        assert_eq!(wave18a_parse(Some("0")), off);
        assert_eq!(wave18a_parse(Some("off")), off);
        assert_eq!(wave18a_parse(Some("r2t")), Wave18a { r2t: true, ..off });
        assert_eq!(wave18a_parse(Some("r2t")), WAVE18A_DEFAULT);
        assert_eq!(wave18a_parse(Some("merge1")), Wave18a { merge1: true, ..off });
        assert_eq!(wave18a_parse(Some("r2t,merge1")), Wave18a { r2t: true, merge1: true });
        assert_eq!(wave18a_parse(Some("r2t,1")), WAVE18A_DEFAULT);
        assert_eq!(wave18a_parse(Some("junk")), off);
    }

    /// `DSX_WAVE19A` words: `0` none, unset / `1` / `all` the winning subset, else the listed words.
    #[test]
    fn wave19a_parse_words() {
        let off = Wave19a::default();
        assert_eq!(wave19a_parse(None), WAVE19A_DEFAULT);
        assert_eq!(wave19a_parse(Some("1")), WAVE19A_DEFAULT);
        assert_eq!(wave19a_parse(Some("all")), WAVE19A_DEFAULT);
        assert_eq!(wave19a_parse(Some("0")), off);
        assert_eq!(wave19a_parse(Some("off")), off);
        assert_eq!(wave19a_parse(Some("r2t24")), Wave19a { r2t24: true, ..off });
        assert_eq!(wave19a_parse(Some("midflag")), Wave19a { midflag: true, ..off });
        assert_eq!(wave19a_parse(Some("r2t24,midflag")), Wave19a { r2t24: true, midflag: true });
        assert_eq!(wave19a_parse(Some("midflag,1")), WAVE19A_DEFAULT);
        assert_eq!(wave19a_parse(Some("junk")), off);
    }

    /// `DSX_WAVE17` words: `0` none, unset / `1` / `all` the winning subset, else the listed words.
    #[test]
    fn wave17_parse_words() {
        let off = Wave17::default();
        assert_eq!(wave17_parse(None), WAVE17_DEFAULT);
        assert_eq!(wave17_parse(Some("1")), WAVE17_DEFAULT);
        assert_eq!(wave17_parse(Some("all")), WAVE17_DEFAULT);
        assert_eq!(wave17_parse(Some("0")), off);
        assert_eq!(wave17_parse(Some("off")), off);
        assert_eq!(wave17_parse(Some("cpu")), Wave17 { cpu: true, ..off });
        assert_eq!(wave17_parse(Some("gate")), Wave17 { gate: true, ..off });
        assert_eq!(wave17_parse(Some("eng")), Wave17 { eng: true, ..off });
        assert_eq!(wave17_parse(Some("cpu,eng")), Wave17 { cpu: true, eng: true, ..off });
        assert_eq!(wave17_parse(Some("cpu,gate,eng")), Wave17 { cpu: true, gate: true, eng: true });
        assert_eq!(wave17_parse(Some("cpu,1")), WAVE17_DEFAULT);
        assert_eq!(wave17_parse(Some("junk")), off);
    }
}
