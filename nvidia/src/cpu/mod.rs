pub mod iq1s_shadow;
pub mod moe;
pub mod pool;
pub mod qdot;
pub mod t16k;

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
