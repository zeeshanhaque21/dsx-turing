#![cfg(feature = "cuda")]
//! PCIe expert streaming (gpumodel/pcie_offload.rs): experts DMA'd as raw GGUF bytes through the lane's ring, repacked and
//! run by the resident kernels must give the sums a resident store gives (same kernels and bytes, only the f32 accumulation
//! order differs), on the 8-token tile path and the one-pass 32-token path, with and without DSX_DEFER's two halves; two
//! lanes splitting a handoff must add up to the whole; the lane must agree with the CPU kernels it replaces; and the
//! throughput of the DMA + repack + compute pipeline from pinned memory is printed (run with `--nocapture`).
use dsx::experts::{ExpCfg, GpuExperts, MAXK, RawExpert};
use dsx::gguf::GType;
use dsx::gpu::*;
use dsx::gpumodel::pcie_offload::{Job, Mailbox, Streamer, Wait, XPtr, wait_flag};
use dsx::gpumodel::pcie_plan::{Layout, pick_slots};
use dsx::handoff::MAX_BATCH;
use std::time::Instant;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// random blocks with sane fp16 scales (as gpu_expert_fast.rs)
fn random_rows(ty: GType, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let (w, b) = ty.block();
    let nb = rows * cols / w;
    let mut v: Vec<u8> = (0..nb * b).map(|_| rng(seed) as u8).collect();
    let at = match ty {
        GType::Iq2Xxs | GType::Iq1S | GType::Iq2Xs | GType::Iq2S => 0,
        GType::Q2K => 80,
        _ => unreachable!("{ty:?}"),
    };
    for blk in 0..nb {
        let s = half::f16::from_f32(0.01 * (1.0 + (rng(seed) % 100) as f32 * 0.01)).to_le_bytes();
        v[blk * b + at..blk * b + at + 2].copy_from_slice(&s);
        if ty == GType::Q2K {
            v[blk * b + 82..blk * b + 84].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
        }
    }
    v
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}

/// rms(a - b) / rms(a)
fn nrms(want: &[f32], got: &[f32]) -> f64 {
    rms(&want.iter().zip(got).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(want).max(1e-30)
}

type Mats = (Vec<u8>, Vec<u8>, Vec<u8>);

struct Setup {
    c: ExpCfg,
    gu: GType,
    dn: GType,
    mats: Vec<Mats>,
}

fn setup(gu: GType, dn: GType, dim: usize, inter: usize, n_experts: usize, seed: &mut u64) -> Setup {
    let c = ExpCfg { n_layers: 2, n_experts, inter, dim, lim: 10.0, rot: 0 };
    let mats = (0..n_experts).map(|_| (random_rows(gu, inter, dim, seed), random_rows(gu, inter, dim, seed), random_rows(dn, dim, inter, seed))).collect();
    Setup { c, gu, dn, mats }
}

/// [nt][k] picks of distinct experts, and their weights
fn picks(nt: usize, k: usize, n_experts: usize, seed: &mut u64) -> (Vec<i32>, Vec<f32>) {
    let mut sel = vec![0i32; nt * k];
    for t in 0..nt {
        let mut row: Vec<i32> = vec![];
        while row.len() < k {
            let e = (rng(seed) % n_experts as u64) as i32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        sel[t * k..(t + 1) * k].copy_from_slice(&row);
    }
    let wts = (0..nt * k).map(|_| 0.05 + (rng(seed) % 100) as f32 * 0.003).collect();
    (sel, wts)
}

/// the picks one half of a handoff owns (DSX_DEFER: rank >= R is the late half), the rest dropped (-1)
fn half_sel(sel: &[i32], k: usize, defer: Option<usize>, late: bool) -> Vec<i32> {
    sel.iter().enumerate().map(|(i, &e)| if defer.is_some_and(|r| i % k >= r) == late { e } else { -1 }).collect()
}

/// the distinct experts a picks array names, ascending
fn distinct(sel: &[i32]) -> Vec<usize> {
    let mut v: Vec<usize> = sel.iter().filter(|&&e| e >= 0).map(|&e| e as usize).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// the resident store's sum over `sel` (layer 1 holds every expert): the reference
fn resident(g: &Gpu, s: &Setup, sel: &[i32], wts: &[f32], x: &[f32], nt: usize, k: usize) -> Vec<f32> {
    let items: Vec<((usize, usize), RawExpert)> = s.mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu: s.gu, dn: s.dn })).collect();
    let mut store = GpuExperts::build(g, s.c, &items, true).unwrap();
    store.reserve_rows(g, MAX_BATCH).unwrap();
    g.htod_sync(store.sel.ptr, sel).unwrap();
    g.htod_sync(store.wts.ptr, wts).unwrap();
    g.htod_sync(store.x.ptr, x).unwrap();
    store.run_device_fast(g, 1, store.sel.ptr, store.wts.ptr, k, nt, store.x.ptr, store.out.ptr).unwrap();
    g.download(store.out.ptr, nt * s.c.dim).unwrap()
}

fn lane(ordinal: i32, s: &Setup, max_experts: usize) -> (Streamer, Mailbox) {
    // the GPU first: creating it makes its context current on this thread, which the mailbox's pinned registration needs
    let g = Gpu::new(ordinal).unwrap();
    let mb = Mailbox::new(Layout { dim: s.c.dim, rows: MAX_BATCH, top_k: MAXK, max_experts }).unwrap();
    let layers = vec![None, Some((s.gu, s.dn))];
    let st = Streamer::new(g, s.c, &layers, &mb).unwrap();
    (st, mb)
}

/// the lane's job for `lists` (experts per half) over one handoff
#[allow(clippy::too_many_arguments)]
fn job(seq: u32, nt: usize, k: usize, defer: Option<usize>, x: &[f32], sel: &[i32], wts: &[f32], lists: [Vec<usize>; 2]) -> Job {
    // SAFETY: `x` outlives the job (the test waits for its flags)
    Job { seq, layer: 1, nt, top_k: k, defer_rank: defer, x: unsafe { XPtr::new(x) }, sel: sel.to_vec(), wts: wts.to_vec(), lists }
}

fn raw_of<'a>(s: &'a Setup) -> impl Fn(usize, usize) -> Option<[&'a [u8]; 3]> + 'a {
    move |l, e| (l == 1).then(|| [&s.mats[e].0[..], &s.mats[e].1[..], &s.mats[e].2[..]])
}

fn pairs() -> [(GType, GType); 3] {
    [(GType::Iq1S, GType::Iq1S), (GType::Iq2Xxs, GType::Iq2Xxs), (GType::Iq1S, GType::Iq2Xxs)]
}

/// Every streamed half equals the resident store's sum over the same picks: 1e-4 normalised rms is the bar; the two differ
/// only in the order the experts' partial sums are added in (about 1e-7).
#[test]
fn streamed_experts_match_the_resident_store() {
    let mut seed = 0x51ed_270b_0c0f_fee1u64;
    let g = Gpu::new(0).unwrap();
    let k = 6;
    for (gu, dn) in pairs() {
        let s = setup(gu, dn, 2048, 1024, 24, &mut seed);
        let (mut st, mb) = lane(0, &s, 48);
        let raw = raw_of(&s);
        let mut seq = 0u32;
        // 2, 8: the 8-token tile path; 9, 32: the one-pass path
        for nt in [2usize, 8, 9, 32] {
            for defer in [None, Some(2)] {
                let (sel, wts) = picks(nt, k, s.c.n_experts, &mut seed);
                let x: Vec<f32> = (0..nt * s.c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let halves: Vec<Vec<i32>> = [false, true].iter().map(|&late| half_sel(&sel, k, defer, late)).collect();
                let lists = [distinct(&halves[0]), distinct(&halves[1])];
                seq += 1;
                st.run(&mb, &raw, &job(seq, nt, k, defer, &x, &sel, &wts, lists.clone())).unwrap();
                for kd in 0..2 {
                    if lists[kd].is_empty() {
                        continue;
                    }
                    assert_eq!(wait_flag(mb.flag(kd), seq), Wait::Done, "{gu:?}/{dn:?} nt {nt} defer {defer:?} half {kd}");
                    let want = resident(&g, &s, &halves[kd], &wts, &x, nt, k);
                    let e = nrms(&want, mb.result(kd, seq, nt * s.c.dim).expect("the lane raised the flag but holds no result"));
                    eprintln!("{gu:?}/{dn:?} nt {nt:2} defer {defer:?} half {kd}: {} experts streamed, nrms vs resident {e:.2e}", lists[kd].len());
                    assert!(e < 1e-4, "{gu:?}/{dn:?} nt {nt} defer {defer:?} half {kd}: nrms {e:.2e}");
                }
            }
        }
        st.drain();
    }
}

/// The experts a lane replaces are computed by the CPU worker's own kernels (`CpuMoe`: its own int8 activations, its own
/// summation order). The lane's sum has to agree with them to the quantisation of the two paths (a few 1e-3 of the rms
/// between two int8-activation kernels), far below what a layout, weight or pick-renaming mistake gives; the figure is printed.
#[test]
fn streamed_experts_agree_with_the_cpu_kernels() {
    use dsx::cpu::moe::{CpuMoe, ExpertW};
    use dsx::cpu::pool::Pool;
    let mut seed = 0xc0ff_ee00_1234_5678u64;
    let k = 6;
    for (gu, dn) in [(GType::Iq1S, GType::Iq1S), (GType::Iq2Xxs, GType::Iq2Xxs)] {
        let s = setup(gu, dn, 2048, 1024, 16, &mut seed);
        let (mut st, mb) = lane(0, &s, 48);
        let raw = raw_of(&s);
        let mut cm = CpuMoe::new(Pool::new(&[0], std::time::Duration::from_millis(1)));
        for (seq, nt) in [(1u32, 4usize), (2, 16)] {
            let (sel, wts) = picks(nt, k, s.c.n_experts, &mut seed);
            let x: Vec<f32> = (0..nt * s.c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let list = distinct(&sel);
            // the CPU's view of the same picks: per expert, its weight for each token
            let mut w = vec![0f32; list.len() * nt];
            for (i, &e) in list.iter().enumerate() {
                for t in 0..nt {
                    for j in 0..k {
                        if sel[t * k + j] == e as i32 {
                            w[i * nt + t] = wts[t * k + j];
                        }
                    }
                }
            }
            let ex: Vec<ExpertW> = list.iter().map(|&e| ExpertW { gu, gate: &s.mats[e].0, up: &s.mats[e].1, dn, down: &s.mats[e].2 }).collect();
            let mut want = vec![0f32; nt * s.c.dim];
            cm.forward(&ex, s.c.dim, &x, nt, &w, &mut want);
            st.run(&mb, &raw, &job(seq, nt, k, None, &x, &sel, &wts, [list.clone(), vec![]])).unwrap();
            assert_eq!(wait_flag(mb.flag(0), seq), Wait::Done);
            let e = nrms(&want, mb.result(0, seq, nt * s.c.dim).unwrap());
            eprintln!("{gu:?}/{dn:?} nt {nt:2}: {} experts, lane vs the CPU kernels: nrms {e:.2e}", list.len());
            assert!(e < 5e-2, "{gu:?}/{dn:?} nt {nt}: nrms {e:.2e} against the CPU kernels");
        }
        st.drain();
    }
}

/// `pick_slots` is what names the experts to the kernels: running one expert at a time through the lane gives that expert's
/// resident contribution (the sum over single-expert halves is the whole)
#[test]
fn one_expert_at_a_time_adds_up_to_the_whole() {
    let mut seed = 0xbeef_0bad_cafe_f00du64;
    let g = Gpu::new(0).unwrap();
    let (nt, k) = (5usize, 6usize);
    let s = setup(GType::Iq2Xxs, GType::Iq2Xxs, 2048, 1024, 12, &mut seed);
    let (mut st, mb) = lane(0, &s, 4);
    let raw = raw_of(&s);
    let (sel, wts) = picks(nt, k, s.c.n_experts, &mut seed);
    let x: Vec<f32> = (0..nt * s.c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let mut sum = vec![0f32; nt * s.c.dim];
    for (seq, &e) in distinct(&sel).iter().enumerate() {
        let seq = seq as u32 + 1;
        let mut one = vec![0i32; nt * k];
        assert!(pick_slots(&sel, nt, k, e, 0, None, false, &mut one) > 0);
        st.run(&mb, &raw, &job(seq, nt, k, None, &x, &sel, &wts, [vec![e], vec![]])).unwrap();
        assert_eq!(wait_flag(mb.flag(0), seq), Wait::Done);
        for (a, b) in sum.iter_mut().zip(mb.result(0, seq, nt * s.c.dim).unwrap()) {
            *a += *b;
        }
    }
    let want = resident(&g, &s, &sel, &wts, &x, nt, k);
    let e = nrms(&want, &sum);
    eprintln!("{} single-expert jobs summed: nrms vs the resident whole {e:.2e}", distinct(&sel).len());
    assert!(e < 1e-4, "nrms {e:.2e}");
    st.drain();
}

/// DSX_PCIE_OFFLOAD=both: two lanes (GPU0 and GPU1 when there are two; two handles of GPU0 otherwise) each take half the
/// experts of one handoff, and their sums add up to the resident whole
#[test]
fn two_lanes_split_a_handoff() {
    let mut seed = 0x0123_4567_89ab_cdefu64;
    let ngpu = Gpu::count().unwrap().max(1);
    let g = Gpu::new(0).unwrap();
    let (nt, k) = (16usize, 6usize);
    let s = setup(GType::Iq1S, GType::Iq1S, 2048, 1024, 24, &mut seed);
    let (mut a, mba) = lane(0, &s, 48);
    let (mut b, mbb) = lane(1.min(ngpu - 1), &s, 48);
    let raw = raw_of(&s);
    let (sel, wts) = picks(nt, k, s.c.n_experts, &mut seed);
    let x: Vec<f32> = (0..nt * s.c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let all = distinct(&sel);
    let (mine, theirs): (Vec<usize>, Vec<usize>) = (all.iter().copied().step_by(2).collect(), all.iter().copied().skip(1).step_by(2).collect());
    a.run(&mba, &raw, &job(1, nt, k, None, &x, &sel, &wts, [mine, vec![]])).unwrap();
    b.run(&mbb, &raw, &job(1, nt, k, None, &x, &sel, &wts, [theirs, vec![]])).unwrap();
    assert_eq!(wait_flag(mba.flag(0), 1), Wait::Done);
    assert_eq!(wait_flag(mbb.flag(0), 1), Wait::Done);
    let sum: Vec<f32> = mba.result(0, 1, nt * s.c.dim).unwrap().iter().zip(mbb.result(0, 1, nt * s.c.dim).unwrap()).map(|(p, q)| p + q).collect();
    let want = resident(&g, &s, &sel, &wts, &x, nt, k);
    let e = nrms(&want, &sum);
    eprintln!("two lanes on {ngpu} GPU(s), {} experts split {}/{}: nrms vs resident {e:.2e}", all.len(), all.len().div_ceil(2), all.len() / 2);
    assert!(e < 1e-4, "nrms {e:.2e}");
    a.drain();
    b.drain();
}

/// Pipeline throughput at the real expert shape: raw bytes DMA'd from pinned memory, repacked and run, per second. Prints
/// GB/s of raw expert bytes for the whole lane (copy engine, repack and kernels) and the PCIe link alone for comparison;
/// it asserts only that the lane is not slower than 1 GB/s (a broken overlap or pageable copies show up far below).
#[test]
fn streaming_throughput_from_pinned_memory() {
    let mut seed = 0x7a11_ed00_dead_beefu64;
    let g = Gpu::new(0).unwrap();
    let (nt, k) = (16usize, 6usize);
    for (gu, dn) in [(GType::Iq1S, GType::Iq1S), (GType::Iq2Xxs, GType::Iq2Xxs)] {
        let s = setup(gu, dn, 5120, 2304, 16, &mut seed);
        // the experts in one pinned buffer, gate | up | down back to back like the arena
        let per: Vec<usize> = s.mats.iter().map(|m| m.0.len() + m.1.len() + m.2.len()).collect();
        let mut buf = HostBuf::new(per.iter().sum()).unwrap();
        let mut offs = vec![];
        let mut o = 0usize;
        for (m, &n) in s.mats.iter().zip(&per) {
            let dst = &mut buf.as_mut_slice::<u8>()[o..o + n];
            dst[..m.0.len()].copy_from_slice(&m.0);
            dst[m.0.len()..m.0.len() + m.1.len()].copy_from_slice(&m.1);
            dst[m.0.len() + m.1.len()..].copy_from_slice(&m.2);
            offs.push(o);
            o += n;
        }
        let base = buf.host_ptr() as usize;
        let lens: Vec<[usize; 3]> = s.mats.iter().map(|m| [m.0.len(), m.1.len(), m.2.len()]).collect();
        let raw = |l: usize, e: usize| -> Option<[&[u8]; 3]> {
            (l == 1).then(|| {
                let p = base + offs[e];
                // SAFETY: inside `buf`, which outlives every call below
                unsafe { [std::slice::from_raw_parts(p as *const u8, lens[e][0]), std::slice::from_raw_parts((p + lens[e][0]) as *const u8, lens[e][1]), std::slice::from_raw_parts((p + lens[e][0] + lens[e][1]) as *const u8, lens[e][2])] }
            })
        };
        let (mut st, mb) = lane(0, &s, 24);
        let (sel, wts) = picks(nt, k, s.c.n_experts, &mut seed);
        let x: Vec<f32> = (0..nt * s.c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
        let list = distinct(&sel);
        let bytes: usize = list.iter().map(|&e| per[e]).sum();
        // correctness of the very run being timed
        st.run(&mb, &raw, &job(1, nt, k, None, &x, &sel, &wts, [list.clone(), vec![]])).unwrap();
        assert_eq!(wait_flag(mb.flag(0), 1), Wait::Done);
        let want = resident(&g, &s, &sel, &wts, &x, nt, k);
        let e = nrms(&want, mb.result(0, 1, nt * s.c.dim).unwrap());
        assert!(e < 1e-4, "{gu:?}: nrms {e:.2e}");
        // timed: posting to the flag, as the CPU worker sees a layer
        let reps = 20u32;
        let mut best = f64::MAX;
        let t_all = Instant::now();
        for r in 0..reps {
            let seq = 2 + r;
            let t = Instant::now();
            st.run(&mb, &raw, &job(seq, nt, k, None, &x, &sel, &wts, [list.clone(), vec![]])).unwrap();
            assert_eq!(wait_flag(mb.flag(0), seq), Wait::Done);
            best = best.min(t.elapsed().as_secs_f64());
        }
        let avg = t_all.elapsed().as_secs_f64() / reps as f64;
        // the link alone: the same bytes as plain copies on the side stream
        let dst = g.alloc(per.iter().copied().max().unwrap()).unwrap();
        g.sync().unwrap();
        let t = Instant::now();
        for &e in &list {
            let [a, b, c] = raw(1, e).unwrap();
            g.htod_side(dst.ptr, a).unwrap();
            g.htod_side(dst.ptr, b).unwrap();
            g.htod_side(dst.ptr, c).unwrap();
        }
        g.side_sync().unwrap();
        let link = t.elapsed().as_secs_f64();
        let gb = bytes as f64 / 1e9;
        eprintln!(
            "{gu:?}/{dn:?} dim 5120 inter 2304: {} experts, {:.1} MB raw per layer; lane best {:.2} ms ({:.1} GB/s), avg {:.2} ms ({:.1} GB/s); link alone {:.2} ms ({:.1} GB/s); nrms {e:.2e}",
            list.len(),
            gb * 1e3,
            best * 1e3,
            gb / best,
            avg * 1e3,
            gb / avg,
            link * 1e3,
            gb / link
        );
        assert!(gb / avg > 1.0, "{gu:?}: lane at {:.2} GB/s", gb / avg);
        st.drain();
    }
}

/// The engine's streams sit in GPU-side waits for the CPU worker (`cuStreamWaitValue32`) while the worker waits for the
/// lanes. A first use inside the driver (a kernel's load, the staging of a copy from pageable memory) does not finish
/// behind such a wait on the same primary context, so a lane that had not done everything once yet never ran (the engine
/// aborted after 20 s on the first batched step). `Streamer::new` does it all once: a lane built first must run with a
/// wait pending. Without that this test deadlocks inside a CUDA call, so a watchdog ends the process instead.
#[test]
fn a_lane_runs_while_another_stream_waits_for_the_host() {
    let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watched = finished.clone();
    std::thread::spawn(move || {
        for _ in 0..300 {
            if watched.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        eprintln!("a_lane_runs_while_another_stream_waits_for_the_host: deadlocked for 30 s, the lane's first job does not run behind a waiting stream");
        std::process::abort();
    });
    let mut seed = 0x0dea_d10c_0b5e_55edu64;
    let (nt, k) = (4usize, 6usize);
    let s = setup(GType::Iq1S, GType::Iq1S, 2048, 1024, 24, &mut seed);
    let (mut st, mb) = lane(0, &s, 48);
    // the engine's stream: blocked on the GPU until the host raises the flag
    let blocker = Gpu::new(0).unwrap();
    let mut gate = HostBuf::new(4096).unwrap();
    gate.as_mut_slice::<u32>()[0] = 0;
    blocker.wait_value(gate.dev_ptr(&blocker).unwrap(), 1).unwrap();
    let (sel, wts) = picks(nt, k, s.c.n_experts, &mut seed);
    let x: Vec<f32> = (0..nt * s.c.dim).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
    let list = distinct(&sel);
    st.run(&mb, &raw_of(&s), &job(1, nt, k, None, &x, &sel, &wts, [list, vec![]])).unwrap();
    let ended = wait_flag(mb.flag(0), 1);
    // release the blocked stream whatever happened, so that a failure does not hang the process too
    // SAFETY: the pinned word is 4 bytes at the start of `gate`
    unsafe { std::ptr::write_volatile(gate.host_ptr() as *mut u32, 1) };
    blocker.sync().unwrap();
    st.drain();
    finished.store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(ended, Wait::Done, "the lane did not run while another stream waited for the host");
}
