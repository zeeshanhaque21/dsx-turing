//! Persistent pinned worker pool: one job per call, all workers run it, spin-then-park between calls.
//! The caller spins until every worker is done. With DSX_POOL_JOIN=1 it also runs the job itself (as worker `n`) when
//! it is pinned alone to a CPU outside the pool: that CPU is otherwise idle for the whole parallel section.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

#[repr(align(128))]
#[derive(Default)]
struct Line<T>(T);

type Job = *const (dyn Fn(&Ctx) + Sync);

struct Shared {
    /// pool threads (the workers; `done` counts them)
    n: usize,
    /// everyone who runs the job and meets at its barriers: the workers, plus the caller when it joins
    total: usize,
    epoch: Line<AtomicU64>,
    done: Line<AtomicUsize>,
    bar_count: Line<AtomicUsize>,
    bar_gen: Line<AtomicUsize>,
    sleeping: Vec<Line<AtomicBool>>,
    stop: AtomicBool,
    spin: Duration,
    job: UnsafeCell<Option<Job>>,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Ctx<'a> {
    pub id: usize,
    pub n: usize,
    sh: &'a Shared,
}

impl Ctx<'_> {
    /// Spin barrier across the pool's workers.
    pub fn barrier(&self) {
        let sh = self.sh;
        let g = sh.bar_gen.0.load(Acquire);
        if sh.bar_count.0.fetch_add(1, AcqRel) == sh.total - 1 {
            sh.bar_count.0.store(0, Relaxed);
            sh.bar_gen.0.store(g + 1, Release);
        } else {
            while sh.bar_gen.0.load(Acquire) == g {
                std::hint::spin_loop();
            }
        }
    }
}

pub struct Pool {
    sh: Arc<Shared>,
    threads: Vec<Thread>,
    handles: Vec<JoinHandle<()>>,
    /// the caller of `run` runs the job too, as worker `sh.n`
    join: bool,
}

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u64) -> i32;
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct SchedParam {
    sched_priority: i32,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_getscheduler(pid: i32) -> i32;
    fn sched_setscheduler(pid: i32, policy: i32, param: *const SchedParam) -> i32;
    fn getpriority(which: i32, who: u32) -> i32;
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
}

/// the nice the spinning threads ask for when `DSX_NICE` is unset
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const DEFAULT_NICE: i32 = -5;

/// `DSX_NICE`: an integer, clamped to -20..=19; unset or unparsable is `DEFAULT_NICE`
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // only Linux has the scheduler classes; kept everywhere so its test runs on any host
fn parse_nice(v: Option<&str>) -> i32 {
    v.and_then(|s| s.trim().parse::<i32>().ok()).map_or(DEFAULT_NICE, |n| n.clamp(-20, 19))
}

/// Make the calling thread a normal-priority one.
///
/// A process started over ssh on the Xeon box inherits SCHED_IDLE (nice 16) from sshd through ananicy-cpp, and so does every
/// thread it spawns. A spin-barrier worker that any SCHED_OTHER task (btop, tailscaled) preempts then loses its CPU for
/// 400-1000 ms, and the barrier makes every other worker wait for it: B=8 decode fell from ~70 to ~34 tok/s.
/// SCHED_IDLE and SCHED_BATCH go back to SCHED_OTHER (an unprivileged thread may leave SCHED_IDLE while its nice is within
/// RLIMIT_NICE), then the nice drops to `DSX_NICE` (default -5, 0 when that is refused). Without `DSX_NICE` a nice the caller
/// already chose below the default is kept. Every step may be refused: the thread keeps what it has, and this never fails.
/// Threads spawned afterwards inherit the result. Once per thread; the first change (or refusal) is logged once per process.
#[cfg(target_os = "linux")]
pub fn ensure_normal_priority() {
    use std::cell::Cell;
    use std::sync::atomic::AtomicBool;
    thread_local! { static DONE: Cell<bool> = const { Cell::new(false) }; }
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if DONE.replace(true) {
        return;
    }
    const SCHED_OTHER: i32 = 0;
    const SCHED_BATCH: i32 = 3;
    const SCHED_IDLE: i32 = 5;
    const RESET_ON_FORK: i32 = 0x4000_0000;
    const PRIO_PROCESS: i32 = 0;
    let name = |p: i32| match p {
        0 => "SCHED_OTHER",
        1 => "SCHED_FIFO",
        2 => "SCHED_RR",
        3 => "SCHED_BATCH",
        5 => "SCHED_IDLE",
        _ => "SCHED_?",
    };
    unsafe {
        let policy0 = sched_getscheduler(0);
        if policy0 < 0 {
            return;
        }
        let policy0 = policy0 & !RESET_ON_FORK;
        let nice0 = getpriority(PRIO_PROCESS, 0);
        let mut refused = None;
        if matches!(policy0, SCHED_IDLE | SCHED_BATCH) {
            let p = SchedParam { sched_priority: 0 };
            if sched_setscheduler(0, SCHED_OTHER, &p) != 0 {
                refused = Some(std::io::Error::last_os_error());
            }
        }
        let env = std::env::var("DSX_NICE").ok();
        let want = parse_nice(env.as_deref());
        if (env.is_some() || nice0 > want) && setpriority(PRIO_PROCESS, 0, want) != 0 && want < 0 && nice0 > 0 {
            let _ = setpriority(PRIO_PROCESS, 0, 0);
        }
        let policy1 = sched_getscheduler(0) & !RESET_ON_FORK;
        let nice1 = getpriority(PRIO_PROCESS, 0);
        let msg = if let Some(e) = refused {
            Some(format!(
                "stuck on {} (nice {nice1}): sched_setscheduler: {e}; a pool worker that any normal task preempts stalls every barrier (start from a normal-priority shell or raise RLIMIT_NICE)",
                name(policy1)
            ))
        } else if matches!(policy0, SCHED_IDLE | SCHED_BATCH) {
            Some(format!("rescued from {} (nice {nice0}) -> {} (nice {nice1})", name(policy0), name(policy1)))
        } else if nice1 != nice0 {
            Some(format!("{} nice {nice0} -> {nice1}", name(policy1)))
        } else {
            None
        };
        if let Some(m) = msg {
            if !LOGGED.swap(true, Relaxed) {
                eprintln!("cpu sched: {m}");
            }
        }
    }
}

/// Only Linux has the scheduler classes this guards against.
#[cfg(not(target_os = "linux"))]
pub fn ensure_normal_priority() {}

/// Pin the calling thread to one logical CPU.
pub fn pin_to(cpu: usize) -> bool {
    pin_to_set(&[cpu])
}

/// restrict the calling thread to `cpus`
pub fn pin_to_set(cpus: &[usize]) -> bool {
    let mut set = [0u64; 16];
    for &cpu in cpus {
        set[cpu / 64] |= 1 << (cpu % 64);
    }
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) == 0 }
}

// i7-12700K: CPUs 0-15 are the 8 P-cores (two threads each), 16-19 the E-cores. Every spinning thread gets a CPU
// of its own: two spinners on one CPU time-slice, and the loser sees its flag milliseconds late.
/// the thread that enqueues GPU work (alone on P-core 7; its sibling 15 stays nearly idle)
pub const MAIN_CPU: usize = 14;
/// the CPU expert worker's coordinator (spins on the route flag)
pub const WORKER_CPU: usize = 16;
/// the decode Engram prefetch and other helpers: off the pool's, the main thread's and the worker's CPUs
pub const AUX_CPUS: [usize; 4] = [15, 17, 18, 19];
/// every CPU (prefill helpers run while the expert pool sleeps)
pub const ALL_CPUS: [usize; 20] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19];

/// Logical CPUs 0..15: the 8 P-cores with their hyperthreads on the i7-12700K (and 13700).
pub const P_CORES: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Where the pinned threads go on this machine.
///
/// When the process may run on every CPU of the reference layout above (CPUs 0-19), that layout is used unchanged.
/// Otherwise (fewer CPUs, a VM, a container cpuset) the constants name CPUs the process cannot use: `pin_to` fails
/// and the two spinning threads (GPU issue, CPU-expert coordinator) float over the expert pool's cores. The layout is
/// then derived from the allowed CPUs: the last two go to the main and coordinator threads, the rest to the pool,
/// and the helpers share the last two (the convention `tests/engram_gather.rs` uses on small runners).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    /// the thread that enqueues GPU work
    pub main: usize,
    /// the CPU expert worker's coordinator
    pub worker: usize,
    /// candidates for the CPU expert pool, in order (the pool takes the first `DSX_CPU_THREADS`)
    pub pool: Vec<usize>,
    /// decode Engram prefetch and other helpers
    pub aux: Vec<usize>,
    /// every CPU the process may use (prefill helpers run while the expert pool sleeps)
    pub all: Vec<usize>,
    /// true when the reference (i7-12700K) constants are in use
    pub reference: bool,
}

impl Topology {
    /// Parse a Linux sysfs CPU list such as "0,20" or "0-3" into sorted logical CPU IDs.
    fn parse_cpu_list(s: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for part in s.trim().split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            if let Some((a, b)) = part.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                    out.extend(lo..=hi);
                }
            } else if let Ok(v) = part.parse::<usize>() {
                out.push(v);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Read physical-core sibling groups from Linux sysfs (`/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`),
    /// intersected with `allowed`. Returns one sorted Vec of allowed logical CPUs per distinct physical core.
    fn read_core_groups(allowed: &[usize]) -> Vec<Vec<usize>> {
        let mut seen = vec![false; allowed.last().copied().unwrap_or(0) + 1];
        let mut groups = Vec::new();
        for &cpu in allowed {
            if seen[cpu] {
                continue;
            }
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            let sibs = std::fs::read_to_string(&path)
                .ok()
                .map(|s| Self::parse_cpu_list(&s))
                .unwrap_or_else(|| vec![cpu]);
            let mut g: Vec<usize> = sibs.into_iter().filter(|c| allowed.binary_search(c).is_ok()).collect();
            if g.is_empty() {
                g.push(cpu);
            }
            for &c in &g {
                if c < seen.len() {
                    seen[c] = true;
                }
            }
            groups.push(g);
        }
        groups
    }

    /// Build a topology given allowed CPUs and optional physical-core sibling groups.
    /// The i7-12700K reference layout is used ONLY when `allowed` is exactly `0..20` (20 logical CPUs);
    /// larger multi-core servers (e.g. 20C/40T Xeon E5-2698 v4) place every spinning thread and expert worker
    /// on distinct physical cores instead of inheriting the 12700K 14-thread cap.
    pub fn for_cpus_with_cores(allowed: &[usize], core_groups: Option<&[Vec<usize>]>) -> Topology {
        Self::for_cpus_with_cores_smt(allowed, core_groups, false)
    }

    /// As `for_cpus_with_cores`. With `smt` (`DSX_POOL_SMT=1`) the pool of a >= 16-core SMT server also runs a worker on
    /// the SMT sibling of each of its cores: the primaries first, then their siblings, so `DSX_CPU_THREADS=n` still
    /// takes whole cores first. The two spinner cores keep both their threads' roles (main/worker on the primaries,
    /// helpers on the siblings), so the pool, main, worker and helper CPUs never overlap. Measured with `cpubench` on
    /// the Xeon E5-2698 v4: 36 pool threads run the IQ2_XXS kernel 12% faster than 18. No effect without SMT siblings.
    pub fn for_cpus_with_cores_smt(allowed: &[usize], core_groups: Option<&[Vec<usize>]>, smt: bool) -> Topology {
        if allowed.len() == ALL_CPUS.len() && allowed == ALL_CPUS {
            return Topology {
                main: MAIN_CPU,
                worker: WORKER_CPU,
                pool: P_CORES.iter().copied().filter(|&c| c != MAIN_CPU).collect(),
                aux: AUX_CPUS.to_vec(),
                all: ALL_CPUS.to_vec(),
                reference: true,
            };
        }
        let n = allowed.len();
        assert!(n > 0, "no allowed CPUs");
        if let Some(groups) = core_groups {
            // One primary logical CPU per physical core, in core order.
            let primaries: Vec<usize> = groups.iter().filter_map(|g| g.first().copied()).collect();
            let nc = primaries.len();
            if nc >= 16 {
                // Large multi-core server (e.g. 20C/40T Xeon E5-2698 v4): give the expert pool nc - 2 physical cores
                // (18 cores on a 20C Xeon), dedicating the last 2 physical cores to main GPU issue and coordinator.
                // The helpers (Engram prefetch / idle tiering) go to those two cores' SMT siblings (38 and 39 on the
                // Xeon): both cores' threads mostly spin (`pause`), so a helper there costs them almost nothing and
                // shares no core with a pool worker. Without SMT siblings in the allowed set they fall back to the
                // pool's last two cores, which only works between MoE bursts.
                let main = primaries[nc - 2];
                let worker = primaries[nc - 1];
                let sibling = |c: usize| groups.iter().find(|g| g.contains(&c)).and_then(|g| g.iter().copied().find(|&x| x != c));
                let aux = match (sibling(main), sibling(worker)) {
                    (Some(a), Some(b)) => vec![a, b],
                    _ => primaries[nc - 4..nc - 2].to_vec(),
                };
                let mut pool = primaries[..nc - 2].to_vec();
                if smt {
                    // the groups partition the CPUs and main/worker/aux sit in the last two groups, so these siblings
                    // overlap none of them
                    let sibs: Vec<usize> = pool.iter().filter_map(|&c| sibling(c)).collect();
                    pool.extend(sibs);
                }
                return Topology { main, worker, pool, aux, all: allowed.to_vec(), reference: false };
            }
            if nc >= 6 {
                // Dedicated physical cores: last 2 for main & worker spinners, previous 2 for Engram/aux helpers,
                // and all remaining physical cores for the expert pool.
                let main = primaries[nc - 2];
                let worker = primaries[nc - 1];
                let aux = primaries[nc - 4..nc - 2].to_vec();
                let pool = primaries[..nc - 4].to_vec();
                return Topology { main, worker, pool, aux, all: allowed.to_vec(), reference: false };
            }
            if nc >= 4 {
                let main = primaries[nc - 2];
                let worker = primaries[nc - 1];
                let pool = primaries[..nc - 2].to_vec();
                let aux = vec![main, worker];
                return Topology { main, worker, pool, aux, all: allowed.to_vec(), reference: false };
            }
        }
        if n < 4 {
            // too few CPUs to give the spinners their own: everything shares
            let last = allowed[n - 1];
            return Topology { main: last, worker: last, pool: allowed.to_vec(), aux: allowed.to_vec(), all: allowed.to_vec(), reference: false };
        }
        if n >= 24 {
            // Fallback when sysfs topology is unavailable (e.g., synthetic tests or containers on >20-CPU hosts):
            // assume standard Linux Intel/AMD half-split SMT (0..half are physical cores) or keep 2 dedicated aux cores.
            let half = n / 2;
            let main = allowed[half - 2];
            let worker = allowed[half - 1];
            let aux = allowed[half - 4..half - 2].to_vec();
            let pool = allowed[..half - 4].to_vec();
            return Topology { main, worker, pool, aux, all: allowed.to_vec(), reference: false };
        }
        Topology {
            main: allowed[n - 2],
            worker: allowed[n - 1],
            pool: allowed[..n - 2].to_vec(),
            aux: allowed[n - 2..].to_vec(),
            all: allowed.to_vec(),
            reference: false,
        }
    }

    /// the layout for a process allowed to run on `allowed` (sorted, deduplicated)
    pub fn for_cpus(allowed: &[usize]) -> Topology {
        Self::for_cpus_with_cores(allowed, None)
    }

    /// default number of expert-pool threads (`DSX_CPU_THREADS` overrides): 14 on the 12700K reference layout,
    /// all physical pool cores on multi-core server CPUs (e.g., 16 on a 20-core Xeon E5-2698 v4).
    pub fn default_threads(&self) -> usize {
        if self.reference { 14.min(self.pool.len()) } else { self.pool.len() }
    }

    /// most expert-pool threads `DSX_CPU_THREADS` may ask for (the reference layout keeps the main thread's CPU free)
    pub fn max_threads(&self) -> usize {
        if self.reference { MAIN_CPU } else { self.pool.len() }
    }

    /// On a derived layout no CPU is otherwise idle, so the helpers share the two spinning CPUs. A smaller
    /// `DSX_CPU_THREADS` leaves pool CPUs unused: give those to the helpers instead (the reference layout keeps its
    /// own helper CPUs). On a 12-vCPU VM, 9 pool threads + helpers on CPU 9 decoded 13% faster than 10 threads with
    /// the helpers on the spinners' CPUs (Engram stage 4.5 -> 2.4 ms/token).
    pub fn give_helpers_unused_pool_cpus(&mut self, threads: usize) {
        if !self.reference && threads > 0 && threads < self.pool.len() {
            self.aux = self.pool[threads..].to_vec();
        }
    }

    /// Every CPU but the GPU-issue thread's, for helpers that run while the expert pool sleeps (prefill's Engram gather):
    /// a helper time-slicing with the issue thread delays its kernel launches. All CPUs when main is the only one.
    pub fn all_but_main(&self) -> Vec<usize> {
        let v: Vec<usize> = self.all.iter().copied().filter(|&c| c != self.main).collect();
        if v.is_empty() { self.all.clone() } else { v }
    }

    /// CPUs of the synchronous (non-handoff) expert pool: all 16 P-core threads on the reference layout
    pub fn sync_pool(&self) -> Vec<usize> {
        if self.reference { P_CORES.to_vec() } else { self.pool.clone() }
    }
}

/// the CPUs the calling thread may run on
pub fn allowed_cpus() -> Vec<usize> {
    let mut set = [0u64; 16];
    if unsafe { sched_getaffinity(0, std::mem::size_of_val(&set), set.as_mut_ptr()) } != 0 {
        return ALL_CPUS.to_vec();
    }
    (0..set.len() * 64).filter(|&c| set[c / 64] >> (c % 64) & 1 == 1).collect()
}

/// This machine's layout, read from the process affinity on first use. The first use must come before any thread
/// pins itself (`GpuModel::new` calls it first).
pub fn topology() -> &'static Topology {
    static T: std::sync::OnceLock<Topology> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let allowed = allowed_cpus();
        let groups = Topology::read_core_groups(&allowed);
        let smt = std::env::var("DSX_POOL_SMT").is_ok_and(|v| v == "1");
        let mut t = Topology::for_cpus_with_cores_smt(&allowed, Some(&groups), smt);
        if let Some(n) = std::env::var("DSX_CPU_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
            t.give_helpers_unused_pool_cpus(n);
        }
        if !t.reference {
            eprintln!(
                "cpu layout: {} allowed CPUs (not the reference 0-19): expert pool {:?}, GPU issue {}, coordinator {}, helpers {:?}",
                t.all.len(),
                t.pool,
                t.main,
                t.worker,
                t.aux
            );
        }
        t
    })
}

/// True when the calling thread is pinned to exactly one CPU, and that CPU is not one of `cpus`.
fn caller_alone_outside(cpus: &[usize]) -> bool {
    let a = allowed_cpus();
    a.len() == 1 && !cpus.contains(&a[0])
}

impl Pool {
    /// One worker per entry of `cpus`, pinned there; workers spin `spin` after a job before parking. With
    /// DSX_POOL_JOIN=1 the caller joins the job when it is pinned alone outside `cpus` (see `with_join`).
    pub fn new(cpus: &[usize], spin: Duration) -> Pool {
        let join = std::env::var("DSX_POOL_JOIN").is_ok_and(|v| v == "1") && caller_alone_outside(cpus);
        Pool::with_join(cpus, spin, join)
    }

    /// As `new`, with the caller's participation chosen: with `join` the thread that calls `run` also runs the job, as
    /// worker `cpus.len()`, on whatever CPU it is on (the caller pins itself, off the workers' CPUs). `threads()`,
    /// `Ctx::n` and the barriers then count it.
    pub fn with_join(cpus: &[usize], spin: Duration, join: bool) -> Pool {
        // the caller may join the job, and the workers inherit its scheduling class: a SCHED_IDLE spinner stalls every barrier
        ensure_normal_priority();
        let n = cpus.len();
        assert!(n > 0);
        let sh = Arc::new(Shared {
            n,
            total: n + join as usize,
            epoch: Line(AtomicU64::new(0)),
            done: Default::default(),
            bar_count: Default::default(),
            bar_gen: Default::default(),
            sleeping: (0..n).map(|_| Line::default()).collect(),
            stop: AtomicBool::new(false),
            spin,
            job: UnsafeCell::new(None),
        });
        let handles: Vec<JoinHandle<()>> = cpus
            .iter()
            .enumerate()
            .map(|(id, &cpu)| {
                let sh = sh.clone();
                thread::Builder::new()
                    .name(format!("cpu-exp-{id}"))
                    .spawn(move || worker(&sh, id, cpu))
                    .expect("spawn pool worker")
            })
            .collect();
        let threads = handles.iter().map(|h| h.thread().clone()).collect();
        Pool { sh, threads, handles, join }
    }

    /// Threads that run a job: the workers, and the caller when it joins (`Ctx::n`).
    pub fn threads(&self) -> usize {
        self.sh.total
    }

    /// Run `f` on every worker (ctx.id = 0..n), and on the caller (id n) when it joins, and wait for all of them.
    pub fn run<F: Fn(&Ctx) + Sync>(&self, f: &F) {
        let sh = &*self.sh;
        let job: *const (dyn Fn(&Ctx) + Sync + '_) = f;
        // lifetime erased: we do not return before every worker has finished with it
        unsafe { *sh.job.get() = Some(std::mem::transmute::<*const (dyn Fn(&Ctx) + Sync + '_), Job>(job)) };
        sh.done.0.store(0, Relaxed);
        sh.epoch.0.fetch_add(1, SeqCst);
        for (i, t) in self.threads.iter().enumerate() {
            if sh.sleeping[i].0.load(SeqCst) {
                t.unpark();
            }
        }
        if self.join {
            // a panic here must not unwind past `f` while workers still use it
            let ctx = Ctx { id: sh.n, n: sh.total, sh };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&ctx))).is_err() {
                eprintln!("cpu pool: the joining caller panicked");
                std::process::abort();
            }
        }
        while sh.done.0.load(Acquire) != sh.n {
            std::hint::spin_loop();
        }
    }
}

fn worker(sh: &Shared, id: usize, cpu: usize) {
    ensure_normal_priority(); // a no-op when it inherited the caller's (already rescued) policy
    if !pin_to(cpu) {
        eprintln!("cpu pool: could not pin worker {id} to cpu {cpu}");
    }
    let mut seen = 0u64;
    loop {
        // wait for the next generation: spin, then park
        let t0 = Instant::now();
        let mut i = 0u32;
        loop {
            if sh.epoch.0.load(Acquire) != seen {
                break;
            }
            std::hint::spin_loop();
            i = i.wrapping_add(1);
            if i % 1024 == 0 && t0.elapsed() > sh.spin {
                sh.sleeping[id].0.store(true, SeqCst);
                if sh.epoch.0.load(SeqCst) == seen {
                    thread::park();
                }
                sh.sleeping[id].0.store(false, Relaxed);
            }
        }
        seen = sh.epoch.0.load(Acquire);
        if sh.stop.load(Acquire) {
            return;
        }
        let job = unsafe { (*sh.job.get()).unwrap() };
        let ctx = Ctx { id, n: sh.total, sh };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)(&ctx) })).is_err() {
            eprintln!("cpu pool worker {id} panicked");
            std::process::abort();
        }
        sh.done.0.fetch_add(1, Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.stop.store(true, Release);
        self.sh.epoch.0.fetch_add(1, SeqCst);
        for t in &self.threads {
            t.unpark();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

type HelperJob = Box<dyn FnOnce() -> Result<(), String> + Send>;

/// One persistent helper thread that runs one job at a time: `start` hands it a job and returns at once, `join` waits for
/// that job and returns its result. The thread is pinned to `cpus` and made a normal-priority one before its first job; a
/// panicking job is an error from `join`, not the end of the thread. Dropping the helper waits for the job in flight, then
/// stops and joins the thread.
pub struct Helper {
    tx: Option<std::sync::mpsc::Sender<HelperJob>>,
    done: std::sync::mpsc::Receiver<Result<(), String>>,
    th: Option<JoinHandle<()>>,
    in_flight: bool,
}

impl Helper {
    /// An empty `cpus` leaves the thread where the OS puts it.
    pub fn spawn(name: &str, cpus: &[usize]) -> std::io::Result<Helper> {
        let (tx, rx) = std::sync::mpsc::channel::<HelperJob>();
        let (dtx, done) = std::sync::mpsc::channel();
        let cpus = cpus.to_vec();
        let th = thread::Builder::new().name(name.to_string()).spawn(move || {
            ensure_normal_priority();
            if !cpus.is_empty() && !pin_to_set(&cpus) {
                eprintln!("cpu helper: could not pin to {cpus:?}");
            }
            while let Ok(job) = rx.recv() {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).unwrap_or_else(|_| Err("the helper thread's job panicked".into()));
                if dtx.send(r).is_err() {
                    break;
                }
            }
        })?;
        Ok(Helper { tx: Some(tx), done, th: Some(th), in_flight: false })
    }

    /// Start `job`. An error when the previous job has not been `join`ed, or the thread is gone.
    pub fn start(&mut self, job: impl FnOnce() -> Result<(), String> + Send + 'static) -> Result<(), String> {
        if self.in_flight {
            return Err("the helper's previous job is still in flight".into());
        }
        self.tx.as_ref().ok_or("the helper is stopped")?.send(Box::new(job)).map_err(|_| "the helper thread died")?;
        self.in_flight = true;
        Ok(())
    }

    /// Wait for the job in flight and return its result; `Ok` at once when there is none.
    pub fn join(&mut self) -> Result<(), String> {
        if !std::mem::take(&mut self.in_flight) {
            return Ok(());
        }
        self.done.recv().unwrap_or_else(|_| Err("the helper thread died".into()))
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        let _ = self.join();
        self.tx = None; // the thread's recv fails and it returns
        if let Some(h) = self.th.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_runs_one_job_per_start_in_order_and_join_returns_its_result() {
        let mut h = Helper::spawn("test-helper", &[]).unwrap();
        assert_eq!(h.join(), Ok(()), "nothing in flight: join returns at once");
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        for i in 0..50 {
            let job_log = log.clone();
            h.start(move || {
                job_log.lock().unwrap().push(i);
                Ok(())
            })
            .unwrap();
            assert_eq!(h.join(), Ok(()));
            assert_eq!(log.lock().unwrap().len(), i + 1, "join returns after the job ran");
        }
        assert_eq!(*log.lock().unwrap(), (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn helper_reports_errors_and_panics_and_stays_usable() {
        let mut h = Helper::spawn("test-helper", &[]).unwrap();
        h.start(|| Err("enqueue failed".into())).unwrap();
        assert_eq!(h.join(), Err("enqueue failed".to_string()));
        h.start(|| panic!("boom")).unwrap();
        assert!(h.join().unwrap_err().contains("panicked"));
        let ran = Arc::new(AtomicBool::new(false));
        let r = ran.clone();
        h.start(move || {
            r.store(true, SeqCst);
            Ok(())
        })
        .unwrap();
        assert_eq!(h.join(), Ok(()));
        assert!(ran.load(SeqCst), "a failed job does not end the thread");
    }

    #[test]
    fn helper_refuses_a_second_start_before_join() {
        let mut h = Helper::spawn("test-helper", &[]).unwrap();
        let gate = Arc::new(AtomicBool::new(false));
        let g = gate.clone();
        h.start(move || {
            while !g.load(SeqCst) {
                thread::yield_now();
            }
            Ok(())
        })
        .unwrap();
        assert!(h.start(|| Ok(())).is_err(), "one job at a time");
        gate.store(true, SeqCst);
        assert_eq!(h.join(), Ok(()));
        assert!(h.start(|| Ok(())).is_ok(), "free again after join");
        assert_eq!(h.join(), Ok(()));
    }

    #[test]
    fn dropping_a_helper_waits_for_the_job_in_flight_and_ends_the_thread() {
        let ran = Arc::new(AtomicBool::new(false));
        let probe = Arc::new(());
        let (r, p) = (ran.clone(), probe.clone());
        let mut h = Helper::spawn("test-helper", &[]).unwrap();
        h.start(move || {
            thread::sleep(Duration::from_millis(60));
            r.store(true, SeqCst);
            drop(p);
            Ok(())
        })
        .unwrap();
        drop(h); // never joined
        assert!(ran.load(SeqCst), "drop returned before the job finished");
        assert_eq!(Arc::strong_count(&probe), 1, "the job's captures are gone: nothing is still running or queued");
    }

    #[test]
    fn topology_reference_layout_unchanged() {
        let allowed = (0..20).collect::<Vec<_>>();
        let t = Topology::for_cpus(&allowed);
        assert!(t.reference);
        assert_eq!((t.main, t.worker), (MAIN_CPU, WORKER_CPU));
        assert_eq!(t.aux, AUX_CPUS.to_vec());
        assert_eq!(t.all, ALL_CPUS.to_vec());
        // the handoff pool's default 14 threads: CPUs 0-13, as before
        assert_eq!(&t.pool[..t.default_threads()], &(0..14).collect::<Vec<_>>()[..]);
        assert_eq!(t.max_threads(), MAIN_CPU);
        assert_eq!(t.sync_pool(), P_CORES.to_vec());
    }

    #[test]
    fn topology_xeon_20c_40t_uses_physical_cores() {
        // Xeon E5-2698 v4: 20 physical cores, sibling pairs (i, i+20)
        let allowed: Vec<usize> = (0..40).collect();
        let groups: Vec<Vec<usize>> = (0..20).map(|i| vec![i, i + 20]).collect();
        let t = Topology::for_cpus_with_cores(&allowed, Some(&groups));
        assert!(!t.reference);
        assert_eq!((t.main, t.worker), (18, 19));
        // the helpers sit on the SMT siblings of the GPU-issue and coordinator cores, not on pool workers 16 and 17
        assert_eq!(t.aux, vec![38, 39]);
        assert_eq!(t.pool, (0..18).collect::<Vec<_>>());
        assert_eq!(t.default_threads(), 18);
        assert_eq!(t.max_threads(), 18);
        // Also verify interleaved sibling pairs (2i, 2i+1) never collide on a physical core
        let interleaved: Vec<Vec<usize>> = (0..20).map(|i| vec![2 * i, 2 * i + 1]).collect();
        let t2 = Topology::for_cpus_with_cores(&allowed, Some(&interleaved));
        assert_eq!((t2.main, t2.worker), (36, 38));
        assert_eq!(t2.aux, vec![37, 39]);
        assert_eq!(t2.pool.len(), 18);
        assert!(t2.pool.iter().all(|c| c % 2 == 0));
        // no helper shares a CPU with a pool worker, in either numbering
        for t in [&t, &t2] {
            assert!(t.aux.iter().all(|c| !t.pool.contains(c)), "{:?} overlaps {:?}", t.aux, t.pool);
        }
    }

    #[test]
    fn smt_pool_takes_every_pool_core_sibling_and_overlaps_nothing() {
        let allowed: Vec<usize> = (0..40).collect();
        // both numberings of a 20C/40T Xeon: siblings (i, i+20) and (2i, 2i+1)
        let split: Vec<Vec<usize>> = (0..20).map(|i| vec![i, i + 20]).collect();
        let paired: Vec<Vec<usize>> = (0..20).map(|i| vec![2 * i, 2 * i + 1]).collect();
        for groups in [&split, &paired] {
            let plain = Topology::for_cpus_with_cores(&allowed, Some(groups));
            let t = Topology::for_cpus_with_cores_smt(&allowed, Some(groups), true);
            // 18 cores x 2 threads; main, worker and helpers unchanged
            assert_eq!(t.pool.len(), 36);
            assert_eq!((t.main, t.worker, &t.aux), (plain.main, plain.worker, &plain.aux));
            // whole cores first: DSX_CPU_THREADS=18 is the old pool
            assert_eq!(&t.pool[..18], &plain.pool[..]);
            assert_eq!(t.default_threads(), 36);
            // zero overlap, and together they are every CPU
            let mut seen: Vec<usize> = t.pool.iter().copied().chain([t.main, t.worker]).chain(t.aux.iter().copied()).collect();
            seen.sort_unstable();
            assert_eq!(seen, allowed, "pool, main, worker and helpers must tile the 40 CPUs");
        }
        assert_eq!(Topology::for_cpus_with_cores_smt(&allowed, Some(&split), true).pool[18..], (20..38).collect::<Vec<_>>()[..]);
        // prefill's helpers get every CPU but the issue thread's; a one-CPU process keeps its only CPU
        let t = Topology::for_cpus_with_cores(&allowed, Some(&split));
        assert_eq!(t.all_but_main(), allowed.iter().copied().filter(|&c| c != 18).collect::<Vec<_>>());
        assert_eq!(Topology::for_cpus(&[5]).all_but_main(), vec![5]);
        // off by default, and a no-op without SMT siblings
        assert_eq!(Topology::for_cpus_with_cores_smt(&allowed, Some(&split), false), Topology::for_cpus_with_cores(&allowed, Some(&split)));
        let single: Vec<usize> = (0..24).collect();
        let solo: Vec<Vec<usize>> = single.iter().map(|&c| vec![c]).collect();
        assert_eq!(Topology::for_cpus_with_cores_smt(&single, Some(&solo), true), Topology::for_cpus_with_cores(&single, Some(&solo)));
    }

    #[test]
    fn topology_without_smt_siblings_keeps_helpers_on_the_pool_tail() {
        // 24 single-thread CPUs (no sibling to put a helper on): pool 0-21, spinners 22 and 23, helpers on the last two
        // pool CPUs, as before
        let allowed: Vec<usize> = (0..24).collect();
        let groups: Vec<Vec<usize>> = allowed.iter().map(|&c| vec![c]).collect();
        let t = Topology::for_cpus_with_cores(&allowed, Some(&groups));
        assert_eq!((t.main, t.worker), (22, 23));
        assert_eq!(t.aux, vec![20, 21]);
        assert_eq!(t.pool, (0..22).collect::<Vec<_>>());
    }

    #[test]
    fn topology_small_machine() {
        // a 12-CPU VM: pool 0-9, spinners on 10 and 11, nothing outside the allowed set
        let t = Topology::for_cpus(&(0..12).collect::<Vec<_>>());
        assert!(!t.reference);
        assert_eq!((t.main, t.worker), (10, 11));
        assert_eq!(t.pool, (0..10).collect::<Vec<_>>());
        assert_eq!(t.default_threads(), 10);
        assert_eq!(t.aux, vec![10, 11]);
        assert!(!t.pool.contains(&t.main) && !t.pool.contains(&t.worker));
        // a cpuset that does not start at 0
        let t = Topology::for_cpus(&(20..28).collect::<Vec<_>>());
        assert_eq!((t.main, t.worker, t.pool.clone()), (26, 27, (20..26).collect::<Vec<_>>()));
        // tiny: everything shares
        let t = Topology::for_cpus(&[0, 1]);
        assert_eq!((t.main, t.worker, t.pool.len()), (1, 1, 2));
    }

    #[test]
    fn helpers_take_unused_pool_cpus() {
        let mut t = Topology::for_cpus(&(0..12).collect::<Vec<_>>());
        t.give_helpers_unused_pool_cpus(9);
        assert_eq!(t.aux, vec![9]);
        assert_eq!(&t.pool[..9], &(0..9).collect::<Vec<_>>()[..]);
        let mut t = Topology::for_cpus(&(0..12).collect::<Vec<_>>());
        t.give_helpers_unused_pool_cpus(10); // the whole pool in use: unchanged
        assert_eq!(t.aux, vec![10, 11]);
        let mut t = Topology::for_cpus(&(0..20).collect::<Vec<_>>());
        t.give_helpers_unused_pool_cpus(8); // reference layout: unchanged
        assert_eq!(t.aux, AUX_CPUS.to_vec());
    }

    #[test]
    fn dsx_nice_parses_clamps_and_falls_back() {
        assert_eq!(parse_nice(None), -5);
        assert_eq!(parse_nice(Some("")), -5);
        assert_eq!(parse_nice(Some("abc")), -5);
        assert_eq!(parse_nice(Some("3")), 3);
        assert_eq!(parse_nice(Some(" -2\n")), -2);
        assert_eq!(parse_nice(Some("0")), 0);
        assert_eq!(parse_nice(Some("99")), 19);
        assert_eq!(parse_nice(Some("-99")), -20);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_sched_idle_thread_ends_on_sched_other_or_stays_idle_and_never_fails() {
        // rescued on a box with RLIMIT_NICE headroom, refused (and still IDLE) without it; never anything else
        thread::spawn(|| unsafe {
            let p = SchedParam { sched_priority: 0 };
            assert_eq!(sched_setscheduler(0, 5, &p), 0, "a thread may always move itself to SCHED_IDLE");
            ensure_normal_priority();
            let after = sched_getscheduler(0) & !0x4000_0000;
            assert!(after == 0 || after == 5, "policy {after}");
            ensure_normal_priority(); // once per thread: the second call changes nothing
            assert_eq!(sched_getscheduler(0) & !0x4000_0000, after);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn allowed_cpus_is_the_affinity_mask() {
        // available_parallelism() also applies cgroup CPU quotas, so it can be smaller than the mask: only a bound
        let cpus = allowed_cpus();
        assert!(!cpus.is_empty());
        assert!(cpus.windows(2).all(|w| w[0] < w[1]), "sorted, no duplicates");
        assert!(cpus.len() >= std::thread::available_parallelism().unwrap().get());
    }

    #[test]
    fn joined_caller_runs_one_share_and_meets_the_barriers() {
        // 3 workers + the calling thread: 4 participants, ids 0..4 once each per run, barriers count all four
        let pool = Pool::with_join(&[0, 1, 2], Duration::from_micros(200), true);
        assert_eq!(pool.threads(), 4);
        let seen: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        let hits = AtomicUsize::new(0);
        for round in 0..300 {
            let before = hits.load(Relaxed);
            pool.run(&|c: &Ctx| {
                assert_eq!(c.n, 4);
                seen[c.id].fetch_add(1, Relaxed);
                hits.fetch_add(1, Relaxed);
                c.barrier();
                assert!(hits.load(Relaxed) >= before + 4, "a participant passed the barrier early");
                c.barrier();
            });
            assert_eq!(hits.load(Relaxed), 4 * (round + 1));
            if round % 100 == 0 {
                thread::sleep(Duration::from_millis(2)); // let workers park, then wake them
            }
        }
        assert!(seen.iter().all(|s| s.load(Relaxed) == 300), "every id runs once per call: {:?}", seen);
        // not joined: the caller is not counted
        let plain = Pool::with_join(&[0, 1, 2], Duration::from_micros(200), false);
        assert_eq!(plain.threads(), 3);
    }

    #[test]
    fn runs_and_barriers() {
        let pool = Pool::new(&[0, 1, 2, 3], Duration::from_micros(200));
        let hits = AtomicUsize::new(0);
        for round in 0..200 {
            let before = hits.load(Relaxed);
            pool.run(&|c: &Ctx| {
                hits.fetch_add(1, Relaxed);
                c.barrier();
                // everyone incremented before anyone passes the barrier
                assert!(hits.load(Relaxed) >= before + c.n);
                c.barrier();
            });
            assert_eq!(hits.load(Relaxed), 4 * (round + 1));
            if round % 50 == 0 {
                thread::sleep(Duration::from_millis(2)); // let workers park
            }
        }
    }
}
