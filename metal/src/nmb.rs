//! The `nmb_*` C interface on relish-metal: the interface UniXNU's Objective-C Metal frontend
//! (drivers/AdrenoMetal/NativeBridgeMetalFrontend.mm) drives its bridge through
//! (drivers/AdrenoMetal/bridge/NativeMetalObjects.h), so that frontend runs on the native driver.
//!
//! - One big lock: relish-metal's objects are single-threaded (Rc) and gallium has one context, while Metal is called
//!   from any thread. Every entry point holds it; nothing in here calls another entry point.
//! - Command buffers record: encoders keep their calls as a list, and `nmb_command_buffer_commit` replays them on
//!   relish-metal's encoders (which drive gallium directly) and flushes. Metal lets command buffers be encoded at
//!   once on several threads and committed in any order; recording keeps each one whole.
//! - Completion: a thread waits on each committed fence without the lock, then (with it) drops what the command
//!   buffer kept and marks it done, and (without it) runs its handlers.
//! - Callbacks into the frontend (completion handlers, no-copy deallocators) never run under the lock.
//! - What is not built yet answers as the bridge does when it refuses: 0/NULL/false and a reason in
//!   `nmb_last_error`; each such entry point says so once on stderr (nmb_stubs.rs).
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::*;

/// RELISH_NMB_DEBUG=1, or /var/local/relish-nmb-debug present when the process starts (for system processes such as
/// WindowServer, whose environment cannot be set): passes, textures, pipelines, blits, commits, every refusal.
fn debug() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RELISH_NMB_DEBUG").is_some() || std::path::Path::new("/var/local/relish-nmb-debug").exists())
}

/// A debug line: stderr, and the log (note) for its first 20000 lines in a process.
fn debug_line(line: &str) {
    static LINES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    // /var/local/relish-nmb-trace: every debug line goes to the log while the file is there (past the 20000)
    let trace = runtime_flag("trace");
    if LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20000 || trace {
        note(line);
    } else {
        eprintln!("relish-nmb: {line}");
    }
}

macro_rules! dlog {
    ($($t:tt)*) => { debug_line(&format!($($t)*)) };
}

// ---- the lock, errors, deferred callbacks ---------------------------------------------------------------------

static BIG: Mutex<()> = Mutex::new(());
/// The thread holding BIG and since when (debug only): who a slow lock wait waited for.
static BIG_HOLDER: Mutex<Option<(String, Instant)>> = Mutex::new(None);

/// 332: where relish blocks, per 10 s (the frametimes replay line): (count, total us, max us, what the max was) for
/// the driver lock (other threads; the completion thread), entries that took over 2 ms (wall, lock included; the max
/// names the entry), command buffer waits (waitUntilCompleted), event waits, the kernel submit, commit to handlers done
/// (how late a completion reaches the app), and the completion handlers themselves (the app's code)
// 341: "lock" split by thread: the frontend's encode thread (native-metal-encode: the runtime half of Core Animation's
// encoding, eager replay and commit), the completion thread, and the rest (Core Animation's own thread: texture and
// pipeline creation, heap calls)
const WAIT_NAMES: [&str; 9] = [
    "lock (encode/replay thread)",
    "lock (completion)",
    "slow entries",
    "cb waits",
    "event waits",
    "submit",
    "commit to handlers done",
    "handlers",
    "lock (other threads)",
];
static WAITS: Mutex<[(u64, u64, u64, &'static str); 9]> = Mutex::new([(0, 0, 0, ""); 9]);

/// 341: which thread this is, for the lock's waits: 0 the frontend's encode thread, 1 the completion thread, 8 any
/// other (read once per thread from its pthread name)
fn thread_kind() -> usize {
    thread_local! { static KIND: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) }; }
    KIND.with(|k| {
        if k.get() == usize::MAX {
            extern "C" {
                fn pthread_self() -> usize;
                fn pthread_getname_np(thread: usize, name: *mut c_char, len: usize) -> i32;
            }
            let mut buf = [0 as c_char; 64];
            let ok = unsafe { pthread_getname_np(pthread_self(), buf.as_mut_ptr(), buf.len()) } == 0;
            let name = if ok { unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned() } else { String::new() };
            k.set(match name.as_str() {
                "native-metal-encode" | "relish-nmb-replay" => 0,
                "relish-nmb-completion" => 1,
                _ => 8,
            });
        }
        k.get()
    })
}

/// 341: how long each entry held the driver lock, these 10 s (name, count, total us, longest us): what the waits above
/// waited behind
static HOLDS: Mutex<Vec<(&'static str, u64, u64, u64)>> = Mutex::new(Vec::new());

/// 342: every 8th entry of a thread is timed (each clock read is a kernel trap on the phone), counted 8 times
const HOLD_SAMPLE: u64 = if crate::flags::CHEAP { 64 } else { 8 };

fn hold_sampled() -> bool {
    thread_local! { static N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
    N.with(|n| {
        let v = n.get().wrapping_add(1);
        n.set(v);
        v % HOLD_SAMPLE == 0
    })
}

fn hold_stat(what: &'static str, since: Instant) {
    let us = since.elapsed().as_micros() as u64 * HOLD_SAMPLE;
    let mut h = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    match h.iter_mut().find(|e| std::ptr::eq(e.0, what)) {
        Some(e) => {
            e.1 += HOLD_SAMPLE;
            e.2 += us;
            e.3 = e.3.max(us / HOLD_SAMPLE);
        }
        None => h.push((what, HOLD_SAMPLE, us, us / HOLD_SAMPLE)),
    }
}

/// the lock holders of these 10 s, the longest in total first (8 of them), then zeroed
fn hold_summary() -> String {
    let mut h = std::mem::take(&mut *HOLDS.lock().unwrap_or_else(|e| e.into_inner()));
    let total: u64 = h.iter().map(|e| e.2).sum();
    h.sort_by(|a, b| b.2.cmp(&a.2));
    let parts: Vec<String> = h
        .iter()
        .take(8)
        .map(|e| {
            let n = e.0.trim_start_matches("relish_metal::nmb::").trim_end_matches("::{{closure}}");
            format!("{n} {} {:.0} ms max {:.1}", e.1, e.2 as f64 / 1000.0, e.3 as f64 / 1000.0)
        })
        .collect();
    let spun = SPUN.swap(0, std::sync::atomic::Ordering::Relaxed);
    let y = std::mem::take(&mut *YIELDS.lock().unwrap_or_else(|e| e.into_inner()));
    format!(
        "; lock held ~{:.0} ms (every 8th entry timed): {}; lock taken in the spin {spun}; replay yields {}",
        total as f64 / 1000.0,
        parts.join(", "),
        y.0
    )
}
/// 332: each wait over 5 ms, when it ended (the last 64): what a long frame gap overlapped
static LONG_WAITS: Mutex<Vec<(Instant, f64, &'static str)>> = Mutex::new(Vec::new());

fn wait_stat(i: usize, t0: Instant, what: &'static str) {
    let us = t0.elapsed().as_micros() as u64;
    {
        let mut w = WAITS.lock().unwrap_or_else(|e| e.into_inner());
        let e = &mut w[i];
        e.0 += 1;
        e.1 += us;
        if us > e.2 {
            e.2 = us;
            e.3 = what;
        }
    }
    if us > 5000 && i != 6 {
        let mut l = LONG_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        if l.len() >= 64 {
            l.remove(0);
        }
        l.push((Instant::now(), us as f64 / 1000.0, if what.is_empty() { WAIT_NAMES[i] } else { what }));
    }
}

/// wait_stat when dropped (a wait with several returns)
struct Timed(usize, Instant, &'static str);

impl Drop for Timed {
    fn drop(&mut self) {
        wait_stat(self.0, self.1, self.2);
    }
}

/// the waits of these 10 s, for the frametimes replay line, then zeroed
fn wait_summary() -> String {
    let w = std::mem::take(&mut *WAITS.lock().unwrap_or_else(|e| e.into_inner()));
    let parts: Vec<String> = WAIT_NAMES
        .iter()
        .zip(w.iter())
        .filter(|(_, e)| e.0 > 0)
        .map(|(n, e)| {
            let what = if e.3.is_empty() { String::new() } else { format!(" {}", e.3.trim_start_matches("relish_metal::nmb::").trim_end_matches("::{{closure}}")) };
            format!("{n} {} {:.0} ms max {:.1}{what}", e.0, e.1 as f64 / 1000.0, e.2 as f64 / 1000.0)
        })
        .collect();
    format!("; waits: {}", parts.join(", "))
}

/// 332: a frame gap over 50 ms: the waits over 5 ms that ended within it (first 30 per process)
fn note_long_gap(gap_ms: f64, start: Instant) {
    static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 30 {
        return;
    }
    let from = start.checked_sub(std::time::Duration::from_secs_f64(gap_ms / 1000.0)).unwrap_or(start);
    // 336: other processes' GPU submits during the gap (the kernel's fences are one sequence for every process)
    let others = {
        let now = unsafe { crate::ffi::darwin_now_ns() };
        let end = now.saturating_sub(start.elapsed().as_nanos() as u64);
        let begin = end.saturating_sub((gap_ms * 1e6) as u64);
        let mut ours = 0u32;
        let n = unsafe { crate::ffi::darwin_others_between(begin, end, &mut ours) };
        if n == u32::MAX { "other processes' submits: not known".to_string() } else { format!("other processes' submits {n}, this one's {ours}") }
    };
    let l = LONG_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let during: Vec<String> = l
        .iter()
        .filter(|(end, _, _)| *end >= from && *end <= start)
        .map(|(_, ms, what)| format!("{} {ms:.0} ms", what.trim_start_matches("relish_metal::nmb::").trim_end_matches("::{{closure}}")))
        .collect();
    drop(l);
    note(&format!(
        "frame gap {gap_ms:.0} ms: {}; {others}",
        if during.is_empty() { "no relish wait over 5 ms ended in it (the app or Core Animation was elsewhere)".to_string() } else { during.join(", ") }
    ));
}

/// 342: the lock tried in a short spin (~10-20 us, no clock read: a clock read traps into the kernel on the phone)
/// before the thread sleeps on it: a holder's entry is usually shorter than a sleep and wake (the lock's waits in 341:
/// 7,000 per 10 s on Core Animation's thread, 0.17 ms on average). /var/local/relish-nmb-lock-spin-off: no spin.
fn try_spin() -> Option<MutexGuard<'static, ()>> {
    static OFF: OnceLock<bool> = OnceLock::new();
    let spins = if *OFF.get_or_init(|| std::path::Path::new("/var/local/relish-nmb-lock-spin-off").exists()) { 0 } else { 256 };
    for _ in 0..spins {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
        match BIG.try_lock() {
            Ok(g) => {
                SPUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(g);
            }
            Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
    }
    None
}
static SPUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 342: the replay's yield (replay_yield): while set, the lock is lent to the polite entries (texture creation on Core
/// Animation's thread) in the middle of an encoder's replay; any other entry that gets the lock then gives it back and
/// waits until the replay has it again (nothing else may use the gallium context mid-pass).
static YIELDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// polite entries waiting for the lock
static POLITE_WAIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// yields these 10 s: count, us the replay was off the lock
static YIELDS: Mutex<(u64, u64)> = Mutex::new((0, 0));

thread_local! {
    /// the driver lock as an entry holds it (entry_impl), so replay_yield can lend it out
    static HELD: std::cell::RefCell<Option<MutexGuard<'static, ()>>> = const { std::cell::RefCell::new(None) };
}

/// 344: the lock's condition for the yield: the replay sleeps on it while it has lent the lock out, and an impolite
/// holder sleeps on it until the replay has the lock back (343 spun on sched_yield in both places: ~930 of 16,638
/// samples in prof343-switcher.txt, a third of them on Core Animation's thread in texture releases)
static YIELD_CV: std::sync::Condvar = std::sync::Condvar::new();
/// 365: a replay is asleep on YIELD_CV (changed and read under the lock). Every texture Core Animation made during a
/// yield woke the replay with a kernel call from Core Animation's own thread (__psynch_cvbroad, 13% of its samples in late
/// frames, hitch 1224-071450): the replay now watches for the waiter a moment first, and only a sleeping one is woken.
static REPLAY_ASLEEP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// an impolite holder: keep off while a replay has lent the lock out (sleeping on YIELD_CV, which gives the lock up)
fn unyielded(mut g: MutexGuard<'static, ()>) -> MutexGuard<'static, ()> {
    while YIELDED.load(std::sync::atomic::Ordering::Acquire) {
        g = YIELD_CV.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    g
}

/// 342: the lock for a polite entry (one touching only relish's objects and the gallium screen, never the context):
/// it may take the lock while a replay has yielded it
fn big_polite() -> MutexGuard<'static, ()> {
    if let Ok(g) = BIG.try_lock() {
        return g;
    }
    POLITE_WAIT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let t = Instant::now();
    let g = try_spin().unwrap_or_else(|| BIG.lock().unwrap_or_else(|e| e.into_inner()));
    POLITE_WAIT.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    wait_stat(thread_kind(), t, "");
    g
}

/// 342: called between the commands of an encoder's replay (under an entry): when a polite entry waits for the lock,
/// it is lent to it and taken back. In 341 Core Animation's thread waited 0.7-1.2 s per 10 s for the lock, behind the
/// encode thread's encoder ends (2.0-2.6 s of lock per 10 s), nearly all of it in texture creation from its heaps.
/// /var/local/relish-nmb-no-replay-yield: no yield.
pub(crate) fn replay_yield() {
    if POLITE_WAIT.load(std::sync::atomic::Ordering::Relaxed) == 0 || runtime_flag("no-replay-yield") {
        return;
    }
    let Some(mut g) = HELD.with(|h| h.borrow_mut().take()) else { return };
    YIELDED.store(true, std::sync::atomic::Ordering::Release);
    // 344: asleep on YIELD_CV (the lock given up meanwhile) until the polite waiters have had it -- each one notifies
    // when its entry ends. 347: no timeout (its clock reads, kernel traps here, were ~1% of backboardd's samples with
    // the entry clocks, prof346-switcher.txt): every waiter counted in POLITE_WAIT gets the lock once it is given up
    // and notifies at its end while YIELDED is still set, so a wait always ends; at most 8 waits a yield.
    // 365: first without sleeping: the lock let go, the waiters (spinning on it, or being woken) watched for up to ~60 us
    // until each has had it, then the lock taken back behind the last one.
    // /var/local/relish-nmb-yield-sleep: asleep at once, as before.
    if !runtime_flag("yield-sleep") {
        drop(g);
        for _ in 0..1024 {
            if POLITE_WAIT.load(std::sync::atomic::Ordering::Acquire) == 0 {
                break;
            }
            for _ in 0..16 {
                std::hint::spin_loop();
            }
        }
        g = try_spin().unwrap_or_else(|| BIG.lock().unwrap_or_else(|e| e.into_inner()));
    }
    let mut n = 0;
    while POLITE_WAIT.load(std::sync::atomic::Ordering::Acquire) > 0 && n < 8 {
        REPLAY_ASLEEP.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        g = YIELD_CV.wait(g).unwrap_or_else(|e| e.into_inner());
        REPLAY_ASLEEP.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        n += 1;
    }
    YIELDED.store(false, std::sync::atomic::Ordering::Release);
    // the impolite holders asleep in unyielded: the lock is the replay's again
    YIELD_CV.notify_all();
    HELD.with(|h| *h.borrow_mut() = Some(g));
    YIELDS.lock().unwrap_or_else(|e| e.into_inner()).0 += 1;
}

/// 410: runtime_flag without a lock or a search: a table by the string's address. One call in 512 looks at the clock, and once a second
/// has passed that call looks at every switch's file (so a rarely asked one is no longer the last to know).
mod switches {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
    const N: usize = 256;
    static KEYS: [AtomicUsize; N] = [const { AtomicUsize::new(0) }; N];
    static ON: [AtomicBool; N] = [const { AtomicBool::new(false) }; N];
    static KNOWN: Mutex<Vec<(&'static str, usize)>> = Mutex::new(Vec::new());
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static CALLS: AtomicU32 = AtomicU32::new(0);

    /// (two strings may begin at one address: the length is part of the key)
    fn key(name: &'static str) -> usize {
        name.as_ptr() as usize ^ name.len() << 48
    }
    fn there(name: &str) -> bool {
        std::path::Path::new(&format!("/var/local/relish-nmb-{name}")).exists()
    }
    pub fn on(name: &'static str) -> bool {
        if CALLS.fetch_add(1, Relaxed) % 512 == 511 {
            look();
        }
        let k = key(name);
        let first = (k ^ k >> 7 ^ k >> 48) % N;
        for i in (first..N).chain(0..first) {
            match KEYS[i].load(Acquire) {
                0 => break,
                have if have == k => return ON[i].load(Relaxed),
                _ => {}
            }
        }
        // the first time this string is asked for
        let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        let on = there(name);
        if on {
            note(&format!("switch {name}: on"));
        }
        for i in (first..N).chain(0..first) {
            let have = KEYS[i].load(Acquire);
            if have == k {
                break;
            }
            if have == 0 {
                ON[i].store(on, Relaxed);
                KEYS[i].store(k, Release);
                known.push((name, i));
                break;
            }
        }
        on
    }
    fn look() {
        let Ok(mut last) = LAST.try_lock() else { return };
        if last.is_some_and(|t| t.elapsed().as_millis() < 1000) {
            return;
        }
        *last = Some(Instant::now());
        let known = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (name, i) in known {
            let on = there(name);
            if ON[i].swap(on, Relaxed) != on {
                note(&format!("switch {name}: {}", if on { "on" } else { "off" }));
            }
        }
    }
}

/// 410: the driver lock for the completion thread, which nobody waits for in a hurry: asleep at once, no spinning
fn big_patient() -> MutexGuard<'static, ()> {
    if !crate::flags::CHEAP || debug() {
        return big();
    }
    unyielded(BIG.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The driver lock. With debug on, a wait over 50 ms is noted with the thread that held it.
fn big() -> MutexGuard<'static, ()> {
    if !debug() {
        let g = match BIG.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let t = Instant::now();
                let g = try_spin().unwrap_or_else(|| BIG.lock().unwrap_or_else(|e| e.into_inner()));
                wait_stat(thread_kind(), t, "");
                g
            }
        };
        return unyielded(g);
    }
    let t = Instant::now();
    let g = match BIG.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let holder = BIG_HOLDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let g = BIG.lock().unwrap_or_else(|e| e.into_inner());
            let waited = t.elapsed().as_secs_f64() * 1000.0;
            if waited > 50.0 {
                let me = std::thread::current().name().unwrap_or("?").to_string();
                let by = holder.map_or("?".to_string(), |(n, since)| format!("{n}, held {:.0} ms before", (t - since.min(t)).as_secs_f64() * 1000.0));
                slow_note(&format!("{me} waited {waited:.0} ms for the driver lock (held by {by})"));
            }
            g
        }
    };
    let g = unyielded(g);
    *BIG_HOLDER.lock().unwrap_or_else(|e| e.into_inner()) =
        Some((std::thread::current().name().unwrap_or("?").to_string(), Instant::now()));
    g
}

/// A switch flipped at run time with a file: /var/local/relish-nmb-NAME present = on. Looked at again at most once a
/// second, so one boot can try several things (touch / rm the file and watch the screen). A change is noted.
pub(crate) fn runtime_flag(name: &'static str) -> bool {
    if crate::flags::CHEAP {
        return switches::on(name);
    }
    static FLAGS: Mutex<Vec<(&'static str, Instant, bool)>> = Mutex::new(Vec::new());
    // the clock is read every 64th call only: a clock read is a trap into the kernel on the phone, and these are
    // asked per draw and per commit (1% of backboardd in an iOS profile, 2026-12-13)
    static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let look = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 64 == 0;
    let mut flags = FLAGS.lock().unwrap_or_else(|e| e.into_inner());
    // 354: the same &'static str is passed every time: its address first, the string only if that misses
    let i = match flags.iter().position(|f| std::ptr::eq(f.0, name)).or_else(|| flags.iter().position(|f| f.0 == name)) {
        Some(i) => i,
        None => {
            let on = std::path::Path::new(&format!("/var/local/relish-nmb-{name}")).exists();
            if on {
                note(&format!("switch {name}: on"));
            }
            flags.push((name, Instant::now(), on));
            return on;
        }
    };
    if look && flags[i].1.elapsed().as_millis() >= 1000 {
        let on = std::path::Path::new(&format!("/var/local/relish-nmb-{name}")).exists();
        if on != flags[i].2 {
            note(&format!("switch {name}: {}", if on { "on" } else { "off" }));
        }
        flags[i] = (name, Instant::now(), on);
    }
    flags[i].2
}

/// /var/local/relish-nmb-sysmem-where (a test): which render passes go to memory directly instead of GMEM tiles, by
/// the file's text: fb (targets 1920x1080 or larger), notfb, load (color 0 loaded), noload, buffer (color 0 a texture
/// over a buffer), nobuffer, odd (height not a multiple of 4), even, mrt (more than one color attachment: RenderBox's
/// programmable-blending passes), nomrt, all; "MODE@NAME" applies it in the process named NAME alone. Read at most once a second; None without it.
pub(crate) fn sysmem_where() -> Option<String> {
    static WHERE: Mutex<Option<(Instant, Option<String>)>> = Mutex::new(None);
    let mut w = WHERE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((t, v)) = w.as_ref() {
        if t.elapsed().as_millis() < 1000 {
            return v.clone();
        }
    }
    // "MODE@NAME": MODE in the process named NAME only, every other process as without the file (2026-12-13)
    let v = std::fs::read_to_string("/var/local/relish-nmb-sysmem-where").ok().map(|s| s.trim().to_string()).and_then(|s| {
        match s.split_once('@') {
            Some((mode, who)) => {
                unsafe extern "C" {
                    fn getprogname() -> *const c_char;
                }
                let me = unsafe { CStr::from_ptr(getprogname()) }.to_string_lossy().to_string();
                (me == who.trim()).then(|| mode.trim().to_string())
            }
            None => Some(s),
        }
    });
    if w.as_ref().map(|(_, old)| old != &v).unwrap_or(v.is_some()) {
        note(&format!("switch sysmem-where: {}", v.as_deref().unwrap_or("off")));
    }
    *w = Some((Instant::now(), v.clone()));
    v
}

/// Every render pipeline's "vertex / fragment" function names, by pipeline id (skip_draw).
static RENDER_NAMES: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);

/// A render pipeline's "vertex / fragment" function names (shader statistics label), if known.
pub(crate) fn render_name(id: u64) -> Option<String> {
    RENDER_NAMES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&id).cloned())
}

/// /var/local/relish-nmb-skip-draws (a diagnostic): draws whose pipeline's "vertex / fragment" names contain any line of
/// the file are not drawn, so what each pipeline puts on screen shows by its absence. Read at most once a second (no
/// reboot: edit or remove the file and the next frames follow); the log says which pipelines it skipped.
fn skip_draw(pipeline: Option<u64>) -> bool {
    static LIST: Mutex<Option<(Instant, Vec<String>)>> = Mutex::new(None);
    static SKIPPED: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
    let Some(id) = pipeline else { return false };
    let words = {
        let mut l = LIST.lock().unwrap_or_else(|e| e.into_inner());
        if l.as_ref().is_none_or(|(t, _)| t.elapsed().as_millis() >= 1000) {
            let v: Vec<String> = std::fs::read_to_string("/var/local/relish-nmb-skip-draws")
                .map(|s| s.lines().map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect())
                .unwrap_or_default();
            if l.as_ref().map(|(_, old)| old != &v).unwrap_or(!v.is_empty()) {
                note(&format!("switch skip-draws: {}", if v.is_empty() { "off".to_string() } else { v.join(" | ") }));
                *SKIPPED.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            *l = Some((Instant::now(), v));
        }
        l.as_ref().map(|(_, v)| v.clone()).unwrap_or_default()
    };
    if words.is_empty() {
        return false;
    }
    let names = RENDER_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(name) = names.as_ref().and_then(|m| m.get(&id)) else { return false };
    if !words.iter().any(|w| name.contains(w.as_str())) {
        return false;
    }
    let mut sk = SKIPPED.lock().unwrap_or_else(|e| e.into_inner());
    let n = sk.get_or_insert_with(HashMap::new).entry(id).or_insert(0);
    *n += 1;
    if n.is_power_of_two() {
        note(&format!("skip-draws: {n} draws of {name} skipped"));
    }
    true
}

/// How render passes choose GMEM or sysmem: the sysmem-where file when there is one, else "buffer" (passes whose first
/// color attachment is a texture over a buffer, WindowServer's framebuffers and layer surfaces among them, go to memory
/// directly, every pass flushed on its own). GMEM tiles into those targets left lasting streaks and blocks in
/// WindowServer (the desktop icon layer under the menu bar, window corners) that no single draw replay showed; this
/// is the one configuration of the switch sweep that left the desktop clean (2026-12-13).
/// (Earlier the default; now /var/local/relish-nmb-sysmem-buffer, see below.)
pub(crate) fn pass_mode() -> Option<String> {
    // 2026-12-13: back to GMEM by default (patches/mesa/0021, 0022 fixed the framebuffer fetch reads that made the
    // streaks); /var/local/relish-nmb-sysmem-buffer: the "buffer" mode again (a diagnostic)
    sysmem_where().or_else(|| runtime_flag("sysmem-buffer").then(|| "buffer".to_string()))
}

/// A slow-path line (debug only): always in the log (debug_line stops at 20000 lines), at most 3000 a process.
pub(crate) fn slow_note(line: &str) {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if debug() && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3000 {
        note(&format!("slow: {line}"));
    }
}

/// Elapsed milliseconds when debug is on (the clock is a kernel call on this kernel: read only then).
pub(crate) fn debug_clock() -> Option<Instant> {
    debug().then(Instant::now)
}
/// A clock for the compile notes: read when debug or the frametimes switch is on (a kernel call on the phone).
pub(crate) fn slow_clock() -> Option<Instant> {
    (debug() || runtime_flag("frametimes")).then(Instant::now)
}

/// Compiles inside the commit being replayed (frametimes, 2026-12-13): count and milliseconds of shader compiles
/// (AIR to ir3), render pipeline variants, compute pipeline variants (the last count is unused since 404). launch
/// clears them at its start; launch runs under the big lock, so only that commit's compiles land here.
pub(crate) const COMPILE_NAMES: [&str; 4] = ["shaders", "render variants", "compute variants", "binding plans"];
pub(crate) static COMPILES: Mutex<[(u32, f64); 4]> = Mutex::new([(0, 0.0); 4]);
pub(crate) fn compile_note(kind: usize, t: Option<Instant>) {
    if let Some(t) = t {
        let mut c = COMPILES.lock().unwrap_or_else(|e| e.into_inner());
        c[kind].0 += 1;
        c[kind].1 += t.elapsed().as_secs_f64() * 1000.0;
    }
}

pub(crate) fn ms_since(t: Option<Instant>) -> f64 {
    t.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0)
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    /// callbacks into the frontend found under the lock, run once it is released
    static LATER: RefCell<Vec<Box<dyn FnOnce()>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn set_error(message: impl Into<String>) {
    let mut m = message.into().into_bytes();
    m.retain(|&b| b != 0);
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(m).unwrap_or_default());
}

fn later(f: impl FnOnce() + 'static) {
    LATER.with(|l| l.borrow_mut().push(Box::new(f)));
}

fn run_later() {
    let jobs = LATER.with(|l| std::mem::take(&mut *l.borrow_mut()));
    for j in jobs {
        j();
    }
}

// ---- 389: textures that ended outside the driver lock ------------------------------------------------------------

/// What a texture given up without the driver lock left (Texture::give_up), until someone who has the lock ends it:
/// the replay thread after its jobs, or any entry that ran on the gallium context.
static ENDED: Mutex<Vec<Locked<crate::LastTexture>>> = Mutex::new(Vec::new());
static ENDED_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn give_up(t: Texture) {
    if let Some(last) = t.give_up() {
        let mut e = ENDED.lock().unwrap_or_else(|e| e.into_inner());
        e.push(Locked(last));
        ENDED_N.store(e.len(), std::sync::atomic::Ordering::Release);
    }
}

/// Ends them, under the driver lock (not one lent out in the middle of a replay).
fn end_textures() {
    if ENDED_N.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let all = {
        let mut e = ENDED.lock().unwrap_or_else(|e| e.into_inner());
        ENDED_N.store(0, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *e)
    };
    drop(all);
}

/// Many of them (or no replay thread to end them soon): here, if the lock is free; waiting for it only with very many.
fn end_textures_soon() {
    let n = ENDED_N.load(std::sync::atomic::Ordering::Acquire);
    if n == 0 || (n < 64 && replay_thread_on()) {
        return;
    }
    if n >= 512 {
        entry((), || Ok(()));
        return;
    }
    if let Ok(g) = BIG.try_lock() {
        if !YIELDED.load(std::sync::atomic::Ordering::Acquire) {
            end_textures();
        }
        drop(g);
    }
}

/// 389: relish's own threads at the client's priority. Core Animation's render thread runs at a fixed priority of its
/// own (54) and waits for the replay thread every frame, which ran at 37, on the small cores 61% of the time; the
/// completion thread shares the driver lock with both. The policy of the first thread that commits with a fixed one is
/// theirs too. (policy << 32 | priority; 0: none seen)
static CLIENT_SCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[repr(C)]
struct SchedParam {
    priority: i32,
    opaque: [u8; 4],
}
const SCHED_OTHER: i32 = 1;
unsafe extern "C" {
    fn pthread_self() -> usize;
    fn pthread_getschedparam(thread: usize, policy: *mut i32, param: *mut SchedParam) -> i32;
    fn pthread_setschedparam(thread: usize, policy: i32, param: *const SchedParam) -> i32;
}

/// the committing thread's policy noted (replay_send, a commit)
fn note_client_sched() {
    use std::sync::atomic::Ordering::Relaxed;
    if CLIENT_SCHED.load(Relaxed) != 0 {
        return;
    }
    let (mut policy, mut param) = (SCHED_OTHER, SchedParam { priority: 0, opaque: [0; 4] });
    if unsafe { pthread_getschedparam(pthread_self(), &mut policy, &mut param) } == 0 && policy != SCHED_OTHER && param.priority > 0 {
        CLIENT_SCHED.store((policy as u64) << 32 | param.priority as u64, Relaxed);
    }
}

/// one of relish's threads takes it, once there is one
fn adopt_client_sched(adopted: &mut bool) {
    let v = CLIENT_SCHED.load(std::sync::atomic::Ordering::Relaxed);
    if *adopted || v == 0 {
        return;
    }
    *adopted = true;
    let param = SchedParam { priority: v as u32 as i32, opaque: [0; 4] };
    let r = unsafe { pthread_setschedparam(pthread_self(), (v >> 32) as i32, &param) };
    let me = std::thread::current().name().unwrap_or("?").to_string();
    note(&format!("{me}: the client's scheduling, policy {} priority {}{}", v >> 32, param.priority, if r == 0 { String::new() } else { format!(": refused ({r})") }));
}

/// Runs `f` under the lock; a refusal or a panic becomes `fail` and the reason. Deferred callbacks run after.
/// One line for the person running a process on the native driver: stderr, and /var/local/relish-metal.log when it
/// exists (install-plugin.sh makes it, 0666; never created here), so a system process's needs can be read afterwards.
pub(crate) fn note(line: &str) {
    use std::io::Write;
    unsafe extern "C" {
        fn getprogname() -> *const c_char;
    }
    let name = unsafe { CStr::from_ptr(getprogname()) }.to_string_lossy();
    // UTC time of day (the phone's log show prints local time, -0800): matches a line to what the screen did
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let (secs, ms) = (t.as_secs() % 86400, t.subsec_millis());
    let text = format!(
        "{:02}:{:02}:{:02}.{:03}Z RELISH-NMB[{} {}]: {}\n",
        secs / 3600,
        secs / 60 % 60,
        secs % 60,
        ms,
        std::process::id(),
        name,
        line
    );
    let _ = std::io::stderr().write_all(text.as_bytes());
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open("/var/local/relish-metal.log") {
        let _ = f.write_all(text.as_bytes());
    }
}

extern "C" {
    fn darwin_frame_promise(surface: u32, ask: bool) -> u64;
    fn darwin_frame_kept(ticket: u64);
}

/// 432: the render server's next swap may come before its work: a ticket when the kernel's display will hold it until
/// nmb_frame_kept(ticket), 0 when the caller has to wait as before (another surface than those on the display, an older kernel). `ask`: no promise yet, 1 or 0.
#[no_mangle]
pub unsafe extern "C" fn nmb_frame_promise(surface: u32, ask: bool) -> u64 {
    unsafe { darwin_frame_promise(surface, ask) }
}

/// 432: the promised work is in the kernel (or will never come).
#[no_mangle]
pub unsafe extern "C" fn nmb_frame_kept(ticket: u64) {
    unsafe { darwin_frame_kept(ticket) }
}

/// Mesa's own reasons (patch 0016: an ir3 compile error), into the same log.
#[no_mangle]
pub unsafe extern "C" fn relish_note_c(line: *const c_char) {
    if !line.is_null() {
        note(&unsafe { CStr::from_ptr(line) }.to_string_lossy());
    }
}

/// A refusal, noted the first time each reason comes up (the first 64 reasons a process): what a real client asked
/// for that relish-metal does not do yet. RELISH_NMB_DEBUG=1 still prints every one.
pub(crate) fn note_refusal(reason: &str) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 64 && !seen.iter().any(|s| s == reason) {
        seen.push(reason.to_string());
        note(&format!("refused: {reason}"));
    }
}

fn entry<T, F: FnOnce() -> Result<T>>(fail: T, f: F) -> T {
    entry_impl(fail, f, false)
}

/// 342: an entry that may run while a replay has lent the lock out (big_polite, replay_yield): it touches only
/// relish's objects and the gallium screen (texture creation, a heap's parking lists), never the gallium context
fn entry_polite<T, F: FnOnce() -> Result<T>>(fail: T, f: F) -> T {
    entry_impl(fail, f, true)
}

fn entry_impl<T, F: FnOnce() -> Result<T>>(fail: T, f: F, polite: bool) -> T {
    // 343: the encoder setters (78,000 nmb_encoder_set_buffer per 10 s alone, pull342.txt) are not timed: two clock
    // reads an entry, each a kernel trap on the phone; their lock waits are still counted (big)
    // 345: and of the rest every 4th a thread makes (clock reads were still ~1% of backboardd's samples in
    // prof344-switcher.txt): the slow-entry counts are of that sample
    let sampled = |every: u32| {
        thread_local! { static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
        N.with(|n| {
            let v = n.get().wrapping_add(1);
            n.set(v);
            v % every == 0
        })
    };
    // (410: counted first, the name searched only for one that would be timed)
    let timed = if crate::flags::CHEAP {
        sampled(32) && !std::any::type_name::<F>().contains("_set_")
    } else {
        !std::any::type_name::<F>().contains("_set_") && sampled(4)
    };
    let t0 = if timed { Some(Instant::now()) } else { None };
    let w0 = unsafe { crate::ffi::darwin_thread_wait_ns() };
    // 335: this thread's CPU time, for the two entries that do the replay: a slow one then says whether it ran or was
    // off the CPU. 339: only under /var/local/relish-nmb-entry-cpu: the thread-time read is a kernel call, twice per
    // encoder end and commit under the driver lock, ~3% of backboardd's samples (prof338-switcher.txt)
    static ENTRY_CPU: OnceLock<bool> = OnceLock::new();
    let cpu_timed = *ENTRY_CPU.get_or_init(|| std::path::Path::new("/var/local/relish-nmb-entry-cpu").exists()) && {
        let n = std::any::type_name::<F>();
        n.contains("nmb_encoder_end") || n.contains("nmb_command_buffer_commit")
    };
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    let c0 = if cpu_timed { unsafe { crate::ffi::clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) } } else { 0 };
    let out = {
        let g = if polite { big_polite() } else { big() };
        HELD.with(|h| *h.borrow_mut() = Some(g));
        let held = hold_sampled().then(Instant::now);
        let v = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                if debug() {
                    dlog!("refused: {e}");
                } else {
                    note_refusal(&e.to_string());
                }
                set_error(e.to_string());
                fail
            }
            Err(p) => {
                let what = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
                let what = format!("relish-metal panicked: {}", what.unwrap_or_default());
                note(&what);
                set_error(what);
                fail
            }
        };
        if !polite {
            end_textures();
        }
        if let Some(held) = held {
            hold_stat(std::any::type_name::<F>(), held);
        }
        // 344: a polite entry that ran while a replay had lent the lock: wake the replay (replay_yield). 365: only one that
        // sleeps (read before the lock goes: a replay that comes to the wait after this one no longer counts this waiter)
        let wake = polite && REPLAY_ASLEEP.load(std::sync::atomic::Ordering::Acquire) != 0;
        drop(HELD.with(|h| h.borrow_mut().take()));
        if wake {
            YIELD_CV.notify_all();
        }
        v
    };
    run_later();
    let Some(t0) = t0 else { return out };
    let us = t0.elapsed().as_micros();
    if us > 2000 {
        wait_stat(2, t0, std::any::type_name::<F>());
    }
    // 334: an entry over 20 ms (the first 60 a process): how much of it was kernel fence waits on this thread (the
    // rest: the lock, running, or not scheduled). nmb_encoder_end held the lock for up to 86 ms in 333 (waits333.txt)
    if us > 20000 {
        static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
            let fence = unsafe { crate::ffi::darwin_thread_wait_ns() }.saturating_sub(w0) as f64 / 1e6;
            let name = std::any::type_name::<F>().trim_start_matches("relish_metal::nmb::").trim_end_matches("::{{closure}}");
            let ran = if cpu_timed {
                let c = unsafe { crate::ffi::clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) }.saturating_sub(c0) as f64 / 1e6;
                format!(", on the CPU {c:.1} ms")
            } else {
                String::new()
            };
            note(&format!("slow entry {name} {:.1} ms: kernel fence waits {fence:.1} ms{ran}", us as f64 / 1000.0));
        }
    }
    out
}

unsafe fn obj<'a, T>(p: *const T, what: &str) -> Result<&'a T> {
    unsafe { p.as_ref() }.ok_or_else(|| format!("{what} is null").into())
}

unsafe fn obj_mut<'a, T>(p: *mut T, what: &str) -> Result<&'a mut T> {
    unsafe { p.as_mut() }.ok_or_else(|| format!("{what} is null").into())
}

fn boxed<T>(v: T) -> *mut T {
    Box::into_raw(Box::new(v))
}

unsafe fn release<T>(p: *mut T) {
    if !p.is_null() {
        entry((), || {
            drop(unsafe { Box::from_raw(p) });
            Ok(())
        })
    }
}

fn copy_out(text: &str, out: *mut c_char, size: usize) -> usize {
    if !out.is_null() && size > 0 {
        let n = text.len().min(size - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), out as *mut u8, n);
            *out.add(n) = 0;
        }
    }
    text.len()
}

/// Sends what it holds across threads. Only ever touched with the big lock held (or, for the fence words, by
/// calls that need no lock).
struct Locked<T>(T);
unsafe impl<T> Send for Locked<T> {}

// ---- objects ----------------------------------------------------------------------------------------------------

pub struct NmbDevice {
    dev: Device,
}
type Dealloc = (unsafe extern "C" fn(*mut c_void, *mut c_void, u64), usize, usize, u64);

pub struct NmbBuffer {
    buf: Buffer,
    /// a no-copy buffer's deallocator: (release, context, pointer, length)
    dealloc: Option<Dealloc>,
}
impl Drop for NmbBuffer {
    fn drop(&mut self) {
        // the pages must outlive every hold on them (textures over the buffer, command buffers that named it): the
        // deallocator runs once the Buffer is the last of its kind (sweep)
        if let Some(d) = self.dealloc.take() {
            PARKED.lock().unwrap_or_else(|e| e.into_inner()).push(Locked((self.buf.clone(), d)));
        }
    }
}
pub struct NmbTexture {
    tex: Texture,
}
pub struct NmbLibrary {
    lib: Library,
}
pub struct NmbFunction {
    lib: Library,
    name: String,
    /// setSpecializedName: what the function calls itself once specialized (the library's own name stays `name`)
    alias: Option<String>,
    stage: FunctionStage,
    desc: FunctionDescriptor,
}
pub struct NmbComputePipeline {
    pso: ComputePipelineState,
}
pub struct NmbRenderPipeline {
    pso: RenderPipelineState,
}
pub struct NmbSampler {
    smp: SamplerState,
}
pub struct NmbDepthStencil {
    dss: Option<DepthStencilState>,
}
pub struct NmbQueue {
    queue: CommandQueue,
}

/// no-copy buffers whose handle went while something still held their pages (touched with the big lock held)
static PARKED: Mutex<Vec<Locked<(Buffer, Dealloc)>>> = Mutex::new(Vec::new());

/// The deallocators of parked buffers nothing holds any more, to run after the lock.
fn sweep_all() {
    let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    let mut i = 0;
    while i < parked.len() {
        if parked[i].0 .0.holders() == 1 {
            let Locked((buf, (f, ctx, ptr, len))) = parked.swap_remove(i);
            drop(buf);
            later(move || unsafe { f(ctx as *mut c_void, ptr as *mut c_void, len) });
        } else {
            i += 1;
        }
    }
}

// ---- recording --------------------------------------------------------------------------------------------------

enum Bind {
    Buffer(u32, Buffer, u64, u32),
    Bytes(u32, Vec<u8>, u32),
    Texture(u32, Texture, u32),
    Sampler(u32, SamplerState, u32),
}

enum ComputeCmd {
    Bind(Bind),
    Pipeline(ComputePipelineState),
    Threadgroup(u32, u32),
    /// setImageblockWidth:height: (392)
    Imageblock(u32, u32),
    Dispatch([u32; 3], [u32; 3], bool),
    /// 408: the arguments' buffer and offset, threads per threadgroup
    DispatchIndirect(Buffer, u64, [u32; 3]),
}

enum RenderCmd {
    Bind(Bind),
    Pipeline(RenderPipelineState),
    DepthStencil(Option<DepthStencilState>),
    Viewport([f64; 6]),
    Scissor([u32; 4]),
    /// setViewports:count:'s viewport of an index above 0
    ViewportAt(u32, [f64; 6]),
    /// setScissorRects:count:'s rectangle of an index above 0
    ScissorAt(u32, [u32; 4]),
    Raster(CullMode, Winding, bool),
    StencilRef(u32, u32),
    BlendColor([f32; 4]),
    Draw(PrimitiveType, u32, u32, u32, u32),
    DrawIndexed(PrimitiveType, u32, IndexType, Buffer, u64, u32, i32, u32),
    DrawIndirect(PrimitiveType, Buffer, u64),
    DrawIndexedIndirect(PrimitiveType, IndexType, Buffer, u64, Buffer, u64),
    /// setDepthClipMode: clamp (true) or clip
    DepthClamp(bool),
    /// Metal's private OpenGL state, and the pass's size (nmb_gl_state)
    Gl(crate::ffi::rg_gl, [u32; 2]),
    /// setDepthBias:slopeScale:clamp:
    DepthBias(f32, f32, f32),
    /// 416: patches; setTessellationFactorBuffer:offset:instanceStride:, setTessellationFactorScale:
    Patches(Box<crate::render::PatchDraw>),
    TessFactors(Option<(Buffer, u64, u64)>),
    TessScale(f32),
}

enum BlitCmd {
    CopyBuffer(Buffer, u64, Buffer, u64, u64),
    Fill(Buffer, u64, u64, u8),
    CopyTexture(Texture, u32, u32, [u32; 3], [u32; 3], Texture, u32, u32, [u32; 3]),
    Mipmaps(Texture),
    Compressed(Box<CompressedCopy>),
}

/// 371: a copy between a buffer and a compressed texture (Photos' library: every thumbnail is ASTC blocks copied into an
/// atlas; refused before, and the photos were black)
struct CompressedCopy {
    buf: Buffer,
    /// the blocks, read when the copy was encoded: the caller's own pages (no-copy), which it may unmap once it has
    /// committed; None: a buffer of ours, read when its turn comes
    taken: Option<Vec<u8>>,
    offset: u64,
    bytes_per_row: u32,
    tex: Texture,
    slice: u32,
    level: u32,
    region: Region,
    to_texture: bool,
}

enum Recorded {
    Compute(Vec<ComputeCmd>),
    Render(RenderPassDescriptor, Vec<RenderCmd>),
    Blit(Vec<BlitCmd>),
}

/// Metal's command buffer status and error, shared with the completion thread and waiters
struct CbShared {
    state: Mutex<(u64, Option<String>)>,
    done: Condvar,
}

type Handler = (unsafe extern "C" fn(*mut c_void), usize);

pub struct NmbCommandBuffer {
    queue: CommandQueue,
    recorded: Vec<Recorded>,
    shared: Arc<CbShared>,
    completed: Vec<Handler>,
    scheduled: Vec<Handler>,
    committed: bool,
    /// encoders open on it (Metal allows one at a time)
    open: bool,
    /// encodeSignalEvent:value: (set once the GPU is done) and encodeWaitForEvent:value: (the work starts after)
    signals: Vec<(Arc<EventInner>, u64)>,
    waits: Vec<(Arc<EventInner>, u64)>,
    /// eager replay (2026-12-19): the gallium command buffer the encoders ended so far were already replayed into, as
    /// each ended, and what they named; commit replays only the rest. See eager_replay.
    eager: Option<(CommandBuffer, Vec<Recorded>)>,
    /// an encoder could not be replayed early: this one and every later one wait for commit (the order is kept)
    eager_stopped: bool,
    /// the imported ranges eager replay already cache-flushed for this command buffer: once each, as the commit flush
    /// did (relish 299 flushed a surface again for every encoder that used it)
    /// (range, used only as an attachment then): a range first seen as an attachment and later used another way is
    /// passed to the commit flush again, which drops it from the clean set as at commit
    eager_flushed: Vec<((usize, u64), bool)>,
    /// 341: imported_ranges of the encoders replayed early, merged as each went (launch's completion ranges)
    eager_imp: Option<Imported>,
    /// 340: this command buffer's id on the replay thread (its early encoders' state lives there, ReplayJob)
    replay_id: u64,
}

/// 340: a command buffer released without a commit: the replay thread forgets what it replayed of it
impl Drop for NmbCommandBuffer {
    fn drop(&mut self) {
        if !self.committed && replay_thread_on() {
            replay_send(ReplayJob::Forget(self.replay_id));
        }
    }
}

pub struct NmbEncoder {
    cb: *mut NmbCommandBuffer,
    kind: EncKind,
    /// the buffer each (stage, index) slot was last given, for setBufferOffset
    slots: HashMap<(u32, u32), Buffer>,
    /// 406: where among the commands each buffer index was last bound (32 a stage), and what the last draw's argument buffers held
    args: Option<Box<([u32; 96], u64)>>,
}

enum EncKind {
    Compute(Vec<ComputeCmd>),
    Render(Option<RenderPassDescriptor>, Vec<RenderCmd>),
    Blit(Vec<BlitCmd>),
}

// ---- the completion thread -------------------------------------------------------------------------------------

struct InFlight {
    words: Option<(usize, usize)>,
    /// 346: its work already went to the kernel in launch (the submit thread has nothing to flush)
    presubmitted: bool,
    /// the replayed command buffer and what it named: dropped under the lock once the GPU is done
    cb: Locked<(CommandBuffer, Vec<Recorded>)>,
    shared: Arc<CbShared>,
    completed: Vec<Handler>,
    /// imported memory to flush from the CPU caches once the GPU is done (imported_ranges)
    ranges: Vec<(usize, u64)>,
    /// the part of it used only as render attachments (clean after the completion flush: ATTACHMENTS_CLEAN)
    attachment_only: Vec<(usize, u64)>,
    /// /var/local/relish-nmb-frametimes: when commit began, when the replay was submitted, and the CPU time the
    /// committing thread actually ran in between (ns; the rest it was blocked or waiting for a core) (FrameTimes)
    frame: Option<(Instant, Instant, u64)>,
    /// when commit began and when its replay ended (RELISH_NMB_TIMING; None without it: a clock read is a kernel call)
    times: Option<(Instant, Instant)>,
    /// events the command buffer signals when the GPU is done
    signals: Vec<(Arc<EventInner>, u64)>,
    /// a draw to write out once the GPU is done (relish-nmb-capture)
    capture: Locked<Option<Capture>>,
    /// shadow textures the command buffer may have written: copied back to their buffers once the GPU is done
    shadows: Locked<Vec<Texture>>,
    /// mirrored no-copy buffers the command buffer uses: copied back to the caller's memory once the GPU is done
    mirrors: Locked<Vec<Buffer>>,
    /// GMEM checks to compare once the GPU is done (relish-nmb-gmem-check)
    checks: Vec<Locked<GmemCheck>>,
    /// render-pass targets copied after each pass, to look for NaN/inf once the GPU is done (relish-nmb-nan-check)
    nans: Vec<Locked<NanSnap>>,
}

/// /var/local/relish-nmb-frametimes (read live, no debug needed): every command buffer's pacing and cost, summed up
/// in one log line every 10 s. Gap: from the previous commit's start to this one's (a frame's interval while the
/// process animates; gaps over 250 ms are idle time and left out). CPU: commit to submit (relish's replay and the
/// gallium flush). GPU: submit to the fence. A long gap with fast CPU and GPU is the client not asking in time, not
/// relish. For stutter, 2026-12-13: relish's slow notes start at 50-200 ms and need debug, whose logging stutters.
struct FrameTimes {
    since: Option<Instant>,
    last_start: Option<Instant>,
    /// (gap ms, cpu ms, gpu ms, ran ms) of each command buffer
    rows: Vec<(f64, f64, f64, f64)>,
}
static FRAME_TIMES: Mutex<FrameTimes> = Mutex::new(FrameTimes { since: None, last_start: None, rows: Vec::new() });

fn thread_cpu_ns() -> u64 {
    unsafe { crate::ffi::clock_gettime_nsec_np(16) }
}

fn frame_times_record(start: Instant, submitted: Instant, done: Instant, run_ns: u64) {
    let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1000.0;
    let mut f = FRAME_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let gap = f.last_start.map_or(0.0, |l| ms(l, start));
    if gap > 50.0 && gap <= 250.0 {
        note_long_gap(gap, start);
    }
    f.last_start = Some(f.last_start.map_or(start, |l| l.max(start)));
    f.rows.push((if gap > 250.0 { 0.0 } else { gap }, ms(start, submitted), ms(submitted, done), run_ns as f64 / 1e6));
    let since = *f.since.get_or_insert(done);
    if done.saturating_duration_since(since).as_secs() < 10 {
        return;
    }
    let rows = std::mem::take(&mut f.rows);
    f.since = Some(done);
    drop(f);
    let pct = |mut v: Vec<f64>, q: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() - 1) as f64 * q).round() as usize]
    };
    let gaps: Vec<f64> = rows.iter().map(|r| r.0).filter(|g| *g > 0.0).collect();
    let cpu: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let gpu: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let ran: Vec<f64> = rows.iter().map(|r| r.3).collect();
    let over = |t: f64| gaps.iter().filter(|g| **g > t).count();
    let mut worst = rows.clone();
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    let worst: Vec<String> = worst.iter().take(5).map(|r| format!("{:.0}/{:.1}/{:.1}", r.0, r.1, r.2)).collect();
    note(&format!(
        "frametimes 10 s: {} command buffers, frame gaps {} (over 12 ms {}, 25 ms {}, 50 ms {}; median {:.1}); cpu median \
         {:.1} p95 {:.1} max {:.1} ms (of it running: median {:.1} p95 {:.1} ms); gpu median {:.1} p95 {:.1} max {:.1} ms; \
         worst gap/cpu/gpu {}",
        rows.len(),
        gaps.len(),
        over(12.0),
        over(25.0),
        over(50.0),
        pct(gaps.clone(), 0.5),
        pct(cpu.clone(), 0.5),
        pct(cpu.clone(), 0.95),
        pct(cpu, 1.0),
        pct(ran.clone(), 0.5),
        pct(ran, 0.95),
        pct(gpu.clone(), 0.5),
        pct(gpu.clone(), 0.95),
        pct(gpu, 1.0),
        worst.join(" ")
    ));
    // the kernel calls of these 10 s (all threads): count, total and longest wall time per method
    let (mut c, mut n, mut m) = ([0u64; 32], [0u64; 32], [0u64; 32]);
    if unsafe { crate::ffi::darwin_stats_take(c.as_mut_ptr(), n.as_mut_ptr(), m.as_mut_ptr()) } {
        let mut parts = Vec::new();
        for i in 0..32 {
            if c[i] > 0 {
                let name = unsafe { std::ffi::CStr::from_ptr(crate::ffi::darwin_method_name(i as u32)) }.to_string_lossy();
                parts.push(format!(
                    "{name} {} calls {:.1} ms (avg {:.0} us, max {:.1} ms)",
                    c[i],
                    n[i] as f64 / 1e6,
                    n[i] as f64 / 1e3 / c[i] as f64,
                    m[i] as f64 / 1e6
                ));
            }
        }
        let eager = EAGER_ENCODERS.swap(0, std::sync::atomic::Ordering::Relaxed);
        let eager_ms = EAGER_US.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
        let culled = CULLED.swap(0, std::sync::atomic::Ordering::Relaxed);
        note(&format!(
            "frametimes kernel calls 10 s: {}; encoders replayed early {eager} in {eager_ms:.0} ms; draws culled {culled}",
            parts.join("; ")
        ));
        // where the replay's time went these 10 s (all command buffers, eager encoders included), ms
        {
            static LAST: Mutex<([f64; 8], [f64; crate::render::NDP])> = Mutex::new(([0.0; 8], [0.0; crate::render::NDP]));
            let p = *PHASES.lock().unwrap_or_else(|e| e.into_inner());
            let d = *crate::render::DRAW_PHASES.lock().unwrap_or_else(|e| e.into_inner());
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            let fmt = |names: &[&str], now: &[f64], before: &[f64]| -> String {
                names.iter().zip(now.iter().zip(before.iter())).map(|(n, (a, b))| format!("{n} {:.0}", (a - b) / 1000.0)).collect::<Vec<_>>().join(", ")
            };
            let cull_ms = CULL_US.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
            note(&format!(
                "frametimes replay 10 s (ms): {}; draws: {}; cull analysis {cull_ms:.0}{}",
                fmt(&PHASE_NAMES, &p[..], &last.0[..]),
                fmt(&crate::render::DRAW_PHASE_NAMES, &d[..], &last.1[..]),
                flush_pipe_summary()
            ));
            *last = (p, d);
        }
        if let Some(st) = CULL_STATS.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let mut why: Vec<(&&str, &u64)> = st.why.iter().collect();
            why.sort_by(|a, b| b.1.cmp(a.1));
            let why: Vec<String> = why.iter().map(|(k, v)| format!("{k} {v}")).collect();
            note(&format!(
                "frametimes cull 10 s: draws {} victims {} quad boxes {} rectangles {} covers {} culled {culled}; no box: {}",
                st.draws,
                st.victims,
                st.boxes,
                st.rects,
                st.covers,
                why.join(", ")
            ));
        }
    }
}

/// frametimes: a commit whose CPU part (commit to submit) took over 30 ms, and where its time went: before the replay
/// (mirrors, shadow textures, the commit flush), the replay phases and the draw steps (ms, over 0.5 only), and the
/// compiles inside it. "frametimes slow commit" in /var/local/relish-metal.log.
/// relish_gallium.c's rg_shader_stats: linked-NIR cache hits, stores; ir3 variants created, disk cache hits, ns
/// compiling (all threads: ir3 compiles a shader's first variants on its own queue), ns draws waited for them
fn shader_stats() -> [u64; 6] {
    let mut s = [0u64; 6];
    unsafe { crate::ffi::rg_shader_stats(s.as_mut_ptr()) };
    s
}

fn slow_commit_note(
    start: Instant,
    t_replay: Instant,
    encoders: usize,
    draws: usize,
    p0: [f64; 8],
    d0: [f64; crate::render::NDP],
    s0: [u64; 6],
) {
    let total = start.elapsed().as_secs_f64() * 1000.0;
    if total <= 30.0 {
        return;
    }
    let pre = t_replay.saturating_duration_since(start).as_secs_f64() * 1000.0;
    let p1 = *PHASES.lock().unwrap_or_else(|e| e.into_inner());
    let d1 = *crate::render::DRAW_PHASES.lock().unwrap_or_else(|e| e.into_inner());
    let list = |names: &[&str], a: &[f64], b: &[f64]| -> String {
        let v: Vec<String> = names
            .iter()
            .zip(a.iter().zip(b.iter()))
            .map(|(n, (x, y))| (n, (y - x) / 1000.0))
            .filter(|(_, ms)| *ms > 0.5)
            .map(|(n, ms)| format!("{n} {ms:.1}"))
            .collect();
        if v.is_empty() { "-".into() } else { v.join(", ") }
    };
    let c = *COMPILES.lock().unwrap_or_else(|e| e.into_inner());
    let comp: Vec<String> =
        COMPILE_NAMES.iter().zip(c.iter()).filter(|(_, (n, _))| *n > 0).map(|(name, (n, ms))| format!("{n} {name} {ms:.1}")).collect();
    let s1 = shader_stats();
    let ds: Vec<u64> = s1.iter().zip(s0.iter()).map(|(a, b)| a.wrapping_sub(*b)).collect();
    note(&format!(
        "frametimes slow commit {total:.1} ms ({encoders} encoders, {draws} render commands): before replay {pre:.1}; replay: {}; \
         draws: {}; compiles: {}; NIR cache {} hits {} stored; ir3 {} variants ({} from disk), {:.1} ms compiling, draws \
         waited {:.1} ms",
        list(&PHASE_NAMES, &p0, &p1),
        list(&crate::render::DRAW_PHASE_NAMES, &d0, &d1),
        if comp.is_empty() { "none".into() } else { comp.join(", ") },
        ds[0],
        ds[1],
        ds[2],
        ds[3],
        ds[4] as f64 / 1e6,
        ds[5] as f64 / 1e6
    ));
}

/// Every render pass straight to memory (sysmem), no GMEM tiles. macOS: on by default (2026-12-13): WindowServer's
/// frames are ~65 mostly full-screen passes with few draws each, where tile loads and stores cost more than they
/// save; docked, its GPU time per frame went from ~9 ms to ~4.3 ms (median, dragging a window).
/// /var/local/relish-nmb-gmem: tiled as freedreno chooses, as before. iOS: GMEM unless /var/local/relish-nmb-sysmem.
fn force_sysmem() -> bool {
    if cfg!(target_os = "macos") {
        !runtime_flag("gmem")
    } else {
        runtime_flag("sysmem")
    }
}

fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RELISH_NMB_TIMING").is_some())
}

/// replay's own steps (RELISH_NMB_TIMING): opening a render encoder (the gallium pass), binds, pipeline sets, draws,
/// the other render commands, ending the encoders, compute and blit encoders, and the command buffer's commit
const PHASE_NAMES: [&str; 8] = ["render pass", "binds", "pipelines", "draws", "other", "end encoding", "compute+blit", "commit"];
static PHASES: Mutex<[f64; 8]> = Mutex::new([0.0; 8]);

/// `since` is None while timing is off (a clock read is a kernel call on the phone)
fn phase(on: bool, i: usize, since: &mut Option<Instant>) {
    if let (true, Some(then)) = (on, *since) {
        let now = Instant::now();
        PHASES.lock().unwrap_or_else(|e| e.into_inner())[i] += now.duration_since(then).as_secs_f64() * 1e6;
        *since = Some(now);
    }
}

/// RELISH_NMB_TIMING=1: every 200 command buffers, the average time of each step from commit to the last completed
/// handler, in microseconds, on stderr
fn timing_note(steps: [f64; 6]) {
    static SUM: Mutex<([f64; 6], u32, Option<Instant>)> = Mutex::new(([0.0; 6], 0, None));
    let mut t = SUM.lock().unwrap_or_else(|e| e.into_inner());
    for (a, b) in t.0.iter_mut().zip(steps) {
        *a += b;
    }
    t.1 += 1;
    let start = *t.2.get_or_insert_with(Instant::now);
    if t.1 == 200 {
        let n = t.1 as f64;
        let a = t.0.map(|v| v / n);
        eprintln!(
            "relish-nmb timing (us, average of 200): replay {:.1}, commit end to completion thread {:.1}, fence wait {:.1}, \
             cache flush {:.1}, release under lock {:.1}, handlers {:.1}; commit to handlers done {:.1}; one per {:.1}",
            a[0], a[1], a[2], a[3], a[4], a[5], a[1..].iter().sum::<f64>() + a[0], start.elapsed().as_secs_f64() * 1e6 / n
        );
        let mut p = PHASES.lock().unwrap_or_else(|e| e.into_inner());
        let parts: Vec<String> = PHASE_NAMES.iter().zip(p.iter()).map(|(name, v)| format!("{name} {:.1}", v / n)).collect();
        eprintln!("relish-nmb timing (us, average of 200): replay = {}", parts.join(", "));
        *p = [0.0; 8];
        let mut d = crate::render::DRAW_PHASES.lock().unwrap_or_else(|e| e.into_inner());
        let parts: Vec<String> =
            crate::render::DRAW_PHASE_NAMES.iter().zip(d.iter()).map(|(name, v)| format!("{name} {:.1}", v / n)).collect();
        eprintln!("relish-nmb timing (us, average of 200): draws = {}", parts.join(", "));
        *d = [0.0; crate::render::NDP];
        *t = ([0.0; 6], 0, Some(Instant::now()));
    }
}

/// The kernel gets each command buffer's work as soon as it is committed, on a thread of its own, in commit order.
/// freedreno's drm layer holds a flushed batch until its fence is first waited on, and the completion thread waits
/// on one command buffer at a time, so a command buffer reached the kernel only once the one before it had finished on
/// the GPU and its handlers had run. Meanwhile another process (WindowServer) sampled the surface it draws into, its own
/// job already ahead in the ring: half-drawn layers, blocks of stale bins, and the display taking WindowServer's frame
/// before its drawing was queued (2026-12-13). /var/local/relish-nmb-lazy-submit: the old way (a diagnostic only).
fn submitter() -> &'static Mutex<std::sync::mpsc::Sender<InFlight>> {
    static TX: OnceLock<Mutex<std::sync::mpsc::Sender<InFlight>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<InFlight>();
        std::thread::Builder::new()
            .name("relish-nmb-submit".into())
            .spawn(move || {
                for job in rx {
                    if let (Some(w), false) = (job.words, job.presubmitted) {
                        if !runtime_flag("lazy-submit") {
                            // timeout 1 ns: freedreno's held submits up to this fence go to the kernel, then one poll.
                            // Not 0: fd_pipe_wait_timeout returns at once for 0 without flushing anything.
                            let t = Instant::now();
                            let _ = fence_wait_detached(w, 1);
                            wait_stat(5, t, "");
                        }
                    }
                    if completer().lock().unwrap_or_else(|e| e.into_inner()).send(job).is_err() {
                        note("the completion thread is gone");
                    }
                }
            })
            .expect("relish-nmb-submit thread");
        Mutex::new(tx)
    })
}

fn completer() -> &'static Mutex<std::sync::mpsc::Sender<InFlight>> {
    static TX: OnceLock<Mutex<std::sync::mpsc::Sender<InFlight>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<InFlight>();
        std::thread::Builder::new()
            .name("relish-nmb-completion".into())
            .spawn(move || {
                // 2026-12-19: this thread at the user-interactive QoS. A command buffer's completion (its handlers,
                // CoreAnimation's surface recycling, the waits on it) waited behind ordinary threads at the default QoS;
                // ios-redfin raising its GPU waiter thread the same way improved Control Center and Settings pacing
                // (docs/learnings/metal.md L4 there). /var/local/relish-nmb-completion-default-qos: as before (a test).
                if !runtime_flag("completion-default-qos") {
                    extern "C" {
                        fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                    }
                    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
                    let r = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
                    if r != 0 {
                        note(&format!("completion thread: user-interactive QoS refused ({r})"));
                    }
                }
                let mut adopted = false;
                for job in rx {
                    adopt_client_sched(&mut adopted);
                    let on = timing();
                    let now = || on.then(Instant::now);
                    let t_pick = now();
                    if debug() {
                        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
                        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
                        if last.is_none_or(|t| t.elapsed().as_secs() >= 10) {
                            *last = Some(Instant::now());
                            note(&crate::live::summary());
                        }
                    }
                    let t_gpu = debug_clock();
                    let signalled = job.words.is_none_or(|w| fence_wait_detached(w, u64::MAX));
                    if let Some((start, submitted, run)) = job.frame {
                        frame_times_record(start, submitted, Instant::now(), run);
                    }
                    let gpu_ms = ms_since(t_gpu);
                    // 334: submit to done, for the slow-GPU notes below
                    let gpu_wall = job.frame.map(|(_, submitted, _)| submitted.elapsed().as_secs_f64() * 1000.0);
                    if gpu_ms > 200.0 {
                        slow_note(&format!("GPU fence wait {gpu_ms:.0} ms ({} imported ranges)", job.ranges.len()));
                    }
                    let t_fence = now();
                    // the pages are still held (the command buffer below keeps them) until this is done
                    // /var/local/relish-nmb-no-complete-flush: a test (does the completion flush write stale CPU lines back?)
                    if !runtime_flag("no-complete-flush") {
                        for r in &job.ranges {
                            flush_stat(5, r.1);
                        }
                        flush_ranges(&job.ranges);
                        note_attachments_clean(&job.attachment_only);
                    }
                    // /var/local/relish-nmb-dump: the framebuffer-sized imported surfaces (1920x1080 BGRA, 8 MB) as the GPU
                    // left them, a quarter size (480x270, every 4th pixel and row), at most one per surface per 500 ms and
                    // 400 files, to /tmp/relish-dump-MSEC-ADDR.raw: a timeline of both framebuffers from the switch on
                    // (a test: what is in the frame's memory, and when it went wrong). Again: make the switch file again.
                    // Sizes: 8388608 (one 1920x1080 BGRA surface, page-rounded) and 33177600 (four of them, or one
                    // 3840x2160: read as 1920 wide, 4320 rows). Files: /tmp/relish-dump-MSEC-ADDR-480xROWS.raw.
                    let dumpable = |n: u64| n == 8388608 || n == 33177600;
                    if runtime_flag("dump") && job.ranges.iter().any(|r| dumpable(r.1)) {
                        static DUMPED: Mutex<(usize, Vec<(usize, Option<Instant>)>)> = Mutex::new((0, Vec::new()));
                        let mut d = DUMPED.lock().unwrap_or_else(|e| e.into_inner());
                        for &(p, n) in &job.ranges {
                            if !dumpable(n) || d.0 >= 400 {
                                continue;
                            }
                            let last = d.1.iter().position(|e| e.0 == p);
                            if let Some(i) = last {
                                if d.1[i].1.is_some_and(|t| t.elapsed().as_millis() < 500) {
                                    continue;
                                }
                                d.1[i].1 = Some(Instant::now());
                            } else {
                                d.1.push((p, Some(Instant::now())));
                            }
                            d.0 += 1;
                            let rows: usize = if n == 33177600 { 4320 } else { 1080 };
                            let src = unsafe { std::slice::from_raw_parts(p as *const u8, rows * 7680) };
                            let mut out = Vec::with_capacity(480 * (rows / 4) * 4);
                            for y in (0..rows).step_by(4) {
                                for x in (0..1920).step_by(4) {
                                    let o = y * 7680 + x * 4;
                                    out.extend_from_slice(&src[o..o + 4]);
                                }
                            }
                            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
                            let ms = (t.as_secs() % 86400) * 1000 + t.subsec_millis() as u64;
                            let path = format!("/tmp/relish-dump-{ms:08}-{p:x}-480x{}.raw", rows / 4);
                            match std::fs::write(&path, &out) {
                                Ok(()) => note(&format!("dump: {path}")),
                                Err(e) => note(&format!("dump: {path}: {e}")),
                            }
                        }
                    }
                    let t_flush = now();
                    {
                        let _g = big_patient();
                        let held = hold_sampled().then(Instant::now);
                        let (mut cb, recorded) = job.cb.0;
                        if let Some(g) = gpu_wall.filter(|g| *g > 40.0) {
                            note_slow_gpu(g, &recorded);
                        }
                        if !signalled {
                            cb.set_error("the GPU did not finish (fence wait failed)".into());
                        }
                        let error = cb.error().map(str::to_string);
                        if let Some(e) = &error {
                            note_refusal(&format!("command buffer failed: {e}"));
                            // every failure, with its time (note_refusal says each reason once): a frame not drawn
                            slow_note(&format!("command buffer failed: {e}"));
                        }
                        glass_after(&recorded);
                        if let Some(c) = job.capture.0 {
                            capture_write(c);
                        }
                        // /var/local/relish-nmb-dump naming sizes ("1920x128 1920x30"): those render targets too
                        if runtime_flag("dump") {
                            dump_targets(&recorded);
                        }
                        for c in job.checks {
                            gmem_check_compare(c.0);
                        }
                        nan_check_compare(job.nans.into_iter().map(|n| n.0).collect());
                        // shadow textures the command buffer may have written: their texels back to the buffers' rows
                        for t in &job.shadows.0 {
                            t.shadow_download();
                        }
                        drop(job.shadows);
                        for m in &job.mirrors.0 {
                            m.mirror_out();
                        }
                        drop(job.mirrors);
                        if crate::flags::CHEAP {
                            for r in recorded {
                                if let Recorded::Render(_, cmds) = r {
                                    keep_cmds(cmds);
                                }
                            }
                        } else {
                            drop(recorded);
                        }
                        drop(cb);
                        let mut st = job.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        *st = (if error.is_some() { 5 } else { 4 }, error);
                        job.shared.done.notify_all();
                        drop(st);
                        sweep_all();
                        if let Some(held) = held {
                            hold_stat("completion thread", held);
                        }
                    }
                    let t_release = now();
                    for (event, value) in &job.signals {
                        event.set(*value);
                    }
                    run_later();
                    let t_handlers = Instant::now();
                    let any_handlers = !job.completed.is_empty();
                    for (f, ctx) in job.completed {
                        unsafe { f(ctx as *mut c_void) };
                    }
                    if any_handlers {
                        wait_stat(7, t_handlers, "");
                    }
                    if let Some((start, _, _)) = job.frame {
                        wait_stat(6, start, "");
                    }
                    if let (Some((t_commit, t_replayed)), Some(t_pick), Some(t_fence), Some(t_flush), Some(t_release)) =
                        (job.times, t_pick, t_fence, t_flush, t_release)
                    {
                        let us = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1e6;
                        timing_note([
                            us(t_commit, t_replayed),
                            us(t_replayed, t_pick),
                            us(t_pick, t_fence),
                            us(t_fence, t_flush),
                            us(t_flush, t_release),
                            us(t_release, Instant::now()),
                        ]);
                    }
                }
            })
            .expect("the completion thread");
        Mutex::new(tx)
    })
}

// ---- device -----------------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn nmb_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_last_warning(out: *mut c_char, size: usize) -> usize {
    copy_out("", out, size)
}

#[no_mangle]
pub extern "C" fn nmb_runtime_build() -> *const c_char {
    c"relish-metal (gallium freedreno)".as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_open(_loader: *const c_char, _cache: *const c_char) -> *mut NmbDevice {
    entry(std::ptr::null_mut(), || Ok(boxed(NmbDevice { dev: Device::system_default()? })))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_release(d: *mut NmbDevice) {
    unsafe { release(d) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_name(d: *const NmbDevice, out: *mut c_char, size: usize) -> usize {
    entry(0, || Ok(copy_out(&unsafe { obj(d, "device") }?.dev.name(), out, size)))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_vendor_name(_d: *const NmbDevice, out: *mut c_char, size: usize) -> usize {
    copy_out("Qualcomm", out, size)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_max_buffer_length(_d: *const NmbDevice) -> u64 {
    256 << 20 // the kernel's largest BO (NativeAdrenoAbiMaxBoBytesShift)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_max_threads_per_threadgroup(_d: *const NmbDevice, out: *mut u64) -> bool {
    if out.is_null() {
        return false;
    }
    unsafe { std::ptr::copy_nonoverlapping([1024u64, 1024, 1024].as_ptr(), out, 3) };
    true
}

/// Linear rows the a6xx samples and renders: 64-byte aligned for 1-4 byte texels, 128 for 8, 256 for 16.
#[no_mangle]
pub unsafe extern "C" fn nmb_device_linear_bytes_per_row(_d: *const NmbDevice, format: u64, width: u64) -> u64 {
    let bpp = unsafe { ffi::rg_format_bytes(format as u32) } as u64;
    if bpp == 0 {
        set_error(format!("pixel format {format} is not supported yet"));
        return 0;
    }
    let align = match bpp {
        8 => 128,
        16 => 256,
        _ => 64,
    };
    (bpp * width).div_ceil(align) * align
}

// ---- buffers ----------------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_new(d: *mut NmbDevice, length: u64, _options: u64, bytes: *const c_void) -> *mut NmbBuffer {
    // 385: polite: memory and an unsynchronized map, nothing of the pass being replayed; Core Animation (image uploads) and
    // Minecraft (82 ms) waited here for the whole encoder
    entry_polite(std::ptr::null_mut(), || {
        let buf = unsafe { obj(d, "device") }?.dev.new_buffer(length)?;
        if !bytes.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(bytes as *const u8, buf.contents(), length as usize) };
        }
        Ok(boxed(NmbBuffer { buf, dealloc: None }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_new_no_copy(d: *mut NmbDevice, pointer: *mut c_void, length: u64, _options: u64) -> *mut NmbBuffer {
    entry_polite(std::ptr::null_mut(), || {
        let buf = unsafe { obj(d, "device")?.dev.new_buffer_no_copy(pointer as *mut u8, length)? };
        if debug() {
            dlog!("no-copy buffer {pointer:p} +{length}");
        }
        Ok(boxed(NmbBuffer { buf, dealloc: None }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_new_no_copy_releasing(
    d: *mut NmbDevice,
    pointer: *mut c_void,
    length: u64,
    _options: u64,
    release: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, u64)>,
    context: *mut c_void,
) -> *mut NmbBuffer {
    entry_polite(std::ptr::null_mut(), || {
        let buf = unsafe { obj(d, "device")?.dev.new_buffer_no_copy(pointer as *mut u8, length)? };
        let dealloc = release.map(|f| (f, context as usize, pointer as usize, length));
        if debug() {
            dlog!("no-copy buffer {pointer:p} +{length} (with a deallocator)");
        }
        Ok(boxed(NmbBuffer { buf, dealloc }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_release(b: *mut NmbBuffer) {
    if !b.is_null() {
        entry((), || {
            let p = unsafe { &*b }.buf.contents() as usize;
            ALIASABLE.lock().unwrap_or_else(|e| e.into_inner()).retain(|a| *a != p);
            drop(unsafe { Box::from_raw(b) });
            sweep_all();
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_contents(b: *const NmbBuffer) -> *mut c_void {
    unsafe { b.as_ref() }.map_or(std::ptr::null_mut(), |b| b.buf.contents() as *mut c_void)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_length(b: *const NmbBuffer) -> u64 {
    unsafe { b.as_ref() }.map_or(0, |b| b.buf.length())
}

/// Nothing is discarded yet (no purgeable memory), so a hold has nothing to stop.
#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_hold(_b: *const NmbBuffer) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_unhold(_b: *const NmbBuffer) {}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_hold(_t: *const NmbTexture) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_unhold(_t: *const NmbTexture) {}

// ---- textures ---------------------------------------------------------------------------------------------------

#[repr(C)]
pub struct NmbTextureDescriptor {
    ty: u64,
    format: u64,
    width: u64,
    height: u64,
    depth: u64,
    levels: u64,
    samples: u64,
    array_length: u64,
    usage: u64,
    options: u64,
    rotation: u64,
    framebuffer_only: u64,
    is_drawable: u64,
    swizzle: u64,
    allow_gpu_optimized_contents: u64,
}

fn texture_desc(d: &NmbTextureDescriptor) -> Result<TextureDescriptor> {
    // MTLTextureType: 0 1D, 1 1DArray, 2 2D, 3 2DArray, 4 2DMultisample, 7 3D. A 1D texture is a 2D one of height 1:
    // the a6xx has no 1D images and ir3 samples a 1D texture as 2D at y 0.5 (Core Animation's lookup tables; replayd,
    // com.apple.dock.extra, 2026-12-12: "texture type 0 is not supported yet")
    let texture_type = match d.ty {
        0 | 2 => TextureType::D2,
        1 | 3 => TextureType::D2Array,
        4 => TextureType::D2Multisample,
        5 => TextureType::Cube,
        6 => TextureType::CubeArray,
        7 => TextureType::D3,
        8 => TextureType::D2MultisampleArray,
        t => return Err(format!("texture type {t} is not supported yet").into()),
    };
    Ok(TextureDescriptor {
        texture_type,
        pixel_format: d.format as u32,
        width: d.width.max(1) as u32,
        height: d.height.max(1) as u32,
        depth: d.depth.max(1) as u32,
        array_length: d.array_length.max(1) as u32,
        mipmap_level_count: d.levels.max(1) as u32,
        usage: (d.usage & 7) as u32,
        sample_count: d.samples.max(1) as u32,
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new(d: *mut NmbDevice, desc: *const NmbTextureDescriptor) -> *mut NmbTexture {
    entry_polite(std::ptr::null_mut(), || {
        let raw_desc = unsafe { obj(desc, "descriptor") }?;
        let desc = texture_desc(raw_desc)?;
        let tex = unsafe { obj(d, "device") }?.dev.new_texture(&desc)?;
        if debug() {
            dlog!("texture {:#x}: {:?} format {} {}x{} usage {}", tex.id(), desc.texture_type, desc.pixel_format,
                      desc.width, desc.height, desc.usage);
        }
        Ok(boxed(NmbTexture { tex: swizzled(tex, raw_desc) }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new_on_buffer(
    b: *mut NmbBuffer,
    desc: *const NmbTextureDescriptor,
    offset: u64,
    bytes_per_row: u64,
    _iosurface: bool,
) -> *mut NmbTexture {
    entry(std::ptr::null_mut(), || {
        let raw_desc = unsafe { obj(desc, "descriptor") }?;
        let desc = texture_desc(raw_desc)?;
        let buf = &unsafe { obj(b, "buffer") }?.buf;
        let tex = buf.new_texture(&desc, offset, bytes_per_row as u32)?;
        if debug() {
            dlog!("texture {:#x} on buffer {:p}+{offset} rows {bytes_per_row}: format {} {}x{} usage {}", tex.id(),
                      buf.contents(), desc.pixel_format, desc.width, desc.height, desc.usage);
        }
        Ok(boxed(NmbTexture { tex: swizzled(tex, raw_desc) }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_release(t: *mut NmbTexture) {
    if !t.is_null() {
        // 389: a texture of its own memory given up without the driver lock (5,000-11,000 a 10 s in backboardd, waiting
        // up to 10 ms behind a replay); the replay thread ends it if this was the last handle
        if replay_thread_on() && unsafe { &*t }.tex.stands_alone() {
            give_up(unsafe { Box::from_raw(t) }.tex);
            end_textures_soon();
            return;
        }
        entry((), || {
            drop(unsafe { Box::from_raw(t) });
            sweep_all();
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_describe(t: *const NmbTexture, out: *mut NmbTextureDescriptor) {
    let (Some(t), Some(out)) = (unsafe { t.as_ref() }, unsafe { out.as_mut() }) else { return };
    let d = t.tex.descriptor();
    *out = NmbTextureDescriptor {
        ty: match d.texture_type {
            TextureType::D2 => 2,
            TextureType::D2Array => 3,
            TextureType::D2Multisample => 4,
            TextureType::D3 => 7,
            TextureType::D2MultisampleArray => 8,
            TextureType::Cube => 5,
            TextureType::CubeArray => 6,
        },
        format: d.pixel_format as u64,
        width: d.width as u64,
        height: d.height as u64,
        depth: d.depth as u64,
        levels: d.mipmap_level_count as u64,
        samples: d.sample_count as u64,
        array_length: d.array_length as u64,
        usage: d.usage as u64,
        options: 0,
        rotation: 0,
        framebuffer_only: 0,
        is_drawable: 0,
        swizzle: 0,
        allow_gpu_optimized_contents: 1,
    };
}

fn region(r: *const u64) -> Result<Region> {
    let r = unsafe { std::slice::from_raw_parts(r.as_ref().ok_or("region is null")?, 6) };
    Ok(Region { origin: [r[0] as u32, r[1] as u32, r[2] as u32], size: [r[3] as u32, r[4] as u32, r[5] as u32] })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_replace(
    t: *mut NmbTexture,
    r: *const u64,
    level: u64,
    slice: u64,
    bytes: *const c_void,
    bytes_per_row: u64,
    bytes_per_image: u64,
    length: u64,
) -> bool {
    entry(false, || {
        let data = unsafe { std::slice::from_raw_parts(bytes as *const u8, length as usize) };
        unsafe { obj(t, "texture") }?.tex.replace_region(region(r)?, level as u32, slice as u32, data, bytes_per_row as u32, bytes_per_image as u32)?;
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_get_bytes(
    t: *const NmbTexture,
    bytes: *mut c_void,
    bytes_per_row: u64,
    bytes_per_image: u64,
    length: u64,
    r: *const u64,
    level: u64,
    slice: u64,
) -> bool {
    entry(false, || {
        let data = unsafe { std::slice::from_raw_parts_mut(bytes as *mut u8, length as usize) };
        let tex = &unsafe { obj(t, "texture") }?.tex;
        tex.get_bytes(data, bytes_per_row as u32, bytes_per_image as u32, region(r)?, level as u32, slice as u32)?;
        glass_read_note("getBytes", tex, data);
        Ok(true)
    })
}

// ---- libraries and functions -----------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_library_new(d: *mut NmbDevice, bytes: *const c_void, length: usize, _air: bool) -> *mut NmbLibrary {
    entry(std::ptr::null_mut(), || {
        if bytes.is_null() || length == 0 {
            return Err("a library of no bytes".into());
        }
        let data = unsafe { std::slice::from_raw_parts(bytes as *const u8, length) };
        let mut lib = unsafe { obj(d, "device") }?.dev.new_library_with_data(data)?;
        // /var/local/relish-nmb-dump-libs: each library to /tmp/relish-lib-HASH.metallib once, with its function names
        // in the log (for relish-offline on a function that comes out wrong; local files only)
        if runtime_flag("dump-libs") {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            data.hash(&mut h);
            lib.tag = h.finish();
            let path = format!("/tmp/relish-lib-{:016x}.metallib", lib.tag);
            if !std::path::Path::new(&path).exists() {
                let _ = std::fs::write(&path, data);
                let names: Vec<String> = lib.function_list().into_iter().map(|(n, _)| n).take(80).collect();
                note(&format!("library {path}: {length} bytes, functions {}", names.join(" ")));
            }
        }
        Ok(boxed(NmbLibrary { lib }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_library_release(l: *mut NmbLibrary) {
    unsafe { release(l) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_library_function_count(l: *const NmbLibrary) -> u32 {
    entry(0, || Ok(unsafe { obj(l, "library") }?.lib.function_list().len() as u32))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_library_function_name(l: *const NmbLibrary, index: u32, out: *mut c_char, size: usize) -> usize {
    entry(0, || {
        let list = unsafe { obj(l, "library") }?.lib.function_list();
        let (name, _) = list.get(index as usize).ok_or("no function at that index")?;
        Ok(copy_out(name, out, size))
    })
}

fn function(lib: &Library, name: *const c_char, constants: FunctionConstantValues) -> Result<NmbFunction> {
    let name = unsafe { CStr::from_ptr(name.as_ref().ok_or("function name is null")?) }.to_str()?.to_string();
    let stage = lib.function_list().into_iter().find(|(n, _)| *n == name).map(|(_, s)| s).ok_or_else(|| format!("no function {name}"))?;
    let desc = lib.function_descriptor(&name, constants)?;
    Ok(NmbFunction { lib: lib.clone(), name, alias: None, stage, desc })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_new(l: *mut NmbLibrary, name: *const c_char) -> *mut NmbFunction {
    entry(std::ptr::null_mut(), || Ok(boxed(function(&unsafe { obj(l, "library") }?.lib, name, FunctionConstantValues::default())?)))
}

#[repr(C)]
pub struct NmbConstant {
    ty: u64,
    index: u64,
    name: *const c_char,
    bytes: *const c_void,
    length: u64,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_new_specialized(
    l: *mut NmbLibrary,
    name: *const c_char,
    constants: *const NmbConstant,
    count: u32,
) -> *mut NmbFunction {
    entry(std::ptr::null_mut(), || {
        let mut values = FunctionConstantValues::default();
        let list = if count == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(constants, count as usize) } };
        for c in list {
            let bytes = unsafe { std::slice::from_raw_parts(c.bytes as *const u8, c.length as usize) }.to_vec();
            let v = FunctionConstantValue::new(c.ty as u32, bytes);
            values = if c.name.is_null() {
                values.with_index(c.index as u32, v)
            } else {
                values.with_name(unsafe { CStr::from_ptr(c.name) }.to_str()?, v)
            };
        }
        Ok(boxed(function(&unsafe { obj(l, "library") }?.lib, name, values)?))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_release(f: *mut NmbFunction) {
    unsafe { release(f) }
}

/// MTLFunctionType: 1 vertex, 2 fragment, 3 kernel, 5 visible, 7 mesh, 8 object; 4 for a Core Image kernel library's
/// extern function, as Metal answers it (no SDK enumerator)
#[no_mangle]
pub unsafe extern "C" fn nmb_function_type(f: *const NmbFunction) -> u64 {
    match unsafe { f.as_ref() }.map(|f| f.stage) {
        Some(FunctionStage::Vertex) => 1,
        Some(FunctionStage::Fragment) => 2,
        Some(FunctionStage::Kernel) => 3,
        Some(FunctionStage::Visible) => 5,
        Some(FunctionStage::Extern) => 4,
        Some(FunctionStage::Mesh) => 7,
        Some(FunctionStage::Object) => 8,
        _ => 0,
    }
}

// ---- pipelines and states ----------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_new(d: *mut NmbDevice, f: *mut NmbFunction) -> *mut NmbComputePipeline {
    let ready = kernel_ready(d, || Ok(unsafe { obj(f, "function") }?.desc.clone()));
    entry(std::ptr::null_mut(), || {
        let func = unsafe { obj(f, "function") }?;
        let pso = unsafe { obj(d, "device") }?.dev.new_compute_pipeline_state_ready(ready)?;
        note_compute_pipeline(&pso, func.alias.as_deref().unwrap_or(&func.name));
        capture_note_compute(pso.id(), func, Vec::new());
        Ok(boxed(NmbComputePipeline { pso }))
    })
}

/// 391: a compute pipeline's kernel translated and compiled without the driver lock held (as prewarm_render_pipeline): the
/// description is read under it, briefly.
fn kernel_ready(d: *mut NmbDevice, desc: impl FnOnce() -> Result<FunctionDescriptor>) -> Result<crate::KernelReady> {
    let (dev, desc) = {
        let _g = big();
        catch_unwind(AssertUnwindSafe(|| -> Result<_> { Ok((unsafe { obj(d, "device") }?.dev.raw_device(), desc()?)) })).unwrap_or_else(|_| Err("a panic reading the kernel's description".into()))?
    };
    catch_unwind(AssertUnwindSafe(|| crate::KernelReady::new(dev, &desc))).unwrap_or_else(|_| Err("a panic translating the kernel".into()))
}

/// A compute pipeline descriptor's function with its linked ones.
fn compute_function(desc: &NmbComputePipelineDescriptor) -> Result<FunctionDescriptor> {
    let mut fdesc = unsafe { obj(desc.function, "function") }?.desc.clone();
    if desc.linked_count != 0 || desc.private_linked_count != 0 {
        fdesc.linked = linked_functions(desc.linked, desc.linked_count, desc.private_linked, desc.private_linked_count)?;
    }
    Ok(fdesc)
}

#[repr(C)]
pub struct NmbPipelineOptions {
    flags: u64,
    archives: *const *mut c_void,
    archive_count: usize,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_new_with_options(
    d: *mut NmbDevice,
    f: *mut NmbFunction,
    _options: *const NmbPipelineOptions,
) -> *mut NmbComputePipeline {
    unsafe { nmb_compute_pipeline_new(d, f) }
}

#[repr(C)]
pub struct NmbComputePipelineDescriptor {
    function: *mut NmbFunction,
    max_threads: u64,
    multiple_of_execution_width: u64,
    indirect: u64,
    max_call_stack_depth: u64,
    adding_binary_functions: u64,
    mutability: [u64; 31],
    linked: *const *mut NmbFunction,
    linked_count: u64,
    private_linked: *const *mut NmbFunction,
    private_linked_count: u64,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_new_with_descriptor(
    d: *mut NmbDevice,
    desc: *const NmbComputePipelineDescriptor,
    _options: *const NmbPipelineOptions,
) -> *mut NmbComputePipeline {
    let ready = kernel_ready(d, || compute_function(unsafe { obj(desc, "descriptor") }?));
    entry(std::ptr::null_mut(), || {
        let desc = unsafe { obj(desc, "descriptor") }?;
        let func = unsafe { obj(desc.function, "function") }?;
        let fname = func.alias.clone().unwrap_or_else(|| func.name.clone());
        let pso = unsafe { obj(d, "device") }?.dev.new_compute_pipeline_state_ready(ready)?;
        note_compute_pipeline(&pso, &fname);
        if debug() {
            let linked = [
                linked_json(desc.linked, desc.linked_count, false),
                linked_json(desc.private_linked, desc.private_linked_count, true),
            ]
            .concat();
            capture_note_compute(pso.id(), func, linked);
        }
        Ok(boxed(NmbComputePipeline { pso }))
    })
}

/// A compute pipeline's description for a capture (debug on): its function's library file, name, specializedName,
/// constants and linked functions; relish-replay dispatches it again (2026-12-13).
fn capture_note_compute(id: u64, f: &NmbFunction, linked: Vec<String>) {
    if !debug() {
        return;
    }
    let lib = if f.lib.tag != 0 { jstr(&format!("relish-lib-{:016x}.metallib", f.lib.tag)) } else { "null".into() };
    let json = format!(
        "{{\"kind\":\"compute\",\"library\":{lib},\"function\":{},\"specialized_name\":{},\"constants\":{},\"linked\":[{}]}}",
        jstr(&f.name),
        f.alias.as_deref().map_or("null".into(), jstr),
        constants_json(&f.desc),
        linked.join(",")
    );
    let name = f.alias.clone().unwrap_or_else(|| f.name.clone());
    let mut m = CAP_PIPES.lock().unwrap_or_else(|e| e.into_inner());
    m.get_or_insert_with(HashMap::new).insert(id, (name, json));
}

/// Debug only: a compute pipeline's function, by the pipeline's id, for the dispatch lines.
static COMPUTE_NAMES: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);
fn note_compute_pipeline(pso: &ComputePipelineState, name: &str) {
    if !debug() {
        return;
    }
    dlog!("compute pipeline {:#x} {name}", pso.id());
    COMPUTE_NAMES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(pso.id(), name.to_string());
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_release(p: *mut NmbComputePipeline) {
    unsafe { release(p) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_max_threads(_p: *const NmbComputePipeline) -> u64 {
    1024
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_execution_width(_p: *const NmbComputePipeline) -> u64 {
    64
}

#[repr(C)]
pub struct NmbColorAttachment {
    format: u64,
    write_mask: u64,
    blending: u64,
    source_rgb: u64,
    destination_rgb: u64,
    rgb_operation: u64,
    source_alpha: u64,
    destination_alpha: u64,
    alpha_operation: u64,
}
#[repr(C)]
pub struct NmbVertexAttribute {
    format: u64,
    offset: u64,
    buffer: u64,
}
#[repr(C)]
pub struct NmbVertexLayout {
    stride: u64,
    step_function: u64,
    step_rate: u64,
}
#[repr(C)]
pub struct NmbTessellation {
    tessellates: u64,
    max_factor: u64,
    partition_mode: u64,
    factor_format: u64,
    factor_step_function: u64,
    output_winding: u64,
    control_point_index_type: u64,
    factor_scale_enabled: u64,
}
#[repr(C)]
pub struct NmbRenderPipelineDescriptor {
    vertex: *mut NmbFunction,
    fragment: *mut NmbFunction,
    colors: [NmbColorAttachment; 8],
    depth_format: u64,
    stencil_format: u64,
    samples: u64,
    topology: u64,
    rasterization: u64,
    vertex_inputs: u64,
    attributes: [NmbVertexAttribute; 31],
    layouts: [NmbVertexLayout; 31],
    tessellation: NmbTessellation,
    vertex_linked: *const *mut NmbFunction,
    vertex_linked_count: u64,
    vertex_private_linked: *const *mut NmbFunction,
    vertex_private_linked_count: u64,
    fragment_linked: *const *mut NmbFunction,
    fragment_linked_count: u64,
    fragment_private_linked: *const *mut NmbFunction,
    fragment_private_linked_count: u64,
}

/// A stage's MTLLinkedFunctions: each `functions` and `privateFunctions` entry with its own constant values and its
/// specializedName, which is the symbol the calling shader names (Core Image's "custom_fn": com.apple.dock.extra's Apps grid,
/// 2026-12-13).
fn linked_functions(
    functions: *const *mut NmbFunction,
    count: u64,
    private: *const *mut NmbFunction,
    private_count: u64,
) -> Result<Vec<crate::airlib::LinkedFunction>> {
    let mut out = Vec::new();
    for (p, n) in [(functions, count), (private, private_count)] {
        for i in 0..n {
            let f = unsafe { obj(*p.add(i as usize), "linked function") }?;
            out.push(crate::airlib::LinkedFunction { function: f.desc.function.clone(), constants: f.desc.constants.clone(), specialized_name: f.alias.clone() });
        }
    }
    Ok(out)
}

/// 333, 384: a render pipeline's shaders made ready without the driver lock held: the descriptor is read under the lock
/// (briefly), the shaders are built without it (libraries and functions are shared, immutable, Arc'd). Failures are left for render_pipeline to report.
fn prewarm_render_pipeline(d: *mut NmbDevice, desc: *const NmbRenderPipelineDescriptor) {
    let job = {
        let _g = big();
        catch_unwind(AssertUnwindSafe(|| -> Option<_> {
            let (dev, vf, rd) = render_rd(d, desc).ok()?;
            dev.render_job(&vf.lib, &rd).ok()
        }))
        .ok()
        .flatten()
    };
    if let Some(job) = job {
        let _ = catch_unwind(AssertUnwindSafe(|| job.run()));
    }
}

/// The device, the vertex function and relish's description of a render pipeline descriptor.
fn render_rd<'a>(d: *mut NmbDevice, desc: *const NmbRenderPipelineDescriptor) -> Result<(&'a Device, &'a NmbFunction, RenderPipelineDescriptor)> {
    let dev = &unsafe { obj(d, "device") }?.dev;
    let (vf, rd) = render_rd_parts(desc)?;
    Ok((dev, vf, rd))
}

/// 358: the vertex function and relish's description of a render pipeline descriptor (render_rd without the device)
fn render_rd_parts<'a>(desc: *const NmbRenderPipelineDescriptor) -> Result<(&'a NmbFunction, RenderPipelineDescriptor)> {
    let n = unsafe { obj(desc, "descriptor") }?;
    if n.tessellation.tessellates != 0 && !crate::flags::TESS {
        return Err("tessellation is not supported yet".into());
    }
    // linked functions (MTLLinkedFunctions): linked and inlined (com.apple.dock.extra uses them)
    let vf = unsafe { obj(n.vertex, "vertex function") }?;
    let mut vdesc = vf.desc.clone();
    if n.vertex_linked_count + n.vertex_private_linked_count != 0 {
        vdesc.linked = linked_functions(n.vertex_linked, n.vertex_linked_count, n.vertex_private_linked, n.vertex_private_linked_count)?;
    }
    let mut rd = RenderPipelineDescriptor { vertex: Some(vdesc), vertex_function: vf.name.clone(), ..Default::default() };
    if let Some(ff) = unsafe { n.fragment.as_ref() } {
        let mut fdesc = ff.desc.clone();
        if n.fragment_linked_count + n.fragment_private_linked_count != 0 {
            fdesc.linked = linked_functions(n.fragment_linked, n.fragment_linked_count, n.fragment_private_linked, n.fragment_private_linked_count)?;
        }
        rd.fragment = Some(fdesc);
        rd.fragment_function = Some(ff.name.clone());
    }
    for (i, c) in n.colors.iter().enumerate() {
        if c.format == 0 {
            continue;
        }
        rd.color_formats[i] = Some(c.format as u32);
        rd.write_mask[i] = Some(c.write_mask as u32);
        if c.blending != 0 {
            rd.blend[i] = Some(Blend {
                source_rgb: c.source_rgb as u32,
                destination_rgb: c.destination_rgb as u32,
                rgb_operation: c.rgb_operation as u32,
                source_alpha: c.source_alpha as u32,
                destination_alpha: c.destination_alpha as u32,
                alpha_operation: c.alpha_operation as u32,
            });
        }
    }
    rd.depth_format = (n.depth_format != 0).then_some(n.depth_format as u32);
    rd.stencil_format = (n.stencil_format != 0).then_some(n.stencil_format as u32);
    rd.sample_count = n.samples.max(1) as u32;
    rd.no_raster = n.rasterization == 0;
    if n.tessellation.tessellates != 0 {
        // 416. MTLWinding: 0 clockwise. MTLTessellationControlPointIndexType: none, UInt16, UInt32
        let t = &n.tessellation;
        rd.tess = Some(crate::ffi::rg_air_tess {
            partition: t.partition_mode as u32,
            ccw: t.output_winding as u32,
            index_size: [0, 2, 4][(t.control_point_index_type as usize).min(2)],
            factor_step: t.factor_step_function as u32,
            scaled: (t.factor_scale_enabled != 0) as u32,
            max_factor: (t.max_factor.clamp(1, 64) as f32).to_bits(),
            ..Default::default()
        });
    }
    if n.vertex_inputs != 0 {
        let mut vd = VertexDescriptor::default();
        let mut used = [false; 31];
        for (i, a) in n.attributes.iter().enumerate() {
            if a.format == 0 {
                continue; // MTLVertexFormatInvalid: no attribute there
            }
            vd.attributes.push(VertexAttribute { index: i as u32, format: a.format as u32, offset: a.offset as u32, buffer_index: a.buffer as u32 });
            if let Some(u) = used.get_mut(a.buffer as usize) {
                *u = true;
            }
        }
        for (i, l) in n.layouts.iter().enumerate() {
            if used[i] {
                vd.layouts.push(VertexLayout {
                    buffer_index: i as u32,
                    stride: l.stride as u32,
                    step_function: l.step_function as u32,
                    step_rate: l.step_rate.max(1) as u32,
                });
            }
        }
        rd.vertex_descriptor = Some(vd);
    }
    Ok((vf, rd))
}

fn render_pipeline(d: *mut NmbDevice, desc: *const NmbRenderPipelineDescriptor) -> Result<*mut NmbRenderPipeline> {
    let (dev, vf, rd) = render_rd(d, desc)?;
    let n = unsafe { obj(desc, "descriptor") }?;
    let t_pso = debug_clock();
    let pso = dev.new_render_pipeline_state(&vf.lib, &rd);
    let pso_ms = ms_since(t_pso);
    if let Ok(p) = &pso {
        let fname = |f: &NmbFunction| f.alias.clone().unwrap_or_else(|| f.name.clone());
        let name = format!("{} / {}", fname(vf), unsafe { n.fragment.as_ref() }.map_or("-".to_string(), fname));
        RENDER_NAMES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(p.id(), name);
    }
    if debug() {
        if let Ok(p) = &pso {
            capture_note_pipeline(p.id(), n, vf, unsafe { n.fragment.as_ref() });
        }
    }
    if debug() {
        let fname = |f: &NmbFunction| f.alias.clone().unwrap_or_else(|| f.name.clone());
        dlog!(
            "render pipeline {:#x} {} / {}: colors {:?} depth {:?} samples {}: {} ({pso_ms:.0} ms)",
            pso.as_ref().map_or(0, |p| p.id()),
            fname(vf),
            unsafe { n.fragment.as_ref() }.map_or("-".to_string(), fname),
            rd.color_formats.iter().flatten().collect::<Vec<_>>(),
            rd.depth_format,
            rd.sample_count,
            match &pso { Ok(_) => "ok".to_string(), Err(e) => e.to_string() }
        );
    }
    Ok(boxed(NmbRenderPipeline { pso: pso? }))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_pipeline_new(d: *mut NmbDevice, desc: *const NmbRenderPipelineDescriptor) -> *mut NmbRenderPipeline {
    counted_render_pipeline(d, desc)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_pipeline_new_with_options(
    d: *mut NmbDevice,
    desc: *const NmbRenderPipelineDescriptor,
    _options: *const NmbPipelineOptions,
) -> *mut NmbRenderPipeline {
    counted_render_pipeline(d, desc)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_pipeline_release(p: *mut NmbRenderPipeline) {
    unsafe { release(p) }
}

#[repr(C)]
pub struct NmbSamplerDescriptor {
    min_filter: u64,
    mag_filter: u64,
    mip_filter: u64,
    s_address: u64,
    t_address: u64,
    r_address: u64,
    border_color: u64,
    normalized: u64,
    max_anisotropy: u64,
    compare: u64,
    lod_average: u64,
    lod_min: f32,
    lod_max: f32,
}

#[no_mangle]
pub unsafe extern "C" fn nmb_sampler_new(d: *mut NmbDevice, desc: *const NmbSamplerDescriptor) -> *mut NmbSampler {
    entry(std::ptr::null_mut(), || {
        let n = unsafe { obj(desc, "descriptor") }?;
        let s = SamplerDescriptor {
            min_filter: n.min_filter as u32,
            mag_filter: n.mag_filter as u32,
            mip_filter: n.mip_filter as u32,
            address: [n.s_address as u32, n.t_address as u32, n.r_address as u32],
            border_color: n.border_color as u32,
            normalized_coordinates: n.normalized != 0,
            max_anisotropy: n.max_anisotropy.max(1) as u32,
            compare_function: n.compare as u32,
            lod_min_clamp: n.lod_min,
            lod_max_clamp: n.lod_max,
        };
        if !s.is_valid() {
            return Err(format!("a sampler descriptor with a value Metal does not have: {s:?}").into());
        }
        let smp = unsafe { obj(d, "device") }?.dev.new_sampler_state(s);
        if debug() {
            capture_note_sampler(smp.id(), n);
        }
        Ok(boxed(NmbSampler { smp }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_sampler_release(s: *mut NmbSampler) {
    unsafe { release(s) }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NmbStencil {
    compare: u64,
    failure: u64,
    depth_failure: u64,
    pass: u64,
    read_mask: u64,
    write_mask: u64,
}
#[repr(C)]
pub struct NmbDepthStencilDescriptor {
    compare: u64,
    write: u64,
    front: NmbStencil,
    back: NmbStencil,
}

fn stencil(s: &NmbStencil) -> Option<StencilDescriptor> {
    // Metal's default stencil descriptor (always, keep, keep, keep): no stencil test
    if s.compare == 7 && s.failure == 0 && s.depth_failure == 0 && s.pass == 0 {
        return None;
    }
    Some(StencilDescriptor {
        compare: s.compare as u32,
        stencil_failure: s.failure as u32,
        depth_failure: s.depth_failure as u32,
        depth_stencil_pass: s.pass as u32,
        read_mask: s.read_mask as u32,
        write_mask: s.write_mask as u32,
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_depth_stencil_new(d: *mut NmbDevice, desc: *const NmbDepthStencilDescriptor) -> *mut NmbDepthStencil {
    entry(std::ptr::null_mut(), || {
        let n = unsafe { obj(desc, "descriptor") }?;
        let (front, back) = (stencil(&n.front), stencil(&n.back));
        let off = n.compare == 7 && n.write == 0 && front.is_none() && back.is_none();
        let dss = if off {
            None
        } else {
            let desc = DepthStencilDescriptor {
                depth_compare: n.compare as u32,
                depth_write: n.write != 0,
                front: front.or(back.map(|_| stencil_keep())),
                back: back.or(front.map(|_| stencil_keep())),
            };
            Some(unsafe { obj(d, "device") }?.dev.new_depth_stencil_state(&desc))
        };
        Ok(boxed(NmbDepthStencil { dss }))
    })
}

fn stencil_keep() -> StencilDescriptor {
    StencilDescriptor { compare: 7, stencil_failure: 0, depth_failure: 0, depth_stencil_pass: 0, read_mask: 0xff, write_mask: 0xff }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_depth_stencil_release(s: *mut NmbDepthStencil) {
    unsafe { release(s) }
}

// ---- queues and command buffers -------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn nmb_queue_new(d: *mut NmbDevice) -> *mut NmbQueue {
    entry(std::ptr::null_mut(), || Ok(boxed(NmbQueue { queue: unsafe { obj(d, "device") }?.dev.new_command_queue() })))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_queue_new_with_max_command_buffer_count(d: *mut NmbDevice, _count: usize) -> *mut NmbQueue {
    unsafe { nmb_queue_new(d) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_queue_release(q: *mut NmbQueue) {
    unsafe { release(q) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_new(q: *mut NmbQueue) -> *mut NmbCommandBuffer {
    entry_split(std::ptr::null_mut(), || {
        Ok(boxed(NmbCommandBuffer {
            queue: unsafe { obj(q, "queue") }?.queue.clone(),
            recorded: Vec::new(),
            shared: Arc::new(CbShared { state: Mutex::new((0, None)), done: Condvar::new() }),
            completed: Vec::new(),
            scheduled: Vec::new(),
            committed: false,
            open: false,
            signals: Vec::new(),
            waits: Vec::new(),
            eager: None,
            eager_stopped: false,
            eager_flushed: Vec::new(),
            eager_imp: None,
            replay_id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
        }))
    })
}

/// A command buffer released without a commit drops what it recorded; a committed one lives on in the
/// completion thread until the GPU is done.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_release(c: *mut NmbCommandBuffer) {
    // 389: one whose work went to the replay thread holds nothing of the driver's any more
    if replay_thread_on() && unsafe { c.as_ref() }.is_some_and(|c| c.committed && c.recorded.is_empty() && c.eager.is_none() && c.queue.shared()) {
        drop(unsafe { Box::from_raw(c) });
        return;
    }
    unsafe { release(c) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_on_completed(
    c: *mut NmbCommandBuffer,
    handler: Option<unsafe extern "C" fn(*mut c_void)>,
    context: *mut c_void,
) -> bool {
    entry_split(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        if cb.committed {
            return Err("a completed handler added after commit".into());
        }
        cb.completed.push((handler.ok_or("handler is null")?, context as usize));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_on_scheduled(
    c: *mut NmbCommandBuffer,
    handler: Option<unsafe extern "C" fn(*mut c_void)>,
    context: *mut c_void,
) -> bool {
    entry_split(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        if cb.committed {
            return Err("a scheduled handler added after commit".into());
        }
        cb.scheduled.push((handler.ok_or("handler is null")?, context as usize));
        Ok(true)
    })
}

fn bind_render(enc: &mut RenderCommandEncoder<'_>, b: Bind) {
    match b {
        Bind::Buffer(1, buf, off, i) => enc.set_vertex_buffer(&buf, off, i),
        Bind::Buffer(_, buf, off, i) => enc.set_fragment_buffer(&buf, off, i),
        Bind::Bytes(1, bytes, i) => enc.set_vertex_bytes(&bytes, i),
        Bind::Bytes(_, bytes, i) => enc.set_fragment_bytes(&bytes, i),
        Bind::Texture(1, t, i) => enc.set_vertex_texture(&t, i),
        Bind::Texture(_, t, i) => enc.set_fragment_texture(&t, i),
        Bind::Sampler(1, s, i) => enc.set_vertex_sampler_state(&s, i),
        Bind::Sampler(_, s, i) => enc.set_fragment_sampler_state(&s, i),
    }
}

fn bind_compute(enc: &mut ComputeCommandEncoder<'_>, b: Bind) {
    match b {
        Bind::Buffer(_, buf, off, i) => enc.set_buffer(&buf, off, i),
        Bind::Bytes(_, bytes, i) => enc.set_bytes(&bytes, i),
        Bind::Texture(_, t, i) => enc.set_texture(&t, i),
        Bind::Sampler(_, s, i) => enc.set_sampler_state(&s, i),
    }
}

/// The shadow textures (Buffer::new_texture over rows the a6xx cannot take) a recording uses, each once, and whether
/// the recording writes it: a render-pass attachment, a blit's destination, mipmaps, or shader-writable. A written one
/// is copied back to its buffer when the work is done. The usage flags alone missed a blit's destination: Metal's
/// copyFromTexture:toBuffer: with rows not 64-byte aligned lands in such a texture, and its buffer stayed as it was
/// (all zero in the replay of every 426- and 574-wide WindowServer capture, replay 53).
fn shadow_textures(recorded: &[Recorded]) -> Vec<(Texture, bool)> {
    let mut out: Vec<(Texture, bool)> = Vec::new();
    fn note(out: &mut Vec<(Texture, bool)>, t: &Texture, written: bool) {
        if !t.is_shadow() {
            return;
        }
        let written = written || t.shadow_written();
        match out.iter_mut().find(|o| o.0.id() == t.id()) {
            Some(o) => o.1 |= written,
            None => out.push((t.clone(), written)),
        }
    }
    for r in recorded {
        match r {
            Recorded::Compute(cmds) => {
                for c in cmds {
                    if let ComputeCmd::Bind(Bind::Texture(_, t, _)) = c {
                        note(&mut out, t, false);
                    }
                }
            }
            Recorded::Render(pass, cmds) => {
                for c in pass.colors.iter().flatten() {
                    note(&mut out, &c.texture, true);
                    if let Some((t, _, _)) = &c.resolve {
                        note(&mut out, t, true);
                    }
                }
                if let Some(d) = &pass.depth {
                    note(&mut out, &d.texture, true);
                    if let Some(s) = &d.stencil {
                        note(&mut out, s, true);
                    }
                }
                for c in cmds {
                    if let RenderCmd::Bind(Bind::Texture(_, t, _)) = c {
                        note(&mut out, t, false);
                    }
                }
            }
            Recorded::Blit(cmds) => {
                for c in cmds {
                    match c {
                        BlitCmd::CopyTexture(s, _, _, _, _, d, _, _, _) => {
                            note(&mut out, s, false);
                            note(&mut out, d, true);
                        }
                        BlitCmd::Mipmaps(t) => note(&mut out, t, true),
                        BlitCmd::Compressed(c) => note(&mut out, &c.tex, c.to_texture),
                        _ => {}
                    }
                }
            }
        }
    }
    out
}

/// The imported memory (IOSurfaces, no-copy buffers) a recording uses, each range once: the GPU sees those pages
/// uncached while the CPU caches them, so they are flushed from the CPU caches at commit (CPU writes reach memory
/// before the GPU reads) and again at completion (the CPU then reads what the GPU wrote).
/// The third list: the ranges this recording uses only as render-pass attachments (never bound, blitted or drawn
/// from): the GPU writes them and nothing reads them through the CPU caches in between (see ATTACHMENTS_CLEAN).
fn imported_ranges(recorded: &[Recorded]) -> Imported {
    let mut out: Vec<(usize, u64)> = Vec::new();
    let mut mirrors: Vec<Buffer> = Vec::new();
    let mut other: Vec<(usize, u64)> = Vec::new();
    let as_attachment = std::cell::Cell::new(false);
    // 329: what the GPU may write (attachments, blit destinations, buffers and textures a shader can write), and the
    // surface seeds at commit
    let writing = std::cell::Cell::new(false);
    let mut written: Vec<(usize, u64)> = Vec::new();
    // 331: the bytes of each written range the GPU may change, [start, end) from its start: all of it, except a render
    // attachment over a buffer loaded (Load) and drawn only in some rows (`rows`, offsets from the buffer's start, as
    // Texture::rows_in_backing gives them, set around it)
    let mut spans: Vec<((usize, u64), (u64, u64))> = Vec::new();
    let rows: std::cell::Cell<Option<(u64, u64)>> = std::cell::Cell::new(None);
    let mut seeds: Vec<((usize, u64), u32)> = Vec::new();
    let mut add = |b: &Buffer| {
        if b.is_mirror() && !mirrors.iter().any(|m| m.contents() == b.contents() && m.length() == b.length()) {
            mirrors.push(b.clone());
        }
        if b.is_imported() {
            let r = (b.contents() as usize, b.length());
            if !out.contains(&r) {
                out.push(r);
            }
            if !as_attachment.get() && !other.contains(&r) {
                other.push(r);
            }
            if writing.get() {
                if !written.contains(&r) {
                    written.push(r);
                }
                let span = match rows.get() {
                    // 333: offsets already (331 took them for addresses and subtracted the range's address: every
                    // loaded attachment over a buffer got an empty span and no completion flush, rows332.txt)
                    Some((a, e)) => (a.min(r.1), e.min(r.1)),
                    None => (0, r.1),
                };
                match spans.iter_mut().find(|x| x.0 == r) {
                    Some(x) => x.1 = (x.1 .0.min(span.0), x.1 .1.max(span.1)),
                    None => spans.push((r, span)),
                }
            }
            if !seeds.iter().any(|s| s.0 == r) {
                if let Some(seed) = b.surface_seed() {
                    seeds.push((r, seed));
                }
            }
        }
    };
    let mut tex = |t: &Texture, add: &mut dyn FnMut(&Buffer)| {
        if let Some(b) = t.backing() {
            add(b);
        }
    };
    // a bound texture is written only if its usage lets a shader write it (MTLTextureUsageShaderWrite); a bound
    // buffer may always be
    let bind = |b: &Bind, add: &mut dyn FnMut(&Buffer), tex: &mut dyn FnMut(&Texture, &mut dyn FnMut(&Buffer))| match b {
        Bind::Buffer(_, buf, _, _) => {
            writing.set(true);
            add(buf);
            writing.set(false);
        }
        Bind::Texture(_, t, _) => {
            writing.set(t.descriptor().usage & 2 != 0);
            tex(t, add);
            writing.set(false);
        }
        _ => {}
    };
    for r in recorded {
        match r {
            Recorded::Compute(cmds) => {
                for c in cmds {
                    if let ComputeCmd::DispatchIndirect(b, ..) = c {
                        add(b);
                    }
                    if let ComputeCmd::Bind(b) = c {
                        // a compute pass may write anything it binds
                        if let Bind::Texture(_, t, _) = b {
                            writing.set(true);
                            tex(t, &mut add);
                            writing.set(false);
                        } else {
                            bind(b, &mut add, &mut tex);
                        }
                    }
                }
            }
            Recorded::Render(pass, cmds) => {
                as_attachment.set(true);
                writing.set(true);
                let drawn = drawn_rows(cmds, pass);
                for c in pass.colors.iter().flatten() {
                    // 331: a loaded attachment drawn only in some rows changes only those rows (the tiles freedreno
                    // writes back beyond them hold what was loaded)
                    if c.load_action == LoadAction::Load && c.level == 0 && c.slice == 0 && !runtime_flag("flush-rows-off") {
                        if let Some((y0, y1)) = drawn {
                            rows.set(c.texture.rows_in_backing(y0, y1));
                        }
                    }
                    tex(&c.texture, &mut add);
                    rows.set(None);
                    if let Some((t, _, _)) = &c.resolve {
                        tex(t, &mut add);
                    }
                }
                if let Some(d) = &pass.depth {
                    tex(&d.texture, &mut add);
                    if let Some(s) = &d.stencil {
                        tex(s, &mut add);
                    }
                }
                as_attachment.set(false);
                writing.set(false);
                for c in cmds {
                    match c {
                        RenderCmd::Bind(b) => bind(b, &mut add, &mut tex),
                        RenderCmd::DrawIndexed(_, _, _, ib, ..) => add(ib),
                        RenderCmd::DrawIndirect(_, b, _) => add(b),
                        RenderCmd::Patches(p) => [&p.patch_indices, &p.point_indices, &p.indirect].into_iter().flatten().for_each(|b| add(&b.0)),
                        RenderCmd::TessFactors(Some(f)) => add(&f.0),
                        RenderCmd::DrawIndexedIndirect(_, _, ib, _, b, _) => {
                            add(ib);
                            add(b);
                        }
                        _ => {}
                    }
                }
            }
            Recorded::Blit(cmds) => {
                for c in cmds {
                    match c {
                        BlitCmd::CopyBuffer(s, _, d, _, _) => {
                            add(s);
                            writing.set(true);
                            add(d);
                            writing.set(false);
                        }
                        BlitCmd::Fill(b, ..) => {
                            writing.set(true);
                            add(b);
                            writing.set(false);
                        }
                        BlitCmd::CopyTexture(s, _, _, _, _, d, ..) => {
                            tex(s, &mut add);
                            writing.set(true);
                            tex(d, &mut add);
                            writing.set(false);
                        }
                        BlitCmd::Mipmaps(t) => {
                            writing.set(true);
                            tex(t, &mut add);
                            writing.set(false);
                        }
                        BlitCmd::Compressed(c) => {
                            writing.set(!c.to_texture);
                            if c.taken.is_none() {
                                add(&c.buf);
                            }
                            writing.set(c.to_texture);
                            tex(&c.tex, &mut add);
                            writing.set(false);
                        }
                    }
                }
            }
        }
    }
    drop(add);
    let attachment_only = out.iter().copied().filter(|r| !other.contains(r)).collect();
    Imported { ranges: out, mirrors, attachment_only, written, spans, seeds, other }
}

/// 341: imported_ranges of two recordings together, from each one's answer (what imported_ranges of both would give,
/// but for the seeds, read when each was taken, and the mirrors, which are not merged): the completion ranges of a
/// command buffer whose encoders went early, without walking them again at commit
fn merge_imported(mut a: Imported, b: &Imported) -> Imported {
    for r in &b.ranges {
        if !a.ranges.contains(r) {
            a.ranges.push(*r);
        }
    }
    for r in &b.other {
        if !a.other.contains(r) {
            a.other.push(*r);
        }
    }
    for r in &b.written {
        if !a.written.contains(r) {
            a.written.push(*r);
        }
    }
    for (r, sp) in &b.spans {
        match a.spans.iter_mut().find(|x| x.0 == *r) {
            Some(x) => x.1 = (x.1 .0.min(sp.0), x.1 .1.max(sp.1)),
            None => a.spans.push((*r, *sp)),
        }
    }
    for (r, seed) in &b.seeds {
        if !a.seeds.iter().any(|s| s.0 == *r) {
            a.seeds.push((*r, *seed));
        }
    }
    a.attachment_only = a.ranges.iter().copied().filter(|r| !a.other.contains(r)).collect();
    a
}

/// 331: the rows of a render pass's attachments its draws can reach: the union over its draws of the viewport within
/// the scissor (8 rows of margin each way), (0, 0) for none; None when that is not known (more than one viewport or
/// scissor). Metal's defaults: viewport and scissor the whole target.
fn drawn_rows(cmds: &[RenderCmd], pass: &RenderPassDescriptor) -> Option<(u32, u32)> {
    let t = pass.colors.iter().flatten().next().map(|c| c.texture.descriptor())?;
    let (w, h) = (t.width as i64, t.height as i64);
    let mut vp = [0.0, 0.0, w as f64, h as f64];
    let mut sc = [0i64, 0, w, h];
    let (mut y0, mut y1) = (i64::MAX, i64::MIN);
    // 332: what was seen, for the first notes of a process (draws, those inside the scissor, the viewports and
    // scissors of the draws, as "x,y,w,h")
    let (mut draws, mut inside) = (0u32, 0u32);
    let mut seen: Vec<String> = Vec::new();
    // 341: the strings only while notes are still being told (they were made for every pass, 2-3 times an encoder)
    static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let telling = TOLD.load(std::sync::atomic::Ordering::Relaxed) < 40;
    for c in cmds {
        match c {
            RenderCmd::Viewport(v) => vp = [v[0], v[1], v[2], v[3]],
            RenderCmd::Scissor(s) => sc = [s[0] as i64, s[1] as i64, s[0] as i64 + s[2] as i64, s[1] as i64 + s[3] as i64],
            RenderCmd::ViewportAt(..) | RenderCmd::ScissorAt(..) => return None,
            // a target stored bottom up: its rows are not the viewport's
            RenderCmd::Gl(g, _) if g.invert != 0 => return None,
            RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) | RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..) | RenderCmd::Patches(..) => {
                draws += 1;
                if telling && seen.len() < 6 {
                    let v = format!("vp {:.0},{:.0},{:.0},{:.0} sc {},{},{},{}", vp[0], vp[1], vp[2], vp[3], sc[0], sc[1], sc[2] - sc[0], sc[3] - sc[1]);
                    if !seen.contains(&v) {
                        seen.push(v);
                    }
                }
                if sc[0] >= sc[2] || sc[1] >= sc[3] {
                    continue;
                }
                inside += 1;
                let (lo, hi) = if vp[3] >= 0.0 { (vp[1], vp[1] + vp[3]) } else { (vp[1] + vp[3], vp[1]) };
                let a = (lo.floor() as i64 - 8).max(sc[1]).max(0);
                let b = (hi.ceil() as i64 + 8).min(sc[3]).min(h);
                if a < b {
                    y0 = y0.min(a);
                    y1 = y1.max(b);
                }
            }
            _ => {}
        }
    }
    let out = if y0 >= y1 { (0, 0) } else { (y0 as u32, y1 as u32) };
    // 332: the first 40 passes per process whose rows are not all of the target, as drawn_rows saw them (331 left out
    // nearly every attachment's whole range: "rows not drawn" 1.9-3.4 GB per 10 s, flush331.txt; checked here)
    if telling && (out.1 - out.0) as i64 != h {
        if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
            let loads: Vec<String> = pass.colors.iter().flatten().map(|c| format!("{:?} f{} {}x{}", c.load_action, c.texture.descriptor().pixel_format, c.texture.descriptor().width, c.texture.descriptor().height)).collect();
            note(&format!(
                "drawn rows {}..{} of {w}x{h}: {draws} draws ({inside} inside the scissor), {}; colors {}",
                out.0, out.1, seen.join(" | "), loads.join(", ")
            ));
        }
    }
    Some(out)
}

/// imported_ranges' answer
struct Imported {
    /// every imported range the recording uses, once
    ranges: Vec<(usize, u64)>,
    mirrors: Vec<Buffer>,
    /// used only as render attachments (ATTACHMENTS_CLEAN)
    attachment_only: Vec<(usize, u64)>,
    /// those the GPU may write: the only ones the completion flush needs (the GPU leaves the rest as they were)
    written: Vec<(usize, u64)>,
    /// of `written`: the bytes the GPU may change, [start, end) from the range's start (331)
    spans: Vec<((usize, u64), (u64, u64))>,
    /// the surface seeds of those over IOSurfaces, read now (SEED_CLEAN)
    seeds: Vec<((usize, u64), u32)>,
    /// 341: used some other way than as a render attachment (merge_imported)
    other: Vec<(usize, u64)>,
}

/// Imported ranges whose last CPU cache maintenance was the completion flush (clean + invalidate after the GPU was
/// done) and that have been used only as render attachments since: no CPU lines of theirs can be dirty, so the commit
/// flush skips them. WindowServer's framebuffers (8 MB each) were cleaned line by line on every commit: a third of
/// its commit time (sample, 2026-12-13). A range used any other way (sampled, bound, blitted) leaves the set and is
/// flushed at commit as before. /var/local/relish-nmb-flush-all: every range at every commit again (a diagnostic).
static ATTACHMENTS_CLEAN: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());

/// Imported IOSurface ranges the GPU only reads, with the surface seed they had when last cleaned at a commit (329).
/// IOSurface CPU access goes through IOSurfaceLock/Unlock, which changes the seed; while it has not changed, no CPU
/// line of the surface can be dirty, so the commit flush skips it. Core Animation samples the same large surfaces
/// frame after frame (app snapshots in the switcher, icons, wallpapers): cleaning every line of each one at every
/// commit was the largest single item in backboardd's profile (kern.sweet_profile, 2026-12-20: rg_cpu_cache_flush_mapped
/// 1269 of 17018 samples, on Core Animation's render thread and before every completion handler).
/// /var/local/relish-nmb-flush-read: seeds ignored, and read-only ranges flushed at completion too (as before 329).
static SEED_CLEAN: Mutex<Option<HashMap<(usize, u64), u32>>> = Mutex::new(None);

/// 330: what the flushes did these 10 s (the frametimes replay line), as (ranges, bytes) pairs: commit flushed because
/// the GPU writes it, because it has no seed, because its seed moved (or was first seen); commit skipped by seed, by
/// ATTACHMENTS_CLEAN; completion flushed, completion skipped (read only); 331: completion bytes left out as rows not
/// drawn, commit skipped for a written surface whose seed has not moved
/// 354: atomics (a mutex taken per range, several thousand ranges per 10 s on the replay and completion threads)
static FLUSH_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

fn flush_stat(i: usize, bytes: u64) {
    FLUSH_STATS[2 * i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FLUSH_STATS[2 * i + 1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// 330: render pipelines made these 10 s: (made, already made in this process, microseconds), and the descriptors seen
static PIPE_STATS: Mutex<(u64, u64, f64, Option<std::collections::HashSet<u64>>)> = Mutex::new((0, 0, 0.0, None));
/// 341: render pipeline creation these 10 s, us: outside the lock (the shaders), waiting for the lock, under it; and
/// the longest one
static PIPE_PHASES: Mutex<[u64; 4]> = Mutex::new([0; 4]);

/// the frametimes replay line's tail: the flushes and pipelines of these 10 s, then zeroed
fn flush_pipe_summary() -> String {
    let f: [u64; 18] = std::array::from_fn(|i| FLUSH_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let mb = |b: u64| b as f64 / 1048576.0;
    let mut p = PIPE_STATS.lock().unwrap_or_else(|e| e.into_inner());
    let (made, again, us) = (p.0, p.1, p.2);
    p.0 = 0;
    p.1 = 0;
    p.2 = 0.0;
    drop(p);
    let waits = wait_summary() + &hold_summary();
    let mut bc = [0u64; 10];
    unsafe { crate::ffi::fd_bo_cache_stats_take(bc.as_mut_ptr()) };
    let tp = std::mem::take(&mut *crate::TEX_POOL_STATS.lock().unwrap_or_else(|e| e.into_inner()));
    let ph = std::mem::take(&mut *PIPE_PHASES.lock().unwrap_or_else(|e| e.into_inner()));
    format!(
        "; pipelines since the start: {} made, {} refused; compute {} / {}; flush MB: commit {:.0} (written {:.0} in {}, no seed {:.0} in {}, seed moved {:.0} in {}), skipped seed {:.0} in {}, \
         attachments {:.0} in {}, written skipped seed {:.0} in {}; completion {:.0} in {}, skipped {:.0} in {}, rows not drawn {:.0} in {}; \
         pipelines {made} made ({again} made before), {:.0} ms (outside the lock {:.0}, lock wait {:.0}, under the lock {:.0}, longest {:.1}), texture pool: reused {}, new {} ({} of them evicted for room earlier), put back {}; bo cache: hits {}, missed busy {}, missed flags {}, too big {}, kept {}, refused {}, expired {}, last flags miss {:#x} (cached << 32 | asked), last busy fence {} vs done {}{waits}",
        crate::render::OWN_STATS[0].load(std::sync::atomic::Ordering::Relaxed), crate::render::OWN_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
        crate::KERNEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed), crate::KERNEL_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
        mb(f[1] + f[3] + f[5]), mb(f[1]), f[0], mb(f[3]), f[2], mb(f[5]), f[4], mb(f[7]), f[6], mb(f[9]), f[8],
        mb(f[17]), f[16], mb(f[11]), f[10], mb(f[13]), f[12], mb(f[15]), f[14], us / 1000.0, ph[0] as f64 / 1000.0, ph[1] as f64 / 1000.0, ph[2] as f64 / 1000.0, ph[3] as f64 / 1000.0, tp[0], tp[1], tp[3], tp[2], bc[0], bc[1], bc[2], bc[3], bc[4], bc[5], bc[6], bc[7], bc[8], bc[9]
    )
}

/// render_pipeline, counted for the frametimes line (330): how many, how long, and how many this process made before
/// (the descriptor's bytes, its function objects included)
fn counted_render_pipeline(d: *mut NmbDevice, desc: *const NmbRenderPipelineDescriptor) -> *mut NmbRenderPipeline {
    let t0 = Instant::now();
    let key = if desc.is_null() {
        0
    } else {
        use std::hash::{Hash, Hasher};
        let bytes = unsafe { std::slice::from_raw_parts(desc as *const u8, std::mem::size_of::<NmbRenderPipelineDescriptor>()) };
        let mut h = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut h);
        h.finish()
    };
    // 333: the shaders (read from the cache or built) first without the driver lock, so the other threads (Core
    // Animation encoding, the completion thread) are not held behind it: pipeline creation under the lock was the
    // longest wait inside backboardd's long frame gaps (counted_render_pipeline 40-76 ms with the lock waits and
    // nmb_encoder_end beside it; lock waits 2.2 s per 10 s, waits332.txt). The pipeline is then made under the lock as
    // before. /var/local/relish-nmb-pipeline-under-lock: all of it under the lock (a test).
    if !runtime_flag("pipeline-under-lock") {
        prewarm_render_pipeline(d, desc);
    }
    // 341: where a pipeline's time goes: the shaders outside the lock, the wait for the lock, the rest under it
    let t1 = Instant::now();
    let built = std::cell::Cell::new((0u64, 0u64));
    let r = entry(std::ptr::null_mut(), || {
        let tl = Instant::now();
        let r = render_pipeline(d, desc);
        built.set(((tl - t1).as_micros() as u64, tl.elapsed().as_micros() as u64));
        r
    });
    {
        let mut ph = PIPE_PHASES.lock().unwrap_or_else(|e| e.into_inner());
        let (w, b) = built.get();
        ph[0] += (t1 - t0).as_micros() as u64;
        ph[1] += w;
        ph[2] += b;
        ph[3] = ph[3].max(t0.elapsed().as_micros() as u64);
    }
    let mut p = PIPE_STATS.lock().unwrap_or_else(|e| e.into_inner());
    p.0 += 1;
    p.2 += t0.elapsed().as_secs_f64() * 1e6;
    let seen = p.3.get_or_insert_with(std::collections::HashSet::new);
    if seen.len() > 8192 {
        seen.clear();
    }
    if !seen.insert(key) {
        p.1 += 1;
    }
    r
}

/// A surface buffer is gone: its range is no longer known clean (another surface may be mapped there next).
pub(crate) fn forget_seed_clean(contents: usize, length: u64) {
    if let Some(map) = SEED_CLEAN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        map.remove(&(contents, length));
    }
}

/// What the completion flush covers: what the GPU may have written (the rest it left as it was); all of it under
/// /var/local/relish-nmb-flush-read or flush-all.
fn completion_ranges(imp: &Imported) -> Vec<(usize, u64)> {
    if runtime_flag("flush-read") || runtime_flag("flush-all") {
        return imp.ranges.clone();
    }
    let mut out = Vec::new();
    for r in &imp.ranges {
        if imp.written.contains(r) {
            // 331: only the bytes the GPU may have changed (a render pass drawn in some rows of a loaded attachment)
            let (a, e) = imp.spans.iter().find(|x| x.0 == *r).map(|x| x.1).unwrap_or((0, r.1));
            if e > a {
                out.push((r.0 + a as usize, e - a));
            }
            if e - a.min(e) < r.1 {
                static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                    note(&format!("completion rows: {:#x}+{} flushed only bytes {a}..{e}", r.0, r.1));
                }
            }
            if r.1 > e - a.min(e) {
                flush_stat(7, r.1 - (e - a.min(e)));
            }
        } else {
            flush_stat(6, r.1);
        }
    }
    out
}

/// The commit flush: every imported range of `ranges` except attachment-only ones already clean and read-only
/// surfaces no CPU has written since they were last cleaned (SEED_CLEAN).
fn flush_ranges_for_commit(ranges: &[(usize, u64)], imp: &Imported) {
    if runtime_flag("flush-all") {
        return flush_ranges(ranges);
    }
    let attachment_only = &imp.attachment_only;
    let mut clean = ATTACHMENTS_CLEAN.lock().unwrap_or_else(|e| e.into_inner());
    // a range used other than as an attachment now: no longer known clean after this command buffer
    clean.retain(|r| !ranges.contains(r) || attachment_only.contains(r));
    let mut todo: Vec<(usize, u64)> = Vec::new();
    for r in ranges {
        if attachment_only.contains(r) && clean.contains(r) {
            flush_stat(4, r.1);
        } else {
            todo.push(*r);
        }
    }
    drop(clean);
    if !runtime_flag("flush-read") {
        let mut sc = SEED_CLEAN.lock().unwrap_or_else(|e| e.into_inner());
        let map = sc.get_or_insert_with(HashMap::new);
        if map.len() > 4096 {
            map.clear();
        }
        let seed_of = |r: &(usize, u64)| imp.seeds.iter().find(|s| s.0 == *r).map(|s| s.1);
        todo.retain(|r| {
            if imp.written.contains(r) {
                // the GPU writes it: the completion flush cleans and invalidates what it wrote. The seed does not move
                // for a GPU write (the frontend bumps it only after a CPU replaceRegion), so the surface stays known
                // clean: a later commit that reads or writes it again skips it while its seed is the same (331; before,
                // it was forgotten here and flushed again as "first" by the next frame that sampled it: 3.1 GB per
                // 10 s in the switcher, flush330.txt)
                match seed_of(r) {
                    Some(seed) if map.get(r) == Some(&seed) => {
                        flush_stat(8, r.1);
                        return false;
                    }
                    Some(seed) => {
                        map.insert(*r, seed);
                    }
                    None => {}
                }
                flush_stat(0, r.1);
                return true;
            }
            match seed_of(r) {
                Some(seed) if map.get(r) == Some(&seed) => {
                    flush_stat(3, r.1);
                    false
                }
                Some(seed) => {
                    map.insert(*r, seed);
                    flush_stat(2, r.1);
                    true
                }
                None => {
                    flush_stat(1, r.1);
                    // 332: what the no-seed ranges are (0.7-0.9 GB per 10 s of commit flush in 331)
                    static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 30 {
                        note(&format!(
                            "no-seed commit flush {:#x}+{}{}",
                            r.0,
                            r.1,
                            if imp.attachment_only.contains(r) { " (attachment only)" } else { "" }
                        ));
                    }
                    true
                }
            }
        });
    }
    if runtime_flag("commit-civac") {
        flush_ranges(&todo);
    } else {
        clean_ranges(&todo);
    }
}

/// 352: the commit flush as a clean (dc cvac) over the readable spans of each range, remembered per range. Before a
/// GPU read a clean is enough (the bytes reach memory; the lines stay valid in the CPU's caches, so Core Animation's
/// next writes to its vertex and uniform buffers do not miss); what the GPU writes is cleaned and invalidated at
/// completion as before. The region walk (one mach_vm_region call per VM region, for CoreAnimation's guard regions
/// inside a range) ran for every range at every commit -- 4,000-15,000 ranges per 10 s on the replay thread, with
/// ~1 GB of clean-and-invalidate (prof347, pull351) -- and now runs once per range while its buffer lives
/// (forget_spans when it is dropped). At commit the client has just encoded with the buffer, so its pages are mapped;
/// the completion flush, where an unmapped range once crashed WindowServer, still walks every time.
/// /var/local/relish-nmb-commit-civac: clean and invalidate with a walk every time, as before.
static SPANS: Mutex<Option<HashMap<(usize, u64), Vec<(usize, u64)>>>> = Mutex::new(None);

fn readable_spans(p: usize, n: u64) -> Vec<(usize, u64)> {
    extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_region(task: u32, address: *mut u64, size: *mut u64, flavor: i32, info: *mut i32, count: *mut u32, object: *mut u32) -> i32;
    }
    const VM_REGION_BASIC_INFO_64: i32 = 9;
    let mut out = Vec::new();
    let mut at = p as u64;
    let end = at + n;
    while at < end {
        let (mut addr, mut len) = (at, 0u64);
        // vm_region_basic_info_data_64_t: protection first; VM_REGION_BASIC_INFO_COUNT_64 is 9 ints
        let mut info = [0i32; 12];
        let mut count: u32 = 9;
        let mut object: u32 = 0;
        let kr = unsafe { mach_vm_region(mach_task_self_, &mut addr, &mut len, VM_REGION_BASIC_INFO_64, info.as_mut_ptr(), &mut count, &mut object) };
        if kr != 0 || addr >= end {
            break;
        }
        if addr > at {
            at = addr;
        }
        let stop = (addr + len).min(end);
        if info[0] & 1 != 0 {
            out.push((at as usize, stop - at));
        }
        at = stop;
    }
    out
}

fn cpu_clean(p: usize, n: u64) {
    #[cfg(target_arch = "aarch64")]
    {
        // 64-byte lines (rg_cpu_cache_flush: CTR_EL0 is not readable at EL0 here); dc cvac is allowed at EL0 as civac is
        let mut a = p & !63;
        let end = p + n as usize;
        while a < end {
            unsafe { std::arch::asm!("dc cvac, {0}", in(reg) a, options(nostack, preserves_flags)) };
            a += 64;
        }
        unsafe { std::arch::asm!("dsb sy", options(nostack, preserves_flags)) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    crate::cpu_cache_flush(p as *const u8, n);
}

fn clean_ranges(ranges: &[(usize, u64)]) {
    for &r in ranges {
        let known = SPANS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(&r).cloned();
        let spans = match known {
            Some(s) => s,
            None => {
                let s = readable_spans(r.0, r.1);
                let readable: u64 = s.iter().map(|x| x.1).sum();
                if readable < r.1 {
                    note_refusal(&format!("imported memory {:#x}+{} is not all readable ({} bytes skipped by its clean)", r.0, r.1, r.1 - readable));
                }
                let mut m = SPANS.lock().unwrap_or_else(|e| e.into_inner());
                let map = m.get_or_insert_with(HashMap::new);
                if map.len() > 8192 {
                    map.clear();
                }
                map.insert(r, s.clone());
                s
            }
        };
        for (p, n) in spans {
            cpu_clean(p, n);
        }
    }
}

/// 352: an imported buffer is gone: its range's readable spans are no longer known (another mapping may come there)
pub(crate) fn forget_spans(contents: usize, length: u64) {
    // 379: nor is it known clean as an attachment. It stayed so, and a new surface mapped there was drawn without the commit flush:
    // the CPU's zeros from its making, still in a cache line, then landed on what the GPU drew (16 pixels in a row, now and then)
    ATTACHMENTS_CLEAN.lock().unwrap_or_else(|e| e.into_inner()).retain(|r| *r != (contents, length));
    if let Some(map) = SPANS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        map.remove(&(contents, length));
    }
}

/// 334: a command buffer 40 ms or more from submit to done (the first 40 a process): what it held, by encoder (render
/// passes with their target, load action, draws and up to 3 pipelines by name; compute dispatches; blits). Submit to
/// done includes waiting behind other processes' work on the one ring: SpringBoard's reached 272-281 ms (waits333.txt).
fn note_slow_gpu(ms: f64, recorded: &[Recorded]) {
    static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 40 {
        return;
    }
    let names = RENDER_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let mut parts: Vec<String> = Vec::new();
    for r in recorded.iter().take(24) {
        match r {
            Recorded::Render(pass, cmds) => {
                let target = pass.colors.iter().flatten().next().map_or("no color".to_string(), |c| {
                    let d = c.texture.descriptor();
                    format!("{}x{} f{} {:?}", d.width, d.height, d.pixel_format, c.load_action)
                });
                let draws = cmds.iter().filter(|c| matches!(c, RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) | RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..) | RenderCmd::Patches(..))).count();
                let mut pso: Vec<String> = Vec::new();
                for c in cmds {
                    if let RenderCmd::Pipeline(p) = c {
                        let n = names.as_ref().and_then(|m| m.get(&p.id()).cloned()).unwrap_or_else(|| format!("{:#x}", p.id()));
                        if pso.len() < 3 && !pso.contains(&n) {
                            pso.push(n);
                        }
                    }
                }
                parts.push(format!("render {target}: {draws} draws [{}]", pso.join("; ")));
            }
            Recorded::Compute(cmds) => {
                let n = cmds.iter().filter(|c| matches!(c, ComputeCmd::Dispatch(..) | ComputeCmd::DispatchIndirect(..))).count();
                parts.push(format!("compute: {n} dispatches"));
            }
            Recorded::Blit(cmds) => parts.push(format!("blit: {} copies", cmds.len())),
        }
    }
    drop(names);
    note(&format!("slow GPU job {ms:.0} ms (submit to done), {} encoders: {}", recorded.len(), parts.join(" | ")));
}

/// After the completion flush: the job's attachment-only ranges are clean (at most 64 remembered, newest kept).
fn note_attachments_clean(attachment_only: &[(usize, u64)]) {
    if attachment_only.is_empty() {
        return;
    }
    let mut clean = ATTACHMENTS_CLEAN.lock().unwrap_or_else(|e| e.into_inner());
    for r in attachment_only {
        if !clean.contains(r) {
            clean.push(*r);
        }
    }
    let n = clean.len();
    if n > 64 {
        clean.drain(..n - 64);
    }
}

/// /var/local/relish-nmb-dump holding sizes ("1920x128 1920x30", texture sizes): every render target of one of those
/// sizes, as the command buffer left it, at most once per texture per 250 ms and 600 files a process, to
/// /tmp/relish-tex-MSEC-ID-WxH-fFORMAT-bBPP.raw (ID: the texture's id, as "c0 0x..." in the render pass lines).
fn dump_targets(recorded: &[Recorded]) {
    let want = std::fs::read_to_string("/var/local/relish-nmb-dump").unwrap_or_default();
    let size = |w: &str| -> Option<(u32, u32)> {
        let (a, b) = w.split_once('x')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    };
    let sizes: Vec<(u32, u32)> = want.split_whitespace().filter_map(size).collect();
    // "src:WxH": every texture sampled by a render pass into a WxH target, once per texture (its id) per process
    let srcs: Vec<(u32, u32)> = want.split_whitespace().filter_map(|w| size(w.strip_prefix("src:")?)).collect();
    if sizes.is_empty() && srcs.is_empty() {
        return;
    }
    static DONE: Mutex<(usize, Vec<(u64, Instant)>)> = Mutex::new((0, Vec::new()));
    static SRC_DONE: Mutex<(u64, Vec<u64>)> = Mutex::new((0, Vec::new()));   // (bytes written, ids)
    let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
    let write = |t: &Texture, level: u32, slice: u32, what: &str| {
        let d = t.descriptor();
        let (w, h, bpp) = (d.width, d.height, t.bytes_per_pixel());
        let id = t.id();
        let mut px = vec![0u8; (w * h * bpp) as usize];
        let region = Region { origin: [0, 0, 0], size: [w, h, 1] };
        if let Err(e) = t.get_bytes(&mut px, w * bpp, w * h * bpp, region, level, slice) {
            note(&format!("dump: texture {id:#x} ({w}x{h}): {e}"));
            return;
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let ms = (now.as_secs() % 86400) * 1000 + now.subsec_millis() as u64;
        let path = format!("/tmp/relish-{what}-{ms:08}-{id:x}-{w}x{h}-f{}-b{bpp}.raw", d.pixel_format);
        match std::fs::write(&path, &px) {
            Ok(()) => note(&format!("dump: {path}{}", match t.backing() {
                Some(b) => format!(" (over buffer {:p}{})", b.contents(), if t.is_shadow() { ", shadow" } else { "" }),
                None => String::new(),
            })),
            Err(e) => note(&format!("dump: {path}: {e}")),
        }
    };
    for r in recorded {
        let Recorded::Render(pass, cmds) = r else { continue };
        let target = pass.colors.iter().flatten().next().map(|c| (c.texture.descriptor().width, c.texture.descriptor().height));
        if target.is_some_and(|t| srcs.contains(&t)) {
            let mut sd = SRC_DONE.lock().unwrap_or_else(|e| e.into_inner());
            for c in cmds {
                if let RenderCmd::Bind(Bind::Texture(_, t, _)) = c {
                    let d = t.descriptor();
                    let bytes = d.width as u64 * d.height as u64 * t.bytes_per_pixel() as u64;
                    // 300 MB a process at most
                    if sd.0 + bytes > 300 << 20 || sd.1.contains(&t.id()) || bytes == 0 {
                        continue;
                    }
                    sd.1.push(t.id());
                    sd.0 += bytes;
                    write(t, 0, 0, "src");
                }
            }
        }
        for c in pass.colors.iter().flatten() {
            let t = &c.texture;
            let d = t.descriptor();
            let (w, h, bpp) = (d.width, d.height, t.bytes_per_pixel());
            if !sizes.contains(&(w, h)) || bpp == 0 || done.0 >= 600 {
                continue;
            }
            let id = t.id();
            if let Some(e) = done.1.iter_mut().find(|e| e.0 == id) {
                if e.1.elapsed().as_millis() < 250 {
                    continue;
                }
                e.1 = Instant::now();
            } else {
                done.1.push((id, Instant::now()));
            }
            done.0 += 1;
            write(t, c.level, c.slice, "tex");
        }
    }
}

/// /var/local/relish-nmb-gmem-check (targets over a buffer use GMEM by default; not with sysmem-buffer/sysmem-where): a
/// render pass into a texture over a buffer is drawn twice, as it is (GMEM) and again into a copy of the target as it
/// was before the pass, in sysmem; once the GPU is done the two results are compared, and a pass whose GMEM result
/// differs is logged ("gmem check: ...") with both images in /tmp/relish-gmemcheck-*.raw (at most 24). At most 4
/// passes a second, one color attachment, no depth, not sampling its own target. Re-runnable: the switch is read live.
struct GmemCheck {
    gmem: Texture,
    sysmem: Texture,
    what: String,
    size: (u32, u32, u32),
}
static GMEM_CHECKS: Mutex<Vec<Locked<GmemCheck>>> = Mutex::new(Vec::new());

fn run_render_cmds(enc: &mut crate::render::RenderCommandEncoder<'_>, cmds: &[RenderCmd]) {
    for c in cmds {
        match c {
            RenderCmd::Bind(b) => bind_render(enc, clone_bind(b)),
            RenderCmd::Pipeline(p) => enc.set_render_pipeline_state(p),
            RenderCmd::DepthStencil(d) => enc.set_depth_stencil_state(d.as_ref()),
            RenderCmd::Viewport(v) => enc.set_viewport(v[0], v[1], v[2], v[3], v[4], v[5]),
            RenderCmd::Scissor(s) => enc.set_scissor_rect(s[0], s[1], s[2], s[3]),
            RenderCmd::ViewportAt(i, v) => enc.set_viewport_at(*i, v[0], v[1], v[2], v[3], v[4], v[5]),
            RenderCmd::ScissorAt(i, s) => enc.set_scissor_rect_at(*i, s[0], s[1], s[2], s[3]),
            RenderCmd::Raster(cull, winding, lines) => {
                enc.set_cull_mode(*cull);
                enc.set_front_facing_winding(*winding);
                enc.set_triangle_fill_lines(*lines);
            }
            RenderCmd::StencilRef(f, b) => enc.set_stencil_reference_values(*f, *b),
            RenderCmd::BlendColor(c) => enc.set_blend_color(*c),
            RenderCmd::Draw(ty, start, count, inst, base) => enc.draw_primitives(*ty, *start, *count, *inst, *base),
            RenderCmd::DrawIndexed(ty, count, it, ib, off, inst, bv, bi) => {
                enc.draw_indexed_primitives(*ty, *count, *it, ib, *off, *inst, *bv, *bi)
            }
            RenderCmd::DrawIndirect(ty, b, off) => enc.draw_primitives_indirect(*ty, b, *off),
            RenderCmd::DrawIndexedIndirect(ty, it, ib, ioff, b, off) => enc.draw_indexed_primitives_indirect(*ty, *it, ib, *ioff, b, *off),
            RenderCmd::DepthClamp(clamp) => enc.set_depth_clamp(*clamp),
            RenderCmd::Patches(p) => enc.draw_patches(p),
            RenderCmd::TessFactors(f) => enc.set_tessellation_factor_buffer(f.clone()),
            RenderCmd::TessScale(s) => enc.set_tessellation_factor_scale(*s),
            RenderCmd::Gl(g, size) => enc.set_gl(g, *size),
            RenderCmd::DepthBias(b, s, c) => enc.set_depth_bias(*b, *s, *c),
        }
    }
}

/// Before a pass: whether to check it, and if so the target's contents copied to a scratch texture (the sysmem twin).
fn gmem_check_before(cb: &mut CommandBuffer, pass: &RenderPassDescriptor, cmds: &[RenderCmd]) -> Option<(Texture, String)> {
    if !runtime_flag("gmem-check") || pass_mode().is_some() || pass.depth.is_some() {
        return None;
    }
    let colors: Vec<_> = pass.colors.iter().flatten().collect();
    if colors.len() != 1 || pass.colors.first().map_or(true, |c| c.is_none()) {
        return None;
    }
    let c = colors[0];
    let backing = c.texture.backing()?.clone();
    let d = c.texture.descriptor();
    if c.resolve.is_some() || d.texture_type != TextureType::D2 || d.sample_count > 1 || c.texture.bytes_per_pixel() == 0 {
        return None;
    }
    let draws = cmds.iter().filter(|c| matches!(c, RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) | RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..) | RenderCmd::Patches(..))).count();
    if draws == 0 {
        return None;
    }
    // a pass that samples its own memory would read the GMEM result in its sysmem twin
    let own = backing.contents();
    if cmds.iter().any(|c| matches!(c, RenderCmd::Bind(Bind::Texture(_, t, _)) if t.backing().is_some_and(|b| b.contents() == own))) {
        return None;
    }
    {
        static LAST: Mutex<(Option<Instant>, u32)> = Mutex::new((None, 0));
        let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if l.0.is_none_or(|t| t.elapsed().as_millis() >= 1000) {
            *l = (Some(Instant::now()), 0);
        }
        if l.1 >= 4 {
            return None;
        }
        l.1 += 1;
    }
    let (w, h) = ((d.width >> c.level).max(1), (d.height >> c.level).max(1));
    let mut desc = TextureDescriptor::new_2d(d.pixel_format, w, h, false);
    desc.usage = USAGE_SHADER_READ | USAGE_RENDER_TARGET;
    let twin = backing.device().new_texture(&desc).ok()?;
    cb.flush_now();
    {
        let mut b = cb.blit_command_encoder();
        b.copy_from_texture(&c.texture, c.slice, c.level, [0, 0, 0], [w, h, 1], &twin, 0, 0, [0, 0, 0]);
        b.end_encoding();
    }
    cb.flush_now();
    let rects: Vec<String> = cmds.iter().filter_map(|c| match c {
        RenderCmd::Scissor(s) => Some(format!("{s:?}")),
        _ => None,
    }).take(8).collect();
    let pipes: Vec<String> = cmds.iter().filter_map(|c| match c {
        RenderCmd::Pipeline(p) => Some(format!("{:#x}", p.id())),
        _ => None,
    }).collect();
    let what = format!(
        "target {:#x} {w}x{h} format {} over buffer {:p} ({} bytes), {:?}, {draws} draws, scissors {}, pipelines {}",
        c.texture.id(), d.pixel_format, own, backing.length(), c.load_action, rects.join(" "), pipes.join(" ")
    );
    Some((twin, what))
}

/// After the pass (drawn as it is, in GMEM): its result copied aside, and the pass drawn again into the twin in sysmem.
fn gmem_check_after(cb: &mut CommandBuffer, pass: &RenderPassDescriptor, cmds: &[RenderCmd], (twin, what): (Texture, String)) {
    let Some(c) = pass.colors.iter().flatten().next() else { return };
    let Some(backing) = c.texture.backing().cloned() else { return };
    let d = c.texture.descriptor();
    let (w, h) = ((d.width >> c.level).max(1), (d.height >> c.level).max(1));
    let mut desc = TextureDescriptor::new_2d(d.pixel_format, w, h, false);
    desc.usage = USAGE_SHADER_READ | USAGE_RENDER_TARGET;
    let Ok(gmem) = backing.device().new_texture(&desc) else { return };
    cb.flush_now();
    {
        let mut b = cb.blit_command_encoder();
        b.copy_from_texture(&c.texture, c.slice, c.level, [0, 0, 0], [w, h, 1], &gmem, 0, 0, [0, 0, 0]);
        b.end_encoding();
    }
    cb.flush_now();
    let mut twin_pass = pass.clone();
    if let Some(Some(tc)) = twin_pass.colors.first_mut() {
        tc.texture = twin.clone();
        tc.level = 0;
        tc.slice = 0;
    }
    unsafe { crate::ffi::rg_set_force_sysmem(true) };
    match cb.render_command_encoder(&twin_pass) {
        Ok(mut enc) => {
            run_render_cmds(&mut enc, cmds);
            enc.end_encoding();
        }
        Err(e) => {
            note(&format!("gmem check: the sysmem twin pass was refused: {e}"));
        }
    }
    cb.flush_now();
    unsafe { crate::ffi::rg_set_force_sysmem(force_sysmem()) };
    GMEM_CHECKS.lock().unwrap_or_else(|e| e.into_inner()).push(Locked(GmemCheck {
        gmem,
        sysmem: twin,
        what,
        size: (w, h, c.texture.bytes_per_pixel()),
    }));
}

/// Once the GPU is done: the GMEM and sysmem results compared (pixels that differ, their bounding box, the largest
/// byte difference); a difference goes to the log, with both images in /tmp (at most 24 pairs a process).
/// Metal's answer for a `DontCare` load (metal2vulkan's measurements on an M3 Max and an M4, clear_reach.rs, which the
/// stock driver gives): in a pass with a draw call, the tiles the draws touch start at zero (every color attachment)
/// or at the clear value (depth, stencil); in a pass without one, the texels stay. relish passed `DontCare` to
/// gallium, whose tiles then held what the last bin left: RenderBox's accumulators (the second and third colors of
/// its programmable-blending pipelines, which read them back by framebuffer fetch) started as garbage and turned NaN,
/// and the icons came out streaked (iconservicesagent, nan check, 2026-12-13). /var/local/relish-nmb-dont-care-raw:
/// `DontCare` as it is (a test).
fn metal_dont_care_loads(pass: &mut RenderPassDescriptor, cmds: &[RenderCmd]) {
    let draws = cmds.iter().any(|c| {
        matches!(c, RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) | RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..) | RenderCmd::Patches(..))
    });
    let pipes: Vec<&RenderPipelineState> = cmds.iter().filter_map(|c| if let RenderCmd::Pipeline(p) = c { Some(p) } else { None }).collect();
    for (i, c) in pass.colors.iter_mut().enumerate() {
        let Some(c) = c else { continue };
        if c.load_action != LoadAction::DontCare {
            continue;
        }
        // every DontCare color of a pass with a draw call clears: the pipeline description relish checked first
        // (touches_color) missed colors a pipeline's variant writes (RenderBox's third color stayed DontCare and still
        // took NaN, 2026-12-13); the stock driver keeps DontCare only for memoryless attachments, which relish cannot
        // tell apart here
        let _ = (i, &pipes);
        if !draws {
            c.load_action = LoadAction::Load;
        } else {
            c.load_action = LoadAction::Clear;
            c.clear_color = [0.0; 4];
        }
    }
    if let Some(d) = pass.depth.as_mut() {
        if d.load_action == LoadAction::DontCare {
            d.load_action = if draws { LoadAction::Clear } else { LoadAction::Load };
        }
        if d.stencil_load_action == LoadAction::DontCare {
            d.stencil_load_action = if draws { LoadAction::Clear } else { LoadAction::Load };
        }
    }
}

/// /var/local/relish-nmb-nan-check (a diagnostic, read live): each render pass's float color targets (R16F, RG16F,
/// RGBA16F, R32F, RG32F, RGBA32F) are copied on the GPU right after the pass; once the GPU is done the copies are
/// checked in order, and a pass that leaves NaN or infinity in a target that was clean before it (in this command
/// buffer, or the last time this process checked that texture) is logged with its pipelines and the textures it
/// sampled, and whether those held NaN. The icons' NaN green and alpha (2026-12-13): which pass writes them first.
struct NanSnap {
    pass: usize,
    target: u64,
    copy: Texture,
    level: u32,
    slice: u32,
    pipes: Vec<String>,
    samples: Vec<u64>,
    /// false: copied just before the pass, true: just after
    after: bool,
    /// the color attachment's index and load action
    index: usize,
    load: String,
}
static NAN_SNAPS: Mutex<Vec<Locked<NanSnap>>> = Mutex::new(Vec::new());

fn nan_snap_after(cb: &mut CommandBuffer, pass_index: usize, pass: &RenderPassDescriptor, cmds: &[RenderCmd]) {
    nan_snap(cb, pass_index, pass, cmds, true)
}

fn nan_snap(cb: &mut CommandBuffer, pass_index: usize, pass: &RenderPassDescriptor, cmds: &[RenderCmd], after: bool) {
    let float = |f: u32| matches!(f, 25 | 55 | 65 | 105 | 115 | 125);
    let targets: Vec<(usize, &ColorAttachment)> = pass
        .colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.as_ref().map(|c| (i, c)))
        .filter(|(_, c)| float(c.texture.descriptor().pixel_format))
        .collect();
    if targets.is_empty() {
        return;
    }
    let names = RENDER_NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let mut pipes: Vec<String> = Vec::new();
    let mut samples: Vec<u64> = Vec::new();
    for c in cmds {
        match c {
            RenderCmd::Pipeline(p) => {
                let n = names.as_ref().and_then(|m| m.get(&p.id()).cloned()).unwrap_or_else(|| format!("{:#x}", p.id()));
                if !pipes.contains(&n) {
                    pipes.push(n);
                }
            }
            RenderCmd::Bind(Bind::Texture(_, t, _)) if !samples.contains(&t.id()) => samples.push(t.id()),
            _ => {}
        }
    }
    drop(names);
    let mut enc = cb.blit_command_encoder();
    let mut snaps = NAN_SNAPS.lock().unwrap_or_else(|e| e.into_inner());
    // before the pass: the float textures it samples too (index 100 + k), so a NaN that comes in shows where from
    if !after {
        let mut k = 0;
        let mut seen_tex: Vec<u64> = Vec::new();
        for c in cmds {
            let RenderCmd::Bind(Bind::Texture(_, t, _)) = c else { continue };
            if seen_tex.contains(&t.id()) || !float(t.descriptor().pixel_format) || t.descriptor().sample_count > 1 {
                continue;
            }
            seen_tex.push(t.id());
            let Ok(copy) = t.new_like() else { continue };
            let size = t.level_size(0);
            enc.copy_from_texture(t, 0, 0, [0, 0, 0], size, &copy, 0, 0, [0, 0, 0]);
            snaps.push(Locked(NanSnap {
                pass: pass_index,
                target: t.id(),
                copy,
                level: 0,
                slice: 0,
                pipes: pipes.clone(),
                samples: samples.clone(),
                after: false,
                index: 100 + k,
                load: if t.is_shadow() { "shadow".into() } else if t.backing().is_some() { "over-buffer".into() } else { "texture".into() },
            }));
            k += 1;
        }
    }
    for (index, c) in targets {
        let t = &c.texture;
        let Ok(copy) = t.new_like() else { continue };
        let size = t.level_size(c.level);
        enc.copy_from_texture(t, c.slice, c.level, [0, 0, 0], size, &copy, c.slice, c.level, [0, 0, 0]);
        snaps.push(Locked(NanSnap {
            pass: pass_index,
            target: t.id(),
            copy,
            level: c.level,
            slice: c.slice,
            pipes: pipes.clone(),
            samples: samples.clone(),
            after,
            index,
            load: format!("{:?}", c.load_action),
        }));
    }
    enc.end_encoding();
}

/// How many NaN/inf halves or floats a texture level holds (None: not readable).
fn nan_count(t: &Texture, level: u32, slice: u32) -> Option<u64> {
    let d = t.descriptor();
    let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
    let bpp = t.bytes_per_pixel();
    let mut px = vec![0u8; (w * h * bpp) as usize];
    t.get_bytes(&mut px, w * bpp, w * h * bpp, Region { origin: [0, 0, 0], size: [w, h, 1] }, level, slice).ok()?;
    Some(match d.pixel_format {
        25 | 65 | 115 => px.chunks(2).filter(|c| u16::from_le_bytes([c[0], c[1]]) & 0x7c00 == 0x7c00).count() as u64,
        _ => px.chunks(4).filter(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0x7f80_0000 == 0x7f80_0000).count() as u64,
    })
}

fn nan_check_compare(snaps: Vec<NanSnap>) {
    if snaps.is_empty() {
        return;
    }
    static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    // per pass: each float attachment's NaN/inf count before and after it
    let mut passes: Vec<(usize, Vec<(usize, String, String, Option<u64>, Option<u64>)>, String, String)> = Vec::new();
    let mut last_nan: HashMap<u64, u64> = HashMap::new();
    for s in &snaps {
        let n = nan_count(&s.copy, s.level, s.slice);
        if s.after {
            if let Some(n) = n {
                last_nan.insert(s.target, n);
            }
        }
        let d = s.copy.descriptor();
        let what = if s.index >= 100 {
            format!("s{} {:#x} f{} {}x{}", s.index - 100, s.target, d.pixel_format, d.width, d.height)
        } else {
            format!("c{} f{} {}x{}", s.index, d.pixel_format, d.width >> s.level, d.height >> s.level)
        };
        let k = match passes.iter().position(|p| p.0 == s.pass) {
            Some(k) => k,
            None => {
                let samples: Vec<String> = s
                    .samples
                    .iter()
                    .map(|id| format!("{id:#x}{}", match last_nan.get(id) { Some(0) => " (clean)", Some(_) => " (NaN)", None => "" }))
                    .collect();
                passes.push((s.pass, Vec::new(), s.pipes.join(" | "), samples.join(" ")));
                passes.len() - 1
            }
        };
        let att = &mut passes[k].1;
        let e = match att.iter().position(|a| a.0 == s.index) {
            Some(e) => e,
            None => {
                att.push((s.index, what, s.load.clone(), None, None));
                att.len() - 1
            }
        };
        if s.after {
            att[e].4 = n;
        } else {
            att[e].3 = n;
        }
    }
    for (pass, att, pipes, samples) in passes {
        // a pass that leaves NaN where there was none before it
        let made = att.iter().any(|a| a.0 < 100 && a.4.unwrap_or(0) > 0 && a.3.unwrap_or(0) == 0);
        if !made || TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 200 {
            continue;
        }
        let a: Vec<String> = att
            .iter()
            .map(|a| {
                let f = |n: Option<u64>| n.map_or("?".to_string(), |n| n.to_string());
                if a.0 >= 100 {
                    format!("{} ({}): {} NaN", a.1, a.2, f(a.3))
                } else {
                    format!("{} load {}: {} -> {}", a.1, a.2, f(a.3), f(a.4))
                }
            })
            .collect();
        note(&format!("nan check: pass {pass} makes NaN/inf: {}; pipelines: {pipes}; samples: {samples}", a.join(", ")));
    }
}

fn gmem_check_compare(c: GmemCheck) {
    let (w, h, bpp) = c.size;
    let n = (w * h * bpp) as usize;
    let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
    let region = Region { origin: [0, 0, 0], size: [w, h, 1] };
    if c.gmem.get_bytes(&mut a, w * bpp, w * h * bpp, region, 0, 0).is_err()
        || c.sysmem.get_bytes(&mut b, w * bpp, w * h * bpp, Region { origin: [0, 0, 0], size: [w, h, 1] }, 0, 0).is_err()
    {
        note(&format!("gmem check: could not read back ({})", c.what));
        return;
    }
    let (mut diff, mut maxd) = (0u64, 0u8);
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * bpp) as usize;
            let pa = &a[o..o + bpp as usize];
            let pb = &b[o..o + bpp as usize];
            if pa != pb {
                let m = pa.iter().zip(pb).map(|(p, q)| p.abs_diff(*q)).max().unwrap_or(0);
                maxd = maxd.max(m);
                // a difference of 1-2 is rounding, not a wrong pixel
                if m > 2 {
                    diff += 1;
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                }
            }
        }
    }
    static CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let k = CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if diff == 0 {
        if k % 50 == 0 {
            note(&format!("gmem check: {} passes checked; this one matches (largest byte difference {maxd}): {}", k + 1, c.what));
        }
        return;
    }
    let mut line = format!("gmem check: DIFFER {diff} pixels in [{x0},{y0} .. {x1},{y1}], largest byte difference {maxd}: {}", c.what);
    static DUMPED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let ms = (t.as_secs() % 86400) * 1000 + t.subsec_millis() as u64;
        let base = format!("/tmp/relish-gmemcheck-{ms:08}-{w}x{h}-b{bpp}");
        let _ = std::fs::write(format!("{base}-gmem.raw"), &a);
        let _ = std::fs::write(format!("{base}-sysmem.raw"), &b);
        line.push_str(&format!(" (images {base}-gmem.raw, -sysmem.raw)"));
    }
    note(&line);
}

fn flush_ranges(ranges: &[(usize, u64)]) {
    for &(p, n) in ranges {
        let skipped = crate::cpu_cache_flush_mapped(p as *const u8, n);
        if skipped != 0 {
            note_refusal(&format!("imported memory {p:#x}+{n} was unmapped while a command buffer used it ({skipped} bytes skipped)"));
        }
    }
}

/// Replays the recording on relish-metal (gallium) and flushes. The Recorded list is handed back so its objects
/// live until the GPU is done.
/// Debug only: a step of replay over 100 ms is noted (what it was, how long).
struct StepClock(Option<Instant>);
impl StepClock {
    fn new() -> StepClock {
        StepClock(debug_clock())
    }
    fn lap(&mut self, what: impl FnOnce() -> String) {
        if let Some(t) = self.0 {
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if ms > 100.0 {
                slow_note(&format!("replay step {} took {ms:.0} ms", what()));
            }
            self.0 = Some(Instant::now());
        }
    }
}

/// Draw culling (2026-12-19, after ios-redfin's HM_CULL=3, hakios-metal render.cpp cullNote/cullResolve, MIT): in a
/// render pass, a draw a later opaque rectangle covers completely is not drawn (neither replayed on the CPU nor run on
/// the GPU). Core Animation fills dirty rectangles and then draws the wallpaper (or a tile background) over them: on
/// ios-redfin culling those cut Control Center's GPU time from 15 to 8.2 ms (median). Rules, as theirs:
/// - a cover: CoreAnimation's fixed_vert_lph_spc vertex function (clip position = the 4x4 matrix in the first other
///   vertex buffer times attribute 0, float2 or float4 with w 1, one z), one instance, not indirect, cull mode none, one
///   axis-aligned rectangle (six vertices: two triangles sharing a diagonal, or a 4-vertex strip), and an opaque writer
///   (every attachment it writes with blending off and the full mask, no discard, no sample mask, no framebuffer read,
///   no memory writes). Its pixels for certain: the rectangle through the matrix and the viewport, rounded inward
///   (pixel centres, 1/64 px slack), within the viewport and scissor.
/// - a victim: writes some attachment, no memory writes, single sample, not indirect; its area the viewport and scissor
///   (and for fixed_vert_lph_spc its vertices' box rounded outward).
/// - culled when a later cover that is itself drawn overwrites every attachment it writes and holds its area, and no
///   draw in between that reads an attachment (framebuffer fetch, or sampling one) writes one the cover leaves.
/// Passes with a depth attachment, several viewports or multisampling are left alone.
/// /var/local/relish-nmb-no-cull: every draw drawn, as before (read per pass).
#[derive(Clone, Copy, Default)]
struct CullNote {
    victim: bool,
    cover: bool,
    full: bool,
    dead: bool,
    writes: u8,
    over: u8,
    reads: bool,
    r: [i32; 4],
    c: [i32; 4],
}

static CULLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// draw culling's analysis time, microseconds, for the frametimes replay line
static CULL_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// draw culling's counts since the last frametimes line: draws looked at, possible victims, quad draws whose box was
/// worked out (and of them one rectangle), covers, and why a quad draw's box could not be worked out
#[derive(Default)]
struct CullStats {
    draws: u64,
    victims: u64,
    boxes: u64,
    rects: u64,
    covers: u64,
    why: HashMap<&'static str, u64>,
}
static CULL_STATS: Mutex<Option<CullStats>> = Mutex::new(None);

/// The first quad draws whose box could not be worked out, as data (16 a process): what layout iOS 27's vertex
/// functions really have, if not fixed_vert_lph_spc's.
fn cull_sample(p: &RenderPipelineState, info: &crate::render::CullInfo, vbs: &HashMap<u32, CullVb<'_>>, c: &RenderCmd, vp: &[f64; 6], wh: (i32, i32), why: &str) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
        return;
    }
    let floats = |b: &[u8], n: usize| -> String {
        (0..n).filter_map(|j| f32_at(b, j * 4)).map(|f| format!("{f}")).collect::<Vec<_>>().join(",")
    };
    let mut bufs = Vec::new();
    let mut keys: Vec<&u32> = vbs.keys().collect();
    keys.sort();
    for k in keys {
        let b = vbs[k].bytes();
        bufs.push(format!("b{k}[{}]={}", b.map_or(0, |b| b.len()), b.map_or("-".to_string(), |b| floats(b, 24))));
    }
    let draw = match c {
        RenderCmd::Draw(ty, start, count, inst, base) => format!("draw {ty:?} start {start} count {count} inst {inst} base {base}"),
        RenderCmd::DrawIndexed(ty, count, it, _, off, inst, bv, bi) => {
            format!("indexed {ty:?} count {count} {it:?} off {off} inst {inst} basevertex {bv} baseinst {bi}")
        }
        _ => "?".to_string(),
    };
    note(&format!(
        "cull sample ({why}): {} attr0 {:?} writes {:#x} opaque {:#x} blends {} reads {:#x} side {}; {draw}; viewport {vp:?} target {}x{}; {}",
        render_name(p.id()).unwrap_or_default(),
        info.attr0,
        info.writes,
        info.opaque,
        info.blends,
        info.reads,
        info.side_effects,
        wh.0,
        wh.1,
        bufs.join(" ")
    ));
}

enum CullVb<'a> {
    Buf(&'a Buffer, u64),
    Bytes(&'a [u8]),
}

impl CullVb<'_> {
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            CullVb::Buf(b, off) => {
                let p = b.contents();
                if p.is_null() || *off >= b.length() {
                    return None;
                }
                Some(unsafe { std::slice::from_raw_parts(p.add(*off as usize), (b.length() - off) as usize) })
            }
            CullVb::Bytes(v) => Some(*v),
        }
    }
}

fn f32_at(b: &[u8], o: usize) -> Option<f32> {
    b.get(o..o + 4).map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// The vertex box of a fixed_vert_lph_spc draw in pixels, and whether it is one axis-aligned rectangle.
fn cull_vertex_box(
    info: &crate::render::CullInfo,
    vbs: &HashMap<u32, CullVb<'_>>,
    ty: PrimitiveType,
    count: u32,
    vertex: &dyn Fn(u32) -> Option<i64>,
    vp: &[f64; 6],
) -> std::result::Result<([f64; 4], bool), &'static str> {
    let (format, offset, bi, stride, per_vertex) = info.attr0.ok_or("no attribute 0")?;
    let comps = match format {
        29 => 2, // MTLVertexFormatFloat2
        31 => 4, // MTLVertexFormatFloat4
        _ => return Err("attribute 0 not float2/float4"),
    };
    let tri = ty == PrimitiveType::Triangle && count >= 3 && count <= 64 && count % 3 == 0;
    let strip = ty == PrimitiveType::TriangleStrip && count == 4;
    if !(tri || strip) {
        return Err("not a triangle list of <=64 or a 4-strip");
    }
    if !per_vertex || stride == 0 {
        return Err("attribute 0 not per vertex");
    }
    let src = vbs.get(&bi).ok_or("attribute 0's buffer unbound")?.bytes().ok_or("attribute 0's buffer not CPU-visible")?;
    // the transform: the first other vertex buffer of index below 8 holding 64 bytes
    let mut m = None;
    for k in 0..8u32 {
        if k == bi {
            continue;
        }
        if let Some(v) = vbs.get(&k) {
            let b = v.bytes().ok_or("matrix buffer not CPU-visible")?;
            if b.len() < 64 {
                return Err("matrix buffer under 64 bytes");
            }
            let mut mm = [0f32; 16];
            for (j, x) in mm.iter_mut().enumerate() {
                *x = f32_at(b, j * 4).ok_or("matrix read")?;
            }
            m = Some(mm);
            break;
        }
    }
    let m = m.ok_or("no matrix buffer")?;
    if m.iter().any(|x| !x.is_finite()) {
        return Err("matrix not finite");
    }
    if m[0] == 0.0 || m[5] == 0.0 || [1, 2, 3, 4, 6, 7, 8, 9, 11].iter().any(|&i| m[i] != 0.0) || m[15] != 1.0 {
        return Err("matrix not an axis-aligned 2D map");
    }
    if !(vp.iter().take(4).all(|v| v.is_finite()) && vp[2] > 0.0 && vp[3] > 0.0) {
        return Err("viewport");
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let (mut vx, mut vy) = ([0f32; 6], [0f32; 6]);
    let mut z0 = 0f32;
    for k in 0..count {
        let v = vertex(k).ok_or("index")?;
        if v < 0 {
            return Err("index");
        }
        let o = v as usize * stride as usize + offset as usize;
        let mut q = [0f32, 0.0, 0.0, 1.0];
        for (j, x) in q.iter_mut().enumerate().take(comps) {
            *x = f32_at(src, o + j * 4).ok_or("vertex past its buffer")?;
        }
        if q[3] != 1.0 || !q[0].is_finite() || !q[1].is_finite() || !q[2].is_finite() {
            return Err("vertex w not 1 or not finite");
        }
        if k == 0 {
            z0 = q[2];
        } else if q[2] != z0 {
            return Err("vertices of different z");
        }
        if k < 6 {
            vx[k as usize] = q[0];
            vy[k as usize] = q[1];
        }
        x0 = x0.min(q[0] as f64);
        x1 = x1.max(q[0] as f64);
        y0 = y0.min(q[1] as f64);
        y1 = y1.max(q[1] as f64);
    }
    let cz = m[10] as f64 * z0 as f64 + m[14] as f64;
    if !(0.0..=1.0).contains(&cz) {
        return Err("z outside the clip volume");
    }
    let ax = vp[0] + (m[0] as f64 * x0 + m[12] as f64 + 1.0) * 0.5 * vp[2];
    let bx = vp[0] + (m[0] as f64 * x1 + m[12] as f64 + 1.0) * 0.5 * vp[2];
    let ay = vp[1] + (1.0 - (m[5] as f64 * y0 + m[13] as f64)) * 0.5 * vp[3];
    let by = vp[1] + (1.0 - (m[5] as f64 * y1 + m[13] as f64)) * 0.5 * vp[3];
    let b = [ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)];
    if b.iter().any(|v| !(v.abs() < 1e6)) {
        return Err("box out of range");
    }
    // one rectangle: every vertex a corner; two triangles of three distinct corners sharing a diagonal, or a strip of
    // the four whose middle two are opposite
    let mut rect = false;
    if x0 < x1 && y0 < y1 && count == if tri { 6 } else { 4 } {
        let mut id = [0u32; 6];
        let mut ok = true;
        for k in 0..count as usize {
            let (lx, hx) = (vx[k] == x0 as f32, vx[k] == x1 as f32);
            let (ly, hy) = (vy[k] == y0 as f32, vy[k] == y1 as f32);
            if !(lx || hx) || !(ly || hy) {
                ok = false;
                break;
            }
            id[k] = (hx as u32) | ((hy as u32) << 1);
        }
        if ok {
            rect = if tri {
                let distinct = |a: u32, b: u32, c: u32| a != b && a != c && b != c;
                if !distinct(id[0], id[1], id[2]) || !distinct(id[3], id[4], id[5]) {
                    false
                } else {
                    let ma = (1u32 << id[0]) | (1 << id[1]) | (1 << id[2]);
                    let mb = (1u32 << id[3]) | (1 << id[4]) | (1 << id[5]);
                    let sh = ma & mb;
                    (ma | mb) == 15 && sh.count_ones() == 2 && (sh.trailing_zeros() ^ (31 - sh.leading_zeros())) == 3
                }
            } else {
                let all = (1u32 << id[0]) | (1 << id[1]) | (1 << id[2]) | (1 << id[3]);
                all == 15 && (id[1] ^ id[2]) == 3
            };
        }
    }
    Ok((b, rect))
}

/// The draws of a render pass a later cover hides (true: not drawn), by command index; empty: no culling.
fn cull_pass(pass: &RenderPassDescriptor, cmds: &[RenderCmd]) -> Vec<bool> {
    const SLACK: f64 = 1.0 / 64.0;
    if runtime_flag("no-cull") || pass.depth.is_some() {
        return Vec::new();
    }
    let Some(Some(c0)) = pass.colors.first() else { return Vec::new() };
    if c0.texture.descriptor().sample_count > 1 {
        return Vec::new();
    }
    let [w, h, _] = c0.texture.level_size(c0.level);
    let (w, h) = (w as i32, h as i32);
    let mut present = 0u8;
    let mut att_mem: Vec<usize> = Vec::new();
    for (i, c) in pass.colors.iter().enumerate().take(8) {
        if let Some(c) = c {
            present |= 1 << i;
            att_mem.push(c.texture.memory_id());
        }
    }
    let mut pso: Option<RenderPipelineState> = None;
    // nothing to cull without a cover: a pass none of whose pipelines is an opaque quad writer is left alone (most
    // passes; this analysis was 10% of the replay before, frametimes replay line of 307)
    if !cmds.iter().any(|c| matches!(c, RenderCmd::Pipeline(p) if p.is_quad() && p.cull_info().opaque != 0)) {
        return Vec::new();
    }
    let mut vbs: HashMap<u32, CullVb<'_>> = HashMap::new();
    // texture slots bound to one of the pass's attachments (their count: a draw then may read an attachment)
    let mut att_slots: HashMap<(u32, u32), bool> = HashMap::new();
    let mut att_bound = 0usize;
    let mut vp = [0.0, 0.0, w as f64, h as f64, 0.0, 1.0];
    let mut sc = [0i32, 0, w, h];
    let mut cull_none = true;
    let mut notes: Vec<(usize, CullNote)> = Vec::new();
    // CoreAnimation's quad vertex functions: iOS 16's fixed_vert_lph_spc (ios-redfin) and, assumed of the same layout
    // (the matrix in the first other vertex buffer times attribute 0), iOS 27's generated Vfx* ones; the box checks
    // refuse a layout that is not that, and the frametimes line counts why (cull_sample logs the first few)
    let is_fixed = |p: &RenderPipelineState| p.is_quad();
    let mut stats_guard = CULL_STATS.lock().unwrap_or_else(|e| e.into_inner());
    let stats = stats_guard.get_or_insert_with(CullStats::default);
    for (ci, c) in cmds.iter().enumerate() {
        match c {
            RenderCmd::Bind(Bind::Buffer(1, b, off, i)) => {
                vbs.insert(*i, CullVb::Buf(b, *off));
            }
            RenderCmd::Bind(Bind::Bytes(1, v, i)) => {
                vbs.insert(*i, CullVb::Bytes(v));
            }
            RenderCmd::Bind(Bind::Texture(s, t, i)) => {
                let is_att = att_mem.contains(&t.memory_id());
                if att_slots.insert((*s, *i), is_att).unwrap_or(false) {
                    att_bound -= 1;
                }
                if is_att {
                    att_bound += 1;
                }
            }
            RenderCmd::Bind(_) => {}
            RenderCmd::Pipeline(p) => pso = Some(p.clone()),
            RenderCmd::Viewport(v) => vp = *v,
            RenderCmd::Scissor(s) => {
                sc = [s[0] as i32, s[1] as i32, (s[0] + s[2]) as i32, (s[1] + s[3]) as i32];
            }
            RenderCmd::ViewportAt(..) | RenderCmd::ScissorAt(..) | RenderCmd::Gl(..) | RenderCmd::Patches(..) => return Vec::new(),
            RenderCmd::Raster(cull, _, _) => cull_none = *cull == CullMode::None,
            RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) | RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..) => {
                let Some(p) = &pso else { continue };
                let info = p.cull_info();
                let mut n = CullNote { writes: info.writes & present, ..Default::default() };
                let sampled = att_bound > 0;
                n.reads = info.reads != 0 || sampled;
                // the draw area: viewport (outward) within the scissor and the target
                let area = [
                    (vp[0].floor() as i32).max(sc[0]).max(0),
                    (vp[1].floor() as i32).max(sc[1]).max(0),
                    ((vp[0] + vp[2]).ceil() as i32).min(sc[2]).min(w),
                    ((vp[1] + vp[3]).ceil() as i32).min(sc[3]).min(h),
                ];
                n.r = area;
                let indirect = matches!(c, RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..));
                n.victim = n.writes != 0 && !info.side_effects && info.single_sample && !indirect;
                let geo = match c {
                    RenderCmd::Draw(ty, start, count, 1, _) if is_fixed(p) => {
                        let s = *start as i64;
                        Some(cull_vertex_box(&info, &vbs, *ty, *count, &|k| Some(s + k as i64), &vp))
                    }
                    RenderCmd::DrawIndexed(ty, count, it, ib, off, 1, bv, _) if is_fixed(p) => {
                        let p8 = ib.contents();
                        let isz = if *it == IndexType::UInt16 { 2usize } else { 4 };
                        if p8.is_null() || *off + (*count as u64) * isz as u64 > ib.length() {
                            Some(Err("index buffer not CPU-visible"))
                        } else {
                            let idx = unsafe { std::slice::from_raw_parts(p8.add(*off as usize), *count as usize * isz) };
                            let bv = *bv as i64;
                            Some(cull_vertex_box(
                                &info,
                                &vbs,
                                *ty,
                                *count,
                                &|k| {
                                    let k = k as usize * isz;
                                    let v = if isz == 2 {
                                        let t = u16::from_le_bytes([idx[k], idx[k + 1]]);
                                        if t == 0xffff {
                                            return None;
                                        }
                                        t as i64
                                    } else {
                                        let t = u32::from_le_bytes([idx[k], idx[k + 1], idx[k + 2], idx[k + 3]]);
                                        if t == u32::MAX {
                                            return None;
                                        }
                                        t as i64
                                    };
                                    Some(v + bv)
                                },
                                &vp,
                            ))
                        }
                    }
                    RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) if is_fixed(p) => Some(Err("instanced")),
                    _ => None,
                };
                stats.draws += 1;
                stats.victims += n.victim as u64;
                if let Some(Err(why)) = &geo {
                    *stats.why.entry(*why).or_insert(0) += 1;
                    cull_sample(p, &info, &vbs, c, &vp, (w, h), why);
                }
                if let Some(Ok((b, rect))) = geo {
                    stats.boxes += 1;
                    stats.rects += rect as u64;
                    // the pixels whose centres may lie inside the box: rounded outward, within the area
                    n.r[0] = n.r[0].max((b[0] - 0.5 - SLACK).ceil() as i32);
                    n.r[1] = n.r[1].max((b[1] - 0.5 - SLACK).ceil() as i32);
                    n.r[2] = n.r[2].min((b[2] - 0.5 + SLACK).floor() as i32 + 1);
                    n.r[3] = n.r[3].min((b[3] - 0.5 + SLACK).floor() as i32 + 1);
                    let over = info.opaque & present;
                    if rect && cull_none && !info.side_effects && over != 0 && over == n.writes {
                        // the pixels inside the rectangle for certain: rounded inward, within the area and the viewport
                        let c = [
                            area[0].max((b[0] - 0.5 + SLACK).ceil() as i32).max(vp[0].ceil() as i32),
                            area[1].max((b[1] - 0.5 + SLACK).ceil() as i32).max(vp[1].ceil() as i32),
                            area[2].min((b[2] - 0.5 - SLACK).floor() as i32 + 1).min((vp[0] + vp[2]).floor() as i32),
                            area[3].min((b[3] - 0.5 - SLACK).floor() as i32 + 1).min((vp[1] + vp[3]).floor() as i32),
                        ];
                        if c[0] < c[2] && c[1] < c[3] {
                            stats.covers += 1;
                            n.cover = true;
                            n.over = over;
                            n.c = c;
                            n.full = c == [0, 0, w, h];
                        }
                    }
                }
                if n.r[0] >= n.r[2] || n.r[1] >= n.r[3] {
                    n.r = [0; 4];
                }
                notes.push((ci, n));
            }
            _ => {}
        }
    }
    if !notes.iter().any(|(_, n)| n.cover) {
        return Vec::new();
    }
    let mut culled = 0u64;
    for di in (0..notes.len()).rev() {
        let o = notes[di].1;
        if o.dead || !o.cover {
            continue;
        }
        for ei in (0..di).rev() {
            let f = notes[ei].1;
            if f.dead || !f.victim || (f.writes & !o.over) != 0 || f.r[0] >= f.r[2] || f.r[1] >= f.r[3] {
                continue;
            }
            if f.r[0] < o.c[0] || f.r[1] < o.c[1] || f.r[2] > o.c[2] || f.r[3] > o.c[3] {
                continue;
            }
            // a drawn draw in between that reads an attachment and writes one the cover leaves, where it meets F
            let keep = notes[ei + 1..di].iter().any(|(_, q)| {
                !q.dead
                    && q.reads
                    && (q.writes & !o.over) != 0
                    && q.r[0] < f.r[2]
                    && f.r[0] < q.r[2]
                    && q.r[1] < f.r[3]
                    && f.r[1] < q.r[3]
            });
            if !keep {
                notes[ei].1.dead = true;
                culled += 1;
            }
        }
    }
    if culled == 0 {
        return Vec::new();
    }
    CULLED.fetch_add(culled, std::sync::atomic::Ordering::Relaxed);
    let mut dead = vec![false; cmds.len()];
    for (ci, n) in &notes {
        if n.dead {
            dead[*ci] = true;
        }
    }
    dead
}

/// Replays `recorded` onto `cb` after what it holds already (`keep`: the encoders eager replay put there); `finish`:
/// the command buffer is committed (gallium flush) at the end.
fn replay_into(
    mut cb: CommandBuffer,
    mut keep: Vec<Recorded>,
    recorded: Vec<Recorded>,
    snap: Option<(usize, Vec<Texture>)>,
    finish: bool,
) -> (CommandBuffer, Vec<Recorded>, Vec<(u64, Texture)>) {
    let mut step = StepClock::new();
    keep.reserve(recorded.len());
    // the frametimes switch turns the phase clock on too: launch logs a slow commit's phases
    // 343: the per-command phase clock only under /var/local/relish-nmb-frametimes-phases (was every frametimes run:
    // a clock read per replayed command, ~10 per draw with the draw phases, each a kernel trap on the phone, on the
    // encode thread that is now the frame's longest wait)
    let on = timing() || runtime_flag("frametimes-phases");
    let mut t = on.then(Instant::now);
    let mut snaps: Vec<(u64, Texture)> = Vec::new();
    for (ri, r) in recorded.into_iter().enumerate() {
        if crate::flags::SPARE && !unsafe { crate::ffi::darwin_memory_ready() } {
            cb.set_error(crate::NO_MEMORY.into());
            keep.push(r);
            continue;
        }
        // YCbCr surfaces written since they were converted (372): before the pass, not in the middle of it
        match &r {
            Recorded::Compute(cmds) => cmds.iter().for_each(|c| {
                if let ComputeCmd::Bind(Bind::Texture(_, t, _)) = c {
                    t.ycbcr_refresh();
                }
            }),
            Recorded::Render(_, cmds) => cmds.iter().for_each(|c| {
                if let RenderCmd::Bind(Bind::Texture(_, t, _)) = c {
                    t.ycbcr_refresh();
                }
            }),
            Recorded::Blit(cmds) => cmds.iter().for_each(|c| {
                if let BlitCmd::CopyTexture(t, ..) | BlitCmd::Mipmaps(t) = c {
                    t.ycbcr_refresh();
                }
            }),
        }
        if let Some((pi, texs)) = &snap {
            if *pi == ri {
                let mut enc = cb.blit_command_encoder();
                for tex in texs {
                    let d = tex.descriptor().clone();
                    if snaps.iter().any(|(id, _)| *id == tex.id()) || d.sample_count > 1 || tex.bytes_per_pixel() == 0 {
                        continue;
                    }
                    match tex.new_like() {
                        Ok(copy) => {
                            let slices = d.texture_type.layers(d.array_length);
                            for level in 0..d.mipmap_level_count.max(1) {
                                let size = tex.level_size(level);
                                for slice in 0..slices {
                                    enc.copy_from_texture(tex, slice, level, [0, 0, 0], size, &copy, slice, level, [0, 0, 0]);
                                }
                            }
                            snaps.push((tex.id(), copy));
                        }
                        Err(e) => note(&format!("capture: snapshot of texture {:#x}: {e}", tex.id())),
                    }
                }
                enc.end_encoding();
                note(&format!("capture: {} textures copied just before encoder {ri}", snaps.len()));
            }
        }
        match r {
            Recorded::Compute(cmds) => {
                let mut enc = cb.compute_command_encoder();
                for c in &cmds {
                    replay_yield();
                    match c {
                        ComputeCmd::Bind(b) => bind_compute(&mut enc, clone_bind(b)),
                        ComputeCmd::Pipeline(p) => enc.set_compute_pipeline_state(p),
                        ComputeCmd::Threadgroup(len, i) => enc.set_threadgroup_memory_length(*len, *i),
                        ComputeCmd::Imageblock(w, h) => enc.set_imageblock_size(*w, *h),
                        ComputeCmd::Dispatch(n, per, true) => enc.dispatch_threads(*n, *per),
                        ComputeCmd::Dispatch(n, per, false) => enc.dispatch_threadgroups(*n, *per),
                        ComputeCmd::DispatchIndirect(b, off, per) => enc.dispatch_threadgroups_indirect(b, *off, *per),
                    }
                    step.lap(|| format!("compute {}", match c {
                        ComputeCmd::Bind(_) => "bind",
                        ComputeCmd::Pipeline(_) => "pipeline",
                        ComputeCmd::Threadgroup(..) => "threadgroup memory",
                        ComputeCmd::Imageblock(..) => "imageblock size",
                        ComputeCmd::Dispatch(..) | ComputeCmd::DispatchIndirect(..) => "dispatch",
                    }));
                }
                enc.end_encoding();
                phase(on, 6, &mut t);
                keep.push(Recorded::Compute(cmds));
            }
            Recorded::Render(mut pass, cmds) => {
                let mut refused = None;
                if !runtime_flag("dont-care-raw") {
                    metal_dont_care_loads(&mut pass, &cmds);
                }
                let check = gmem_check_before(&mut cb, &pass, &cmds);
                if runtime_flag("nan-check") {
                    nan_snap(&mut cb, ri, &pass, &cmds, false);
                }
                if runtime_flag("glass-log") {
                    glass_snap(&mut cb, &pass, &cmds);
                }
                match cb.render_command_encoder(&pass) {
                    Ok(mut enc) => {
                        step.lap(|| "render pass begin".to_string());
                        if debug() {
                            // what the pass does, for a trace: its target, its draws, the rects it was cut to
                            let draws = cmds.iter().filter(|c| matches!(c, RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) | RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..) | RenderCmd::Patches(..))).count();
                            let rects: Vec<String> = cmds.iter().filter_map(|c| match c {
                                RenderCmd::Scissor(s) => Some(format!("{s:?}")),
                                _ => None,
                            }).take(6).collect();
                            let target = pass.colors.iter().flatten().next().map_or(0, |c| c.texture.id());
                            let mut sampled: Vec<u64> = Vec::new();
                            for c in &cmds {
                                if let RenderCmd::Bind(Bind::Texture(_, t, _)) = c {
                                    if !sampled.contains(&t.id()) {
                                        sampled.push(t.id());
                                    }
                                }
                            }
                            let sampled: Vec<String> = sampled.iter().map(|i| format!("{i:#x}")).collect();
                            let pipes: Vec<String> = cmds.iter().filter_map(|c| match c {
                                RenderCmd::Pipeline(p) => Some(format!("{:#x}", p.id())),
                                _ => None,
                            }).collect();
                            let load = pass.colors.iter().flatten().next().map_or("-".to_string(), |c| format!("{:?}", c.load_action));
                            dlog!(
                                "replay pass -> {target:#x} ({load}): {draws} draws, scissors {}; samples {}; pipelines {}",
                                rects.join(" "),
                                sampled.join(" "),
                                pipes.join(" ")
                            );
                        }
                        phase(on, 0, &mut t);
                        let mut cur_pipe: Option<u64> = None;
                        let tc = on.then(Instant::now);
                        let culled = cull_pass(&pass, &cmds);
                        if let Some(tc) = tc {
                            CULL_US.fetch_add(tc.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                            t = Some(Instant::now());
                        }
                        for (ci, c) in cmds.iter().enumerate() {
                            if culled.get(ci).copied().unwrap_or(false) {
                                continue;
                            }
                            replay_yield();
                            if let RenderCmd::Pipeline(p) = c {
                                cur_pipe = Some(p.id());
                            }
                            if matches!(
                                c,
                                RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) | RenderCmd::DrawIndirect(..) | RenderCmd::DrawIndexedIndirect(..) | RenderCmd::Patches(..)
                            ) && skip_draw(cur_pipe)
                            {
                                continue;
                            }
                            let which = match c {
                                RenderCmd::Bind(_) => 1,
                                RenderCmd::Pipeline(_) => 2,
                                RenderCmd::Draw(..)
                                | RenderCmd::DrawIndexed(..)
                                | RenderCmd::DrawIndirect(..)
                                | RenderCmd::DrawIndexedIndirect(..)
                                | RenderCmd::Patches(..) => 3,
                                _ => 4,
                            };
                            match c {
                                RenderCmd::Bind(b) => bind_render(&mut enc, clone_bind(b)),
                                RenderCmd::Pipeline(p) => enc.set_render_pipeline_state(p),
                                RenderCmd::DepthStencil(d) => enc.set_depth_stencil_state(d.as_ref()),
                                RenderCmd::Viewport(v) => enc.set_viewport(v[0], v[1], v[2], v[3], v[4], v[5]),
                                RenderCmd::Scissor(s) => enc.set_scissor_rect(s[0], s[1], s[2], s[3]),
                                RenderCmd::ViewportAt(i, v) => enc.set_viewport_at(*i, v[0], v[1], v[2], v[3], v[4], v[5]),
                                RenderCmd::ScissorAt(i, s) => enc.set_scissor_rect_at(*i, s[0], s[1], s[2], s[3]),
                                RenderCmd::Raster(cull, winding, lines) => {
                                    enc.set_cull_mode(*cull);
                                    enc.set_front_facing_winding(*winding);
                                    enc.set_triangle_fill_lines(*lines);
                                }
                                RenderCmd::StencilRef(f, b) => enc.set_stencil_reference_values(*f, *b),
                                RenderCmd::BlendColor(c) => enc.set_blend_color(*c),
                                RenderCmd::Draw(ty, start, count, inst, base) => enc.draw_primitives(*ty, *start, *count, *inst, *base),
                                RenderCmd::DrawIndexed(ty, count, it, ib, off, inst, bv, bi) => {
                                    enc.draw_indexed_primitives(*ty, *count, *it, ib, *off, *inst, *bv, *bi)
                                }
                                RenderCmd::DrawIndirect(ty, b, off) => enc.draw_primitives_indirect(*ty, b, *off),
                                RenderCmd::DrawIndexedIndirect(ty, it, ib, ioff, b, off) => {
                                    enc.draw_indexed_primitives_indirect(*ty, *it, ib, *ioff, b, *off)
                                }
                                RenderCmd::DepthClamp(clamp) => enc.set_depth_clamp(*clamp),
                                RenderCmd::Patches(p) => enc.draw_patches(p),
                                RenderCmd::TessFactors(f) => enc.set_tessellation_factor_buffer(f.clone()),
                                RenderCmd::TessScale(s) => enc.set_tessellation_factor_scale(*s),
                                RenderCmd::Gl(g, size) => enc.set_gl(g, *size),
                                RenderCmd::DepthBias(b, s, c) => enc.set_depth_bias(*b, *s, *c),
                            }
                            phase(on, which, &mut t);
                            step.lap(|| format!("render {}", ["", "bind", "pipeline", "draw", "state"][which]));
                        }
                        enc.end_encoding();
                        step.lap(|| "render pass end".to_string());
                        phase(on, 5, &mut t);
                    }
                    Err(e) => refused = Some(format!("render pass: {e}")),
                }
                if let Some(e) = refused {
                    cb.set_error(e);
                }
                if let Some(c) = check {
                    gmem_check_after(&mut cb, &pass, &cmds, c);
                }
                if runtime_flag("nan-check") {
                    nan_snap_after(&mut cb, ri, &pass, &cmds);
                }
                keep.push(Recorded::Render(pass, cmds));
            }
            Recorded::Blit(cmds) => {
                let mut enc = cb.blit_command_encoder();
                let mut run = false;
                for (i, c) in cmds.iter().enumerate() {
                    let copies = matches!(c, BlitCmd::CopyBuffer(..))
                        && (run || matches!(cmds.get(i + 1), Some(BlitCmd::CopyBuffer(..))));
                    if copies != run {
                        enc.copy_run(copies);
                        run = copies;
                    }
                    match c {
                        BlitCmd::CopyBuffer(s, so, d, dof, n) => enc.copy_from_buffer(s, *so, d, *dof, *n),
                        BlitCmd::Fill(b, start, end, v) => enc.fill_buffer(b, *start..*end, *v),
                        BlitCmd::CopyTexture(s, ss, sl, so, size, d, ds, dl, dorig) => {
                            if debug() {
                                dlog!(
                                    "blit copy texture {:#x} slice {ss} level {sl} at {so:?} size {size:?} -> {:#x} slice {ds} level {dl} at {dorig:?}",
                                    s.id(),
                                    d.id()
                                );
                            }
                            enc.copy_from_texture(s, *ss, *sl, *so, *size, d, *ds, *dl, *dorig)
                        }
                        BlitCmd::Mipmaps(t) => enc.generate_mipmaps(t),
                        BlitCmd::Compressed(c) => enc.copy_compressed(
                            &c.buf,
                            c.taken.as_deref(),
                            c.offset,
                            c.bytes_per_row,
                            &c.tex,
                            c.slice,
                            c.level,
                            c.region,
                            c.to_texture,
                        ),
                    }
                    step.lap(|| format!("blit {}", match c {
                        BlitCmd::CopyBuffer(..) => "copy buffer",
                        BlitCmd::Fill(..) => "fill",
                        BlitCmd::CopyTexture(..) => "copy texture",
                        BlitCmd::Mipmaps(..) => "mipmaps",
                        BlitCmd::Compressed(..) => "copy compressed",
                    }));
                }
                if run {
                    enc.copy_run(false);
                }
                enc.end_encoding();
                phase(on, 6, &mut t);
                keep.push(Recorded::Blit(cmds));
            }
        }
    }
    step.lap(|| "last encoder end".to_string());
    if !finish {
        return (cb, keep, snaps);
    }
    cb.commit();
    // RELISH_NMB_SUBMIT_NOW=1 (or /var/local/relish-nmb-submit-now): the kernel gets the work before commit returns
    // instead of at the completion thread's first fence wait. Off: it did not stop WindowServer's black flicker, made
    // each commit wait for one of the kernel's 8 job slots (50-160 ms a commit, 2026-12-11) and WindowServer crashed
    // in a commit with it on.
    static NOW: OnceLock<bool> = OnceLock::new();
    if *NOW.get_or_init(|| std::env::var_os("RELISH_NMB_SUBMIT_NOW").is_some()) || runtime_flag("submit-now") {
        cb.submit_now();
    }
    // /var/local/relish-nmb-wait-idle: commit returns only once the GPU has finished the work (a test: whether what
    // goes wrong on screen is a frame used before its drawing finished, or drawing that is wrong)
    if runtime_flag("wait-idle") {
        cb.wait_until_completed();
    }
    step.lap(|| "commit (gallium flush and kernel submit)".to_string());
    phase(on, 7, &mut t);
    (cb, keep, snaps)
}

fn clone_bind(b: &Bind) -> Bind {
    match b {
        Bind::Buffer(s, buf, off, i) => Bind::Buffer(*s, buf.clone(), *off, *i),
        Bind::Bytes(s, v, i) => Bind::Bytes(*s, v.clone(), *i),
        Bind::Texture(s, t, i) => Bind::Texture(*s, t.clone(), *i),
        Bind::Sampler(s, smp, i) => Bind::Sampler(*s, smp.clone(), *i),
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_commit(c: *mut NmbCommandBuffer) -> bool {
    entry_split(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        if cb.committed {
            return Err("commit of a committed command buffer".into());
        }
        if cb.open {
            return Err("commit with an encoder still open".into());
        }
        cb.committed = true;
        stall_watch_commit();
        let t_commit = timing().then(Instant::now);
        *cb.shared.state.lock().unwrap_or_else(|e| e.into_inner()) = (3, None); // scheduled
        let pending = Pending {
            queue: cb.queue.clone(),
            recorded: std::mem::take(&mut cb.recorded),
            shared: cb.shared.clone(),
            completed: std::mem::take(&mut cb.completed),
            scheduled: std::mem::take(&mut cb.scheduled),
            signals: std::mem::take(&mut cb.signals),
            t_commit,
            t_commit_dbg: debug_clock(),
            eager: cb.eager.take(),
            eager_imp: cb.eager_imp.take(),
        };
        let waits = std::mem::take(&mut cb.waits);
        // 340: on the replay thread, behind this process's earlier encoders and commits (the order is kept)
        if replay_thread_on() {
            replay_send(ReplayJob::Commit { id: cb.replay_id, pending, waits });
            return Ok(true);
        }
        if waits.iter().all(|(e, v)| e.value() >= *v) {
            for (f, ctx) in launch(pending)? {
                later(move || unsafe { f(ctx as *mut c_void) });
            }
            return Ok(true);
        }
        // encodeWaitForEvent: the work starts once every event reaches its value; a thread waits for that off the
        // caller's (Metal's commit does not block), then replays under the lock. Bounded, so a signal that never
        // comes delays the work instead of losing it.
        let pending = Locked(pending);
        std::thread::Builder::new()
            .name("relish-nmb-event-wait".into())
            .spawn(move || {
                for (e, v) in &waits {
                    if !e.wait(*v, 2000) {
                        note(&format!("a command buffer's event wait for value {v} timed out (2 s): it runs anyway"));
                    }
                }
                let pending = pending;
                let scheduled = {
                    let _g = big();
                    match launch(pending.0) {
                        Ok(s) => s,
                        Err(e) => {
                            note(&format!("a command buffer that waited on an event: {e}"));
                            Vec::new()
                        }
                    }
                };
                run_later();
                for (f, ctx) in scheduled {
                    unsafe { f(ctx as *mut c_void) };
                }
            })
            .map_err(|e| format!("the event wait thread: {e}"))?;
        Ok(true)
    })
}

/// A committed command buffer's work, replayed once nothing holds it back.
struct Pending {
    queue: CommandQueue,
    recorded: Vec<Recorded>,
    shared: Arc<CbShared>,
    completed: Vec<Handler>,
    scheduled: Vec<Handler>,
    signals: Vec<(Arc<EventInner>, u64)>,
    t_commit: Option<Instant>,
    /// commit time with debug on (slow_note: commit to submit)
    t_commit_dbg: Option<Instant>,
    /// the encoders eager replay already put on a gallium command buffer (eager_replay)
    eager: Option<(CommandBuffer, Vec<Recorded>)>,
    /// 341: their imported ranges, merged (None: walked again at commit, as before)
    eager_imp: Option<Imported>,
}

/// 346: patch 0037's switch, as the C side reads it: batches touching shared BOs deferred. 348 (patch 0039): only
/// under /var/local/relish-nmb-defer-shared. 353 (patch 0040): deferred unless /var/local/relish-nmb-flush-shared.
fn defer_shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::path::Path::new("/var/local/relish-nmb-flush-shared").exists())
}

/// 353: with the shared batches deferred, the deferred submits are pushed to the submit queue after every this many
/// encoders replayed early into a command buffer (and at its commit), so the GPU starts on a frame's first passes while
/// the rest are replayed. /var/local/relish-nmb-flush-every holds the number (default 4; read once).
fn flush_every() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::fs::read_to_string("/var/local/relish-nmb-flush-every").ok().and_then(|s| s.trim().parse().ok()).filter(|n| *n > 0).unwrap_or(4)
    })
}

/// 348: freedreno's threaded submit is on (darwin_device.c) unless /var/local/relish-nmb-sync-submit exists
fn threaded_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::path::Path::new("/var/local/relish-nmb-sync-submit").exists())
}

/// Replays `p` onto gallium and hands it to the completion thread (the big lock held); its scheduled handlers, for the
/// caller to run outside the lock.
fn launch(mut p: Pending) -> Result<Vec<Handler>> {
    let frame_start = runtime_flag("frametimes").then(Instant::now);
    let run_start = frame_start.map(|_| thread_cpu_ns());
    // frametimes: the phase sums and compile counts before this commit, for the slow-commit line below
    let phases_before = frame_start.map(|_| {
        *COMPILES.lock().unwrap_or_else(|e| e.into_inner()) = [(0, 0.0); 4];
        (
            *PHASES.lock().unwrap_or_else(|e| e.into_inner()),
            *crate::render::DRAW_PHASES.lock().unwrap_or_else(|e| e.into_inner()),
            shader_stats(),
        )
    });
    // the commit flush and the mirrors: the encoders not replayed early (eager_replay flushed its own); the completion
    // flush: every encoder of the command buffer
    let commit_imp = imported_ranges(&p.recorded);
    let mirrors = commit_imp.mirrors.clone();
    let (ranges, attachment_only) = match p.eager.as_mut() {
        // 341: the early encoders' ranges kept from their replay, merged with the rest's
        Some((_, early)) if !early.is_empty() && p.eager_imp.is_some() && !runtime_flag("eager-imp-off") => {
            let imp = merge_imported(p.eager_imp.take().unwrap(), &commit_imp);
            (completion_ranges(&imp), imp.attachment_only)
        }
        Some((_, early)) if !early.is_empty() => {
            let n = early.len();
            let mut all = std::mem::take(early);
            all.append(&mut p.recorded);
            let imp = imported_ranges(&all);
            p.recorded = all.split_off(n);
            *early = all;
            (completion_ranges(&imp), imp.attachment_only)
        }
        _ => (completion_ranges(&commit_imp), commit_imp.attachment_only.clone()),
    };
    // mirrored no-copy buffers: the caller's bytes in before the replay that reads them
    for m in &mirrors {
        m.mirror_in();
    }
    // shadow textures (Buffer::new_texture over rows the a6xx cannot take): the buffer's rows copied in on the GPU at
    // the start of the command buffer and the written ones back out at its end, in the queue's order
    // (Texture::shadow_stage). /var/local/relish-nmb-shadow-cpu: the CPU copies at commit and completion instead, as
    // before 2026-12-13 (a test).
    let shadows = shadow_textures(&p.recorded);
    let mut cpu_shadows: Vec<Texture> = Vec::new();
    if runtime_flag("shadow-cpu") {
        for (t, _) in &shadows {
            t.shadow_upload();
        }
        cpu_shadows = shadows.into_iter().filter(|(_, w)| *w).map(|(t, _)| t).collect();
    } else if !shadows.is_empty() {
        let (mut pre, mut post) = (Vec::new(), Vec::new());
        for (t, written) in &shadows {
            let (Some((offset, pitch)), Some(b)) = (t.shadow_layout(), t.backing()) else { continue };
            match t.shadow_stage() {
                Ok((staging, rows, spitch)) => {
                    let d = t.descriptor();
                    let row = d.width as u64 * t.bytes_per_pixel() as u64;
                    let extent = [d.width, d.height, 1];
                    for y in 0..d.height as u64 {
                        pre.push(BlitCmd::CopyBuffer(b.clone(), offset + y * pitch as u64, staging.clone(), y * spitch as u64, row));
                    }
                    pre.push(BlitCmd::CopyTexture(rows.clone(), 0, 0, [0, 0, 0], extent, t.clone(), 0, 0, [0, 0, 0]));
                    if *written {
                        post.push(BlitCmd::CopyTexture(t.clone(), 0, 0, [0, 0, 0], extent, rows.clone(), 0, 0, [0, 0, 0]));
                        for y in 0..d.height as u64 {
                            post.push(BlitCmd::CopyBuffer(staging.clone(), y * spitch as u64, b.clone(), offset + y * pitch as u64, row));
                        }
                    }
                }
                Err(e) => {
                    static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        note(&format!("shadow texture: no staging rows ({e}); copied on the CPU"));
                    }
                    t.shadow_upload();
                    if *written {
                        cpu_shadows.push(t.clone());
                    }
                }
            }
        }
        if !pre.is_empty() {
            p.recorded.insert(0, Recorded::Blit(pre));
        }
        if !post.is_empty() {
            p.recorded.push(Recorded::Blit(post));
        }
    }
    let shadows = cpu_shadows;
    glass_log(&p.recorded);
    let capture = if debug() && runtime_flag("capture") { capture_scan(&p.recorded) } else { None };
    if debug() {
        dlog!("commit: {} encoders, imported memory {:?}", p.recorded.len(), ranges);
    }
    // /var/local/relish-nmb-no-commit-flush: a test (the commit flush left out)
    if !runtime_flag("no-commit-flush") {
        flush_ranges_for_commit(&commit_imp.ranges, &commit_imp);
    }
    // every render pass straight to memory or tiled in GMEM: force_sysmem()
    unsafe { crate::ffi::rg_set_force_sysmem(force_sysmem()) };
    // /var/local/relish-nmb-nobin: GMEM without the hardware binning pass (every bin drawn in full; a test: whether bins
    // the visibility stream marked empty are what goes stale)
    unsafe { crate::ffi::rg_set_binning(!runtime_flag("nobin")) };
    // /var/local/relish-nmb-alias-sample-flush: pending work flushed before a texture over a buffer is sampled (a test)
    unsafe { crate::ffi::rg_set_alias_sample_flush(runtime_flag("alias-sample-flush")) };
    let encoders = p.recorded.len();
    let draws_n = p.recorded.iter().map(|r| if let Recorded::Render(_, c) = r { c.len() } else { 0 }).sum::<usize>();
    let t_replay = frame_start.map(|_| Instant::now());
    let t = debug_clock();
    // the captured draw's textures as they are when its pass runs (not after the whole command buffer, which later
    // passes may change): copied just before that pass; /var/local/relish-nmb-capture-late: read after, as before
    let snap = capture.as_ref().filter(|_| !runtime_flag("capture-late")).map(|c| {
        let mut texs: Vec<Texture> =
            c.binds.iter().filter_map(|b| if let Bind::Texture(_, t, _) = b { Some(t.clone()) } else { None }).collect();
        if let Some(w) = &c.whole {
            texs.extend(w.attachments.iter().map(|a| a.1.clone()));
            for d in &w.draws {
                texs.extend(d.binds.iter().filter_map(|b| if let Bind::Texture(_, t, _) = b { Some(t.clone()) } else { None }));
            }
        }
        (c.pass, texs)
    });
    let (gcb, early) = p.eager.take().unwrap_or_else(|| (p.queue.command_buffer(), Vec::new()));
    let (done, keep, snaps) = replay_into(gcb, early, p.recorded, snap, true);
    let capture = capture.map(|mut c| {
        if let Some(w) = c.whole.as_mut() {
            for a in w.attachments.iter_mut() {
                if let Some((_, s)) = snaps.iter().find(|(id, _)| *id == a.1.id()) {
                    a.1 = s.clone();
                }
            }
            for d in w.draws.iter_mut() {
                for b in d.binds.iter_mut() {
                    if let Bind::Texture(_, t, _) = b {
                        if let Some((_, s)) = snaps.iter().find(|(id, _)| *id == t.id()) {
                            *t = s.clone();
                        }
                    }
                }
            }
        }
        for b in c.binds.iter_mut() {
            if let Bind::Texture(_, t, _) = b {
                if let Some((_, s)) = snaps.iter().find(|(id, _)| *id == t.id()) {
                    *t = s.clone();
                }
            }
        }
        c
    });
    let ms = ms_since(t);
    if ms > 50.0 {
        slow_note(&format!("replay of {encoders} encoders took {ms:.0} ms"));
    }
    if let (Some(start), Some(t_replay), Some((p0, d0, s0))) = (frame_start, t_replay, phases_before) {
        slow_commit_note(start, t_replay, encoders, draws_n, p0, d0, s0);
    }
    if let Some(c) = p.t_commit_dbg {
        let total = c.elapsed().as_secs_f64() * 1000.0;
        if total > 100.0 {
            slow_note(&format!("commit to submit {total:.0} ms (replay {ms:.0} ms)"));
        }
    }
    // 346: with patch 0037 deferring the batches that touch shared surfaces too, the command buffer's work goes to the
    // kernel here, before commit returns and its scheduled handlers run: an app's waitUntilScheduled then promises the
    // render server work the kernel already has. Left to the submit thread (345) it could come after the render
    // server's own job that samples the surface: flicker across everything. One merged submit per command buffer on
    // this thread instead of one per pass into a surface (~8 a frame in 344). Not under
    // /var/local/relish-nmb-flush-shared (the passes into surfaces then go at once, and the rest on the submit thread).
    let words = done.fence_words();
    let presubmitted = match words {
        // 348: also with the threaded submit: the queue has the command buffer's work in the kernel before commit
        // returns (the wait is for the queue to catch up)
        Some(w) if (defer_shared() || threaded_submit()) && !runtime_flag("lazy-submit") => {
            let t = Instant::now();
            let _ = fence_wait_detached(w, 1);
            wait_stat(5, t, "");
            true
        }
        _ => false,
    };
    let job = InFlight {
        words,
        presubmitted,
        cb: Locked((done, keep)),
        shared: p.shared,
        completed: p.completed,
        ranges,
        attachment_only,
        frame: frame_start.map(|t| (t, Instant::now(), thread_cpu_ns().saturating_sub(run_start.unwrap_or(0)))),
        times: p.t_commit.map(|t| (t, Instant::now())),
        signals: p.signals,
        capture: Locked(capture),
        shadows: Locked(shadows),
        mirrors: Locked(mirrors),
        checks: std::mem::take(&mut *GMEM_CHECKS.lock().unwrap_or_else(|e| e.into_inner())),
        nans: std::mem::take(&mut *NAN_SNAPS.lock().unwrap_or_else(|e| e.into_inner())),
    };
    submitter().lock().unwrap_or_else(|e| e.into_inner()).send(job).map_err(|_| "the submit thread is gone")?;
    Ok(p.scheduled)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_enqueue(c: *mut NmbCommandBuffer) -> bool {
    entry_split(false, || {
        let cb = unsafe { obj_mut(c, "command buffer") }?;
        let mut st = cb.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.0 == 0 {
            st.0 = 1; // enqueued
        }
        Ok(true)
    })
}

/// Scheduling happens inside commit, so once committed it has happened.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_wait_scheduled(c: *mut NmbCommandBuffer) -> bool {
    // 341: no driver lock (the command buffer's shared state is its own, behind its own mutex): Core Animation's
    // waitUntilScheduled waited here for the lock behind the encode thread's replays, up to 29 ms (slow entries
    // nmb_command_buffer_wait_scheduled, pull340.txt). /var/local/relish-nmb-heap-queries-locked: locked, as before.
    let shared = entry_unlocked(None, || Ok(Some(unsafe { obj(c, "command buffer") }?.shared.clone())));
    shared.is_some_and(|s| s.state.lock().unwrap_or_else(|e| e.into_inner()).0 >= 3)
}

/// 0 completed in time, 1 timed out (timeout_ms 0: no bound). Waits without the lock.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_wait(c: *mut NmbCommandBuffer, timeout_ms: u64) -> i32 {
    // 341: the lookup without the driver lock, as nmb_command_buffer_wait_scheduled
    let Some(shared) = entry_unlocked(None, || {
        let cb = unsafe { obj(c, "command buffer") }?;
        if !cb.committed {
            return Err("wait on a command buffer that was not committed".into());
        }
        Ok(Some(cb.shared.clone()))
    }) else {
        return 1;
    };
    let t_wait = Instant::now();
    let _timed = Timed(3, t_wait, "cb wait");
    let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    let deadline = (timeout_ms != 0).then(|| std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms));
    while st.0 < 4 {
        match deadline {
            None => st = shared.done.wait(st).unwrap_or_else(|e| e.into_inner()),
            Some(d) => {
                let now = std::time::Instant::now();
                if now >= d {
                    return 1;
                }
                st = shared.done.wait_timeout(st, d - now).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_status(c: *const NmbCommandBuffer) -> u64 {
    unsafe { c.as_ref() }.map_or(5, |cb| cb.shared.state.lock().unwrap_or_else(|e| e.into_inner()).0)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_error(c: *const NmbCommandBuffer, out: *mut c_char, size: usize) -> usize {
    let Some(cb) = (unsafe { c.as_ref() }) else { return 0 };
    let st = cb.shared.state.lock().unwrap_or_else(|e| e.into_inner());
    st.1.as_deref().map_or(0, |e| copy_out(e, out, size))
}

/// MTLCommandBufferErrorInternal (1) for a failure, 0 for none
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_metal_error_code(c: *const NmbCommandBuffer) -> u64 {
    (unsafe { nmb_command_buffer_status(c) } == 5) as u64
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_gpu_time(_c: *const NmbCommandBuffer, _end: bool) -> f64 {
    0.0
}

/// Dependencies are not tracked per resource yet: "unknown, wait".
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_uses_buffer(_c: *const NmbCommandBuffer, _b: *const NmbBuffer) -> i32 {
    -1
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_uses_texture(_c: *const NmbCommandBuffer, _t: *const NmbTexture) -> i32 {
    -1
}

// ---- encoders ---------------------------------------------------------------------------------------------------

/// 410: the lists of finished render encoders, emptied, for the next ones (a list grown from nothing was copied 5 times on its way to 64 commands)
struct Spare(Vec<Vec<RenderCmd>>);
unsafe impl Send for Spare {} // (they are empty)
static SPARE: Mutex<Spare> = Mutex::new(Spare(Vec::new()));

fn spare_cmds() -> Vec<RenderCmd> {
    if !crate::flags::CHEAP {
        return Vec::new();
    }
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).0.pop().unwrap_or_else(|| Vec::with_capacity(64))
}

fn keep_cmds(mut cmds: Vec<RenderCmd>) {
    cmds.clear();
    // (at most 32 of at most 512 commands: under 2 MB)
    if (1..=512).contains(&cmds.capacity()) {
        let mut s = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if s.0.len() < 32 {
            s.0.push(cmds);
        }
    }
}

fn new_encoder(c: *mut NmbCommandBuffer, kind: EncKind) -> Result<*mut NmbEncoder> {
    let cb = unsafe { obj_mut(c, "command buffer") }?;
    if cb.committed {
        return Err("an encoder on a committed command buffer".into());
    }
    if cb.open {
        return Err("an encoder while another is open".into());
    }
    cb.open = true;
    Ok(boxed(NmbEncoder { cb: c, kind, slots: HashMap::new(), args: None }))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_encoder_new(c: *mut NmbCommandBuffer) -> *mut NmbEncoder {
    entry_split(std::ptr::null_mut(), || new_encoder(c, EncKind::Compute(Vec::new())))
}

/// MTLDispatchTypeConcurrent and Serial both run in order here.
#[no_mangle]
pub unsafe extern "C" fn nmb_compute_encoder_with_dispatch(c: *mut NmbCommandBuffer, _dispatch_type: u64) -> *mut NmbEncoder {
    entry_split(std::ptr::null_mut(), || new_encoder(c, EncKind::Compute(Vec::new())))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_encoder_new(c: *mut NmbCommandBuffer) -> *mut NmbEncoder {
    entry_split(std::ptr::null_mut(), || new_encoder(c, EncKind::Blit(Vec::new())))
}

#[repr(C)]
pub struct NmbPassAttachment {
    texture: *mut NmbTexture,
    level: u64,
    slice: u64,
    depth_plane: u64,
    load: u64,
    store: u64,
    clear: [f64; 4],
    resolve_texture: *mut NmbTexture,
    resolve_level: u64,
    resolve_slice: u64,
    resolve_depth_plane: u64,
    resolve_filter: u64,
}
#[repr(C)]
pub struct NmbRenderPassDescriptor {
    colors: [NmbPassAttachment; 8],
    depth: NmbPassAttachment,
    stencil: NmbPassAttachment,
    width: u64,
    height: u64,
    array_length: u64,
    samples: u64,
    visibility: *mut NmbBuffer,
    tile_width: u64,
    tile_height: u64,
    imageblock_sample_length: u64,
    threadgroup_memory_length: u64,
}

fn load(l: u64) -> LoadAction {
    match l {
        1 => LoadAction::Load,
        2 => LoadAction::Clear,
        _ => LoadAction::DontCare,
    }
}

fn pass(n: &NmbRenderPassDescriptor) -> Result<RenderPassDescriptor> {
    let mut colors = Vec::new();
    for a in &n.colors {
        let Some(t) = (unsafe { a.texture.as_ref() }) else {
            colors.push(None);
            continue;
        };
        // MTLStoreActionMultisampleResolve 2, StoreAndMultisampleResolve 3
        let resolve = match (unsafe { a.resolve_texture.as_ref() }, a.store) {
            (Some(r), 2 | 3) => Some((r.tex.clone(), a.resolve_level as u32, a.resolve_slice as u32)),
            _ => None,
        };
        colors.push(Some(ColorAttachment {
            texture: t.tex.clone(),
            level: a.level as u32,
            slice: (a.slice + a.depth_plane) as u32,
            load_action: load(a.load),
            clear_color: a.clear,
            resolve,
            resolve_flip: false,
        }));
    }
    while colors.last().is_some_and(|c| c.is_none()) {
        colors.pop();
    }
    let ds = unsafe { n.depth.texture.as_ref() }.map(|t| (t, &n.depth)).or(unsafe { n.stencil.texture.as_ref() }.map(|t| (t, &n.stencil)));
    let depth = ds.map(|(t, a)| DepthAttachment {
        texture: t.tex.clone(),
        level: a.level as u32,
        slice: a.slice as u32,
        load_action: if n.depth.texture.is_null() { LoadAction::DontCare } else { load(n.depth.load) },
        clear_depth: n.depth.clear[0],
        stencil_load_action: if n.stencil.texture.is_null() { LoadAction::DontCare } else { load(n.stencil.load) },
        clear_stencil: n.stencil.clear[0] as u32,
        stencil: unsafe { n.stencil.texture.as_ref() }.filter(|s| s.tex.id() != t.tex.id()).map(|s| s.tex.clone()),
    });
    Ok(RenderPassDescriptor { colors, depth })
}



#[no_mangle]
pub unsafe extern "C" fn nmb_render_encoder_new(c: *mut NmbCommandBuffer, desc: *const NmbRenderPassDescriptor) -> *mut NmbEncoder {
    entry_split(std::ptr::null_mut(), || {
        let n = unsafe { obj(desc, "pass descriptor") }?;
        if debug() {
            let a = |x: &NmbPassAttachment| {
                let id = unsafe { x.texture.as_ref() }.map_or(0, |t| t.tex.id());
                format!("{id:#x} l{} s{} load {} store {}", x.level, x.slice, x.load, x.store)
            };
            dlog!("render pass {}x{} samples {}: c0 {} | c1 {} | depth {} | stencil {}", n.width, n.height, n.samples,
                      a(&n.colors[0]), a(&n.colors[1]), a(&n.depth), a(&n.stencil));
        }
        let mut p = pass(n)?;
        if crate::flags::MORE && p.colors.is_empty() && p.depth.is_none() && n.width > 0 && n.height > 0 {
            // 415: a pass for what its functions write into buffers and textures: a target of a byte a pixel that nobody sees
            let mut d = TextureDescriptor::new_2d(10, n.width.min(16384) as u32, n.height.min(16384) as u32, false);
            d.usage = crate::USAGE_RENDER_TARGET;
            if n.samples > 1 {
                (d.texture_type, d.sample_count) = (TextureType::D2Multisample, n.samples as u32);
            }
            let texture = Device(unsafe { obj(c, "command buffer") }?.queue.dev.0.clone()).new_texture(&d)?;
            p.colors.push(Some(ColorAttachment {
                texture,
                level: 0,
                slice: 0,
                load_action: LoadAction::DontCare,
                clear_color: [0.0; 4],
                resolve: None,
                resolve_flip: false,
            }));
        }
        if p.colors.is_empty() && p.depth.is_none() {
            return Err("a render pass without attachments is not supported yet".into());
        }
        let e = new_encoder(c, EncKind::Render(Some(p), spare_cmds()))?;
        if let Some(vb) = unsafe { n.visibility.as_ref() } {
            let area = n.width.max(1) * n.height.max(1) * n.samples.max(1);
            VIS.lock().unwrap_or_else(|e| e.into_inner()).push((e as usize, Locked(vb.buf.clone()), area));
            VIS_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(e)
    })
}

/// 358: visibility result buffers (occlusion queries), answered "visible": the render encoders with one, by encoder,
/// with the pass's area (samples). setVisibilityResultMode: Boolean writes 1 and Counting the pass's area at its offset
/// when it is set, so a game culling by them draws everything (correct, if not the saving it hoped for) instead of
/// being refused (minecraftpe, 2026-12-20: "visibility result buffers are not supported yet", a black screen).
static VIS: Mutex<Vec<(usize, Locked<Buffer>, u64)>> = Mutex::new(Vec::new());
static VIS_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_end(e: *mut NmbEncoder) -> bool {
    entry_split(false, || {
        if e.is_null() {
            return Err("encoder is null".into());
        }
        // 358: its visibility buffer forgotten (VIS)
        if VIS_N.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            let mut v = VIS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = v.iter().position(|x| x.0 == e as usize) {
                v.swap_remove(i);
                VIS_N.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let enc = unsafe { Box::from_raw(e) };
        let cb = unsafe { obj_mut(enc.cb, "command buffer") }?;
        cb.open = false;
        cb.recorded.push(match enc.kind {
            EncKind::Compute(c) => Recorded::Compute(c),
            EncKind::Render(p, c) => Recorded::Render(p.ok_or("render encoder without its pass")?, c),
            EncKind::Blit(c) => Recorded::Blit(c),
        });
        eager_replay(cb);
        Ok(true)
    })
}

/// Eager replay (2026-12-19): an ended encoder is replayed onto gallium at once, while the client records the next,
/// instead of every encoder at commit. backboardd ends ~64 encoders a Control Center frame and their replay took ~7 ms
/// of CPU (15 ms and more in heavy frames) between its commit and the GPU starting, longer than a 89.6 Hz frame. The
/// work still reaches the kernel only as freedreno flushes it and the command buffer's own fence comes at commit.
/// Kept at commit, as before: event waits (no eager replay once the command buffer waits on an event), mirrored no-copy
/// buffers and shadow textures (an encoder using one stops eager replay: it and the rest replay at commit, in order),
/// and the debug captures (no eager replay with debug on). The imported memory an early encoder uses is cache-flushed
/// when it is replayed rather than at commit. /var/local/relish-nmb-no-eager: everything at commit, as before (read
/// at every encoder end).
fn eager_replay(cb: &mut NmbCommandBuffer) {
    if cb.eager_stopped {
        return;
    }
    // only when every earlier encoder went early: the one just ended is the only one waiting
    if cb.recorded.len() != 1 || !cb.waits.is_empty() || debug() || runtime_flag("no-eager") || runtime_flag("nan-check") {
        cb.eager_stopped = true;
        return;
    }
    // 341: the encoder's imported ranges walked once (the mirror check, the flush and commit's completion ranges)
    let imp = imported_ranges(&cb.recorded);
    if !imp.mirrors.is_empty() || !shadow_textures(&cb.recorded).is_empty() {
        cb.eager_stopped = true;
        return;
    }
    let recorded = std::mem::take(&mut cb.recorded);
    // 340: replayed on the replay thread, off the client's thread
    if replay_thread_on() {
        replay_send(ReplayJob::Encoder { id: cb.replay_id, queue: cb.queue.clone(), recorded, imp: Some(imp) });
        return;
    }
    let first = cb.eager.is_none();
    replay_early(&mut cb.eager, &mut cb.eager_flushed, &cb.queue, recorded, Some(&imp));
    cb.eager_imp = match cb.eager_imp.take() {
        Some(a) => Some(merge_imported(a, &imp)),
        None if first => Some(imp),
        None => None,
    };
}

/// 397: /var/local/relish-nmb-glass-log (a diagnostic, read live): a line for every render pass into a target as large as the screen: its
/// draws, how many of them are Liquid Glass's (background: the frosted fill; other: outline, highlights), the area drawn into,
/// and, for a pass without the fill, which fragment functions it has. Whether the frames with clear glass lack the fill, or have it and are not what the screen shows.
/// 398: and for the fill, each texture it reads: its size, how many encoders ago it was written and by what (with the oldest
/// input of that one), or `never`: a blurred background that was not drawn anew this frame shows as an old one.
fn glass_log(recorded: &[Recorded]) {
    // memory (Texture::memory_id) -> the encoder that wrote it last, and what it was
    static WROTE: Mutex<(u64, Option<HashMap<usize, (u64, String)>>)> = Mutex::new((0, None));
    if !runtime_flag("glass-log") {
        return;
    }
    let mut guard = WROTE.lock().unwrap_or_else(|e| e.into_inner());
    let (serial, wrote) = &mut *guard;
    let wrote = wrote.get_or_insert_with(HashMap::new);
    if wrote.len() > 20000 {
        let old = serial.saturating_sub(20000);
        wrote.retain(|_, w| w.0 > old);
    }
    for r in recorded {
        *serial += 1;
        let now = *serial;
        let (pass, cmds) = match r {
            Recorded::Render(pass, cmds) => (pass, cmds),
            Recorded::Compute(cmds) => {
                // which of them it writes is not looked at: those made for writing count
                for c in cmds {
                    if let ComputeCmd::Bind(Bind::Texture(_, t, _)) = c {
                        if t.descriptor().usage & 2 != 0 {
                            wrote.insert(t.memory_id(), (now, "compute".into()));
                        }
                    }
                }
                continue;
            }
            Recorded::Blit(cmds) => {
                for c in cmds {
                    match c {
                        BlitCmd::CopyTexture(_, _, _, _, _, t, ..) | BlitCmd::Mipmaps(t) => {
                            wrote.insert(t.memory_id(), (now, "blit".into()));
                        }
                        _ => {}
                    }
                }
                continue;
            }
        };
        let targets: Vec<usize> = pass.colors.iter().flatten().map(|c| c.texture.memory_id()).collect();
        let reads = glass_reads(cmds, &targets, wrote, now);
        glass_params_note(cmds);
        for m in &targets {
            wrote.insert(*m, (now, reads.0.clone()));
        }
        let Some(c) = pass.colors.iter().flatten().next() else { continue };
        let d = c.texture.descriptor();
        if d.width.min(d.height) < 800 || d.width.max(d.height) < 1700 {
            continue;
        }
        let (mut draws, mut fill, mut other) = (0u32, 0u32, 0u32);
        let mut kind = 0; // the current pipeline: 1 the fill, 2 the rest of the glass
        let mut frags: Vec<(String, u32)> = Vec::new();
        let mut cur = usize::MAX;
        let mut sc = [0u32, 0, d.width, d.height];
        let mut area: Option<[u32; 4]> = None;
        let mut fill_area: Option<[u32; 4]> = None;
        let grow = |a: &mut Option<[u32; 4]>, s: [u32; 4]| {
            let b = [s[0], s[1], s[0] + s[2], s[1] + s[3]];
            *a = Some(a.map_or(b, |x| [x[0].min(b[0]), x[1].min(b[1]), x[2].max(b[2]), x[3].max(b[3])]));
        };
        for c in cmds {
            match c {
                RenderCmd::Pipeline(p) => {
                    let n = render_name(p.id()).unwrap_or_default();
                    let f = n.rsplit(" / ").next().unwrap_or("").trim_end_matches("_lph").to_string();
                    kind = if f.starts_with("glass_background") { 1 } else if f.contains("glass") { 2 } else { 0 };
                    cur = frags.iter().position(|x| x.0 == f).unwrap_or_else(|| {
                        frags.push((f, 0));
                        frags.len() - 1
                    });
                }
                RenderCmd::Scissor(s) => sc = *s,
                RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) => {
                    draws += 1;
                    grow(&mut area, sc);
                    if let Some(f) = frags.get_mut(cur) {
                        f.1 += 1;
                    }
                    match kind {
                        1 => {
                            fill += 1;
                            grow(&mut fill_area, sc);
                        }
                        2 => other += 1,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        let names = if fill == 0 {
            let mut s = frags.iter().map(|f| format!("{}*{}", f.0, f.1)).collect::<Vec<_>>().join(" ");
            s.truncate(500);
            s
        } else {
            String::new()
        };
        note(&format!(
            "glass-log: {:#x} {} {}x{} {:?}: {draws} draws, fill {fill} other {other}, area {:?}, fill area {:?} {names}{}",
            c.texture.id(),
            if c.texture.backing().is_some() { "surface" } else { "own" },
            d.width,
            d.height,
            c.load_action,
            area.unwrap_or_default(),
            fill_area.unwrap_or_default(),
            reads.1
        ));
    }
}

/// 400: a draw of the frosted fill: what it was told (the first bytes of its uniform buffers) and where it draws
struct GlassFill {
    /// 401: the pipeline, its shaders, and where its uniforms are (buffer, offset)
    pipe: String,
    binds: String,
    params: Vec<u8>,
    hash: u64,
    rect: [u32; 4],
}

fn glass_fills(cmds: &[RenderCmd]) -> Vec<GlassFill> {
    let mut out = Vec::new();
    let mut bufs: Vec<(u32, u32, &Buffer, u64)> = Vec::new();
    let mut rect = [0u32; 4];
    let mut on = false;
    let mut pipe = String::new();
    for c in cmds {
        match c {
            RenderCmd::Bind(Bind::Buffer(stage, b, off, i)) => {
                bufs.retain(|e| (e.0, e.1) != (*stage, *i));
                bufs.push((*stage, *i, b, *off));
            }
            RenderCmd::Pipeline(p) => {
                on = render_name(p.id()).unwrap_or_default().rsplit(" / ").next().unwrap_or("").starts_with("glass_background");
                if on {
                    pipe = format!("{:x} {}", p.id(), p.path());
                }
            }
            RenderCmd::Scissor(s) => rect = *s,
            RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) if on => {
                let mut params = Vec::new();
                let binds = bufs.iter().map(|e| format!("{}{}:{:x}+{}", if e.0 == 1 { "v" } else { "f" }, e.1, e.2.contents() as usize, e.3)).collect::<Vec<_>>().join(" ");
                // the fragment buffers a recording showed: 1 the glass itself, 2 and 6 a pair of floats each, 9 the display's
                for (i, n) in [(1u32, 272u64), (2, 8), (6, 8), (9, 32)] {
                    if let Some(e) = bufs.iter().find(|e| e.0 != 1 && e.1 == i) {
                        let p = e.2.contents();
                        if !p.is_null() && e.3 + n <= e.2.length() {
                            params.extend_from_slice(unsafe { std::slice::from_raw_parts(p.add(e.3 as usize), n as usize) });
                        }
                    }
                }
                let hash = params.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3));
                out.push(GlassFill { pipe: pipe.clone(), binds, params, hash, rect });
            }
            _ => {}
        }
    }
    out
}

/// the fills' uniforms as they are when the pass is replayed, by its command list: compared once the GPU is done (glass_after)
static GLASS_PARAMS: Mutex<Option<HashMap<usize, Vec<u64>>>> = Mutex::new(None);

fn glass_params_note(cmds: &[RenderCmd]) {
    static TOLD: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let fills = glass_fills(cmds);
    if fills.is_empty() {
        return;
    }
    let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    for f in &fills {
        if told.len() < 6000 && !told.contains(&f.hash) {
            told.push(f.hash);
            let hex: String = f.params.iter().map(|b| format!("{b:02x}")).collect();
            note(&format!("glass-params {:016x} {:?} {hex}", f.hash, f.rect));
        }
    }
    let mut g = GLASS_PARAMS.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    if m.len() > 4096 {
        m.clear();
    }
    m.insert(cmds.as_ptr() as usize, fills.iter().map(|f| f.hash).collect());
}

/// 401: the picture of a settled App Library or dock and the two images its glass read, to /tmp/relish-glass-N-*: the surface's
/// bytes when the GPU is done, textures 3 (the blurred background, each level) and 4 (the shape) copied just before the pass.
/// At most one of a kind every 4 s, 6 of a kind a process.
struct GlassSnap {
    key: usize,
    n: u32,
    rect: [u32; 4],
    copies: Vec<(u32, Texture)>,
}
static GLASS_SNAPS: Mutex<Vec<Locked<GlassSnap>>> = Mutex::new(Vec::new());

fn glass_snap(cb: &mut CommandBuffer, pass: &RenderPassDescriptor, cmds: &[RenderCmd]) {
    static TAKEN: Mutex<[(u32, Option<Instant>); 2]> = Mutex::new([(0, None); 2]);
    let Some(c) = pass.colors.iter().flatten().next() else { return };
    if c.texture.backing().is_none() {
        return;
    }
    // the first fill's textures and scissor
    let (mut t3, mut t4, mut rect, mut hit) = (None, None, [0u32; 4], false);
    let mut on = false;
    for c in cmds {
        match c {
            RenderCmd::Bind(Bind::Texture(s, t, 3)) if *s != 1 => t3 = Some(t),
            RenderCmd::Bind(Bind::Texture(s, t, 4)) if *s != 1 => t4 = Some(t),
            RenderCmd::Pipeline(p) => on = render_name(p.id()).unwrap_or_default().contains("/ glass_background_cr"),
            RenderCmd::Scissor(s) => rect = *s,
            RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) if on => {
                hit = true;
                break;
            }
            _ => {}
        }
    }
    let kind = match rect {
        [86, 515, 1148, _] => 0,
        [44, 2458, 1232, _] => 1,
        _ => return,
    };
    let (true, Some(t3), Some(t4)) = (hit, t3, t4) else { return };
    let mut taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
    if taken[kind].0 >= 6 || taken[kind].1.is_some_and(|t| t.elapsed().as_secs() < 4) {
        return;
    }
    taken[kind] = (taken[kind].0 + 1, Some(Instant::now()));
    let n = kind as u32 * 10 + taken[kind].0;
    drop(taken);
    let mut enc = cb.blit_command_encoder();
    let mut copies = Vec::new();
    for (i, t) in [(3, t3), (4, t4)] {
        let Ok(copy) = t.new_like() else { continue };
        for level in 0..t.descriptor().mipmap_level_count.max(1) {
            enc.copy_from_texture(t, 0, level, [0, 0, 0], t.level_size(level), &copy, 0, level, [0, 0, 0]);
        }
        copies.push((i, copy));
    }
    enc.end_encoding();
    GLASS_SNAPS.lock().unwrap_or_else(|e| e.into_inner()).push(Locked(GlassSnap { key: cmds.as_ptr() as usize, n, rect, copies }));
}

fn glass_snap_write(recorded: &[Recorded]) {
    for r in recorded {
        let Recorded::Render(pass, cmds) = r else { continue };
        let snap = {
            let mut s = GLASS_SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            s.iter().position(|s| s.0.key == cmds.as_ptr() as usize).map(|i| s.remove(i).0)
        };
        let Some(snap) = snap else { continue };
        let Some(c) = pass.colors.iter().flatten().next() else { continue };
        let t = &c.texture;
        let d = t.descriptor();
        let mut picture = Vec::new();
        if let Some(b) = t.backing().filter(|b| !b.contents().is_null() && t.bytes_per_pixel() == 4) {
            for y in 0..d.height {
                let Some((start, end)) = t.rows_in_backing(y, y + 1) else { break };
                let len = (d.width as u64 * 4).min(end - start) as usize;
                picture.extend_from_slice(unsafe { std::slice::from_raw_parts(b.contents().add(start as usize), len) });
            }
        }
        let base = format!("/tmp/relish-glass-{:02}", snap.n);
        let mut told = format!("glass-snap: {:02} {:?} picture {}x{}", snap.n, snap.rect, d.width, d.height);
        let _ = std::fs::write(format!("{base}-picture.raw"), &picture);
        for (i, copy) in &snap.copies {
            for level in 0..copy.descriptor().mipmap_level_count.max(1) {
                let s = copy.level_size(level);
                let row = s[0] * copy.bytes_per_pixel();
                let mut bytes = vec![0u8; row as usize * s[1] as usize];
                match copy.get_bytes(&mut bytes, row, row * s[1], Region { origin: [0, 0, 0], size: s }, level, 0) {
                    Ok(()) => {
                        let _ = std::fs::write(format!("{base}-tex{i}-l{level}.raw"), &bytes);
                        told.push_str(&format!(" tex{i}-l{level} {}x{} f{}", s[0], s[1], copy.descriptor().pixel_format));
                    }
                    Err(e) => told.push_str(&format!(" tex{i}-l{level} {e}")),
                }
            }
        }
        for f in glass_fills(cmds).iter().take(1) {
            let _ = std::fs::write(format!("{base}-params.bin"), &f.params);
            told.push_str(&format!(" {:016x} pipe {}", f.hash, f.pipe));
        }
        note(&told);
    }
}

/// 400: a finished command buffer that drew frosted fills into a surface: for each its uniforms (`CHANGED`: not what they were when
/// the draw was made, so the GPU may have read others) and what the surface shows there now: the mean colour of 16x16 points
/// and how much they differ from their neighbours (frosted: little).
fn glass_after(recorded: &[Recorded]) {
    if !runtime_flag("glass-log") {
        return;
    }
    let mut line = String::new();
    for r in recorded {
        let Recorded::Render(pass, cmds) = r else { continue };
        let was = GLASS_PARAMS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|m| m.remove(&(cmds.as_ptr() as usize)));
        let Some(was) = was else { continue };
        let Some(c) = pass.colors.iter().flatten().next() else { continue };
        let t = &c.texture;
        for (i, f) in glass_fills(cmds).iter().enumerate().take(12) {
            let same = was.get(i) == Some(&f.hash);
            if f.rect[2] >= 200 && f.rect[3] >= 120 {
                note(&format!("glass-draw: {:?} {:016x} pipe {} | {}", f.rect, f.hash, f.pipe, f.binds));
            }
            line.push_str(&format!(" | {:#x} {:?} {:016x}{}", t.id(), f.rect, was.get(i).copied().unwrap_or(0), if same { "" } else { " CHANGED" }));
            let d = t.descriptor();
            let Some(b) = t.backing().filter(|b| !b.contents().is_null() && t.bytes_per_pixel() == 4) else { continue };
            let [x, y, w, h] = f.rect;
            let (w, h) = (w.min(d.width.saturating_sub(x)), h.min(d.height.saturating_sub(y)));
            if w < 16 || h < 16 {
                continue;
            }
            let (mut sum, mut rough, mut n) = ([0u64; 3], 0u64, 0u64);
            for j in 0..16 {
                let row = y + (2 * j + 1) * h / 32;
                let Some((start, end)) = t.rows_in_backing(row, row + 1) else { break };
                let mut last: Option<[u8; 4]> = None;
                for k in 0..16 {
                    let at = start + (x + (2 * k + 1) * w / 32) as u64 * 4;
                    if at + 4 > end {
                        break;
                    }
                    let p = unsafe { std::ptr::read_unaligned(b.contents().add(at as usize) as *const [u8; 4]) };
                    for q in 0..3 {
                        sum[q] += p[q] as u64;
                        if let Some(l) = last {
                            rough += p[q].abs_diff(l[q]) as u64;
                        }
                    }
                    last = Some(p);
                    n += 1;
                }
            }
            if n > 0 {
                line.push_str(&format!(" bgr {} {} {} rough {}", sum[0] / n, sum[1] / n, sum[2] / n, rough / n));
            }
        }
    }
    if !line.is_empty() {
        note(&format!("glass-end:{line}"));
    }
    glass_snap_write(recorded);
}

/// 400: what the client reads back from the GPU (Core Animation may choose the glass's look by the brightness behind it)
fn glass_read_note(what: &str, t: &Texture, bytes: &[u8]) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !runtime_flag("glass-log") || N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) > 3000 {
        return;
    }
    let d = t.descriptor();
    note(&format!("glass-read: {what} {}x{} f{} {:02x?}", d.width, d.height, d.pixel_format, &bytes[..bytes.len().min(16)]));
}

/// glass_log's: what a pass is, for those that read its target (its first fragment function, its draws, its oldest input's age),
/// and what its first two fill draws read.
fn glass_reads(cmds: &[RenderCmd], targets: &[usize], wrote: &HashMap<usize, (u64, String)>, now: u64) -> (String, String) {
    let mut bound: Vec<(u32, &Texture)> = Vec::new();
    let (mut first, mut frag, mut draws, mut fills, mut oldest) = (String::new(), String::new(), 0u32, 0u32, 0u64);
    let mut out = String::new();
    for c in cmds {
        match c {
            RenderCmd::Bind(Bind::Texture(stage, t, i)) if *stage != 1 => {
                bound.retain(|b| b.0 != *i);
                bound.push((*i, t));
            }
            RenderCmd::Pipeline(p) => {
                let n = render_name(p.id()).unwrap_or_default();
                frag = n.rsplit(" / ").next().unwrap_or("").to_string();
            }
            RenderCmd::Draw(..) | RenderCmd::DrawIndexed(..) => {
                draws += 1;
                if draws == 1 {
                    first = frag.chars().take(40).collect();
                }
                // a texture left bound from an earlier draw may not be read by this one: ages are of what is bound
                for (_, t) in &bound {
                    if let Some(w) = wrote.get(&t.memory_id()) {
                        oldest = oldest.max(now - w.0);
                    }
                }
                if frag.starts_with("glass_background") && fills < 2 {
                    fills += 1;
                    out.push_str(" | reads");
                    bound.sort_by_key(|b| b.0);
                    for (i, t) in &bound {
                        let d = t.descriptor();
                        let m = t.memory_id();
                        let by = match wrote.get(&m) {
                            _ if targets.contains(&m) => "the target itself".to_string(),
                            Some(w) => format!("{} ago by {}", now - w.0, w.1),
                            None => "never".to_string(),
                        };
                        out.push_str(&format!(" {i}:{:#x} {}x{} f{} ({by});", m, d.width, d.height, d.pixel_format));
                    }
                }
            }
            _ => {}
        }
    }
    (format!("{first}*{draws} in {oldest}"), out)
}

/// An ended encoder replayed onto the command buffer's gallium command buffer, its imported memory cache-flushed first
/// (once per command buffer): eager_replay's work, on the client's thread or the replay thread.
fn replay_early(
    eager: &mut Option<(CommandBuffer, Vec<Recorded>)>,
    eager_flushed: &mut Vec<((usize, u64), bool)>,
    queue: &CommandQueue,
    recorded: Vec<Recorded>,
    known: Option<&Imported>,
) {
    glass_log(&recorded);
    let walked;
    let imp = match known {
        Some(i) => i,
        None => {
            walked = imported_ranges(&recorded);
            &walked
        }
    };
    let (ranges, attachment_only) = (imp.ranges.clone(), imp.attachment_only.clone());
    // 354: timed only with frametimes on (two clock reads an encoder, each a kernel trap, 10-15k encoders per 10 s)
    let t0 = runtime_flag("frametimes").then(Instant::now);
    let fresh: Vec<(usize, u64)> = ranges
        .into_iter()
        .filter(|r| {
            let att = attachment_only.contains(r);
            // 382: a plain no-copy buffer (no surface seed says whether the CPU wrote it) is cleaned again for each encoder that uses it.
            // Cleaned once per command buffer, what the app wrote for a later encoder stayed in the CPU's caches: OpenGL adds to the same
            // upload buffer all frame long. Up to 2 MB: a clean reads through every line.
            if !att && r.1 <= 2 << 20 && !imp.seeds.iter().any(|s| s.0 == *r) {
                return true;
            }
            !(eager_flushed.contains(&(*r, false)) || (att && eager_flushed.contains(&(*r, true))))
        })
        .collect();
    if !fresh.is_empty() && !runtime_flag("no-commit-flush") {
        flush_ranges_for_commit(&fresh, imp);
    }
    for r in fresh {
        let e = (r, attachment_only.contains(&r));
        if !eager_flushed.contains(&e) {
            eager_flushed.push(e);
        }
    }
    if eager.is_none() {
        unsafe { crate::ffi::rg_set_force_sysmem(force_sysmem()) };
        unsafe { crate::ffi::rg_set_binning(!runtime_flag("nobin")) };
        unsafe { crate::ffi::rg_set_alias_sample_flush(runtime_flag("alias-sample-flush")) };
    }
    let (gcb, keep) = eager.take().unwrap_or_else(|| (queue.command_buffer(), Vec::new()));
    let (gcb, keep, _) = replay_into(gcb, keep, recorded, None, false);
    if defer_shared() && keep.len() % flush_every() == 0 {
        unsafe { crate::ffi::darwin_flush_pending() };
    }
    EAGER_ENCODERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Some(t0) = t0 {
        EAGER_US.fetch_add(t0.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    *eager = Some((gcb, keep));
}

// ---- 360: the stall watchdog ----------------------------------------------------------------------------------------
// In an app (not the render server): once it has committed 2 command buffers (361; 30 in 360), a thread checks every second; when no
// commit came for 2.5 s it notes every thread's stack (each thread suspended only while its registers and frame chain
// are read with mach_vm_read_overwrite, no allocation meanwhile; symbols from dladdr after), once a stall, 4 times a
// process. For apps that stop drawing (minecraftpe, 2026-12-20: one frame per screen rotation): where they wait.
// /var/local/relish-nmb-no-stall-watch: off.

static STALL_COMMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STALL_LAST_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn stall_ms() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn stall_watch_commit() {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        if replay_thread_on() || std::path::Path::new("/var/local/relish-nmb-no-stall-watch").exists() {
            return false;
        }
        extern "C" {
            fn getprogname() -> *const c_char;
        }
        let me = unsafe { CStr::from_ptr(getprogname()) }.to_string_lossy().to_string();
        // the system's own GPU clients are not watched (they draw on demand)
        !matches!(me.as_str(), "backboardd" | "SpringBoard" | "MercuryPosterExtension" | "WidgetRenderer_Default" | "iconservicesagent" | "mediaanalysisd")
    });
    if !on {
        return;
    }
    STALL_LAST_MS.store(stall_ms(), std::sync::atomic::Ordering::Relaxed);
    // 361: from the 2nd commit (was the 30th: minecraftpe stops after ~4, so 360 never watched it)
    if STALL_COMMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 2 {
        let _ = std::thread::Builder::new().name("relish-stall-watch".into()).spawn(stall_watch);
    }
}

fn stall_watch() {
    let mut dumps = 0;
    let mut dumped_at = 0u64;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(1000));
        let last = STALL_LAST_MS.load(std::sync::atomic::Ordering::Relaxed);
        if stall_ms().saturating_sub(last) < 2500 || last == dumped_at {
            continue;
        }
        dumped_at = last;
        dumps += 1;
        note(&format!("stall: no command buffer committed for {} ms ({} committed); thread stacks:", stall_ms() - last, STALL_COMMITS.load(std::sync::atomic::Ordering::Relaxed)));
        dump_thread_stacks();
        if dumps >= 4 {
            return;
        }
    }
}

fn dump_thread_stacks() {
    extern "C" {
        static mach_task_self_: u32;
        fn task_threads(task: u32, list: *mut *mut u32, count: *mut u32) -> i32;
        fn mach_thread_self() -> u32;
        fn thread_suspend(t: u32) -> i32;
        fn thread_resume(t: u32) -> i32;
        fn thread_get_state(t: u32, flavor: i32, state: *mut u32, count: *mut u32) -> i32;
        fn mach_vm_read_overwrite(task: u32, addr: u64, size: u64, data: u64, out: *mut u64) -> i32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        fn vm_deallocate(task: u32, addr: usize, size: usize) -> i32;
        fn pthread_from_mach_thread_np(t: u32) -> *mut c_void;
        fn pthread_getname_np(th: *mut c_void, name: *mut c_char, len: usize) -> i32;
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
    }
    #[repr(C)]
    struct DlInfo {
        fname: *const c_char,
        fbase: *mut c_void,
        sname: *const c_char,
        saddr: *mut c_void,
    }
    const MASK: u64 = 0x0000_007F_FFFF_FFFF;
    let task = unsafe { mach_task_self_ };
    let me = unsafe { mach_thread_self() };
    let (mut list, mut count) = (std::ptr::null_mut::<u32>(), 0u32);
    if unsafe { task_threads(task, &mut list, &mut count) } != 0 {
        return;
    }
    let threads: Vec<u32> = unsafe { std::slice::from_raw_parts(list, count as usize) }.to_vec();
    let mut stacks: Vec<(u32, [u64; 24], usize)> = Vec::with_capacity(threads.len());
    for &t in &threads {
        if t == me {
            continue;
        }
        let mut pcs = [0u64; 24];
        let mut n = 0;
        if unsafe { thread_suspend(t) } == 0 {
            // ARM_THREAD_STATE64 (flavor 6, 68 words): x0-x28, fp, lr, sp, pc, cpsr, flags
            let mut st = [0u64; 34];
            let mut words: u32 = 68;
            if unsafe { thread_get_state(t, 6, st.as_mut_ptr().cast(), &mut words) } == 0 {
                let (mut fp, lr, pc) = (st[29] & MASK, st[30] & MASK, st[32] & MASK);
                pcs[0] = pc;
                pcs[1] = lr;
                n = 2;
                while n < pcs.len() && fp != 0 && fp % 8 == 0 {
                    let mut frame = [0u64; 2];
                    let mut got = 0u64;
                    if unsafe { mach_vm_read_overwrite(task, fp, 16, frame.as_mut_ptr() as u64, &mut got) } != 0 || got != 16 {
                        break;
                    }
                    let ret = frame[1] & MASK;
                    if ret == 0 {
                        break;
                    }
                    pcs[n] = ret;
                    n += 1;
                    let next = frame[0] & MASK;
                    if next <= fp {
                        break;
                    }
                    fp = next;
                }
            }
            unsafe { thread_resume(t) };
        }
        stacks.push((t, pcs, n));
    }
    for (t, pcs, n) in stacks {
        let mut name = [0 as c_char; 64];
        let th = unsafe { pthread_from_mach_thread_np(t) };
        if !th.is_null() {
            unsafe { pthread_getname_np(th, name.as_mut_ptr(), name.len()) };
        }
        let tname = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().to_string();
        let frames: Vec<String> = pcs[..n]
            .iter()
            .map(|&pc| {
                let mut info = DlInfo { fname: std::ptr::null(), fbase: std::ptr::null_mut(), sname: std::ptr::null(), saddr: std::ptr::null_mut() };
                if unsafe { dladdr(pc as *const c_void, &mut info) } == 0 || info.fname.is_null() {
                    return format!("{pc:#x}");
                }
                let image = unsafe { CStr::from_ptr(info.fname) }.to_string_lossy();
                let image = image.rsplit('/').next().unwrap_or("?").to_string();
                let off = pc - info.fbase as u64;
                if info.sname.is_null() {
                    format!("{image}+{off:#x}")
                } else {
                    let sym = unsafe { CStr::from_ptr(info.sname) }.to_string_lossy();
                    format!("{image}+{off:#x} {sym}+{:#x}", pc - info.saddr as u64)
                }
            })
            .collect();
        note(&format!("stall thread {t:#x} \"{tname}\": {}", frames.join(" <- ")));
    }
    for &t in &threads {
        unsafe { mach_port_deallocate(task, t) };
    }
    unsafe { vm_deallocate(task, list as usize, count as usize * 4) };
}

// ---- 340: the replay thread ---------------------------------------------------------------------------------------

/// The replay thread (340): for the processes named in /var/local/relish-nmb-replay-thread-for (one a line, read when
/// the process starts), ended encoders are replayed onto gallium and command buffers committed on a thread of relish's
/// own, in the order the client ended and committed them, instead of on the client's thread. backboardd spent ~4 ms
/// of each frame on Core Animation's thread in eager replay (encoders replayed early 2.2-2.3 s per 10 s, pull339.txt)
/// with the 11.1 ms frame budget already tight; on the replay thread Core Animation records its next work while the
/// last is replayed. Every job runs under the driver lock, as everything that touches relish's objects does; a waiter
/// (waitUntilCompleted) waits for the completion as before, which comes only after the replay thread submitted. Off
/// with debug on.
fn replay_thread_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // 350: /var/local/relish-nmb-replay-thread-off: off for every process (the install script lists backboardd)
        if debug() || std::path::Path::new("/var/local/relish-nmb-replay-thread-off").exists() {
            return false;
        }
        extern "C" {
            fn getprogname() -> *const c_char;
        }
        let me = unsafe { CStr::from_ptr(getprogname()) }.to_string_lossy().to_string();
        let on = std::fs::read_to_string("/var/local/relish-nmb-replay-thread-for")
            .map(|s| s.lines().any(|l| l.trim() == me))
            .unwrap_or(false);
        if on {
            note(&format!("replay thread: {me} replays its encoders and commits on relish-nmb-replay"));
        }
        on
    })
}

/// this process is Core Animation's render server
fn is_render_server() -> bool {
    extern "C" {
        fn getprogname() -> *const c_char;
    }
    matches!(unsafe { CStr::from_ptr(getprogname()) }.to_bytes(), b"backboardd" | b"WindowServer")
}

enum ReplayJob {
    /// an ended encoder of command buffer `id`, replayed early onto its gallium command buffer (350: with its imported
    /// ranges, walked on the encode thread)
    Encoder { id: u64, queue: CommandQueue, recorded: Vec<Recorded>, imp: Option<Imported> },
    /// command buffer `id` committed: its early encoders joined to the rest, and launched (or, waiting on events, on
    /// an event-wait thread as before)
    Commit { id: u64, pending: Pending, waits: Vec<(Arc<EventInner>, u64)> },
    /// command buffer `id` released without a commit
    Forget(u64),
}

/// Sends a job to the replay thread (called under the driver lock: the job's objects move, nothing is cloned).
fn replay_send(job: ReplayJob) {
    if matches!(job, ReplayJob::Commit { .. }) {
        note_client_sched();
    }
    if replayer().lock().unwrap_or_else(|e| e.into_inner()).send(Locked(job)).is_err() {
        note("the replay thread is gone");
    }
}

fn replayer() -> &'static Mutex<std::sync::mpsc::Sender<Locked<ReplayJob>>> {
    static TX: OnceLock<Mutex<std::sync::mpsc::Sender<Locked<ReplayJob>>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Locked<ReplayJob>>();
        std::thread::Builder::new()
            .name("relish-nmb-replay".into())
            .spawn(move || {
                extern "C" {
                    fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
                }
                unsafe { pthread_set_qos_class_self_np(0x21, 0) }; // user-interactive, as the completion thread
                // each command buffer's early encoders: (gallium command buffer and what it names, ranges flushed)
                let mut early: HashMap<u64, Early> = HashMap::new();
                // 351: the jobs waiting when the lock is taken are done under that one holding (each encoder's replay
                // still lends it to Core Animation between commands, replay_yield): 350 took it again for every
                // encoder and waited 0.5-0.9 s per 10 s behind Core Animation's texture creation (pull350.txt).
                // The scheduled handlers of the commits launched run once it is let go.
                // 358: the next job polled for a while before the thread parks: each encoder end that found it parked
                // woke it with a kernel call from the frontend's encode thread (SyncWaker::notify from replay_send
                // ~220 samples, the replay thread's park ~150, prof357-switcher.txt); polling, the sender sees no
                // sleeper and makes none. /var/local/relish-nmb-replay-spin: the polls (default 4096, ~1-2 ms; 0: park
                // at once as before), read when the thread starts.
                let polls: u32 = std::fs::read_to_string("/var/local/relish-nmb-replay-spin")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    // 438: a game's frame has 10 ms and more between its encoders, all of them polled on a big core that its own
                    // threads wanted (most of this thread's 6.4 s in 22 s of Minecraft, minecraftpe-1229-0930): 256 there,
                    // ~100 us. The render server, whose frame is short and dense, keeps 4096.
                    .unwrap_or(if is_render_server() { 4096 } else { 256 })
                    .min(1 << 20);
                let next_job = || -> Option<Locked<ReplayJob>> {
                    for _ in 0..polls {
                        match rx.try_recv() {
                            Ok(j) => return Some(j),
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
                            Err(std::sync::mpsc::TryRecvError::Empty) => {
                                for _ in 0..16 {
                                    std::hint::spin_loop();
                                }
                            }
                        }
                    }
                    rx.recv().ok()
                };
                let mut adopted = false;
                while let Some(first) = next_job() {
                    adopt_client_sched(&mut adopted);
                    let mut scheduled: Vec<Handler> = Vec::new();
                    let g = big();
                    HELD.with(|h| *h.borrow_mut() = Some(g));
                    let held = hold_sampled().then(Instant::now);
                    let mut next = Some(first);
                    let mut n = 0;
                    while let Some(job) = next.take() {
                        // a commit ends the holding: its scheduled handlers (Core Animation's waitUntilScheduled)
                        // do not wait for the next frame's encoders
                        let commit = matches!(job.0, ReplayJob::Commit { .. });
                        replay_job(job.0, &mut early, &mut scheduled);
                        n += 1;
                        // at most 32 jobs a holding, then the lock goes back to the others for a moment
                        if !commit && n < 32 {
                            next = rx.try_recv().ok();
                        }
                    }
                    if let Some(t) = held {
                        hold_stat("replay thread", t);
                    }
                    drop(HELD.with(|h| h.borrow_mut().take()));
                    run_later();
                    for (f, ctx) in scheduled {
                        unsafe { f(ctx as *mut c_void) };
                    }
                    // 389: after the handlers: Core Animation waits for those, not for this
                    if ENDED_N.load(std::sync::atomic::Ordering::Acquire) != 0 {
                        let g = big();
                        end_textures();
                        drop(g);
                    }
                }
            })
            .expect("relish-nmb-replay thread");
        Mutex::new(tx)
    })
}

/// 351: one replay-thread job, under the driver lock (held as an entry holds it); the scheduled handlers of a commit
/// launched here go to `scheduled`, for after the lock
type Early = (Option<(CommandBuffer, Vec<Recorded>)>, Vec<((usize, u64), bool)>);
fn replay_job(job: ReplayJob, early: &mut HashMap<u64, Early>, scheduled: &mut Vec<Handler>) {
    match job {
        ReplayJob::Encoder { id, queue, recorded, imp } => {
            let e = early.entry(id).or_insert_with(|| (None, Vec::new()));
            let r = catch_unwind(AssertUnwindSafe(|| replay_early(&mut e.0, &mut e.1, &queue, recorded, imp.as_ref())));
            if r.is_err() {
                note("relish-metal panicked replaying an encoder on the replay thread");
            }
        }
        ReplayJob::Commit { id, mut pending, waits } => {
            if let Some((eager, _)) = early.remove(&id) {
                pending.eager = eager;
            }
            if waits.iter().all(|(e, v)| e.value() >= *v) {
                match catch_unwind(AssertUnwindSafe(|| launch(pending))) {
                    Ok(Ok(s)) => scheduled.extend(s),
                    Ok(Err(e)) => note_refusal(&format!("command buffer failed on the replay thread: {e}")),
                    Err(_) => note("relish-metal panicked launching a command buffer on the replay thread"),
                }
            } else {
                // as commit does: a thread waits for the events, then launches under the lock
                let pending = Locked(pending);
                let _ = std::thread::Builder::new().name("relish-nmb-event-wait".into()).spawn(move || {
                    for (e, v) in &waits {
                        if !e.wait(*v, 2000) {
                            note(&format!("a command buffer's event wait for value {v} timed out (2 s): it runs anyway"));
                        }
                    }
                    let pending = pending;
                    let scheduled = {
                        let _g = big();
                        launch(pending.0).unwrap_or_else(|e| {
                            note(&format!("a command buffer that waited on an event: {e}"));
                            Vec::new()
                        })
                    };
                    run_later();
                    for (f, ctx) in scheduled {
                        unsafe { f(ctx as *mut c_void) };
                    }
                });
            }
        }
        ReplayJob::Forget(id) => {
            early.remove(&id);
        }
    }
}

/// eager replay's time (flush and replay), microseconds, for the frametimes line
static EAGER_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// encoders replayed early, for the frametimes line
static EAGER_ENCODERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_discard(e: *mut NmbEncoder) {
    entry((), || {
        if !e.is_null() {
            let enc = unsafe { Box::from_raw(e) };
            if let Some(cb) = unsafe { enc.cb.as_mut() } {
                cb.open = false;
            }
        }
        Ok(())
    })
}

fn push_bind(enc: &mut NmbEncoder, b: Bind) -> Result<bool> {
    if let (Some(args), Bind::Buffer(s, _, _, i) | Bind::Bytes(s, _, i)) = (&mut enc.args, &b) {
        if *i < 32 {
            args.0[(s.min(&2) * 32 + i) as usize] = match &enc.kind {
                EncKind::Compute(c) => c.len() as u32,
                EncKind::Render(_, c) => c.len() as u32,
                EncKind::Blit(_) => u32::MAX,
            };
        }
    }
    match &mut enc.kind {
        EncKind::Compute(c) => c.push(ComputeCmd::Bind(b)),
        EncKind::Render(_, c) => c.push(RenderCmd::Bind(b)),
        EncKind::Blit(_) => return Err("a binding on a blit encoder".into()),
    }
    Ok(true)
}

fn stage_of(enc: &NmbEncoder, stage: u32) -> Result<u32> {
    match (&enc.kind, stage) {
        (EncKind::Compute(_), 0) | (EncKind::Render(..), 1 | 2) => Ok(stage),
        (EncKind::Render(..), 3) => Err("tile functions are not supported yet".into()),
        _ => Err(format!("stage {stage} on this encoder").into()),
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_buffer(e: *mut NmbEncoder, stage: u32, b: *mut NmbBuffer, offset: u64, index: u32) -> bool {
    entry_split(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let Some(b) = (unsafe { b.as_ref() }) else {
            // Metal takes nil: the slot is empty, and a shader that reads it all the same gets zeros. Refused until 372: the
            // command buffer was dropped, and Photos, which binds nil in every frame but its first, stayed on that one
            enc.slots.remove(&(stage, index));
            return push_bind(enc, Bind::Bytes(stage, vec![0; 256], index));
        };
        let buf = b.buf.clone();
        enc.slots.insert((stage, index), buf.clone());
        push_bind(enc, Bind::Buffer(stage, buf, offset, index))
    })
}

/// 406: before a draw or dispatch: what its pipeline reads through argument buffers, bound (argbuf.rs)
fn bind_arguments(e: *mut NmbEncoder) -> Result<()> {
    if !crate::flags::ARGBUF {
        return Ok(());
    }
    let enc = unsafe { obj_mut(e, "encoder") }?;
    let Some(args) = &mut enc.args else { return Ok(()) }; // no pipeline of this encoder reads one
    // (stage as recorded, members) of the pipeline set last
    let (stages, id): (Vec<(u32, Vec<_>)>, u64) = match &enc.kind {
        EncKind::Render(_, cmds) => {
            let Some(p) = cmds.iter().rev().find_map(|c| if let RenderCmd::Pipeline(p) = c { Some(p) } else { None }) else { return Ok(()) };
            (vec![(1, p.members(0).to_vec()), (2, p.members(1).to_vec())], p.id())
        }
        EncKind::Compute(cmds) => {
            let Some(p) = cmds.iter().rev().find_map(|c| if let ComputeCmd::Pipeline(p) = c { Some(p) } else { None }) else { return Ok(()) };
            (vec![(0, p.members().to_vec())], p.id())
        }
        _ => return Ok(()),
    };
    if stages.iter().all(|s| s.1.is_empty()) {
        return Ok(());
    }
    let mut out = Vec::new();
    {
        let bound = |stage: u32, index: u32| -> Option<&[u8]> {
            let at = *args.0.get((stage.min(2) * 32 + index) as usize)? as usize;
            let bind = match &enc.kind {
                EncKind::Render(_, c) => c.get(at).and_then(|c| if let RenderCmd::Bind(b) = c { Some(b) } else { None }),
                EncKind::Compute(c) => c.get(at).and_then(|c| if let ComputeCmd::Bind(b) = c { Some(b) } else { None }),
                _ => None,
            }?;
            match bind {
                Bind::Buffer(_, b, off, i) if *i == index && *off < b.length() && !b.contents().is_null() => {
                    Some(unsafe { std::slice::from_raw_parts(b.contents().add(*off as usize), (b.length() - off) as usize) })
                }
                Bind::Bytes(_, b, i) if *i == index => Some(b),
                _ => None,
            }
        };
        // the same pipeline and the same handles as at the last draw: bound already
        let mut h = (0xcbf2_9ce4_8422_2325u64 ^ id).wrapping_mul(0x100_0000_01b3);
        for (stage, members) in &stages {
            for m in members {
                let at = m.offset as usize;
                let v = bound(*stage, m.set as u32).and_then(|b| b.get(at..at + 8)).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
                h = (h ^ v).wrapping_mul(0x100_0000_01b3).rotate_left(17);
            }
        }
        if h == args.1 {
            return Ok(());
        }
        args.1 = h;
        for (stage, members) in &stages {
            crate::argbuf::resolve(members, |set| bound(*stage, set), |index, r| {
                out.push(match r {
                    crate::argbuf::Resource::Buffer(b, off) => Bind::Buffer(*stage, b, off, index),
                    crate::argbuf::Resource::Texture(t) => Bind::Texture(*stage, t, index),
                    crate::argbuf::Resource::Sampler(s) => Bind::Sampler(*stage, s, index),
                })
            });
        }
    }
    for b in out {
        match &mut enc.kind {
            EncKind::Render(_, c) => c.push(RenderCmd::Bind(b)),
            EncKind::Compute(c) => c.push(ComputeCmd::Bind(b)),
            _ => {}
        }
    }
    Ok(())
}

/// 406: the encoder begins to follow its buffers when a pipeline that reads argument buffers is set; what was bound before is looked up once
fn follow_arguments(enc: &mut NmbEncoder) {
    if enc.args.is_some() {
        return;
    }
    let mut at = [u32::MAX; 96];
    let mut note = |i: usize, b: &Bind| {
        if let Bind::Buffer(s, _, _, x) | Bind::Bytes(s, _, x) = b {
            if *x < 32 {
                at[(s.min(&2) * 32 + x) as usize] = i as u32;
            }
        }
    };
    match &enc.kind {
        EncKind::Render(_, c) => c.iter().enumerate().for_each(|(i, c)| if let RenderCmd::Bind(b) = c { note(i, b) }),
        EncKind::Compute(c) => c.iter().enumerate().for_each(|(i, c)| if let ComputeCmd::Bind(b) = c { note(i, b) }),
        _ => {}
    }
    enc.args = Some(Box::new((at, 0)));
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_buffer_offset(e: *mut NmbEncoder, stage: u32, offset: u64, index: u32) -> bool {
    entry_split(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let buf = enc.slots.get(&(stage, index)).cloned().ok_or("setBufferOffset on a slot without a buffer")?;
        push_bind(enc, Bind::Buffer(stage, buf, offset, index))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_bytes(e: *mut NmbEncoder, stage: u32, bytes: *const c_void, length: usize, index: u32) -> bool {
    entry_split(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let data = if length == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(bytes as *const u8, length) }.to_vec() };
        enc.slots.remove(&(stage, index));
        push_bind(enc, Bind::Bytes(stage, data, index))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_texture(e: *mut NmbEncoder, stage: u32, t: *mut NmbTexture, index: u32) -> bool {
    entry_split(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let Some(t) = (unsafe { t.as_ref() }) else { return Ok(true) }; // unbinding: nothing to replay
        push_bind(enc, Bind::Texture(stage, t.tex.clone(), index))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_set_sampler(e: *mut NmbEncoder, stage: u32, s: *mut NmbSampler, index: u32) -> bool {
    entry_split(false, || {
        let enc = unsafe { obj_mut(e, "encoder") }?;
        let stage = stage_of(enc, stage)?;
        let Some(s) = (unsafe { s.as_ref() }) else { return Ok(true) };
        push_bind(enc, Bind::Sampler(stage, s.smp.clone(), index))
    })
}

fn compute_cmds(e: *mut NmbEncoder) -> Result<&'static mut Vec<ComputeCmd>> {
    match &mut unsafe { obj_mut(e, "encoder") }?.kind {
        EncKind::Compute(c) => Ok(c),
        _ => Err("not a compute encoder".into()),
    }
}

fn render_cmds(e: *mut NmbEncoder) -> Result<&'static mut Vec<RenderCmd>> {
    match &mut unsafe { obj_mut(e, "encoder") }?.kind {
        EncKind::Render(_, c) => Ok(c),
        _ => Err("not a render encoder".into()),
    }
}

fn blit_cmds(e: *mut NmbEncoder) -> Result<&'static mut Vec<BlitCmd>> {
    match &mut unsafe { obj_mut(e, "encoder") }?.kind {
        EncKind::Blit(c) => Ok(c),
        _ => Err("not a blit encoder".into()),
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_set_pipeline(e: *mut NmbEncoder, p: *mut NmbComputePipeline) -> bool {
    entry_split(false, || {
        let pso = unsafe { obj(p, "pipeline") }?.pso.clone();
        let reads = !pso.members().is_empty();
        compute_cmds(e)?.push(ComputeCmd::Pipeline(pso));
        if reads {
            follow_arguments(unsafe { obj_mut(e, "encoder") }?);
        }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_set_threadgroup_memory(e: *mut NmbEncoder, length: u32, index: u32) -> bool {
    entry_split(false, || {
        // an index no threadgroup buffer has: setImageblockWidth:height:, which UniXNU's bridge has no call for
        // (tools/nmbdispatch.py adds the method to its encoder)
        compute_cmds(e)?.push(match index {
            0xffff_ff1b => ComputeCmd::Imageblock(length & 0xffff, length >> 16),
            _ => ComputeCmd::Threadgroup(length, index),
        });
        Ok(true)
    })
}

fn three(p: *const u64) -> Result<[u32; 3]> {
    let s = unsafe { std::slice::from_raw_parts(p.as_ref().ok_or("size is null")?, 3) };
    Ok([s[0] as u32, s[1] as u32, s[2] as u32])
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_dispatch(e: *mut NmbEncoder, size: *const u64, per_group: *const u64, threads: bool) -> bool {
    entry_split(false, || {
        let (n, per) = (three(size)?, three(per_group)?);
        bind_arguments(e)?;
        let cmds = compute_cmds(e)?;
        if debug() {
            // which kernel, over what grid (at most 4000 lines a process)
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4000 {
                let pipe = cmds.iter().rev().find_map(|c| match c {
                    ComputeCmd::Pipeline(p) => Some(p.id()),
                    _ => None,
                });
                let name = pipe.and_then(|id| COMPUTE_NAMES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&id).cloned()));
                dlog!("compute dispatch {}: {} {n:?} per group {per:?}", name.as_deref().unwrap_or("?"), if threads { "threads" } else { "groups" });
            }
        }
        cmds.push(ComputeCmd::Dispatch(n, per, threads));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_pipeline(e: *mut NmbEncoder, p: *mut NmbRenderPipeline) -> bool {
    entry_split(false, || {
        let pso = unsafe { obj(p, "pipeline") }?.pso.clone();
        let reads = !pso.members(0).is_empty() || !pso.members(1).is_empty();
        render_cmds(e)?.push(RenderCmd::Pipeline(pso));
        if reads {
            follow_arguments(unsafe { obj_mut(e, "encoder") }?);
        }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_depth_stencil(e: *mut NmbEncoder, s: *mut NmbDepthStencil) -> bool {
    entry_split(false, || {
        let dss = unsafe { s.as_ref() }.and_then(|s| s.dss.clone());
        render_cmds(e)?.push(RenderCmd::DepthStencil(dss));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_viewport(e: *mut NmbEncoder, v: *const f64) -> bool {
    entry_split(false, || {
        let v = unsafe { std::slice::from_raw_parts(v.as_ref().ok_or("viewport is null")?, 6) };
        render_cmds(e)?.push(RenderCmd::Viewport([v[0], v[1], v[2], v[3], v[4], v[5]]));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_viewports(e: *mut NmbEncoder, values: *const f64, count: usize) -> bool {
    // up to the a6xx's 16 (maxViewportCount); a shader's [[viewport_array_index]] picks one (2026-12-13)
    if count > 16 {
        set_error("more than 16 viewports");
        return false;
    }
    if count == 0 {
        return true;
    }
    entry_split(false, || {
        let v = unsafe { std::slice::from_raw_parts(values.as_ref().ok_or("viewports are null")?, 6 * count) };
        let cmds = render_cmds(e)?;
        cmds.push(RenderCmd::Viewport([v[0], v[1], v[2], v[3], v[4], v[5]]));
        for i in 1..count {
            let w = &v[6 * i..6 * i + 6];
            cmds.push(RenderCmd::ViewportAt(i as u32, [w[0], w[1], w[2], w[3], w[4], w[5]]));
        }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_scissor(e: *mut NmbEncoder, r: *const u64) -> bool {
    entry_split(false, || {
        let r = unsafe { std::slice::from_raw_parts(r.as_ref().ok_or("scissor is null")?, 4) };
        render_cmds(e)?.push(RenderCmd::Scissor([r[0] as u32, r[1] as u32, r[2] as u32, r[3] as u32]));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_scissors(e: *mut NmbEncoder, values: *const u64, count: usize) -> bool {
    if count > 16 {
        set_error("more than 16 scissor rectangles");
        return false;
    }
    if count == 0 {
        return true;
    }
    entry_split(false, || {
        let r = unsafe { std::slice::from_raw_parts(values.as_ref().ok_or("scissors are null")?, 4 * count) };
        let cmds = render_cmds(e)?;
        cmds.push(RenderCmd::Scissor([r[0] as u32, r[1] as u32, r[2] as u32, r[3] as u32]));
        for i in 1..count {
            let q = &r[4 * i..4 * i + 4];
            cmds.push(RenderCmd::ScissorAt(i as u32, [q[0] as u32, q[1] as u32, q[2] as u32, q[3] as u32]));
        }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_raster(e: *mut NmbEncoder, cull: u64, winding: u64, fill: u64) -> bool {
    entry_split(false, || {
        let cull = match cull {
            1 => CullMode::Front,
            2 => CullMode::Back,
            _ => CullMode::None,
        };
        let winding = if winding == 1 { Winding::CounterClockwise } else { Winding::Clockwise };
        render_cmds(e)?.push(RenderCmd::Raster(cull, winding, fill == 1));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_stencil_reference(e: *mut NmbEncoder, front: u32, back: u32) -> bool {
    entry_split(false, || {
        render_cmds(e)?.push(RenderCmd::StencilRef(front, back));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_blend_color(e: *mut NmbEncoder, c: *const f32) -> bool {
    entry_split(false, || {
        let c = unsafe { std::slice::from_raw_parts(c.as_ref().ok_or("color is null")?, 4) };
        render_cmds(e)?.push(RenderCmd::BlendColor([c[0], c[1], c[2], c[3]]));
        Ok(true)
    })
}

/// relish 364: depth bias (gallium's polygon offset; was refused unless zero, which refused Minecraft's command buffers).
#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_depth_bias(e: *mut NmbEncoder, bias: f32, slope_scale: f32, clamp: f32) -> bool {
    entry_split(false, || {
        if !bias.is_finite() || !slope_scale.is_finite() || !clamp.is_finite() {
            return Err("depth bias is not a finite number".into());
        }
        render_cmds(e)?.push(RenderCmd::DepthBias(bias, slope_scale, clamp));
        Ok(true)
    })
}

/// Metal's private OpenGL state of a render encoder (iOS's OpenGL ES on Metal; the frontend finds this by name, UniXNU's bridge
/// has no such entry): values [flags (RG_GL_*), alpha test function + 1 or 0, the target's rows are stored bottom up]. All of it
/// each time; sent before the encoder's other state when the target is inverted.
#[no_mangle]
pub unsafe extern "C" fn nmb_gl_state(e: *mut NmbEncoder, values: *const u32, alpha_ref: f32) -> bool {
    entry_split(false, || {
        let v = unsafe { std::slice::from_raw_parts(values.as_ref().ok_or("state is null")?, 3) };
        let EncKind::Render(p, cmds) = &mut unsafe { obj_mut(e, "encoder") }?.kind else {
            return Err("not a render encoder".into());
        };
        let p = p.as_ref().ok_or("render encoder without its pass")?;
        let size = p
            .colors
            .iter()
            .flatten()
            .next()
            .map(|c| c.texture.level_size(c.level))
            .or_else(|| p.depth.as_ref().map(|d| d.texture.level_size(d.level)))
            .ok_or("a render pass without attachments")?;
        let gl = crate::ffi::rg_gl { flags: v[0], alpha_func: v[1], alpha_ref, invert: if v[2] != 0 { size[1] as u32 } else { 0 } };
        cmds.push(RenderCmd::Gl(gl, [size[0] as u32, size[1] as u32]));
        Ok(true)
    })
}

/// `setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:`: where an attachment of the pass resolves to, given while it
/// is encoded (OpenGL's glResolveMultisampleFramebufferAPPLE and glBlitFramebuffer).
#[no_mangle]
pub unsafe extern "C" fn nmb_gl_resolve(e: *mut NmbEncoder, index: u32, t: *mut NmbTexture, slice: u32, level: u32, invert: bool) -> bool {
    entry_split(false, || {
        let t = unsafe { obj(t, "texture") }?.tex.clone();
        let EncKind::Render(Some(p), _) = &mut unsafe { obj_mut(e, "encoder") }?.kind else {
            return Err("not a render encoder".into());
        };
        let c = p.colors.get_mut(index as usize).and_then(|c| c.as_mut()).ok_or("no color attachment to resolve")?;
        c.resolve = Some((t, level, slice));
        c.resolve_flip = invert;
        Ok(true)
    })
}

/// The store actions: gallium always stores what a pass drew.
#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_color_store_action(_e: *mut NmbEncoder, _action: u64, _index: u32) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_depth_store_action(_e: *mut NmbEncoder, _action: u64) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_stencil_store_action(_e: *mut NmbEncoder, _action: u64) -> bool {
    true
}

fn primitive(p: u64) -> Result<PrimitiveType> {
    Ok(match p {
        0 => PrimitiveType::Point,
        1 => PrimitiveType::Line,
        2 => PrimitiveType::LineStrip,
        3 => PrimitiveType::Triangle,
        4 => PrimitiveType::TriangleStrip,
        5 => PrimitiveType::LineLoop,
        6 => PrimitiveType::TriangleFan,
        p => return Err(format!("primitive type {p}").into()),
    })
}

fn index_type(t: u64) -> IndexType {
    if t == 1 { IndexType::UInt32 } else { IndexType::UInt16 }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw(e: *mut NmbEncoder, prim: u64, start: u32, count: u32, instances: u32, base_instance: u32) -> bool {
    entry_split(false, || {
        bind_arguments(e)?;
        render_cmds(e)?.push(RenderCmd::Draw(primitive(prim)?, start, count, instances, base_instance));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw_indexed(
    e: *mut NmbEncoder,
    prim: u64,
    count: u32,
    it: u64,
    indices: *mut NmbBuffer,
    offset: u64,
    instances: u32,
    base_vertex: i32,
    base_instance: u32,
) -> bool {
    entry_split(false, || {
        let ib = unsafe { obj(indices, "index buffer") }?.buf.clone();
        bind_arguments(e)?;
        render_cmds(e)?.push(RenderCmd::DrawIndexed(primitive(prim)?, count, index_type(it), ib, offset, instances, base_vertex, base_instance));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw_indirect(e: *mut NmbEncoder, prim: u64, indirect: *mut NmbBuffer, offset: u64) -> bool {
    entry_split(false, || {
        let b = unsafe { obj(indirect, "indirect buffer") }?.buf.clone();
        bind_arguments(e)?;
        render_cmds(e)?.push(RenderCmd::DrawIndirect(primitive(prim)?, b, offset));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw_indexed_indirect(
    e: *mut NmbEncoder,
    prim: u64,
    it: u64,
    indices: *mut NmbBuffer,
    index_offset: u64,
    indirect: *mut NmbBuffer,
    indirect_offset: u64,
) -> bool {
    entry_split(false, || {
        let ib = unsafe { obj(indices, "index buffer") }?.buf.clone();
        let b = unsafe { obj(indirect, "indirect buffer") }?.buf.clone();
        bind_arguments(e)?;
        render_cmds(e)?.push(RenderCmd::DrawIndexedIndirect(primitive(prim)?, index_type(it), ib, index_offset, b, indirect_offset));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_copy_buffer(
    e: *mut NmbEncoder,
    s: *mut NmbBuffer,
    so: u64,
    d: *mut NmbBuffer,
    dof: u64,
    size: u64,
) -> bool {
    entry_split(false, || {
        let (s, d) = (unsafe { obj(s, "source") }?.buf.clone(), unsafe { obj(d, "destination") }?.buf.clone());
        blit_cmds(e)?.push(BlitCmd::CopyBuffer(s, so, d, dof, size));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_fill_buffer(e: *mut NmbEncoder, b: *mut NmbBuffer, start: u64, end: u64, value: u8) -> bool {
    entry_split(false, || {
        let b = unsafe { obj(b, "buffer") }?.buf.clone();
        blit_cmds(e)?.push(BlitCmd::Fill(b, start, end, value));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_copy_texture(
    e: *mut NmbEncoder,
    s: *mut NmbTexture,
    ss: u64,
    sl: u64,
    so: *const u64,
    size: *const u64,
    d: *mut NmbTexture,
    ds: u64,
    dl: u64,
    dorig: *const u64,
) -> bool {
    entry_split(false, || {
        let (st, dt) = (unsafe { obj(s, "source") }?.tex.clone(), unsafe { obj(d, "destination") }?.tex.clone());
        if debug() {
            dlog!("blit texture {:#x} -> {:#x}", st.id(), dt.id());
        }
        blit_cmds(e)?.push(BlitCmd::CopyTexture(st, ss as u32, sl as u32, three(so)?, three(size)?, dt, ds as u32, dl as u32, three(dorig)?));
        Ok(true)
    })
}

// ---- answers with nothing behind them yet -----------------------------------------------------------------------

/// The frontend's command buffers name what they keep alive until completion; recorded commands already hold every
/// object they use, so there is nothing more to keep.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_keep(_c: *const NmbCommandBuffer, _what: *const c_void, _kind: u32) -> bool {
    true
}

/// IOSurface seeds tell when a CPU wrote a surface: relish-metal keeps the reader on the buffer and skips the commit
/// flush of a surface the GPU only reads while its seed has not changed (SEED_CLEAN, 329). The frontend keeps the
/// surface (the reader's context) until the buffer is released.
#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_set_surface_seed_source(b: *mut NmbBuffer, seed: *const c_void, context: *const c_void) -> bool {
    if b.is_null() {
        return false;
    }
    let _g = big();
    unsafe { (*b).buf.set_seed_source(seed as usize, context as usize) };
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_set_surface_seed(_t: *const NmbTexture, _seed: u32) {}

/// 416: MTLPatchType: 0 none, 1 triangle, 2 quad
#[no_mangle]
pub unsafe extern "C" fn nmb_function_patch_type(f: *const NmbFunction) -> u64 {
    unsafe { f.as_ref() }.map_or(0, |f| f.desc.function.patch().0 as u64)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_patch_control_point_count(f: *const NmbFunction) -> i64 {
    match unsafe { f.as_ref() }.map_or((0, 0), |f| f.desc.function.patch()) {
        (0, _) | (_, 0) => -1,
        (_, n) => n as i64,
    }
}

/// What the texture's memory takes: texels of every level and slice (an estimate: the a6xx's tiling and UBWC metadata
/// add some).
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_allocated_size(t: *const NmbTexture) -> u64 {
    let Some(t) = (unsafe { t.as_ref() }) else { return 0 };
    let d = t.tex.descriptor();
    let mut total = 0u64;
    for l in 0..d.mipmap_level_count.max(1) {
        let s = t.tex.level_size(l);
        total += s[0] as u64 * s[1] as u64 * s[2] as u64;
    }
    total * t.tex.bytes_per_pixel() as u64 * d.array_length.max(1) as u64 * d.sample_count.max(1) as u64
}

/// The frontend asks this before committing a command buffer that presents (draws into a surface the display
/// shows): false refuses the commit. relish-metal submits at commit and its completion follows the GPU's own fence,
/// which is all the frontend's display fence snapshots need.
#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_native_presentation(_c: *const NmbCommandBuffer) -> bool {
    true
}

/// Nothing is purgeable yet
#[no_mangle]
pub unsafe extern "C" fn nmb_device_purge_pending(_d: *const NmbDevice) -> u64 {
    0
}

/// The texture's identity: the frontend keys its attachment memo by it, so no two live textures may share one.
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_native_image_id(t: *const NmbTexture) -> u64 {
    unsafe { t.as_ref() }.map_or(0, |t| t.tex.id())
}

/// No target family rows are waived (none are claimed yet).
#[no_mangle]
pub unsafe extern "C" fn nmb_device_family_waivers(_d: *const NmbDevice, out: *mut c_char, size: usize) -> usize {
    copy_out("", out, size)
}

/// No private selectors answered by the driver yet: the frontend answers them itself.
// ---- device queries ----------------------------------------------------------------------------------------------
// The selectors the frontend installs on its device object (installAnswers: kind 0 a count, 1 a flag, 2 a count and 3
// a flag of one argument) and asks through nmb_device_answer. Every limit is gallium's own for this GPU
// (Device::limits); every feature relish-metal does not do answers no. Without answers each limit read 0: Core
// Animation then refused every image as "too large for GPU" (WindowServer, 2026-12-11).

const ANSWERS: &[(&CStr, u32)] = &[
    // counts
    (c"gpuCoreCount", 0),
    (c"maxVertexAmplificationCount", 0),
    (c"deviceLinearTextureAlignmentBytes", 0),
    (c"linearTextureAlignmentBytes", 0),
    (c"iosurfaceTextureAlignmentBytes", 0),
    (c"iosurfaceReadOnlyTextureAlignmentBytes", 0),
    (c"maxVertexBuffers", 0),
    (c"maxFragmentBuffers", 0),
    (c"maxComputeBuffers", 0),
    (c"maxTileBuffers", 0),
    (c"maxVertexTextures", 0),
    (c"maxFragmentTextures", 0),
    (c"maxComputeTextures", 0),
    (c"maxTileTextures", 0),
    (c"maxVertexSamplers", 0),
    (c"maxFragmentSamplers", 0),
    (c"maxComputeSamplers", 0),
    (c"maxTileSamplers", 0),
    (c"maxComputeLocalMemorySizes", 0),
    (c"maxComputeThreadgroupMemory", 0),
    (c"maxComputeThreadgroupMemoryAlignmentBytes", 0),
    (c"maxPredicatedNestingDepth", 0),
    (c"maxRasterizationRateLayerCount", 0),
    (c"maxTextureWidth2D", 0),
    (c"maxTextureHeight2D", 0),
    (c"maxTextureLayers", 0),
    (c"maxTotalComputeThreadsPerThreadgroup", 0),
    (c"maxViewportCount", 0),
    (c"maxThreadgroupMemoryLength", 0),
    (c"argumentBuffersSupport", 0),
    (c"readWriteTextureSupport", 0),
    (c"maxColorAttachments", 0),
    (c"minConstantBufferAlignmentBytes", 0),
    (c"deviceLinearReadOnlyTextureAlignmentBytes", 0),
    // flags
    (c"isFramebufferReadSupported", 1),
    (c"isLargeMRTSupported", 1),
    (c"isRGB10A2GammaSupported", 1),
    (c"supportsBufferWithAddressRanges", 1),
    (c"supportsBufferWithIOSurface", 1),
    (c"supportsCommandBufferJump", 1),
    (c"supportsComputeCompressedTextureWrite", 1),
    (c"supportsConditionalLoadStore", 1),
    (c"supportsDynamicAttributeStride", 1),
    (c"supportsExtendedXR10Formats", 1),
    (c"supportsFloat16BCubicFiltering", 1),
    (c"supportsHeapWithAddressRanges", 1),
    (c"supportsImageBlocks", 1),
    (c"supportsMemoryOrderAtomics", 1),
    (c"supportsNativeHardwareFP16", 1),
    (c"supportsNonSquareTileShaders", 1),
    (c"supportsProgrammableSamplePositions", 1),
    (c"supportsResourceDetachBacking", 1),
    (c"supportsSharedTextureHandles", 1),
    (c"supportsSIMDReduction", 1),
    (c"supportsSIMDShuffleAndFill", 1),
    (c"supportsTexture2DMultisampleArray", 1),
    (c"supportsTileShaders", 1),
    (c"areRasterOrderGroupsSupported", 1),
    (c"supportsRasterOrderGroups", 1),
    (c"isDepth24Stencil8PixelFormatSupported", 1),
    (c"areProgrammableSamplePositionsSupported", 1),
    (c"supports32BitFloatFiltering", 1),
    (c"supportsMemorylessRenderTargets", 1),
    (c"supportsSamplerReductionMode", 1),
    (c"supportsYCBCRFormats12", 1),
    (c"supportsYCBCRPackedFormats12", 1),
    (c"supportsSIMDGroup", 1),
    // of one argument
    (c"minimumLinearTextureAlignmentForPixelFormat:", 2),
    (c"supportsTextureSampleCount:", 3),
    (c"supportsVertexAmplificationCount:", 3),
    (c"supportsRasterizationRateMapWithLayerCount:", 3),
    (c"supportsFamily:", 3),
    (c"supportsPrimitiveType:", 3),
    (c"supportsTextureWriteRoundingMode:", 3),
];

/// A linear texture's row alignment in bytes for texels of `bpp` bytes (the a6xx's, Buffer::new_texture).
fn linear_alignment(bpp: u32) -> u64 {
    match bpp {
        0..=4 => 64,
        5..=8 => 128,
        _ => 256,
    }
}

fn answer(dev: &Device, selector: &str, arg: u64) -> Result<u64> {
    let l = dev.limits();
    Ok(match selector {
        "gpuCoreCount" | "maxVertexAmplificationCount" => 1,
        // Buffer::new_texture's row rule: 64 bytes for texels of up to 4 bytes, up to 256 for wider ones
        "deviceLinearTextureAlignmentBytes"
        | "linearTextureAlignmentBytes"
        | "deviceLinearReadOnlyTextureAlignmentBytes" => 256,
        "iosurfaceTextureAlignmentBytes" | "iosurfaceReadOnlyTextureAlignmentBytes" => 64,
        "minimumLinearTextureAlignmentForPixelFormat:" => {
            let bpp = unsafe { crate::ffi::rg_format_bytes(arg as u32) };
            if bpp == 0 {
                return Err(format!("pixel format {arg} is not supported").into());
            }
            linear_alignment(bpp)
        }
        "maxVertexBuffers" | "maxFragmentBuffers" | "maxComputeBuffers" => 31,
        "maxVertexTextures" | "maxFragmentTextures" | "maxComputeTextures" => l.max_textures.min(128) as u64,
        "maxVertexSamplers" | "maxFragmentSamplers" | "maxComputeSamplers" => l.max_samplers.min(16) as u64,
        "maxTileBuffers" | "maxTileTextures" | "maxTileSamplers" | "maxPredicatedNestingDepth" | "maxRasterizationRateLayerCount" => 0,
        "maxComputeThreadgroupMemory" | "maxThreadgroupMemoryLength" => l.max_threadgroup_memory as u64,
        // the threadgroup memory table's entries (setThreadgroupMemoryLength:atIndex:'s indices), not a size: 31, as
        // the stock plugin answers (it said 32768, 2026-12-13)
        "maxComputeLocalMemorySizes" => 31,
        "maxComputeThreadgroupMemoryAlignmentBytes" => 16,
        "maxTextureWidth2D" | "maxTextureHeight2D" => l.max_texture_2d as u64,
        "maxTextureLayers" => l.max_array_layers.min(2048) as u64,
        // what every compute pipeline answers too (nmb_compute_pipeline_max_threads): gallium says 2048 for the a640,
        // which a client sizing its threadgroups by the device would exceed
        "maxTotalComputeThreadsPerThreadgroup" => (l.max_threads_per_threadgroup as u64).min(1024),
        // gallium's 16 on the a6xx (rg_set_viewport_index, nmb_render_set_viewports), as the stock plugin answers
        "maxViewportCount" => l.max_viewports.min(16) as u64,
        // MTLArgumentBuffersTier1 (0), where the stock plugin says Tier2 (1): tier 2 needs buffers' addresses in the shaders, which
        // they do not have; read-write textures of Tier2 (2): the a6xx reads and writes every format of both tiers in one shader
        "argumentBuffersSupport" => runtime_flag("argument-buffers-tier2") as u64,
        "readWriteTextureSupport" => 2,
        "supportsSIMDGroup" | "supportsSIMDShuffleAndFill" | "supportsSIMDReduction" => 1,
        // a 2D multisample array is a gallium 2D array with samples (TextureType::D2MultisampleArray), made wherever a
        // multisample texture is
        "supportsTexture2DMultisampleArray" => (l.msaa[0] || l.msaa[1]) as u64,
        "maxColorAttachments" => l.max_render_targets.min(8) as u64,
        // a buffer binds at any offset (gallium's constant buffers and SSBOs take a byte offset); 4 is a scalar's
        // alignment, as the stock plugin answers
        "minConstantBufferAlignmentBytes" => 4,
        "isLargeMRTSupported" => (l.max_render_targets >= 8) as u64,
        "isDepth24Stencil8PixelFormatSupported" => l.depth24_stencil8 as u64,
        // the a6xx computes in half precision natively
        "supportsNativeHardwareFP16" => 1,
        "supportsTextureSampleCount:" => match arg {
            1 => 1,
            2 => l.msaa[0] as u64,
            4 => l.msaa[1] as u64,
            8 => l.msaa[2] as u64,
            _ => 0,
        },
        "supportsVertexAmplificationCount:" => (arg == 1) as u64,
        // point, line, line strip, triangle, triangle strip
        "supportsPrimitiveType:" => (arg <= 4) as u64,
        // native, round to zero and round to nearest even (raw 0 to 2): every mode a pipeline descriptor takes, as
        // the stock plugin answers
        "supportsTextureWriteRoundingMode:" => (arg <= 2) as u64,
        // Apple1-3 (1001-1003), Common1-2 (3001-3002), Mac1-2 (2001-2002) and Common3 (3003): what the stock plugin
        // reports on macOS, so a client sees the same families whichever driver its process has
        "supportsFamily:" => [1001, 1002, 1003, 2001, 2002, 3001, 3002, 3003].contains(&arg) as u64,
        "supportsRasterizationRateMapWithLayerCount:" => 0,
        // framebuffer fetch is implemented (freedreno's framebuffer fetch), as the
        // stock plugin reports: answered 0, Core Animation took its opaque reduced-transparency path (solid dark menu
        // bar, opaque windows, no Dock glass; WindowServer, 2026-12-12)
        "isFramebufferReadSupported" => 1,
        // the a6xx filters 32-bit float textures (add_a6xx_formats), as the stock plugin reports: answered 0, active
        // windows' glass backgrounds came out see-through around an opaque middle where the stock plugin's are frosted
        // all over (WindowServer, 2026-12-13). /var/local/relish-nmb-no-float-filter: 0 again (a diagnostic)
        "supports32BitFloatFiltering" => (!runtime_flag("no-float-filter")) as u64,
        // the rest of the listed flags: features relish-metal does not do
        _ if ANSWERS.iter().any(|(s, _)| s.to_bytes() == selector.as_bytes()) => 0,
        _ => return Err(format!("no answer for {selector}").into()),
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_answer_selector(index: usize, kind: *mut u32) -> *const c_char {
    let Some((name, k)) = ANSWERS.get(index) else { return std::ptr::null() };
    if let Some(kind) = unsafe { kind.as_mut() } {
        *kind = *k;
    }
    name.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_answer(d: *const NmbDevice, selector: *const c_char, arg: u64, out: *mut u64) -> bool {
    entry(false, || {
        if selector.is_null() || out.is_null() {
            return Err("a null selector or answer".into());
        }
        let name = unsafe { CStr::from_ptr(selector) }.to_str()?;
        let value = answer(&unsafe { obj(d, "device") }?.dev, name, arg)?;
        if debug() {
            dlog!("device answer {name}({arg}) = {value}");
        }
        unsafe { *out = value };
        Ok(true)
    })
}

/// A texture over an IOSurface plane: a plane in a format of its own (R8, RG8, ...) as a linear texture over the surface's
/// no-copy buffer; both planes of a YCbCr surface in one of Metal's formats that sample as RGB: crate::YCbCr (372).
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new_on_surface(
    _d: *mut NmbDevice,
    b: *mut NmbBuffer,
    desc: *const NmbTextureDescriptor,
    offset: u64,
    bytes_per_row: u64,
    pixel_format: u32,
    plane: u64,
    _width: u64,
    _height: u64,
    chroma_offset: u64,
    chroma_bytes_per_row: u64,
    ycbcr_matrix: u32,
    seed: *const c_void,
    seed_context: *const c_void,
) -> *mut NmbTexture {
    entry(std::ptr::null_mut(), || {
        let raw_desc = unsafe { obj(desc, "descriptor") }?;
        let mut desc = texture_desc(raw_desc)?;
        let buf = &unsafe { obj(b, "buffer") }?.buf;
        // MTLPixelFormatYCBCR8_420_2P (500), 422 (502), 444 (503), 10-bit 505-507; the same as sRGB at 520
        let srgb = (520..=527).contains(&desc.pixel_format);
        let family = if srgb { desc.pixel_format - 20 } else { desc.pixel_format };
        if let 500 | 502 | 503 | 505 | 506 | 507 = family {
            if plane != 0 || chroma_offset == 0 || desc.usage & !1 != 0 {
                return Err(format!("a YCbCr texture (format {}, plane {plane}, usage {}) is not supported yet", desc.pixel_format, desc.usage).into());
            }
            // the surface's OSType ends in f (full range): 420f, 422f, 444f, xf20, xf22, xf44
            let full = [0x34323066, 0x34323266, 0x34343466, 0x78663230, 0x78663232, 0x78663434].contains(&pixel_format);
            let half = match family {
                500 | 505 => (true, true),
                502 | 506 => (true, false),
                _ => (false, false),
            };
            if !seed.is_null() {
                buf.set_seed_source(seed as usize, seed_context as usize);
            }
            desc.pixel_format = if srgb { 71 } else { 70 };
            let source = crate::YCbCr::new(
                buf.clone(),
                (offset, bytes_per_row as u32),
                (chroma_offset, chroma_bytes_per_row as u32),
                family >= 505,
                half,
                full,
                ycbcr_matrix,
            );
            let tex = Texture::new_ycbcr(&desc, source)?;
            if debug() {
                dlog!("texture {:#x}: YCbCr surface {pixel_format:#x} {}x{} (matrix {ycbcr_matrix}) as RGB", tex.id(), desc.width, desc.height);
            }
            return Ok(boxed(NmbTexture { tex: swizzled(tex, raw_desc) }));
        }
        let tex = buf.new_texture(&desc, offset, bytes_per_row as u32)?;
        if debug() {
            dlog!("texture {:#x} on surface buffer {:p}+{offset} rows {bytes_per_row} plane {plane}: format {} {}x{} usage {}",
                      tex.id(), buf.contents(), desc.pixel_format, desc.width, desc.height, desc.usage);
        }
        Ok(boxed(NmbTexture { tex: swizzled(tex, raw_desc) }))
    })
}

// ---- self-test: the calls the frontend makes, from two threads -------------------------------------------------

/// What relish-metalbench checks through this interface (bench.rs): a textured quad drawn into a cleared target,
/// encoded and committed on another thread, a blit copy after it in the same command buffer, the completed handler,
/// and the result read back. (name, right, total)
pub fn selftest(air: &[u8]) -> Result<Vec<(&'static str, usize, usize)>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (w, h) = (64u64, 48u64);
    unsafe {
        let fail = |what: &str| -> Error { format!("{what}: {}", CStr::from_ptr(nmb_last_error()).to_string_lossy()).into() };
        let d = nmb_device_open(std::ptr::null(), std::ptr::null());
        if d.is_null() {
            return Err(fail("nmb_device_open"));
        }
        let lib = nmb_library_new(d, air.as_ptr().cast(), air.len(), false);
        if lib.is_null() {
            return Err(fail("nmb_library_new"));
        }
        let vf = nmb_function_new(lib, c"quad_vs".as_ptr());
        let ff = nmb_function_new(lib, c"tex_fs".as_ptr());
        if vf.is_null() || ff.is_null() || nmb_function_type(vf) != 1 || nmb_function_type(ff) != 2 {
            return Err(fail("nmb_function_new"));
        }
        let mut pd: NmbRenderPipelineDescriptor = std::mem::zeroed();
        pd.vertex = vf;
        pd.fragment = ff;
        pd.colors[0].format = 80; // BGRA8Unorm
        pd.colors[0].write_mask = 0xf;
        pd.samples = 1;
        let pso = nmb_render_pipeline_new(d, &pd);
        if pso.is_null() {
            return Err(fail("nmb_render_pipeline_new"));
        }
        let mut td: NmbTextureDescriptor = std::mem::zeroed();
        td.ty = 2;
        td.format = 80;
        td.width = w;
        td.height = h;
        td.depth = 1;
        td.levels = 1;
        td.samples = 1;
        td.array_length = 1;
        td.usage = 1;
        let src = nmb_texture_new(d, &td);
        td.usage = 5;
        let dst = nmb_texture_new(d, &td);
        if src.is_null() || dst.is_null() {
            return Err(fail("nmb_texture_new"));
        }
        let texels: Vec<u8> = (0..w * h).flat_map(|i| ((i as u32).wrapping_mul(2654435761) ^ 0xff00_0000).to_le_bytes()).collect();
        let whole = [0, 0, 0, w, h, 1];
        if !nmb_texture_replace(src, whole.as_ptr(), 0, 0, texels.as_ptr().cast(), w * 4, 0, texels.len() as u64) {
            return Err(fail("nmb_texture_replace"));
        }
        let mut sd: NmbSamplerDescriptor = std::mem::zeroed();
        sd.normalized = 1;
        sd.max_anisotropy = 1;
        sd.compare = 0; // never
        sd.lod_max = f32::MAX;
        let smp = nmb_sampler_new(d, &sd);
        if smp.is_null() {
            return Err(fail("nmb_sampler_new"));
        }
        let pattern: Vec<u8> = (0..4096u32).flat_map(|i| (i * 3 + 1).to_le_bytes()).collect();
        let b1 = nmb_buffer_new(d, 16384, 0, pattern.as_ptr().cast());
        let b2 = nmb_buffer_new(d, 16384, 0, std::ptr::null());
        let q = nmb_queue_new(d);
        if b1.is_null() || b2.is_null() || q.is_null() {
            return Err(fail("buffers and queue"));
        }

        // encode and commit on another thread, wait on this one
        static FIRED: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn completed(ctx: *mut c_void) {
            FIRED.fetch_add(ctx as usize, Ordering::SeqCst);
        }
        let words = [d as usize, q as usize, pso as usize, src as usize, dst as usize, smp as usize, b1 as usize, b2 as usize];
        let cbw = std::thread::spawn(move || -> std::result::Result<usize, String> {
            let [_, q, pso, src, dst, smp, b1, b2] = words;
            let err = |what: &str| format!("{what}: {}", CStr::from_ptr(nmb_last_error()).to_string_lossy());
            let cb = nmb_command_buffer_new(q as *mut NmbQueue);
            if cb.is_null() {
                return Err(err("nmb_command_buffer_new"));
            }
            let mut rp: NmbRenderPassDescriptor = std::mem::zeroed();
            rp.colors[0].texture = dst as *mut NmbTexture;
            rp.colors[0].load = 2;
            rp.colors[0].store = 1;
            rp.colors[0].clear = [0.0, 0.0, 1.0, 1.0];
            rp.width = 64;
            rp.height = 48;
            rp.array_length = 1;
            rp.samples = 1;
            let e = nmb_render_encoder_new(cb, &rp);
            if e.is_null() {
                return Err(err("nmb_render_encoder_new"));
            }
            let quad: Vec<u8> = [[-1.0f32, -1.0], [0.0, -1.0], [-1.0, 1.0], [-1.0, 1.0], [0.0, -1.0], [0.0, 1.0]]
                .iter()
                .flat_map(|[x, y]| [*x, *y, 0.0f32, 1.0f32])
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let col: Vec<u8> = (0..24).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            let vp = [0.0, 0.0, 64.0, 48.0, 0.0, 1.0];
            let ok = nmb_render_set_pipeline(e, pso as *mut NmbRenderPipeline)
                && nmb_render_set_viewport(e, vp.as_ptr())
                && nmb_encoder_set_bytes(e, 1, quad.as_ptr().cast(), quad.len(), 0)
                && nmb_encoder_set_bytes(e, 1, col.as_ptr().cast(), col.len(), 1)
                && nmb_encoder_set_texture(e, 2, src as *mut NmbTexture, 0)
                && nmb_encoder_set_sampler(e, 2, smp as *mut NmbSampler, 0)
                && nmb_render_draw(e, 3, 0, 6, 1, 0)
                && nmb_encoder_end(e);
            if !ok {
                return Err(err("render encoding"));
            }
            let e = nmb_blit_encoder_new(cb);
            if e.is_null() || !nmb_blit_copy_buffer(e, b1 as *mut NmbBuffer, 0, b2 as *mut NmbBuffer, 0, 16384) || !nmb_encoder_end(e) {
                return Err(err("blit encoding"));
            }
            if !nmb_command_buffer_on_completed(cb, Some(completed), 1 as *mut c_void) || !nmb_command_buffer_commit(cb) {
                return Err(err("commit"));
            }
            Ok(cb as usize)
        });
        let cb = cbw.join().map_err(|_| "the encoding thread panicked")??  as *mut NmbCommandBuffer;
        if nmb_command_buffer_wait(cb, 5000) != 0 {
            return Err(fail("nmb_command_buffer_wait timed out"));
        }
        let status = nmb_command_buffer_status(cb);
        let mut fired = 0;
        for _ in 0..1000 {
            fired = FIRED.load(Ordering::SeqCst);
            if fired != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut msg = [0 as c_char; 256];
        nmb_command_buffer_error(cb, msg.as_mut_ptr(), msg.len());
        if status != 4 {
            return Err(format!("status {status}: {}", CStr::from_ptr(msg.as_ptr()).to_string_lossy()).into());
        }
        let mut back = vec![0u8; (w * h * 4) as usize];
        if !nmb_texture_get_bytes(dst, back.as_mut_ptr().cast(), w * 4, 0, back.len() as u64, whole.as_ptr(), 0, 0) {
            return Err(fail("nmb_texture_get_bytes"));
        }
        let mut good = 0;
        for i in 0..(w * h) as usize {
            let want: [u8; 4] = if (i as u64 % w) < w / 2 { texels[i * 4..i * 4 + 4].try_into().unwrap() } else { [255, 0, 0, 255] };
            if back[i * 4..i * 4 + 4] == want {
                good += 1;
            } else if good + 3 > i {
                println!("relish-metalbench:   nmbdraw pixel ({},{}) = {:?}, want {want:?}", i as u64 % w, i as u64 / w, &back[i * 4..i * 4 + 4]);
            }
        }
        let copied = std::slice::from_raw_parts(nmb_buffer_contents(b2) as *const u8, 16384) == &pattern[..];
        let out = vec![("nmbdraw", good, (w * h) as usize), ("nmbblit", copied as usize, 1), ("nmbdone", fired.min(1), 1)];
        nmb_command_buffer_release(cb);
        for t in [src, dst] {
            nmb_texture_release(t);
        }
        nmb_buffer_release(b1);
        nmb_buffer_release(b2);
        nmb_sampler_release(smp);
        nmb_render_pipeline_release(pso);
        nmb_function_release(vf);
        nmb_function_release(ff);
        nmb_library_release(lib);
        nmb_queue_release(q);
        nmb_device_release(d);
        Ok(out)
    }
}

// ---- the rest of the frontend's interface (2026-12-11 batch) ------------------------------------------------------
// Everything the header declares that nmb.rs did not answer yet. Real where relish-metal can do it; an explicit
// refusal with its reason where it cannot yet (tessellation, tile shading, occlusion queries, indirect compute, pipeline
// reflection); quiet empty answers for the stock bridge's own statistics, probes and Turnip hooks, which have nothing
// behind them here.

/// MTLTextureSwizzle bytes R, G, B, A of a descriptor's or a view's swizzle word; None for identity (0, or 2 3 4 5).
fn swizzle_of(word: u64) -> Option<[u32; 4]> {
    if word == 0 || word & 0xffff_ffff == 0x0504_0302 {
        return None;
    }
    Some([(word & 0xff) as u32, ((word >> 8) & 0xff) as u32, ((word >> 16) & 0xff) as u32, ((word >> 24) & 0xff) as u32])
}

/// A texture made from a descriptor reads through the descriptor's swizzle.
fn swizzled(tex: Texture, d: &NmbTextureDescriptor) -> Texture {
    if let Some(s) = swizzle_of(d.swizzle) {
        tex.set_swizzle(s);
    }
    tex
}

// ---- functions: constants, attributes, specialization

/// The byte size of a scalar or vector MTLDataType a function constant can have; 0 for any other.
fn constant_bytes(raw: u32) -> usize {
    let (scalar, first) = match raw {
        3..=6 => (4, 3),     // float
        16..=19 => (2, 16),  // half
        29..=32 => (4, 29),  // int
        33..=36 => (4, 33),  // uint
        37..=40 => (2, 37),  // short
        41..=44 => (2, 41),  // ushort
        45..=48 => (1, 45),  // char
        49..=52 => (1, 49),  // uchar
        53..=56 => (1, 53),  // bool
        81..=84 => (8, 81),  // long
        85..=88 => (8, 85),  // ulong
        _ => return 0,
    };
    scalar * (raw - first + 1) as usize
}

/// The caller's constant values, and the names and indices it set.
fn constant_values(constants: *const NmbConstant, count: u32) -> Result<(FunctionConstantValues, Vec<String>, Vec<u32>)> {
    let mut values = FunctionConstantValues::default();
    let (mut names, mut indices) = (Vec::new(), Vec::new());
    if count > 0 && constants.is_null() {
        return Err("constants are null".into());
    }
    let list = if count == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(constants, count as usize) } };
    for c in list {
        if c.bytes.is_null() {
            return Err("a constant without bytes".into());
        }
        let bytes = unsafe { std::slice::from_raw_parts(c.bytes as *const u8, c.length as usize) }.to_vec();
        let v = FunctionConstantValue::new(c.ty as u32, bytes);
        values = if c.name.is_null() {
            indices.push(c.index as u32);
            values.with_index(c.index as u32, v)
        } else {
            let name = unsafe { CStr::from_ptr(c.name) }.to_str()?.to_string();
            names.push(name.clone());
            values.with_name(name, v)
        };
    }
    Ok((values, names, indices))
}

/// The function `name` of `l` with its declared constants that `skip` leaves out set to zero (and, with `one`, the
/// scalar integer constant of that index to one).
fn zeroed_function(
    l: *mut NmbLibrary,
    name: *const c_char,
    mut values: FunctionConstantValues,
    required_only: bool,
    one: Option<u32>,
    skip: impl Fn(&str, u32) -> bool,
) -> Result<NmbFunction> {
    let lib = &unsafe { obj(l, "library") }?.lib;
    let generic = function(lib, name, FunctionConstantValues::default())?;
    let mut found_one = one.is_none();
    for c in generic.desc.function.constants() {
        let key = &c.name;
        if (required_only && !c.required) || skip(key, c.index) {
            continue;
        }
        let raw = c.data_type;
        let n = constant_bytes(raw);
        if n == 0 {
            return Err(format!("function constant {key} of type {raw}").into());
        }
        let mut bytes = vec![0u8; n];
        if one == Some(c.index) {
            if !matches!(raw, 29 | 33 | 37 | 41 | 45 | 49 | 81 | 85) {
                return Err(format!("function constant {key} (index {}) is not a scalar integer", c.index).into());
            }
            bytes[0] = 1;
            found_one = true;
        }
        values = values.with_name(key.clone(), FunctionConstantValue::new(raw, bytes));
    }
    if !found_one {
        return Err(format!("no required constant of index {}", one.unwrap_or(0)).into());
    }
    function(lib, name, values)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_new_zero_constants(l: *mut NmbLibrary, name: *const c_char) -> *mut NmbFunction {
    entry(std::ptr::null_mut(), || {
        Ok(boxed(zeroed_function(l, name, FunctionConstantValues::default(), false, None, |_, _| false)?))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_new_required_constants(l: *mut NmbLibrary, name: *const c_char, one_index: u32) -> *mut NmbFunction {
    entry(std::ptr::null_mut(), || {
        let one = (one_index != u32::MAX).then_some(one_index);
        Ok(boxed(zeroed_function(l, name, FunctionConstantValues::default(), true, one, |_, _| false)?))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_new_specialized_zero_rest(
    l: *mut NmbLibrary,
    name: *const c_char,
    constants: *const NmbConstant,
    count: u32,
) -> *mut NmbFunction {
    entry(std::ptr::null_mut(), || {
        let (values, names, indices) = constant_values(constants, count)?;
        let skip = |key: &str, index: u32| names.iter().any(|n| n == key) || indices.contains(&index);
        Ok(boxed(zeroed_function(l, name, values, false, None, skip)?))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_set_specialized_name(f: *mut NmbFunction, name: *const c_char) -> bool {
    entry(false, || {
        let f = unsafe { obj_mut(f, "function") }?;
        f.alias = if name.is_null() { None } else { Some(unsafe { CStr::from_ptr(name) }.to_str()?.to_string()) };
        Ok(true)
    })
}

fn constants_of<'a>(f: *const NmbFunction) -> Result<&'a [crate::airlib::Constant]> {
    Ok(unsafe { obj(f, "function") }?.desc.function.constants())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_constant_count(f: *const NmbFunction) -> u32 {
    entry(0, || Ok(constants_of(f)?.len() as u32))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_constant_name_size(f: *const NmbFunction, at: u32) -> usize {
    entry(0, || Ok(constants_of(f)?.get(at as usize).ok_or("no such constant")?.name.len() + 1))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_constant_at(
    f: *const NmbFunction,
    at: u32,
    name: *mut c_char,
    capacity: usize,
    index: *mut u64,
    data_type: *mut u64,
    required: *mut bool,
) -> bool {
    entry(false, || {
        if name.is_null() || capacity == 0 || index.is_null() || data_type.is_null() || required.is_null() {
            return Err("a null out pointer".into());
        }
        let list = constants_of(f)?;
        let c = list.get(at as usize).ok_or("no such constant")?;
        copy_out(&c.name, name, capacity);
        unsafe {
            *index = c.index as u64;
            *data_type = c.data_type as u64;
            *required = c.required;
        }
        Ok(true)
    })
}

fn attributes_of<'a>(f: *const NmbFunction) -> Result<&'a [crate::airlib::Attribute]> {
    Ok(unsafe { obj(f, "function") }?.desc.function.attributes())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_attribute_count(f: *const NmbFunction) -> i32 {
    entry(-1, || Ok(attributes_of(f)?.len() as i32))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_attribute_at(f: *const NmbFunction, at: u32, name: *mut c_char, capacity: usize, facts: *mut u64) -> usize {
    entry(0, || {
        if facts.is_null() {
            return Err("null attribute facts".into());
        }
        let list = attributes_of(f)?;
        let a = list.get(at as usize).ok_or("no such attribute")?;
        let v = [a.index as u64, a.data_type as u64, a.active as u64, a.patch as u64, a.control_point as u64];
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), facts, 5) };
        Ok(copy_out(&a.name, name, capacity))
    })
}

// ---- binary archives: accepted, holding nothing (every process compiles its own pipelines)

pub struct NmbBinaryArchive;

#[no_mangle]
pub unsafe extern "C" fn nmb_binary_archive_new(_d: *mut NmbDevice, _path: *const c_char) -> *mut NmbBinaryArchive {
    boxed(NmbBinaryArchive)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_binary_archive_release(a: *mut NmbBinaryArchive) {
    unsafe { release(a) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_binary_archive_serialize(_a: *mut NmbBinaryArchive, _path: *const c_char) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_binary_archive_add_render(_a: *mut NmbBinaryArchive, _d: *const c_void) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_binary_archive_add_compute(_a: *mut NmbBinaryArchive, _f: *mut NmbFunction) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_binary_archive_add_compute_descriptor(_a: *mut NmbBinaryArchive, _d: *const c_void) -> bool {
    true
}

// ---- pipeline reflection (358) ----------------------------------------------------------------------------------
// The `reflection:` of a pipeline's creation, as the frontend's JSON (NativeBridgeMetalFrontend.mm reflectionJSON):
// {"vertex":[..],"fragment":[..]} for a render pipeline, {"bindings":[..]} for a compute one, each argument with its
// name, type (MTLBindingType, which MTLArgumentType's first values are), access, index, use and its buffer, threadgroup
// or texture details. The AIR frontend writes it from the functions' metadata (403: src/compiler/air/air_reflect.h). Refused
// before ("pipeline reflection is not supported yet": minecraftpe, 2026-12-20, which reads its uniforms' layout from it).

pub struct NmbReflection {
    json: CString,
}

/// 403: the buffers a pipeline's vertex descriptor reads, before the vertex function's own arguments, as Metal lists them:
/// vertexBuffer.N, N counting from 0 by rising buffer index, used when the function reads one of the attributes in it
fn vertex_buffers(desc: &RenderPipelineDescriptor) -> Vec<String> {
    let (Some(vd), Some(f)) = (&desc.vertex_descriptor, &desc.vertex) else { return Vec::new() };
    let mut layouts: Vec<_> = vd.layouts.iter().collect();
    layouts.sort_by_key(|l| l.buffer_index);
    let read = |index: u32| f.function.attributes().iter().any(|a| a.index == index && a.active);
    layouts
        .iter()
        .enumerate()
        .map(|(n, l)| {
            let used = vd.attributes.iter().any(|a| a.buffer_index == l.buffer_index && read(a.index));
            format!(
                "{{\"name\":\"vertexBuffer.{n}\",\"type\":0,\"access\":0,\"index\":{},\"used\":{used},\"argument\":false,\"buffer\":{{\"alignment\":4,\"size\":{},\"dataType\":1,\
                 \"pointer\":{{\"elementType\":1,\"access\":0,\"alignment\":4,\"size\":{},\"argumentBuffer\":false}}}}}}",
                l.buffer_index, l.stride, l.stride
            )
        })
        .collect()
}

fn reflection(json: String) -> Result<*mut NmbReflection> {
    Ok(boxed(NmbReflection { json: CString::new(json).map_err(|_| "reflection with a NUL")? }))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_pipeline_reflection(desc: *const NmbRenderPipelineDescriptor) -> *mut NmbReflection {
    entry(std::ptr::null_mut(), || {
        let (_, rd) = render_rd_parts(desc)?;
        let mut vertex = vertex_buffers(&rd);
        let own = crate::reflect(rd.vertex.as_ref().ok_or("no vertex function")?)?;
        if own.len() > 2 {
            vertex.push(own[1..own.len() - 1].to_string());
        }
        let fragment = rd.fragment.as_ref().map_or(Ok("[]".to_string()), crate::reflect)?;
        reflection(format!("{{\"vertex\":[{}],\"fragment\":{fragment}}}", vertex.join(",")))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_pipeline_reflection(desc: *const NmbComputePipelineDescriptor) -> *mut NmbReflection {
    entry(std::ptr::null_mut(), || {
        let f = compute_function(unsafe { obj(desc, "descriptor") }?)?;
        reflection(format!("{{\"bindings\":{}}}", crate::reflect(&f)?))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_reflection_json(r: *const NmbReflection) -> *const c_char {
    unsafe { r.as_ref() }.map_or(std::ptr::null(), |r| r.json.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_reflection_release(r: *mut NmbReflection) {
    unsafe { release(r) }
}

// ---- events (MTLEvent, MTLSharedEvent within the process), fences, barriers

pub struct EventInner {
    value: Mutex<u64>,
    changed: Condvar,
    /// notifyListener:atValue:block: handlers waiting for their value
    listeners: Mutex<Vec<(u64, unsafe extern "C" fn(*mut c_void, u64), usize)>>,
}

impl EventInner {
    fn value(&self) -> u64 {
        *self.value.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Sets the value; listeners whose value it reached run on a thread of their own (Metal runs them on the
    /// listener's queue, never in the signaller's call).
    fn set(&self, v: u64) {
        *self.value.lock().unwrap_or_else(|e| e.into_inner()) = v;
        self.changed.notify_all();
        let due: Vec<_> = {
            let mut l = self.listeners.lock().unwrap_or_else(|e| e.into_inner());
            let (due, keep): (Vec<_>, Vec<_>) = l.drain(..).partition(|(at, _, _)| *at <= v);
            *l = keep;
            due
        };
        if !due.is_empty() {
            let _ = std::thread::Builder::new().name("relish-nmb-event-notify".into()).spawn(move || {
                for (_, f, ctx) in due {
                    unsafe { f(ctx as *mut c_void, v) };
                }
            });
        }
    }
    /// Until the value is at least `v`: true, or false after `timeout_ms` (0: no bound).
    fn wait(&self, v: u64, timeout_ms: u64) -> bool {
        let _timed = Timed(4, Instant::now(), "event wait");
        let mut cur = self.value.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = (timeout_ms != 0).then(|| Instant::now() + std::time::Duration::from_millis(timeout_ms));
        while *cur < v {
            match deadline {
                None => cur = self.changed.wait(cur).unwrap_or_else(|e| e.into_inner()),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return false;
                    }
                    cur = self.changed.wait_timeout(cur, d - now).unwrap_or_else(|e| e.into_inner()).0;
                }
            }
        }
        true
    }
}

pub struct NmbEvent(Arc<EventInner>);

#[no_mangle]
pub unsafe extern "C" fn nmb_event_new(_d: *mut NmbDevice, _shared: bool) -> *mut NmbEvent {
    boxed(NmbEvent(Arc::new(EventInner { value: Mutex::new(0), changed: Condvar::new(), listeners: Mutex::new(Vec::new()) })))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_event_release(e: *mut NmbEvent) {
    if !e.is_null() {
        drop(unsafe { Box::from_raw(e) });
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_shared_event_value(e: *const NmbEvent) -> u64 {
    unsafe { e.as_ref() }.map_or(0, |e| e.0.value())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_shared_event_set_value(e: *mut NmbEvent, value: u64) -> bool {
    match unsafe { e.as_ref() } {
        Some(e) => {
            e.0.set(value);
            true
        }
        None => false,
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_shared_event_wait(e: *mut NmbEvent, value: u64, timeout_ms: u64) -> bool {
    unsafe { e.as_ref() }.is_some_and(|e| e.0.wait(value, timeout_ms))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_shared_event_notify(
    e: *mut NmbEvent,
    value: u64,
    handler: Option<unsafe extern "C" fn(*mut c_void, u64)>,
    context: *mut c_void,
) -> bool {
    let (Some(e), Some(handler)) = (unsafe { e.as_ref() }, handler) else { return false };
    e.0.listeners.lock().unwrap_or_else(|e| e.into_inner()).push((value, handler, context as usize));
    // already there: run it now (set() runs every listener whose value is reached)
    let cur = e.0.value();
    if cur >= value {
        e.0.set(cur);
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_signal_event(c: *mut NmbCommandBuffer, e: *mut NmbEvent, value: u64) -> bool {
    entry_split(false, || {
        let ev = unsafe { obj(e, "event") }?.0.clone();
        unsafe { obj_mut(c, "command buffer") }?.signals.push((ev, value));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_wait_event(c: *mut NmbCommandBuffer, e: *mut NmbEvent, value: u64) -> bool {
    entry_split(false, || {
        let ev = unsafe { obj(e, "event") }?.0.clone();
        unsafe { obj_mut(c, "command buffer") }?.waits.push((ev, value));
        Ok(true)
    })
}

/// MTLFence: one queue replays in commit order, so work after a fence's update always follows it.
pub struct NmbFence;

#[no_mangle]
pub unsafe extern "C" fn nmb_fence_new(_d: *mut NmbDevice) -> *mut NmbFence {
    boxed(NmbFence)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_fence_release(f: *mut NmbFence) {
    unsafe { release(f) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_update_fence(_e: *mut NmbEncoder, _f: *mut NmbFence, _stages: u64) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_wait_fence(_e: *mut NmbEncoder, _f: *mut NmbFence, _stages: u64) -> bool {
    true
}

/// Residency: every allocation is resident; recorded commands already hold what they use.
#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_use_resource(_e: *mut NmbEncoder, _b: *const NmbBuffer, _t: *const NmbTexture, _usage: u64, _stages: u64) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_use_heap(_e: *mut NmbEncoder, _c: *const NmbCommandBuffer, _h: *const NmbHeap, _stages: u64) -> bool {
    true
}

/// gallium orders the passes and draws of one context, and flushes between render and compute work as needed; every
/// dispatch waits for the ones before it (rg_dispatch_barrier), so a compute encoder's barriers are always there.
#[no_mangle]
pub unsafe extern "C" fn nmb_encoder_memory_barrier(_e: *mut NmbEncoder, _after: u64, _before: u64) -> bool {
    true
}

// ---- blits between buffers and textures, mipmaps

/// A buffer's rows as a linear 2D texture of `format` (`newTextureWithDescriptor:offset:bytesPerRow:`): what a
/// buffer-texture copy copies through.
fn rows_texture(buf: &Buffer, format: u32, w: u32, h: u32, offset: u64, bytes_per_row: u64) -> Result<Texture> {
    if bytes_per_row > u32::MAX as u64 {
        return Err("a copy's bytes per row is out of range".into());
    }
    buf.new_texture(&TextureDescriptor::new_2d(format, w, h, false), offset, bytes_per_row as u32)
        .map_err(|e| format!("a buffer-texture copy at offset {offset}, {bytes_per_row} bytes a row (rows must be 64-byte aligned): {e}").into())
}

#[allow(clippy::too_many_arguments)]
fn buffer_texture_copy(
    e: *mut NmbEncoder,
    b: *mut NmbBuffer,
    offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    size: *const u64,
    t: *mut NmbTexture,
    slice: u64,
    level: u64,
    origin: *const u64,
    to_texture: bool,
) -> Result<bool> {
    let buf = unsafe { obj(b, "buffer") }?.buf.clone();
    let tex = unsafe { obj(t, "texture") }?.tex.clone();
    if !to_texture {
        glass_read_note("to a buffer", &tex, &[]);
    }
    let (size, origin) = (three(size)?, three(origin)?);
    let format = tex.descriptor().pixel_format;
    let is3d = tex.descriptor().texture_type == TextureType::D3;
    let cmds = blit_cmds(e)?;
    let bpp = unsafe { crate::ffi::rg_format_bytes(format) } as u64;
    // a compressed texture (ASTC, ETC2) has no linear image to copy through on the a6xx: see CompressedCopy
    if crate::format_block(format) != (1, 1) {
        for z in 0..size[2].max(1) {
            let (slice, tz) = if is3d { (0, origin[2] + z) } else { (slice as u32 + z, 0) };
            let region = Region { origin: [origin[0], origin[1], tz], size: [size[0], size[1], 1] };
            let base = offset + z as u64 * bytes_per_image;
            let row = u32::try_from(bytes_per_row).map_err(|_| "a copy's bytes per row is out of range")?;
            let need = crate::compressed_bytes(&tex, &region, row);
            if base.checked_add(need).is_none_or(|e| e > buf.length()) {
                return Err(format!("a compressed copy of {need} bytes at {base} does not fit in a buffer of {}", buf.length()).into());
            }
            let taken = (to_texture && (buf.is_imported() || buf.is_mirror()))
                .then(|| unsafe { std::slice::from_raw_parts(buf.contents().add(base as usize), need as usize) }.to_vec());
            cmds.push(BlitCmd::Compressed(Box::new(CompressedCopy {
                buf: buf.clone(),
                taken,
                offset: base,
                bytes_per_row: row,
                tex: tex.clone(),
                slice,
                level: level as u32,
                region,
                to_texture,
            })));
        }
        return Ok(true);
    }
    for z in 0..size[2].max(1) {
        let base = offset + z as u64 * bytes_per_image;
        let (tslice, tz) = if is3d { (0, origin[2] + z) } else { (slice as u32 + z, 0) };
        let at = [origin[0], origin[1], tz];
        let extent = [size[0], size[1], 1];
        match rows_texture(&buf, format, size[0], size[1], base, bytes_per_row) {
            Ok(rows) => cmds.push(if to_texture {
                BlitCmd::CopyTexture(rows, 0, 0, [0, 0, 0], extent, tex.clone(), tslice, level as u32, at)
            } else {
                BlitCmd::CopyTexture(tex.clone(), tslice, level as u32, at, extent, rows, 0, 0, [0, 0, 0])
            }),
            // The a6xx takes linear images only with rows 64-byte aligned (128 for 8-byte texels, 256 for 16) at an
            // aligned offset; Metal takes any bytesPerRow. Such a copy goes through a staging buffer with aligned rows,
            // its rows copied one at a time between the two buffers. Refused before, it failed the command buffer, and
            // whatever Core Animation drew from the texture was missing (small text and blur levels, WindowServer).
            Err(direct) => {
                let align = match bpp {
                    8 => 128,
                    16 => 256,
                    _ => 64,
                };
                let row = bpp * size[0] as u64;
                let pitch = row.div_ceil(align) * align;
                let staging = buf.device().new_buffer(pitch * size[1].max(1) as u64)?;
                let srows = rows_texture(&staging, format, size[0], size[1], 0, pitch)
                    .map_err(|e| -> Error { format!("{direct}; through a staging buffer: {e}").into() })?;
                static TOLD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    note(&format!(
                        "buffer-texture copy {}x{} format {format}, {bytes_per_row} bytes a row at {base}: through a staging buffer ({pitch} a row)",
                        size[0], size[1]
                    ));
                }
                if to_texture {
                    for y in 0..size[1] as u64 {
                        cmds.push(BlitCmd::CopyBuffer(buf.clone(), base + y * bytes_per_row, staging.clone(), y * pitch, row));
                    }
                    cmds.push(BlitCmd::CopyTexture(srows, 0, 0, [0, 0, 0], extent, tex.clone(), tslice, level as u32, at));
                } else {
                    cmds.push(BlitCmd::CopyTexture(tex.clone(), tslice, level as u32, at, extent, srows, 0, 0, [0, 0, 0]));
                    for y in 0..size[1] as u64 {
                        cmds.push(BlitCmd::CopyBuffer(staging.clone(), y * pitch, buf.clone(), base + y * bytes_per_row, row));
                    }
                }
            }
        }
    }
    Ok(true)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_buffer_to_texture(
    e: *mut NmbEncoder,
    b: *mut NmbBuffer,
    offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    size: *const u64,
    t: *mut NmbTexture,
    slice: u64,
    level: u64,
    origin: *const u64,
) -> bool {
    entry(false, || buffer_texture_copy(e, b, offset, bytes_per_row, bytes_per_image, size, t, slice, level, origin, true))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_texture_to_buffer(
    e: *mut NmbEncoder,
    t: *mut NmbTexture,
    slice: u64,
    level: u64,
    origin: *const u64,
    size: *const u64,
    b: *mut NmbBuffer,
    offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
) -> bool {
    entry(false, || buffer_texture_copy(e, b, offset, bytes_per_row, bytes_per_image, size, t, slice, level, origin, false))
}

/// MTLBlitOption 0 (none) is the plain copy; depth/stencil plane selection and PVRTC rows are not supported yet.
#[no_mangle]
pub unsafe extern "C" fn nmb_blit_buffer_to_texture_options(
    e: *mut NmbEncoder,
    b: *mut NmbBuffer,
    offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    size: *const u64,
    t: *mut NmbTexture,
    slice: u64,
    level: u64,
    origin: *const u64,
    options: u64,
) -> bool {
    if options != 0 {
        return entry(false, || Err(format!("blit options {options:#x} are not supported yet").into()));
    }
    unsafe { nmb_blit_buffer_to_texture(e, b, offset, bytes_per_row, bytes_per_image, size, t, slice, level, origin) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_texture_to_buffer_options(
    e: *mut NmbEncoder,
    t: *mut NmbTexture,
    slice: u64,
    level: u64,
    origin: *const u64,
    size: *const u64,
    b: *mut NmbBuffer,
    offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    options: u64,
) -> bool {
    if options != 0 {
        return entry(false, || Err(format!("blit options {options:#x} are not supported yet").into()));
    }
    unsafe { nmb_blit_texture_to_buffer(e, t, slice, level, origin, size, b, offset, bytes_per_row, bytes_per_image) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_blit_generate_mipmaps(e: *mut NmbEncoder, t: *mut NmbTexture) -> bool {
    entry_split(false, || {
        let tex = unsafe { obj(t, "texture") }?.tex.clone();
        blit_cmds(e)?.push(BlitCmd::Mipmaps(tex));
        Ok(true)
    })
}

// ---- textures and buffers: views, linear textures, purgeability, aliasing, addresses

fn texture_type_of(kind: u64) -> Result<TextureType> {
    Ok(match kind {
        0 | 2 => TextureType::D2,
        1 | 3 => TextureType::D2Array,
        4 => TextureType::D2Multisample,
        5 => TextureType::Cube,
        6 => TextureType::CubeArray,
        7 => TextureType::D3,
        8 => TextureType::D2MultisampleArray,
        t => return Err(format!("texture type {t} is not supported yet").into()),
    })
}

fn view(t: *mut NmbTexture, format: u64, kind: u64, levels: *const u64, slices: *const u64, whole: bool, swizzle: u64) -> Result<*mut NmbTexture> {
    let tex = &unsafe { obj(t, "texture") }?.tex;
    let d = tex.descriptor();
    let pair = |p: *const u64| -> Result<[u32; 2]> {
        let s = unsafe { std::slice::from_raw_parts(p.as_ref().ok_or("a view's range is null")?, 2) };
        Ok([s[0] as u32, s[1] as u32])
    };
    let (levels, slices) = if whole {
        ([0, d.mipmap_level_count.max(1)], [0, d.array_length.max(1)])
    } else {
        (pair(levels)?, pair(slices)?)
    };
    let v = tex.new_view(format as u32, texture_type_of(kind)?, levels, slices, swizzle_of(swizzle))?;
    Ok(boxed(NmbTexture { tex: v }))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new_view(
    t: *mut NmbTexture,
    format: u64,
    kind: u64,
    levels: *const u64,
    slices: *const u64,
    whole: bool,
) -> *mut NmbTexture {
    entry(std::ptr::null_mut(), || view(t, format, kind, levels, slices, whole, 0))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new_view_swizzle(
    t: *mut NmbTexture,
    format: u64,
    kind: u64,
    levels: *const u64,
    slices: *const u64,
    swizzle: u64,
) -> *mut NmbTexture {
    entry(std::ptr::null_mut(), || view(t, format, kind, levels, slices, false, swizzle))
}

/// A linear texture over a buffer (2D: one image, so bytes_per_image is not needed).
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_new_linear(
    b: *mut NmbBuffer,
    desc: *const NmbTextureDescriptor,
    offset: u64,
    bytes_per_row: u64,
    _bytes_per_image: u64,
) -> *mut NmbTexture {
    unsafe { nmb_texture_new_on_buffer(b, desc, offset, bytes_per_row, false) }
}

/// Never discarded: every answer is NonVolatile (2), the state before as Metal answers.
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_set_purgeable_state(_t: *const NmbTexture, _state: u64) -> u64 {
    2
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_set_purgeable_state(_b: *const NmbBuffer, _state: u64) -> u64 {
    2
}

/// makeAliasable: heap resources never share memory here (nmb_heap_new_*), so it is recorded and changes nothing.
/// 399: buffers only, and until their release. Textures were in this list too, by address, and nothing was ever taken out: each
/// later texture that got the address of an aliasable one was aliasable from birth (isAliasable tells the client its contents may be
/// gone), and was parked instead of reused when released. The longer and busier a process, the more of them, until it ended.
static ALIASABLE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn mark_aliasable(p: usize) -> bool {
    let mut a = ALIASABLE.lock().unwrap_or_else(|e| e.into_inner());
    if !a.contains(&p) {
        a.push(p);
    }
    true
}

fn is_aliasable(p: usize) -> bool {
    ALIASABLE.lock().unwrap_or_else(|e| e.into_inner()).contains(&p)
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_make_aliasable(t: *const NmbTexture) -> bool {
    unsafe { t.as_ref() }.is_some_and(|t| {
        t.tex.set_aliasable(true);
        true
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_texture_is_aliasable(t: *const NmbTexture) -> bool {
    unsafe { t.as_ref() }.is_some_and(|t| t.tex.aliasable())
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_make_aliasable(b: *const NmbBuffer) -> bool {
    unsafe { b.as_ref() }.is_some_and(|b| mark_aliasable(b.buf.contents() as usize))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_is_aliasable(b: *const NmbBuffer) -> bool {
    unsafe { b.as_ref() }.is_some_and(|b| is_aliasable(b.buf.contents() as usize))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_buffer_gpu_address(b: *const NmbBuffer) -> u64 {
    unsafe { b.as_ref() }.map_or(0, |b| if crate::flags::ARGBUF { crate::argbuf::buffer_address(&b.buf) } else { b.buf.gpu_address() })
}

/// 406: `gpuResourceID` of a texture and of a sampler, and one function's arguments (for its argument encoders): tools/m5/relish_argbuf.m
#[no_mangle]
pub unsafe extern "C" fn nmb_texture_resource_id(t: *const NmbTexture) -> u64 {
    unsafe { t.as_ref() }.map_or(0, |t| crate::argbuf::texture_id(&t.tex))
}
#[no_mangle]
pub unsafe extern "C" fn nmb_sampler_resource_id(s: *const NmbSampler) -> u64 {
    unsafe { s.as_ref() }.map_or(0, |s| crate::argbuf::sampler_id(&s.smp))
}
#[no_mangle]
pub unsafe extern "C" fn nmb_function_reflection(f: *const NmbFunction) -> *mut NmbReflection {
    entry(std::ptr::null_mut(), || reflection(format!("{{\"bindings\":{}}}", crate::reflect(&unsafe { obj(f, "function") }?.desc)?)))
}

/// Not counted yet.
#[no_mangle]
pub unsafe extern "C" fn nmb_device_current_allocated_size(_d: *const NmbDevice) -> u64 {
    0
}

// ---- render and compute commands relish-metal does not do yet, and the ones that change nothing

/// Metal draws lines one pixel wide; the a6xx does too.
#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_line_width(_e: *mut NmbEncoder, _width: f32) -> bool {
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_visibility_mode(e: *mut NmbEncoder, mode: u64, offset: u64) -> bool {
    entry_split(false, || {
        if mode == 0 || VIS_N.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return Ok(true);
        }
        let v = VIS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, b, area)) = v.iter().find(|x| x.0 == e as usize) {
            let (p, len) = (b.0.contents() as usize, b.0.length());
            if p != 0 && offset + 8 <= len {
                let value: u64 = if mode == 1 { 1 } else { *area };
                unsafe { std::ptr::write_unaligned((p + offset as usize) as *mut u64, value) };
                cpu_clean(p + offset as usize, 8);
            }
            static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                note("visibility results (occlusion queries) answered as visible: every draw is counted as passing");
            }
        }
        Ok(true)
    })
}

/// MTLDepthClipMode: 0 clip, 1 clamp
#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_depth_clip_mode(e: *mut NmbEncoder, mode: u64) -> bool {
    entry_split(false, || {
        render_cmds(e)?.push(RenderCmd::DepthClamp(mode == 1));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_threadgroup_memory_length(_e: *mut NmbEncoder, length: u64, _offset: u64, _index: u32) -> bool {
    entry(false, || if length == 0 { Ok(true) } else { Err("tile shading (threadgroup memory in a render pass) is not supported yet".into()) })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_tile_pipeline_new(_d: *mut NmbDevice, _desc: *const c_void, _options: *const c_void) -> *mut NmbRenderPipeline {
    entry(std::ptr::null_mut(), || Err("tile pipelines are not supported yet".into()))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_tile_size(_e: *mut NmbEncoder, _size: *mut u64) -> bool {
    entry(false, || Err("tile shading is not supported yet".into()))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_dispatch_threads_per_tile(_e: *mut NmbEncoder, _threads: *const u64) -> bool {
    entry(false, || Err("tile shading is not supported yet".into()))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_dispatch_threads_per_tile_in_region(_e: *mut NmbEncoder, _threads: *const u64, _region: *const u64) -> bool {
    entry(false, || Err("tile shading is not supported yet".into()))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_tessellation_factor_buffer(e: *mut NmbEncoder, b: *mut NmbBuffer, offset: u64, stride: u64) -> bool {
    entry_split(false, || {
        tessellation()?;
        render_cmds(e)?.push(RenderCmd::TessFactors(unsafe { b.as_ref() }.map(|b| (b.buf.clone(), offset, stride))));
        Ok(true)
    })
}

fn tessellation() -> Result<()> {
    if crate::flags::TESS { Ok(()) } else { Err("tessellation is not supported yet".into()) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_render_set_tessellation_factor_scale(e: *mut NmbEncoder, scale: f32) -> bool {
    entry_split(false, || {
        tessellation()?;
        render_cmds(e)?.push(RenderCmd::TessScale(scale));
        Ok(true)
    })
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn nmb_render_draw_patches(
    e: *mut NmbEncoder,
    control_points: u32,
    patch_start: u32,
    patch_count: u32,
    patch_index: *mut NmbBuffer,
    patch_index_offset: u64,
    control_point_index: *mut NmbBuffer,
    control_point_index_offset: u64,
    instances: u32,
    base_instance: u32,
    indirect: *mut NmbBuffer,
    indirect_offset: u64,
) -> bool {
    entry_split(false, || {
        tessellation()?;
        let part = |b: *mut NmbBuffer, at: u64| unsafe { b.as_ref() }.map(|b| (b.buf.clone(), at));
        let p = crate::render::PatchDraw {
            control_points,
            start: patch_start,
            count: patch_count,
            instances,
            base_instance,
            patch_indices: part(patch_index, patch_index_offset),
            point_indices: part(control_point_index, control_point_index_offset),
            indirect: part(indirect, indirect_offset),
        };
        bind_arguments(e)?;
        render_cmds(e)?.push(RenderCmd::Patches(Box::new(p)));
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_compute_dispatch_indirect(e: *mut NmbEncoder, b: *mut NmbBuffer, offset: u64, per_group: *const u64) -> bool {
    entry_split(false, || {
        if !crate::flags::INDIRECT {
            return Err("indirect compute dispatch is not supported yet".into());
        }
        let (args, per) = (unsafe { obj(b, "indirect buffer") }?.buf.clone(), three(per_group)?);
        bind_arguments(e)?;
        compute_cmds(e)?.push(ComputeCmd::DispatchIndirect(args, offset, per));
        Ok(true)
    })
}

// ---- the stock bridge's statistics, probes and Turnip hooks: nothing behind them here

#[no_mangle]
pub unsafe extern "C" fn nmb_device_work_stats(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_shader_cache_detail(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_texture_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_flow_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_fast_path_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_pass_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_memory_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_memory_kinds(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_pipeline_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_purge_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_ycbcr_surface_counts(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_runtime_metrics(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_runtime_memory(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_shader_cache_stats(_d: *const NmbDevice, _out: *mut c_void) -> bool {
    false
}


#[no_mangle]
pub unsafe extern "C" fn nmb_device_runtime_metrics_v3(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_phase1_report(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_phase1_pf_report(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_phase1_pf_exec_report(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_phase1_ic3_detail(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_phase1_m47_stats(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_phase1_im_report(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_phase1_im_top16(_d: *const NmbDevice, _out: *mut u64, _capacity: u32, written: *mut u32) -> bool {
    if let Some(w) = unsafe { written.as_mut() } {
        *w = 0;
    }
    false
}


#[no_mangle]
pub unsafe extern "C" fn nmb_system_cache_counts(_out: *mut u64) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_system_cache_read(_relative: *const c_char, _limit: u64, length: *mut usize) -> *mut u8 {
    if let Some(l) = unsafe { length.as_mut() } {
        *l = 0;
    }
    std::ptr::null_mut()
}

#[no_mangle]
pub unsafe extern "C" fn nmb_system_cache_verdict(_accepted: bool, _bytes: u64) {}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_clear_compiled_pipeline_states(_d: *const NmbDevice) -> u64 {
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_stage_ring_read(from: u64, _out: *mut c_void, _max: usize, next: *mut u64) -> usize {
    if let Some(n) = unsafe { next.as_mut() } {
        *n = from;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_release_kept_memory(_d: *const NmbDevice) -> usize {
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_purge(_d: *const NmbDevice, _cause: u32, _idle_ms: u64) -> u64 {
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_purge_age_ms() -> u64 {
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_allocation_sites(_out: *mut u64, _max: usize) -> usize {
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_no_copy_remaps(_out: *mut u64) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_diagnostic_id(_c: *const NmbCommandBuffer) -> u64 {
    0
}

#[no_mangle]
pub unsafe extern "C" fn nmb_gpu_diagnostic_hook(_hook: *const c_void) {}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_cpu_prof(_c: *const NmbCommandBuffer, _out: *mut u64) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_command_buffer_set_obs5_context(_c: *const NmbCommandBuffer, _scene: u32, _frame: u32) {}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_set_phase1_turnip_hooks(_d: *const NmbDevice, _tag: *const c_void, _seq: *const c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_set_turnip_store_dontcare_hook(_d: *const NmbDevice, _hook: *const c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_set_turnip_surface_gen_hook(_d: *const NmbDevice, _hook: *const c_void) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_set_darwin_submit_manifest(_d: *const NmbDevice, _enabled: bool) -> bool {
    false
}

/// The stock bridge's own AIR fixtures (its self-test, the scanout converter, a function-constant probe): none here.
/// The frontend's callers treat no fixture as "skip": the scanout presenter goes to the display driver's own path.
#[no_mangle]
pub unsafe extern "C" fn nmb_fixture_air(length: *mut usize) -> *const c_void {
    if let Some(l) = unsafe { length.as_mut() } {
        *l = 0;
    }
    std::ptr::null()
}

#[no_mangle]
pub unsafe extern "C" fn nmb_scanout_convert_air(length: *mut usize) -> *const c_void {
    unsafe { nmb_fixture_air(length) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_function_constant_air(length: *mut usize) -> *const c_void {
    unsafe { nmb_fixture_air(length) }
}

// ---- heaps ---------------------------------------------------------------------------------------------------------
// MTLHeap without suballocation: each resource is its own allocation, and the heap keeps the count Metal reports. A
// placement heap's offsets are not honoured, so resources placed to alias do not share memory (Metal leaves an aliased
// resource's contents undefined until it is written, which this meets). Used size is what the heap made that is still
// alive somewhere besides the heap's own list.

const HEAP_ALIGN: u64 = 16384;

enum HeapItem {
    Buffer(Buffer, u64),
    Texture(Texture, u64),
}

pub struct NmbHeap {
    dev: Device,
    size: u64,
    /// MTLPurgeableState: 2 nonvolatile, 3 volatile, 4 empty
    purgeable: std::sync::atomic::AtomicU64,
    /// MTLHeapType (0 automatic, 1 placement, 2 sparse)
    ty: u64,
    /// 389: under a lock of the heap's own instead of the driver's. Core Animation makes ~20 heap textures a frame on the
    /// thread that draws; each waited for the replay thread to lend it the driver lock (0.5-1.0 s per 10 s).
    lists: Mutex<Locked<HeapLists>>,
}

#[derive(Default)]
struct HeapLists {
    items: Vec<HeapItem>,
    /// Placement heaps: the texture made at each offset (its descriptor key, its size). Another texture asked for at the
    /// same offset with the same descriptor is the same memory on Apple's GPUs, so it gets the same texture, contents
    /// and all; one that overlaps it with another descriptor ends the old one's place (2026-12-13).
    placed: Vec<(u64, u64, HeapKey, Texture)>,
    /// Aliasable heap textures the client released (nmb_heap_cache_aliasable_texture), with their key and offset: a new
    /// texture of the same descriptor at the same place gets one back, contents and all, as the stock bridge does.
    parked: Vec<(HeapKey, u64, Texture)>,
    /// every texture this heap made: its key and offset (what parking needs)
    made: HashMap<u64, (HeapKey, u64)>,
}

type HeapKey = [u64; 10];
fn heap_key(d: &NmbTextureDescriptor) -> HeapKey {
    [d.ty, d.format, d.width, d.height, d.depth, d.levels, d.samples, d.array_length, d.usage, d.swizzle]
}

impl NmbHeap {
    fn lists(&self) -> MutexGuard<'_, Locked<HeapLists>> {
        self.lists.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn used(&self) -> u64 {
        self.lists().0.used()
    }
}

impl HeapLists {
    /// Keeps an allocation for the heap's accounting. The ones the client has released (only the heap still holds
    /// them) are let go first: kept until the next used() they piled up, Core Animation's transient textures at ~75 a
    /// second, until the GPU's memory ran out and freedreno crashed (WindowServer, 2026-12-11: 3806 live textures and
    /// 2.7 of the kernel's 3 GB GPU pool after 2 minutes).
    fn keep(&mut self, item: HeapItem) {
        self.used();
        self.items.push(item);
    }

    /// Textures only: called without the driver lock (389). A buffer the client released stays until buffers_let_go.
    fn used(&mut self) -> u64 {
        let mut total = 0;
        let mut i = 0;
        while i < self.items.len() {
            let gone = match &self.items[i] {
                HeapItem::Buffer(..) => false,
                HeapItem::Texture(t, _) => {
                    // the heap's own references (items, and placed/parked) do not keep an allocation in use
                    let ours = 1
                        + self.placed.iter().filter(|e| e.3.id() == t.id()).count()
                        + self.parked.iter().filter(|e| e.2.id() == t.id()).count();
                    t.holders() <= ours
                }
            };
            if gone {
                if let HeapItem::Texture(t, _) = self.items.remove(i) {
                    give_up(t);
                }
                continue;
            }
            total += match &self.items[i] {
                HeapItem::Buffer(b, n) => if b.holders() > 1 { *n } else { 0 },
                // 399: an aliasable one leaves its place free, as Metal counts it
                HeapItem::Texture(t, n) => if t.aliasable() { 0 } else { *n },
            };
            i += 1;
        }
        total
    }

    /// The buffers the client has released, under the driver lock.
    fn buffers_let_go(&mut self) {
        self.items.retain(|i| !matches!(i, HeapItem::Buffer(b, _) if b.holders() <= 1));
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// heapTextureSizeAndAlign: every level, slice and sample at the format's size, page-aligned (gallium's own layout may
/// pad rows further; this only feeds the heap's accounting and the client's own sizing)
fn heap_texture_size(d: &NmbTextureDescriptor) -> Result<[u64; 2]> {
    let desc = texture_desc(d)?;
    let bpp = unsafe { crate::ffi::rg_format_bytes(desc.pixel_format) } as u64;
    if bpp == 0 {
        return Err(format!("pixel format {} is not supported yet", desc.pixel_format).into());
    }
    let (mut w, mut h, mut z) = (desc.width as u64, desc.height as u64, desc.depth as u64);
    let (bw, bh) = crate::format_block(desc.pixel_format);
    let mut total = 0;
    for _ in 0..desc.mipmap_level_count {
        total += align_up(w.div_ceil(bw as u64) * bpp, 64) * h.div_ceil(bh as u64) * z;
        (w, h, z) = ((w / 2).max(1), (h / 2).max(1), (z / 2).max(1));
    }
    // 358: a cube's 6 faces (a cube array's 6 a cube) as layers
    total *= desc.texture_type.layers(desc.array_length).max(desc.array_length) as u64 * desc.sample_count as u64;
    Ok([align_up(total.max(1), HEAP_ALIGN), HEAP_ALIGN])
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_new(d: *mut NmbDevice, ty: u64, size: u64, _options: u64) -> *mut NmbHeap {
    entry(std::ptr::null_mut(), || {
        let dev = unsafe { obj(d, "device") }?.dev.clone();
        Ok(boxed(NmbHeap {
            dev,
            size,
            purgeable: std::sync::atomic::AtomicU64::new(2),
            ty,
            lists: Mutex::new(Locked(HeapLists::default())),
        }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_release(h: *mut NmbHeap) {
    unsafe { release(h) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_size(h: *const NmbHeap) -> u64 {
    entry_unlocked(0, || Ok(unsafe { obj(h, "heap") }?.size))
}

/// 350: an encoder entry of the recording (encoder creation, its commands, its end, the commit): with the replay
/// thread on (replay_thread_on: the processes in /var/local/relish-nmb-replay-thread-for), without the driver lock.
/// They touch only the encoder and its command buffer (the encode thread's own: the frontend calls them from it, in
/// order) and clone the objects the commands name (atomic counts since 350); the frontend keeps each named object
/// alive until the command buffer completes, so no clone dropped here is the last. Everything that replays them runs
/// on the replay thread under the lock. /var/local/relish-nmb-recording-locked: under the lock (a test; read once).
fn entry_split<T, F: FnOnce() -> Result<T>>(fail: T, f: F) -> T {
    static LOCKED: OnceLock<bool> = OnceLock::new();
    if !replay_thread_on() || *LOCKED.get_or_init(|| std::path::Path::new("/var/local/relish-nmb-recording-locked").exists()) {
        return entry(fail, f);
    }
    let out = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            note_refusal(&e.to_string());
            set_error(e.to_string());
            fail
        }
        Err(p) => {
            let what = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
            note(&format!("relish-metal panicked in a recording entry: {}", what.unwrap_or_default()));
            fail
        }
    };
    run_later();
    out
}

/// 336: an entry that touches nothing the driver lock guards (a heap's fixed size, its purgeable state, a texture
/// size computation): no lock, so it does not wait behind a replay. Core Animation's heap queries waited up to 66 ms for
/// the lock while another thread's encoder end held it (slow entry nmb_heap_size / nmb_heap_set_purgeable_state beside
/// nmb_encoder_end, pool335.txt). /var/local/relish-nmb-heap-queries-locked: as before.
fn entry_unlocked<T, F: FnOnce() -> Result<T>>(fail: T, f: F) -> T {
    static LOCKED: OnceLock<bool> = OnceLock::new();
    if *LOCKED.get_or_init(|| std::path::Path::new("/var/local/relish-nmb-heap-queries-locked").exists()) {
        return entry(fail, f);
    }
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            note_refusal(&e.to_string());
            set_error(e.to_string());
            fail
        }
        Err(_) => {
            note("relish-metal panicked in an unlocked entry");
            fail
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_used_size(h: *const NmbHeap) -> u64 {
    entry_unlocked(0, || Ok(unsafe { obj(h, "heap") }?.used()))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_allocated_size(h: *const NmbHeap) -> u64 {
    entry_unlocked(0, || Ok(unsafe { obj(h, "heap") }?.size))
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_max_available_size(h: *const NmbHeap, alignment: u64) -> u64 {
    entry_unlocked(0, || {
        let h = unsafe { obj(h, "heap") }?;
        let free = h.size.saturating_sub(h.used());
        Ok(if alignment > 1 { free / alignment * alignment } else { free })
    })
}

/// Answers the previous state; the memory is never discarded (so never Empty).
#[no_mangle]
pub unsafe extern "C" fn nmb_heap_set_purgeable_state(h: *const NmbHeap, state: u64) -> u64 {
    entry_unlocked(0, || {
        let h = unsafe { obj(h, "heap") }?;
        use std::sync::atomic::Ordering::Relaxed;
        Ok(if state == 2 || state == 3 { h.purgeable.swap(state, Relaxed) } else { h.purgeable.load(Relaxed) })
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_new_buffer(h: *const NmbHeap, length: u64, _options: u64, _offset: u64) -> *mut NmbBuffer {
    entry(std::ptr::null_mut(), || {
        let h = unsafe { obj(h, "heap") }?;
        let buf = h.dev.new_buffer(length)?;
        let mut lists = h.lists();
        lists.0.buffers_let_go();
        lists.0.keep(HeapItem::Buffer(buf.clone(), align_up(length.max(1), 256)));
        Ok(boxed(NmbBuffer { buf, dealloc: None }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_new_texture(
    h: *const NmbHeap,
    d: *const NmbTextureDescriptor,
    offset: u64,
    alias_reused: *mut bool,
) -> *mut NmbTexture {
    if let Some(r) = unsafe { alias_reused.as_mut() } {
        *r = false;
    }
    // 355: the gallium resource is made without the driver lock (its BO is a kernel BoAlloc when the BO cache has none,
    // ~300 us). 389: and the rest too: the heap's lists and the texture pool have locks of their own, a texture in
    // relish is a counted object over the resource, and what ends here is left to a holder of the driver lock (give_up).
    let got = entry_unlocked(std::ptr::null_mut(), || {
        let h = unsafe { obj(h, "heap") }?;
        let raw = unsafe { obj(d, "descriptor") }?;
        let key = heap_key(raw);
        // /var/local/relish-nmb-no-heap-alias: every heap texture new and empty, as before (a diagnostic)
        let alias = !runtime_flag("no-heap-alias");
        if alias {
            let mut lists = h.lists();
            let lists = &mut lists.0;
            // an aliasable texture parked at this place with this descriptor
            if let Some(i) = lists.parked.iter().position(|e| e.0 == key && e.1 == offset) {
                let tex = lists.parked.remove(i).2;
                // 399: a new texture to the client: not aliasable until it says so again
                tex.set_aliasable(false);
                if let Some(r) = unsafe { alias_reused.as_mut() } {
                    *r = true;
                }
                if debug() {
                    dlog!("heap texture {:#x}: format {} {}x{} at {offset:#x}: parked one again", tex.id(), raw.format, raw.width, raw.height);
                }
                return Ok(boxed(NmbTexture { tex }));
            }
            // a placement heap's texture at this offset with this descriptor: the same memory
            if h.ty == 1 && offset != u64::MAX {
                if let Some(tex) = lists.placed.iter().find(|e| e.0 == offset && e.2 == key).map(|e| e.3.clone()) {
                    if let Some(r) = unsafe { alias_reused.as_mut() } {
                        *r = true;
                    }
                    if debug() {
                        dlog!("heap texture {:#x}: format {} {}x{} at {offset:#x}: the placement's texture again", tex.id(), raw.format, raw.width, raw.height);
                    }
                    return Ok(boxed(NmbTexture { tex }));
                }
            }
        }
        let desc = texture_desc(raw)?;
        // one with a swizzle is always new: setting it on a pooled one would end sampler views, the context's
        let pooled = if swizzle_of(raw.swizzle).is_some() { None } else { h.dev.texture_pool_take(&desc)? };
        let rt = match pooled {
            Some(rt) => rt,
            None => unsafe { crate::create_raw_texture(h.dev.raw_device(), &desc) },
        };
        let tex = swizzled(h.dev.texture_from_raw(&desc, rt)?, raw);
        heap_texture_keep(h, raw, offset, tex)
    });
    end_textures_soon();
    got
}

/// a new heap texture: its placement, what the heap made and keeps (nmb_heap_new_texture)
fn heap_texture_keep(h: &NmbHeap, raw: &NmbTextureDescriptor, offset: u64, tex: Texture) -> Result<*mut NmbTexture> {
    let size = heap_texture_size(raw)?[0];
    let key = heap_key(raw);
    if debug() {
        dlog!("heap texture {:#x}: format {} {}x{} heap type {} offset {offset:#x}", tex.id(), raw.format, raw.width, raw.height, h.ty);
    }
    let mut lists = h.lists();
    let lists = &mut lists.0;
    if !runtime_flag("no-heap-alias") && h.ty == 1 && offset != u64::MAX {
        // a new texture over [offset, offset + size) ends the places it overlaps
        let mut i = 0;
        while i < lists.placed.len() {
            let e = &lists.placed[i];
            if e.0 + e.1 <= offset || offset + size <= e.0 {
                i += 1;
            } else {
                give_up(lists.placed.remove(i).3);
            }
        }
        lists.placed.push((offset, size, key, tex.clone()));
    }
    if lists.made.len() > 4096 {
        lists.made.clear();
    }
    lists.made.insert(tex.id(), (key, offset));
    lists.keep(HeapItem::Texture(tex.clone(), size));
    Ok(boxed(NmbTexture { tex }))
}

/// An aliasable heap texture the client released, parked: a new texture of the same descriptor at the same place gets
/// it back with its contents (the stock bridge keeps the image the same way). Core Animation re-creates its transient
/// layer textures (the behind-window blur among them) every frame and finds them filled; each one new and empty left
/// window backgrounds unblurred and see-through (2026-12-13). At most 64 parked a heap; the oldest go first.
/// 399: and at most 128 MB: an animation asks for another size every frame, and 64 of Liquid Glass's full-width textures are
/// up to 1.9 GB (backboardd held 3.3 GB of buffers 17 s after a respring, 2026-12-28).
#[no_mangle]
pub unsafe extern "C" fn nmb_heap_cache_aliasable_texture(h: *const NmbHeap, t: *const NmbTexture, evicted: *mut u64) -> bool {
    if let Some(e) = unsafe { evicted.as_mut() } {
        *e = 0;
    }
    entry_unlocked(false, || {
        if runtime_flag("no-heap-alias") {
            return Ok(false);
        }
        let h = unsafe { obj(h, "heap") }?;
        let t = unsafe { obj(t, "texture") }?;
        let mut lists = h.lists();
        let lists = &mut lists.0;
        let Some(&(key, offset)) = lists.made.get(&t.tex.id()) else { return Ok(false) };
        let mut out = 0;
        let mut bytes = t.tex.bytes() + lists.parked.iter().map(|e| e.2.bytes()).sum::<u64>();
        while !lists.parked.is_empty() && (lists.parked.len() >= 64 || bytes > 128 << 20) {
            let old = lists.parked.remove(0).2;
            bytes -= old.bytes();
            give_up(old);
            out += 1;
        }
        lists.parked.push((key, offset, t.tex.clone()));
        if let Some(e) = unsafe { evicted.as_mut() } {
            *e = out;
        }
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_alias_texture_stats(out: *mut u64) -> bool {
    if !out.is_null() {
        unsafe { std::ptr::write_bytes(out, 0, 3) };
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_heap_texture_size_and_align(
    _d: *const NmbDevice,
    desc: *const NmbTextureDescriptor,
    out: *mut u64,
) -> bool {
    entry_unlocked(false, || {
        let sa = heap_texture_size(unsafe { obj(desc, "descriptor") }?)?;
        unsafe { std::ptr::copy_nonoverlapping(sa.as_ptr(), out, 2) };
        Ok(true)
    })
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_texture_size_and_align(_h: *const NmbHeap, desc: *const NmbTextureDescriptor, out: *mut u64) -> bool {
    unsafe { nmb_device_heap_texture_size_and_align(std::ptr::null(), desc, out) }
}

#[no_mangle]
pub unsafe extern "C" fn nmb_device_heap_buffer_size_and_align(_d: *const NmbDevice, length: u64, _options: u64, out: *mut u64) -> bool {
    if out.is_null() {
        return false;
    }
    unsafe { std::ptr::copy_nonoverlapping([align_up(length.max(1), 256), 256].as_ptr(), out, 2) };
    true
}

/// Holds keep a heap's memory resident; it always is.
#[no_mangle]
pub unsafe extern "C" fn nmb_heap_hold(_h: *const NmbHeap) -> bool {
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_heap_unhold(_h: *const NmbHeap) {}

// ---- shader cache layers ----------------------------------------------------------------------------------------
// relish-metal keeps no shader cache on disk yet (pipelines compile per process), so the system layer the frontend
// offers is declined quietly: no layer, a reason in nmb_last_error, no note (every client asks at device open).

#[no_mangle]
pub unsafe extern "C" fn nmb_system_cache_open(root: *const c_char, _owners: *const u32, _count: usize) -> bool {
    if root.is_null() {
        return true; // "none": nothing to open
    }
    set_error("relish-metal keeps no shader cache layer yet");
    false
}

#[no_mangle]
pub unsafe extern "C" fn nmb_cache_readable_by_all(_on: bool) {}

include!("nmb_stubs.rs");

// ---- capture: one draw, everything it used, for relish-replay (tools/m5/relish_replay.m) ------------------------
//
// With debug on, every render pipeline and sampler made is described (JSON, by its address). With
// /var/local/relish-nmb-capture present, the first draw (up to 3 a process) whose pipeline's fragment function name
// contains the file's text (empty: "Xghc") is captured: its pipeline, every binding current at the draw (buffer and
// texture contents read once the GPU is done with the command buffer), viewport, scissor, raster state, blend color,
// the draw, and its render target's format and size, to /tmp/relish-capture-N/capture.json and its .bin files. The
// library comes from /tmp/relish-lib-HASH.metallib (/var/local/relish-nmb-dump-libs on when it was loaded).

static CAP_PIPES: Mutex<Option<HashMap<u64, (String, String)>>> = Mutex::new(None);
static CAP_SAMPLERS: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);
static CAPTURES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn jstr(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A number JSON can hold (an infinity or NaN as the largest float, 0).
fn jnum(v: f64) -> String {
    if v.is_nan() {
        "0".into()
    } else if v.is_infinite() {
        if v > 0.0 { "3.4e38".into() } else { "-3.4e38".into() }
    } else {
        format!("{v}")
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn constants_json(desc: &FunctionDescriptor) -> String {
    let mut out = Vec::new();
    for (i, v) in &desc.constants.by_index {
        out.push(format!("{{\"index\":{i},\"type\":{},\"hex\":\"{}\"}}", v.ty, hex(&v.bytes)));
    }
    for (n, v) in &desc.constants.by_name {
        out.push(format!("{{\"name\":{},\"type\":{},\"hex\":\"{}\"}}", jstr(n), v.ty, hex(&v.bytes)));
    }
    format!("[{}]", out.join(","))
}

/// Linked functions (MTLLinkedFunctions) for a capture: each one's library file, its name, its specializedName and its
/// constants, so relish-replay links the same functions (the custom_fn pipelines could not be replayed, 2026-12-13).
fn linked_json(p: *const *mut NmbFunction, count: u64, private: bool) -> Vec<String> {
    let mut out = Vec::new();
    for i in 0..count {
        let Some(f) = (unsafe { p.add(i as usize).as_ref() }).and_then(|f| unsafe { f.as_ref() }) else { continue };
        let lib = if f.lib.tag != 0 { jstr(&format!("relish-lib-{:016x}.metallib", f.lib.tag)) } else { "null".into() };
        out.push(format!(
            "{{\"library\":{lib},\"function\":{},\"specialized_name\":{},\"constants\":{},\"private\":{private}}}",
            jstr(&f.name),
            f.alias.as_deref().map_or("null".into(), jstr),
            constants_json(&f.desc)
        ));
    }
    out
}

/// A render pipeline's description for a capture (debug on).
fn capture_note_pipeline(id: u64, n: &NmbRenderPipelineDescriptor, vf: &NmbFunction, ff: Option<&NmbFunction>) {
    let lib = |f: &NmbFunction| if f.lib.tag != 0 { jstr(&format!("relish-lib-{:016x}.metallib", f.lib.tag)) } else { "null".into() };
    let mut colors = Vec::new();
    for (i, c) in n.colors.iter().enumerate() {
        if c.format != 0 {
            colors.push(format!(
                "{{\"index\":{i},\"format\":{},\"write_mask\":{},\"blending\":{},\"src_rgb\":{},\"dst_rgb\":{},\"rgb_op\":{},\"src_a\":{},\"dst_a\":{},\"a_op\":{}}}",
                c.format, c.write_mask, c.blending, c.source_rgb, c.destination_rgb, c.rgb_operation, c.source_alpha,
                c.destination_alpha, c.alpha_operation
            ));
        }
    }
    let mut attrs = Vec::new();
    let mut layouts = Vec::new();
    if n.vertex_inputs != 0 {
        let mut used = [false; 31];
        for (i, a) in n.attributes.iter().enumerate() {
            if a.format != 0 {
                attrs.push(format!("{{\"index\":{i},\"format\":{},\"offset\":{},\"buffer\":{}}}", a.format, a.offset, a.buffer));
                if let Some(u) = used.get_mut(a.buffer as usize) {
                    *u = true;
                }
            }
        }
        for (i, l) in n.layouts.iter().enumerate() {
            if used[i] {
                layouts.push(format!(
                    "{{\"index\":{i},\"stride\":{},\"step_function\":{},\"step_rate\":{}}}",
                    l.stride, l.step_function, l.step_rate.max(1)
                ));
            }
        }
    }
    let fname = ff.map_or(String::new(), |f| f.name.clone());
    let json = format!(
        "{{\"library\":{},\"vertex\":{},\"vertex_constants\":{},\"fragment_library\":{},\"fragment\":{},\"fragment_constants\":{},\"colors\":[{}],\"depth_format\":{},\"stencil_format\":{},\"samples\":{},\"topology\":{},\"vertex_inputs\":{},\"attributes\":[{}],\"layouts\":[{}],\"vertex_linked\":[{}],\"fragment_linked\":[{}]}}",
        lib(vf),
        jstr(&vf.name),
        constants_json(&vf.desc),
        ff.map_or("null".into(), lib),
        ff.map_or("null".into(), |f| jstr(&f.name)),
        ff.map_or("[]".into(), |f| constants_json(&f.desc)),
        colors.join(","),
        n.depth_format,
        n.stencil_format,
        n.samples.max(1),
        n.topology,
        n.vertex_inputs,
        attrs.join(","),
        layouts.join(","),
        [linked_json(n.vertex_linked, n.vertex_linked_count, false), linked_json(n.vertex_private_linked, n.vertex_private_linked_count, true)].concat().join(","),
        [linked_json(n.fragment_linked, n.fragment_linked_count, false), linked_json(n.fragment_private_linked, n.fragment_private_linked_count, true)].concat().join(",")
    );
    let alias = ff.and_then(|f| f.alias.clone()).unwrap_or_default();
    let mut m = CAP_PIPES.lock().unwrap_or_else(|e| e.into_inner());
    m.get_or_insert_with(HashMap::new).insert(id, (format!("{fname} {alias}"), json));
}

fn capture_note_sampler(id: u64, n: &NmbSamplerDescriptor) {
    let json = format!(
        "{{\"min_filter\":{},\"mag_filter\":{},\"mip_filter\":{},\"s_address\":{},\"t_address\":{},\"r_address\":{},\"border_color\":{},\"normalized\":{},\"max_anisotropy\":{},\"compare\":{},\"lod_average\":{},\"lod_min\":{},\"lod_max\":{}}}",
        n.min_filter, n.mag_filter, n.mip_filter, n.s_address, n.t_address, n.r_address, n.border_color, n.normalized,
        n.max_anisotropy, n.compare, n.lod_average, jnum(n.lod_min as f64), jnum(n.lod_max as f64)
    );
    let mut m = CAP_SAMPLERS.lock().unwrap_or_else(|e| e.into_inner());
    m.get_or_insert_with(HashMap::new).insert(id, json);
}

enum CapDraw {
    Draw(PrimitiveType, u32, u32, u32, u32),
    Indexed(PrimitiveType, u32, IndexType, Buffer, u64, u32, i32, u32),
    /// a compute dispatch: the grid, the threadgroup size, and whether the grid counts threads (not groups)
    Dispatch([u32; 3], [u32; 3], bool),
}

struct Capture {
    pipeline: String,
    label: String,
    binds: Vec<Bind>,
    viewport: Option<[f64; 6]>,
    scissor: Option<[u32; 4]>,
    raster: Option<(u32, u32, bool)>,
    blend_color: Option<[f32; 4]>,
    depth_stencil: bool,
    draw: CapDraw,
    /// the render target: format, width, height, and the pass's load action and clear color
    target: Option<(u32, u32, u32, String, [f64; 4])>,
    /// its number: /tmp/relish-capture-N
    index: usize,
    /// the encoder (index in the command buffer) holding the draw: its textures are copied just before it
    pass: usize,
    /// a dispatch's threadgroup memory lengths, by index
    threadgroup: Vec<(u32, u32)>,
    /// "pass:" captures: the whole render pass the draw is in (every attachment as it was before the pass, every draw)
    whole: Option<WholePass>,
}

/// A whole render pass for relish-replay (capture filter "pass:NAME[:N]"): its color attachments (index, texture,
/// level, slice, load action, clear color; the textures copied just before the pass) and each draw with the state
/// current at it, so the replay runs the pass as it ran, draws accumulating into the targets (2026-12-13: every single
/// draw replayed matched stock while the passes they make streaked the icons).
struct WholePass {
    attachments: Vec<(usize, Texture, u32, u32, String, [f64; 4])>,
    draws: Vec<PassDraw>,
}

struct PassDraw {
    pipeline: String,
    label: String,
    binds: Vec<Bind>,
    viewport: Option<[f64; 6]>,
    scissor: Option<[u32; 4]>,
    raster: Option<(u32, u32, bool)>,
    blend_color: Option<[f32; 4]>,
    draw: CapDraw,
}

/// Every draw of a pass (the ones whose pipeline a capture knows), each with the bindings and state current at it.
fn pass_draws(pass: &RenderPassDescriptor, cmds: &[RenderCmd], pipes: &HashMap<u64, (String, String)>) -> WholePass {
    let attachments = pass
        .colors
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.as_ref().map(|c| (i, c.texture.clone(), c.level, c.slice, format!("{:?}", c.load_action), c.clear_color)))
        .collect();
    let mut binds: HashMap<(u32, u8, u32), Bind> = HashMap::new();
    let mut cur: Option<u64> = None;
    let (mut viewport, mut scissor, mut raster, mut blend_color) = (None, None, None, None);
    let mut draws = Vec::new();
    for c in cmds {
        let draw = match c {
            RenderCmd::Bind(b) => {
                let key = match b {
                    Bind::Buffer(s, _, _, i) | Bind::Bytes(s, _, i) => (*s, 0, *i),
                    Bind::Texture(s, _, i) => (*s, 1, *i),
                    Bind::Sampler(s, _, i) => (*s, 2, *i),
                };
                binds.insert(key, clone_bind(b));
                None
            }
            RenderCmd::Pipeline(p) => {
                cur = Some(p.id());
                None
            }
            RenderCmd::Viewport(v) => {
                viewport = Some(*v);
                None
            }
            RenderCmd::Scissor(sc) => {
                scissor = Some(*sc);
                None
            }
            RenderCmd::Raster(cu, w, l) => {
                raster = Some((*cu as u32, *w as u32, *l));
                None
            }
            RenderCmd::BlendColor(b) => {
                blend_color = Some(*b);
                None
            }
            RenderCmd::Draw(p, a, b, c, d) => Some(CapDraw::Draw(*p, *a, *b, *c, *d)),
            RenderCmd::DrawIndexed(p, n, t, ib, off, inst, bv, bi) => Some(CapDraw::Indexed(*p, *n, *t, ib.clone(), *off, *inst, *bv, *bi)),
            _ => None,
        };
        let (Some(draw), Some(id)) = (draw, cur) else { continue };
        let Some((name, json)) = pipes.get(&id) else { continue };
        draws.push(PassDraw {
            pipeline: json.clone(),
            label: name.clone(),
            binds: binds.values().map(clone_bind).collect(),
            viewport,
            scissor,
            raster,
            blend_color,
            draw,
        });
    }
    WholePass { attachments, draws }
}

/// "all" capture mode: the pipelines already captured (the first draw of each distinct pipeline is taken), and the
/// bytes written so far (capturing stops past CAP_ALL_BYTES)
static CAP_SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
static CAP_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const CAP_ALL_MAX: usize = 32;
const CAP_ALL_BYTES: u64 = 512 << 20;

/// The first draw of `recorded` whose pipeline matches the capture filter, with the state current at it.
fn capture_scan(recorded: &[Recorded]) -> Option<Capture> {
    let filter = std::fs::read_to_string("/var/local/relish-nmb-capture").unwrap_or_default().trim().to_string();
    let filter = if filter.is_empty() { "Xghc".to_string() } else { filter };
    // "pass:FILTER": the whole render pass the matching draw is in (WholePass)
    let (whole, filter) = match filter.strip_prefix("pass:") {
        Some(f) => (true, f.to_string()),
        None => (false, filter),
    };
    // "all": the first draw of every distinct pipeline (Xghc once), up to CAP_ALL_MAX captures and CAP_ALL_BYTES.
    // "wide[:N]": the first draw of every distinct pipeline, target size and scissor (Xghc once), up to N captures
    // (default 128) and 1 GB: the later draws of a pipeline into other layers (the menu bar's, a lock screen's clock)
    // that "all" never reaches once a pipeline is seen (2026-12-12)
    let wide = filter == "wide" || filter.starts_with("wide:");
    let all = filter == "all" || wide;
    // a name filter: "a|b|c" (any of them) with an optional ":N" (up to N captures; default 3) (2026-12-13)
    let (names, named_max): (Vec<String>, u64) = match filter.rsplit_once(':') {
        Some((n, m)) if !wide && m.trim().parse::<u64>().is_ok() => {
            (n.split('|').map(str::to_string).collect(), m.trim().parse().unwrap_or(3))
        }
        _ => (filter.split('|').map(str::to_string).collect(), 3),
    };
    let max = if wide {
        filter.strip_prefix("wide:").and_then(|n| n.trim().parse().ok()).unwrap_or(128)
    } else if all {
        CAP_ALL_MAX
    } else {
        named_max as _
    };
    let max_bytes = if wide { 1u64 << 30 } else { CAP_ALL_BYTES };
    if CAPTURES.load(std::sync::atomic::Ordering::Relaxed) >= max
        || (all && CAP_BYTES.load(std::sync::atomic::Ordering::Relaxed) >= max_bytes)
    {
        return None;
    }
    let pipes = CAP_PIPES.lock().unwrap_or_else(|e| e.into_inner());
    let pipes = pipes.as_ref()?;
    let mut seen_names: Vec<String> = Vec::new();
    for (pass_index, r) in recorded.iter().enumerate() {
        // compute dispatches (Core Image's ci_* kernels, 2026-12-13): the first dispatch of each matching pipeline
        if let Recorded::Compute(cmds) = r {
            let mut binds: HashMap<(u32, u8, u32), Bind> = HashMap::new();
            let mut tg: Vec<(u32, u32)> = Vec::new();
            let mut cur: Option<u64> = None;
            for c in cmds {
                match c {
                    ComputeCmd::Bind(b) => {
                        let key = match b {
                            Bind::Buffer(s, _, _, i) | Bind::Bytes(s, _, i) => (*s, 0, *i),
                            Bind::Texture(s, _, i) => (*s, 1, *i),
                            Bind::Sampler(s, _, i) => (*s, 2, *i),
                        };
                        binds.insert(key, clone_bind(b));
                    }
                    ComputeCmd::Pipeline(p) => cur = Some(p.id()),
                    ComputeCmd::Threadgroup(len, i) => {
                        tg.retain(|(_, j)| j != i);
                        tg.push((*len, *i));
                    }
                    ComputeCmd::Imageblock(..) | ComputeCmd::DispatchIndirect(..) => {}
                    ComputeCmd::Dispatch(n, per, threads) => {
                        let Some(id) = cur else { continue };
                        let Some((name, json)) = pipes.get(&id) else { continue };
                        if !all && seen_names.len() < 16 && !seen_names.contains(name) {
                            seen_names.push(name.clone());
                        }
                        if !all && !names.iter().any(|f| !f.is_empty() && name.contains(f.as_str())) {
                            continue;
                        }
                        let mut seen = CAP_SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if !seen.get_or_insert_with(Default::default).insert(id ^ 0x5eed_c0de) {
                            continue;
                        }
                        drop(seen);
                        let index = CAPTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        return Some(Capture {
                            index,
                            pass: pass_index,
                            pipeline: json.clone(),
                            label: name.clone(),
                            binds: binds.values().map(clone_bind).collect(),
                            viewport: None,
                            scissor: None,
                            raster: None,
                            blend_color: None,
                            depth_stencil: false,
                            draw: CapDraw::Dispatch(*n, *per, *threads),
                            target: None,
                            threadgroup: tg.clone(),
                            whole: None,
                        });
                    }
                }
            }
            continue;
        }
        let Recorded::Render(pass, cmds) = r else { continue };
        let mut binds: HashMap<(u32, u8, u32), Bind> = HashMap::new();
        let mut cur: Option<u64> = None;
        let (mut viewport, mut scissor, mut raster, mut blend_color, mut depth_stencil) = (None, None, None, None, false);
        for c in cmds {
            let draw = match c {
                RenderCmd::Bind(b) => {
                    let key = match b {
                        Bind::Buffer(s, _, _, i) | Bind::Bytes(s, _, i) => (*s, 0, *i),
                        Bind::Texture(s, _, i) => (*s, 1, *i),
                        Bind::Sampler(s, _, i) => (*s, 2, *i),
                    };
                    binds.insert(key, clone_bind(b));
                    None
                }
                RenderCmd::Pipeline(p) => {
                    cur = Some(p.id());
                    None
                }
                RenderCmd::Viewport(v) => {
                    viewport = Some(*v);
                    None
                }
                RenderCmd::Scissor(s) => {
                    scissor = Some(*s);
                    None
                }
                RenderCmd::Raster(c, w, l) => {
                    raster = Some((*c as u32, *w as u32, *l));
                    None
                }
                RenderCmd::BlendColor(b) => {
                    blend_color = Some(*b);
                    None
                }
                RenderCmd::DepthStencil(d) => {
                    depth_stencil = d.is_some();
                    None
                }
                RenderCmd::Draw(p, a, b, c, d) => Some(CapDraw::Draw(*p, *a, *b, *c, *d)),
                RenderCmd::DrawIndexed(p, n, t, ib, off, inst, bv, bi) => {
                    Some(CapDraw::Indexed(*p, *n, *t, ib.clone(), *off, *inst, *bv, *bi))
                }
                _ => None,
            };
            let (Some(draw), Some(id)) = (draw, cur) else { continue };
            let Some((name, json)) = pipes.get(&id) else {
                if seen_names.len() < 16 {
                    let n = format!("unknown pipeline {id:#x}");
                    if !seen_names.contains(&n) {
                        seen_names.push(n);
                    }
                }
                continue;
            };
            if !all && seen_names.len() < 16 && !seen_names.contains(name) {
                seen_names.push(name.clone());
            }
            if all {
                let mut seen = CAP_SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let seen = seen.get_or_insert_with(Default::default);
                // Xghc's pipelines differ only by state; one is enough (each replay compiles it for ~13 s)
                let key = if name.contains("Xghc") {
                    1
                } else if wide {
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    id.hash(&mut h);
                    if let Some(c) = pass.colors.iter().flatten().next() {
                        let d = c.texture.descriptor();
                        (d.width >> c.level, d.height >> c.level, d.pixel_format).hash(&mut h);
                    }
                    format!("{scissor:?}").hash(&mut h);
                    h.finish() | 2
                } else {
                    id
                };
                if !seen.insert(key) {
                    continue;
                }
            } else if !names.iter().any(|f| !f.is_empty() && name.contains(f.as_str())) {
                continue;
            } else if named_max > 3 {
                // with a count: the first draw of each pipeline, target size and scissor, as "wide" does
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                id.hash(&mut h);
                if let Some(c) = pass.colors.iter().flatten().next() {
                    let d = c.texture.descriptor();
                    (d.width >> c.level, d.height >> c.level, d.pixel_format, c.level).hash(&mut h);
                }
                format!("{scissor:?}").hash(&mut h);
                let mut seen = CAP_SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if !seen.get_or_insert_with(Default::default).insert(h.finish() | 2) {
                    continue;
                }
            }
            let target = pass.colors.iter().flatten().next().map(|c| {
                let d = c.texture.descriptor();
                (d.pixel_format, d.width >> c.level, d.height >> c.level, format!("{:?}", c.load_action), c.clear_color)
            });
            let index = CAPTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            return Some(Capture {
                index,
                pass: pass_index,
                pipeline: json.clone(),
                label: name.clone(),
                binds: binds.values().map(clone_bind).collect(),
                viewport,
                scissor,
                raster,
                blend_color,
                depth_stencil,
                draw,
                target,
                threadgroup: Vec::new(),
                whole: whole.then(|| pass_draws(pass, cmds, pipes)),
            });
        }
    }
    // a name filter that matched nothing in this command buffer: what it saw, at most every 2 s (why a capture
    // never comes)
    if !all && !seen_names.is_empty() {
        static TOLD: Mutex<Option<Instant>> = Mutex::new(None);
        let mut t = TOLD.lock().unwrap_or_else(|e| e.into_inner());
        if t.is_none_or(|t| t.elapsed().as_secs() >= 2) {
            *t = Some(Instant::now());
            note(&format!("capture: no draw matches {names:?} ({} captures so far); pipelines seen: {}",
                CAPTURES.load(std::sync::atomic::Ordering::Relaxed), seen_names.join(" | ")));
        }
    }
    None
}

/// Writes a capture once the GPU is done with its command buffer (the driver lock held: textures are read back
/// through gallium).

/// A capture's file of a buffer's bytes (each buffer once, by its contents' address).
fn cap_buffer_file(dir: &str, b: &Buffer, files: &mut HashMap<u64, String>) -> String {
    let key = b.contents() as u64;
    if let Some(f) = files.get(&key) {
        return f.clone();
    }
    let name = format!("buf-{}.bin", files.len());
    let bytes = b.as_slice();
    let bytes = &bytes[..bytes.len().min(128 << 20)];
    CAP_BYTES.fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
    if let Err(e) = std::fs::write(format!("{dir}/{name}"), bytes) {
        note(&format!("capture: {dir}/{name}: {e}"));
    }
    files.insert(key, name.clone());
    name
}

/// A capture's description of a texture and its files (each texture once, by id): `"id":..,"type":..,...,"files":[..]`.
fn cap_texture_fields(dir: &str, t: &Texture, texs: &mut HashMap<u64, String>) -> String {
    if let Some(f) = texs.get(&t.id()) {
        return f.clone();
    }
    let k = texs.len();
    let d = t.descriptor().clone();
    let mtl_type = match d.texture_type {
        TextureType::D2 => 2,
        TextureType::D2Array => 3,
        TextureType::D3 => 7,
        TextureType::D2Multisample => 4,
        TextureType::D2MultisampleArray => 8,
            TextureType::Cube => 5,
            TextureType::CubeArray => 6,
    };
    let bpp = unsafe { crate::ffi::rg_format_bytes(d.pixel_format) };
    let mut levels = Vec::new();
    if bpp != 0 && d.sample_count <= 1 && crate::format_block(d.pixel_format) == (1, 1) {
        let slices = d.texture_type.layers(d.array_length);
        for level in 0..d.mipmap_level_count.max(1) {
            let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
            let depth = if d.texture_type == TextureType::D3 { (d.depth >> level).max(1) } else { 1 };
            let (bpr, bpi) = (w * bpp, w * bpp * h);
            let size = bpi as usize * depth as usize;
            if size > 64 << 20 {
                continue;
            }
            for slice in 0..slices {
                let mut data = vec![0u8; size];
                let region = Region { origin: [0, 0, 0], size: [w, h, depth] };
                let name = format!("ptex-{k}-l{level}-s{slice}.bin");
                if t.get_bytes(&mut data, bpr, bpi, region, level, slice).is_ok() {
                    CAP_BYTES.fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    let _ = std::fs::write(format!("{dir}/{name}"), &data);
                    levels.push(format!(
                        "{{\"level\":{level},\"slice\":{slice},\"file\":{},\"bytes_per_row\":{bpr},\"bytes_per_image\":{bpi}}}",
                        jstr(&name)
                    ));
                }
            }
        }
    }
    let f = format!(
        "\"id\":{k},\"type\":{mtl_type},\"format\":{},\"width\":{},\"height\":{},\"depth\":{},\"array_length\":{},\"levels\":{},\"usage\":{},\"samples\":{},\"files\":[{}]",
        d.pixel_format, d.width, d.height, d.depth.max(1), d.array_length.max(1), d.mipmap_level_count.max(1), d.usage,
        d.sample_count.max(1), levels.join(",")
    );
    texs.insert(t.id(), f.clone());
    f
}

fn cap_draw_json(dir: &str, draw: &CapDraw, files: &mut HashMap<u64, String>) -> String {
    match draw {
        CapDraw::Draw(p, start, count, inst, base) => format!(
            "{{\"kind\":\"draw\",\"primitive\":{},\"start\":{start},\"count\":{count},\"instances\":{inst},\"base_instance\":{base}}}",
            *p as u32
        ),
        CapDraw::Indexed(p, count, it, ib, off, inst, bv, bi) => {
            let f = cap_buffer_file(dir, ib, files);
            format!(
                "{{\"kind\":\"indexed\",\"primitive\":{},\"count\":{count},\"index_type\":{},\"index_file\":{},\"index_offset\":{off},\"instances\":{inst},\"base_vertex\":{bv},\"base_instance\":{bi}}}",
                *p as u32,
                *it as u32,
                jstr(&f)
            )
        }
        CapDraw::Dispatch(..) => "null".into(),
    }
}

/// The "pass" object of a whole-pass capture.
fn cap_pass_json(dir: &str, w: &WholePass, files: &mut HashMap<u64, String>) -> String {
    let samplers = CAP_SAMPLERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().cloned().unwrap_or_default();
    let mut texs: HashMap<u64, String> = HashMap::new();
    let opt = |o: Option<String>| o.unwrap_or_else(|| "null".into());
    let atts: Vec<String> = w
        .attachments
        .iter()
        .map(|(i, t, level, slice, load, cc)| {
            format!(
                "{{\"index\":{i},\"level\":{level},\"slice\":{slice},\"load\":{},\"clear\":[{},{},{},{}],\"texture\":{{{}}}}}",
                jstr(load), jnum(cc[0]), jnum(cc[1]), jnum(cc[2]), jnum(cc[3]),
                cap_texture_fields(dir, t, &mut texs)
            )
        })
        .collect();
    let mut draws = Vec::new();
    for d in &w.draws {
        let (mut bufs, mut bytes, mut tx, mut smps) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for b in &d.binds {
            match b {
                Bind::Buffer(st, buf, off, i) => {
                    let f = cap_buffer_file(dir, buf, files);
                    bufs.push(format!("{{\"stage\":{st},\"index\":{i},\"file\":{},\"offset\":{off}}}", jstr(&f)));
                }
                Bind::Bytes(st, v, i) => bytes.push(format!("{{\"stage\":{st},\"index\":{i},\"hex\":\"{}\"}}", hex(v))),
                Bind::Texture(st, t, i) => {
                    tx.push(format!("{{\"stage\":{st},\"index\":{i},{}}}", cap_texture_fields(dir, t, &mut texs)))
                }
                Bind::Sampler(st, smp, i) => {
                    let desc = samplers.get(&smp.id()).cloned().unwrap_or_else(|| "null".into());
                    smps.push(format!("{{\"stage\":{st},\"index\":{i},\"descriptor\":{desc}}}"));
                }
            }
        }
        draws.push(format!(
            "{{\"label\":{},\"pipeline\":{},\"viewport\":{},\"scissor\":{},\"raster\":{},\"blend_color\":{},\"buffers\":[{}],\"bytes\":[{}],\"textures\":[{}],\"samplers\":[{}],\"draw\":{}}}",
            jstr(&d.label),
            d.pipeline,
            opt(d.viewport.map(|v| format!("[{},{},{},{},{},{}]", jnum(v[0]), jnum(v[1]), jnum(v[2]), jnum(v[3]), jnum(v[4]), jnum(v[5])))),
            opt(d.scissor.map(|s| format!("[{},{},{},{}]", s[0], s[1], s[2], s[3]))),
            opt(d.raster.map(|(cu, wi, l)| format!("{{\"cull\":{cu},\"winding\":{wi},\"lines\":{l}}}"))),
            opt(d.blend_color.map(|b| format!("[{},{},{},{}]", jnum(b[0] as f64), jnum(b[1] as f64), jnum(b[2] as f64), jnum(b[3] as f64)))),
            bufs.join(","),
            bytes.join(","),
            tx.join(","),
            smps.join(","),
            cap_draw_json(dir, &d.draw, files)
        ));
    }
    format!("{{\"attachments\":[{}],\"draws\":[{}]}}", atts.join(","), draws.join(","))
}

fn capture_write(c: Capture) {
    let n = c.index;
    // the process id in the name: with every process on relish-metal, each captures its own (replay-all.sh takes all)
    let dir = format!("/tmp/relish-capture-{}-{n}", std::process::id());
    let _ = std::fs::create_dir_all(&dir);
    let mut files: HashMap<u64, String> = HashMap::new();
    let buffer_file = |b: &Buffer, files: &mut HashMap<u64, String>| -> String {
        let key = b.contents() as u64;
        if let Some(f) = files.get(&key) {
            return f.clone();
        }
        let name = format!("buf-{}.bin", files.len());
        let bytes = b.as_slice();
        let bytes = &bytes[..bytes.len().min(128 << 20)];
        CAP_BYTES.fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if let Err(e) = std::fs::write(format!("{dir}/{name}"), bytes) {
            note(&format!("capture: {dir}/{name}: {e}"));
        }
        files.insert(key, name.clone());
        name
    };
    let samplers = CAP_SAMPLERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().cloned().unwrap_or_default();
    let (mut bufs, mut bytes, mut texs, mut smps) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut tex_n = 0;
    for b in &c.binds {
        match b {
            Bind::Buffer(s, buf, off, i) => {
                let f = buffer_file(buf, &mut files);
                bufs.push(format!("{{\"stage\":{s},\"index\":{i},\"file\":{},\"offset\":{off},\"length\":{}}}", jstr(&f), buf.length()));
            }
            Bind::Bytes(s, v, i) => bytes.push(format!("{{\"stage\":{s},\"index\":{i},\"hex\":\"{}\"}}", hex(v))),
            Bind::Texture(s, t, i) => {
                let d = t.descriptor().clone();
                let mtl_type = match d.texture_type {
                    TextureType::D2 => 2,
                    TextureType::D2Array => 3,
                    TextureType::D3 => 7,
                    TextureType::D2Multisample => 4,
                    TextureType::D2MultisampleArray => 8,
            TextureType::Cube => 5,
            TextureType::CubeArray => 6,
                };
                let bpp = unsafe { crate::ffi::rg_format_bytes(d.pixel_format) };
                let mut levels = Vec::new();
                if bpp != 0 && d.sample_count <= 1 && crate::format_block(d.pixel_format) == (1, 1) {
                    let slices = d.texture_type.layers(d.array_length);
                    for level in 0..d.mipmap_level_count.max(1) {
                        let (w, h) = ((d.width >> level).max(1), (d.height >> level).max(1));
                        let depth = if d.texture_type == TextureType::D3 { (d.depth >> level).max(1) } else { 1 };
                        let (bpr, bpi) = (w * bpp, w * bpp * h);
                        let size = bpi as usize * depth as usize;
                        if size > 64 << 20 {
                            continue;
                        }
                        for slice in 0..slices {
                            let mut data = vec![0u8; size];
                            let region = Region { origin: [0, 0, 0], size: [w, h, depth] };
                            let name = format!("tex-{tex_n}-l{level}-s{slice}.bin");
                            match t.get_bytes(&mut data, bpr, bpi, region, level, slice) {
                                Ok(()) => {
                                    CAP_BYTES.fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
                                    let _ = std::fs::write(format!("{dir}/{name}"), &data);
                                    levels.push(format!(
                                        "{{\"level\":{level},\"slice\":{slice},\"file\":{},\"bytes_per_row\":{bpr},\"bytes_per_image\":{bpi}}}",
                                        jstr(&name)
                                    ));
                                }
                                Err(e) => note(&format!("capture: texture {tex_n} level {level} slice {slice}: {e}")),
                            }
                        }
                    }
                }
                texs.push(format!(
                    "{{\"stage\":{s},\"index\":{i},\"type\":{mtl_type},\"format\":{},\"width\":{},\"height\":{},\"depth\":{},\"array_length\":{},\"levels\":{},\"usage\":{},\"samples\":{},\"files\":[{}]}}",
                    d.pixel_format, d.width, d.height, d.depth.max(1), d.array_length.max(1), d.mipmap_level_count.max(1), d.usage,
                    d.sample_count.max(1), levels.join(",")
                ));
                tex_n += 1;
            }
            Bind::Sampler(s, smp, i) => {
                let desc = samplers.get(&smp.id()).cloned().unwrap_or_else(|| "null".into());
                smps.push(format!("{{\"stage\":{s},\"index\":{i},\"descriptor\":{desc}}}"));
            }
        }
    }
    let draw = match &c.draw {
        CapDraw::Draw(p, start, count, inst, base) => format!(
            "{{\"kind\":\"draw\",\"primitive\":{},\"start\":{start},\"count\":{count},\"instances\":{inst},\"base_instance\":{base}}}",
            *p as u32
        ),
        CapDraw::Dispatch(n, per, threads) => format!(
            "{{\"kind\":\"dispatch\",\"grid\":[{},{},{}],\"per_group\":[{},{},{}],\"threads\":{threads}}}",
            n[0], n[1], n[2], per[0], per[1], per[2]
        ),
        CapDraw::Indexed(p, count, it, ib, off, inst, bv, bi) => {
            let f = buffer_file(ib, &mut files);
            format!(
                "{{\"kind\":\"indexed\",\"primitive\":{},\"count\":{count},\"index_type\":{},\"index_file\":{},\"index_offset\":{off},\"instances\":{inst},\"base_vertex\":{bv},\"base_instance\":{bi}}}",
                *p as u32,
                *it as u32,
                jstr(&f)
            )
        }
    };
    let opt = |o: Option<String>| o.unwrap_or_else(|| "null".into());
    let json = format!(
        "{{\"label\":{},\"pass\":{},\"threadgroup_memory\":[{}],\"pipeline\":{},\"target\":{},\"viewport\":{},\"scissor\":{},\"raster\":{},\"blend_color\":{},\"depth_stencil\":{},\"buffers\":[{}],\"bytes\":[{}],\"textures\":[{}],\"samplers\":[{}],\"draw\":{}}}\n",
        jstr(&c.label),
        c.whole.as_ref().map_or("null".to_string(), |w| cap_pass_json(&dir, w, &mut files)),
        c.threadgroup.iter().map(|(l, i)| format!("{{\"index\":{i},\"length\":{l}}}")).collect::<Vec<_>>().join(","),
        c.pipeline,
        opt(c.target.map(|(f, w, h, l, cc)| format!(
            "{{\"format\":{f},\"width\":{w},\"height\":{h},\"load\":{},\"clear\":[{},{},{},{}]}}",
            jstr(&l), jnum(cc[0]), jnum(cc[1]), jnum(cc[2]), jnum(cc[3])
        ))),
        opt(c.viewport.map(|v| format!("[{},{},{},{},{},{}]", jnum(v[0]), jnum(v[1]), jnum(v[2]), jnum(v[3]), jnum(v[4]), jnum(v[5])))),
        opt(c.scissor.map(|s| format!("[{},{},{},{}]", s[0], s[1], s[2], s[3]))),
        opt(c.raster.map(|(cu, w, l)| format!("{{\"cull\":{cu},\"winding\":{w},\"lines\":{l}}}"))),
        opt(c.blend_color.map(|b| format!("[{},{},{},{}]", jnum(b[0] as f64), jnum(b[1] as f64), jnum(b[2] as f64), jnum(b[3] as f64)))),
        c.depth_stencil,
        bufs.join(","),
        bytes.join(","),
        texs.join(","),
        smps.join(","),
        draw
    );
    match std::fs::write(format!("{dir}/capture.json"), json) {
        Ok(()) => note(&format!("capture: {dir} ({}: {} buffers, {} textures, {} samplers)", c.label, bufs.len(), texs.len(), smps.len())),
        Err(e) => note(&format!("capture: {dir}/capture.json: {e}")),
    }
}
