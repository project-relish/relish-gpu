//! 406: argument buffers. A shader's members of them have indices of their own (rg_air_member); what is bound there is read from the
//! buffer's bytes when a draw or dispatch is recorded: eight bytes a handle, as MTLArgumentEncoder (tools/m5/relish_argbuf.m) or the app
//! itself (gpuAddress, gpuResourceID) wrote them. From then on they are ordinary bindings: kept alive, flushed and tracked as those are.
//! Handles only the GPU writes are not seen. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use crate::ffi::rg_air_member;
use crate::{Buffer, SamplerState, Texture};
use std::collections::HashMap;
use std::sync::{Mutex, Weak};

/// where a member's binding is kept in an encoder's tables: past every index Metal has, so that it never replaces the app's own
pub const AT: u32 = 256;

pub enum Resource {
    Buffer(Buffer, u64),
    Texture(Texture),
    Sampler(SamplerState),
}

enum Held {
    Buffer(Weak<crate::BufferInner>),
    Texture(Weak<crate::TextureInner>),
    Sampler(Weak<crate::SamplerInner>),
}
struct Names {
    next: u64,
    /// (kind, name) -> the object, not kept alive by it
    of: HashMap<(u8, u64), Held>,
    /// an object's address -> its name
    named: HashMap<(u8, usize), u64>,
    sweep: usize,
}
// (what the weak references point to is touched under the driver lock or by the encoder's thread, as every clone of them)
struct Shared(Mutex<Option<Names>>);
unsafe impl Sync for Shared {}
static NAMES: Shared = Shared(Mutex::new(None));

impl Held {
    fn alive(&self) -> bool {
        match self {
            Held::Buffer(w) => w.strong_count() != 0,
            Held::Texture(w) => w.strong_count() != 0,
            Held::Sampler(w) => w.strong_count() != 0,
        }
    }
}

fn names<R>(f: impl FnOnce(&mut Names) -> R) -> R {
    let mut g = NAMES.0.lock().unwrap_or_else(|e| e.into_inner());
    let n = g.get_or_insert_with(|| Names { next: 1, of: HashMap::new(), named: HashMap::new(), sweep: 1024 });
    if n.of.len() > n.sweep {
        n.of.retain(|_, h| h.alive());
        let of = &n.of;
        n.named.retain(|(kind, _), name| of.contains_key(&(*kind, *name)));
        n.sweep = (n.of.len() * 2).max(1024);
    }
    f(n)
}

/// `gpuAddress`: from now on the buffer is found by it
pub fn buffer_address(b: &Buffer) -> u64 {
    let a = b.gpu_address();
    names(|n| {
        n.of.entry((0, a >> 32)).or_insert_with(|| Held::Buffer(std::sync::Arc::downgrade(&b.0)));
    });
    a
}

fn name(kind: u8, at: usize, held: Held) -> u64 {
    names(|n| {
        if let Some(name) = n.named.get(&(kind, at)) {
            // the address may be a new object's by now
            if n.of.get(&(kind, *name)).is_some_and(|h| h.alive()) {
                return *name;
            }
        }
        let name = n.next;
        n.next += 1;
        n.of.insert((kind, name), held);
        n.named.insert((kind, at), name);
        name
    })
}

/// `gpuResourceID`
pub fn texture_id(t: &Texture) -> u64 {
    name(1, std::sync::Arc::as_ptr(&t.0) as usize, Held::Texture(std::sync::Arc::downgrade(&t.0)))
}
pub fn sampler_id(s: &SamplerState) -> u64 {
    name(2, std::sync::Arc::as_ptr(&s.0) as usize, Held::Sampler(std::sync::Arc::downgrade(&s.0)))
}

/// what a handle names now
fn find(kind: u8, handle: u64) -> Option<Resource> {
    let key = if kind == 0 { handle >> 32 } else { handle };
    names(|n| match n.of.get(&(kind, key))? {
        Held::Buffer(w) => {
            let b = Buffer(w.upgrade()?);
            let off = handle & 0xffff_ffff;
            (off < b.length()).then_some(Resource::Buffer(b, off))
        }
        Held::Texture(w) => Some(Resource::Texture(Texture(w.upgrade()?))),
        Held::Sampler(w) => Some(Resource::Sampler(SamplerState(w.upgrade()?))),
    })
}

/// The members' resources, by the bytes of the sets they are in (`set`: an argument buffer's bytes from its bound offset on).
pub fn resolve<'a>(members: &[rg_air_member], set: impl Fn(u32) -> Option<&'a [u8]>, mut bind: impl FnMut(u32, Resource)) {
    let mut last: Option<(u8, Option<&[u8]>)> = None;
    for m in members {
        let bytes = match last {
            Some((s, b)) if s == m.set => b,
            _ => set(m.set as u32),
        };
        last = Some((m.set, bytes));
        let at = m.offset as usize;
        let Some(h) = bytes.and_then(|b| b.get(at..at + 8)) else { continue };
        let handle = u64::from_le_bytes(h.try_into().unwrap());
        if handle == 0 {
            continue; // nil: reads as nothing bound
        }
        match find(m.kind, handle) {
            Some(r) => bind(AT + m.index as u32, r),
            None => {
                static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                    let what = ["buffer", "texture", "sampler"][m.kind.min(2) as usize];
                    crate::nmb::note(&format!("argument buffer {}: byte {at} holds {handle:#x}, which names no {what} there is", m.set));
                }
            }
        }
    }
}
