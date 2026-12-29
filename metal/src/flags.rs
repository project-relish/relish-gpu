//! The build flags on this side (flags.sh): a change named in RELISH_OFF is left out. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
/// 406: argument buffers
pub const ARGBUF: bool = option_env!("RELISH_OFF_ARGBUF").is_none();
/// 408: dispatches whose size the GPU reads
pub const INDIRECT: bool = option_env!("RELISH_OFF_INDIRECT").is_none();
/// 410: less work around every command (clock reads, switches, lists that grow again and again)
pub const CHEAP: bool = option_env!("RELISH_OFF_CHEAP").is_none();
/// 415: render passes without attachments (and the small shader gaps, in C)
pub const MORE: bool = option_env!("RELISH_OFF_MORE").is_none();
/// 416: tessellation
pub const TESS: bool = option_env!("RELISH_OFF_TESS").is_none();
/// 417: work refused cleanly when GPU memory is
pub const SPARE: bool = option_env!("RELISH_OFF_SPARE").is_none();
/// 418: shaders for constant buffers bound at multiples of 16 bytes
pub const TIGHT: bool = option_env!("RELISH_OFF_TIGHT").is_none();
/// 420: a pass's bindings in short lists
pub const SLOTS: bool = option_env!("RELISH_OFF_SLOTS").is_none();
