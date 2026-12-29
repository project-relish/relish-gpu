//! 403: Metal's libraries, read here: the MTLB container of a `.metallib` (its function list, and the tags beside each function
//! that Metal itself answers from: function constants, stage-input attributes), and a bare AIR module (iOS's OpenGL ES hands those
//! over). The bitcode is read by the AIR frontend alone (src/compiler/air). Layout, all numbers little endian, worked out from the
//! files Apple's `metal` writes and those of iOS and macOS:
//!
//! - header: "MTLB", at 0x10 the file's size, then four sections as (offset, size): 0x18 the function list, 0x28 the public metadata,
//!   0x38 the private one, 0x48 the bitcode;
//! - the function list: a count (u32), then per function its length (u32, itself included) and tags; a tag is four letters, a length
//!   (u16) and that many bytes; ENDT, without a length, ends a list. NAME; TYPE (u8); MDSZ, the bitcode's size; OFFT, the function's
//!   offsets in the public and private metadata and in the bitcode (u64 each);
//! - public metadata at a function's offset: a length (u32) and tags. CNST: a count (u16), then name, 0, MTLDataType (u8), index
//!   (u16), required (u8). VATT: a count, then name, 0, and a u16: the attribute's index in 5 bits, 0x2000 per patch, 0x4000 a
//!   control point's, 0x8000 read. VATY: a count and an MTLDataType (u8) for each attribute.
//!
//! Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub type Refusal = String;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FunctionStage {
    Vertex,
    Fragment,
    Kernel,
    Visible,
    /// a Core Image kernel library's function (`metal -fcikernel`)
    Extern,
    Intersection,
    Mesh,
    Object,
    Other,
}

/// MTLFunctionConstant
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constant {
    pub name: String,
    /// MTLDataType
    pub data_type: u32,
    pub index: u32,
    pub required: bool,
}

/// MTLAttribute
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attribute {
    pub name: String,
    pub index: u32,
    /// MTLDataType
    pub data_type: u32,
    pub active: bool,
    pub patch: bool,
    pub control_point: bool,
}

struct Entry {
    name: String,
    stage: FunctionStage,
    bitcode: std::ops::Range<usize>,
    /// 416: MTLPatchType and the control points a patch has (0: not said)
    patch: (u8, u8),
    /// by name, as Metal's dictionary of them is asked here
    constants: Vec<Constant>,
    attributes: Vec<Attribute>,
}

struct Data {
    bytes: Vec<u8>,
    functions: Vec<Entry>,
    by_name: HashMap<String, usize>,
}

/// MTLLibrary's contents
#[derive(Clone)]
pub struct Library(Arc<Data>);

/// One function of a library, unspecialized.
#[derive(Clone)]
pub struct Function(Arc<Data>, usize);

/// What the AIR frontend says of a bare module (relish_gallium.h rg_air_describe).
pub struct Described {
    pub name: String,
    pub stage: FunctionStage,
    pub patch: (u8, u8),
    pub constants: Vec<Constant>,
    pub attributes: Vec<Attribute>,
}

/// Bytes read from the front; every read is checked.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_le_bytes(b.try_into().unwrap()))
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn u64(&mut self) -> Option<u64> {
        self.take(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn string(&mut self) -> Option<String> {
        let n = self.0.iter().position(|b| *b == 0)?;
        let s = String::from_utf8_lossy(self.take(n)?).into_owned();
        self.take(1)?;
        Some(s)
    }
    /// the next tag of a list and its bytes; None at ENDT, or where the list is cut short
    fn tag(&mut self) -> Option<(&'a [u8], Reader<'a>)> {
        let t = self.take(4)?;
        if t == b"ENDT" {
            return None;
        }
        let n = self.u16()? as usize;
        Some((t, Reader(self.take(n)?)))
    }
}

/// A section of the file named by the (offset, size) at `at` of its header.
fn section(bytes: &[u8], at: usize) -> Option<&[u8]> {
    let mut r = Reader(bytes.get(at..)?);
    let (offset, size) = (usize::try_from(r.u64()?).ok()?, usize::try_from(r.u64()?).ok()?);
    bytes.get(offset..offset.checked_add(size)?)
}

fn constants(r: &mut Reader) -> Option<Vec<Constant>> {
    let n = r.u16()?;
    (0..n).map(|_| Some(Constant { name: r.string()?, data_type: r.u8()? as u32, index: r.u16()? as u32, required: r.u8()? != 0 })).collect()
}

fn attributes(r: &mut Reader) -> Option<Vec<Attribute>> {
    let n = r.u16()?;
    (0..n)
        .map(|_| {
            let name = r.string()?;
            let w = r.u16()? as u32;
            Some(Attribute { name, index: w & 31, data_type: 0, active: w & 0x8000 != 0, patch: w & 0x2000 != 0, control_point: w & 0x4000 != 0 })
        })
        .collect()
}

impl Library {
    /// A `.metallib`.
    pub fn parse(bytes: &[u8]) -> Result<Library, Refusal> {
        if !bytes.starts_with(b"MTLB") {
            return Err("not a Metal library".into());
        }
        let cut = || Refusal::from("a Metal library cut short");
        // (the bitcode section may run past what its header says of the file in none seen; each function's range is checked below)
        let list = {
            let mut r = Reader(bytes.get(0x18..).ok_or_else(cut)?);
            let at = usize::try_from(r.u64().ok_or_else(cut)?).map_err(|_| cut())?;
            bytes.get(at..).ok_or_else(cut)?
        };
        let public = section(bytes, 0x28).unwrap_or(&[]);
        let code = {
            let mut r = Reader(bytes.get(0x48..).ok_or_else(cut)?);
            let (at, size) = (r.u64().ok_or_else(cut)? as usize, r.u64().ok_or_else(cut)? as usize);
            at..at.checked_add(size).filter(|e| *e <= bytes.len()).ok_or_else(cut)?
        };
        let mut r = Reader(list);
        let count = r.u32().ok_or_else(cut)?;
        let mut functions = Vec::new();
        for _ in 0..count {
            let length = r.u32().ok_or_else(cut)? as usize;
            let mut tags = Reader(r.take(length.checked_sub(4).ok_or_else(cut)?).ok_or_else(cut)?);
            let (mut name, mut kind, mut size, mut offsets, mut patch) = (None, u8::MAX, None, None, 0u8);
            while let Some((t, mut v)) = tags.tag() {
                match t {
                    b"NAME" => name = v.string(),
                    b"TYPE" => kind = v.u8().unwrap_or(u8::MAX),
                    // 416: MTLPatchType in the low two bits, the control points above
                    b"TESS" => patch = v.u8().unwrap_or(0),
                    b"MDSZ" => size = v.u64(),
                    b"OFFT" => offsets = v.u64().zip(v.u64()).zip(v.u64()),
                    _ => {}
                }
            }
            let (Some(name), Some(size), Some(((facts, _), at))) = (name, size, offsets) else {
                return Err("a function of the library without a name, a size or a place".into());
            };
            let start = code.start.checked_add(at as usize).ok_or_else(cut)?;
            let bitcode = start..start.checked_add(size as usize).filter(|e| *e <= code.end).ok_or_else(cut)?;
            let mut e = Entry {
                name,
                stage: match kind {
                    0 => FunctionStage::Vertex,
                    1 => FunctionStage::Fragment,
                    2 => FunctionStage::Kernel,
                    4 => FunctionStage::Visible,
                    5 => FunctionStage::Extern,
                    6 => FunctionStage::Intersection,
                    7 => FunctionStage::Mesh,
                    8 => FunctionStage::Object,
                    _ => FunctionStage::Other,
                },
                bitcode,
                patch: (patch & 3, if patch >> 2 > 32 { 0 } else { patch >> 2 }), // (63: not said)
                constants: Vec::new(),
                attributes: Vec::new(),
            };
            let mut m = Reader(usize::try_from(facts).ok().and_then(|f| public.get(f..)).unwrap_or(&[]));
            let length = m.u32().unwrap_or(0) as usize;
            let mut m = Reader(m.0.get(..length.min(m.0.len())).unwrap_or(&[]));
            let mut types = Vec::new();
            while let Some((t, mut v)) = m.tag() {
                match t {
                    b"CNST" => e.constants = constants(&mut v).ok_or("the function constants of a library cut short")?,
                    b"VATT" => e.attributes = attributes(&mut v).ok_or("the vertex attributes of a library cut short")?,
                    b"VATY" => types = v.u16().and_then(|n| v.take(n as usize)).unwrap_or(&[]).to_vec(),
                    _ => {}
                }
            }
            for (a, t) in e.attributes.iter_mut().zip(types) {
                a.data_type = t as u32;
            }
            e.constants.sort_by(|a, b| a.name.cmp(&b.name));
            functions.push(e);
        }
        Ok(Library::of(bytes.to_vec(), functions))
    }

    /// A bare AIR module with one function, described by the frontend.
    pub fn from_air(bytes: &[u8], d: Described) -> Library {
        let mut constants = d.constants;
        constants.sort_by(|a, b| a.name.cmp(&b.name));
        let e = Entry { name: d.name, stage: d.stage, bitcode: 0..bytes.len(), patch: d.patch, constants, attributes: d.attributes };
        Library::of(bytes.to_vec(), vec![e])
    }

    fn of(bytes: Vec<u8>, functions: Vec<Entry>) -> Library {
        let mut by_name = HashMap::with_capacity(functions.len());
        for (i, f) in functions.iter().enumerate() {
            by_name.entry(f.name.clone()).or_insert(i);
        }
        Library(Arc::new(Data { bytes, functions, by_name }))
    }

    pub fn len(&self) -> usize {
        self.0.functions.len()
    }
    /// The functions in the library's order: name and stage.
    pub fn functions(&self) -> impl Iterator<Item = (&str, FunctionStage)> {
        self.0.functions.iter().map(|f| (f.name.as_str(), f.stage))
    }
    pub fn function_at(&self, index: usize) -> Option<Function> {
        (index < self.len()).then(|| Function(self.0.clone(), index))
    }
    pub fn function(&self, name: &str) -> Result<Function, Refusal> {
        self.0.by_name.get(name).map(|i| Function(self.0.clone(), *i)).ok_or_else(|| format!("no function {name}"))
    }
}

impl Library {
    pub fn bytes(&self) -> &[u8] {
        &self.0.bytes
    }
    /// The same library object.
    pub fn same(&self, o: &Library) -> bool {
        Arc::ptr_eq(&self.0, &o.0)
    }
}

impl Function {
    pub fn library(&self) -> Library {
        Library(self.0.clone())
    }
    fn entry(&self) -> &Entry {
        &self.0.functions[self.1]
    }
    pub fn name(&self) -> &str {
        &self.entry().name
    }
    /// 416: what a post-tessellation vertex function takes: MTLPatchType (0: it is none) and the control points (0: not said)
    pub fn patch(&self) -> (u8, u8) {
        if crate::flags::TESS { self.entry().patch } else { (0, 0) }
    }
    pub fn stage(&self) -> FunctionStage {
        self.entry().stage
    }
    /// The function's module as the library holds it (with its wrapper header).
    pub fn bitcode(&self) -> &[u8] {
        &self.0.bytes[self.entry().bitcode.clone()]
    }
    /// functionConstantsDictionary, by name.
    pub fn constants(&self) -> &[Constant] {
        &self.entry().constants
    }
    /// stageInputAttributes, in declaration order (a vertex function's are its vertexAttributes too).
    pub fn attributes(&self) -> &[Attribute] {
        &self.entry().attributes
    }
}

impl PartialEq for Function {
    fn eq(&self, o: &Function) -> bool {
        (Arc::ptr_eq(&self.0, &o.0) && self.1 == o.1) || (self.name() == o.name() && self.bitcode() == o.bitcode())
    }
}
impl Eq for Function {}

impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Function({})", self.name())
    }
}

/// One value of MTLFunctionConstantValues, its bytes as the caller gave them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstantValue {
    /// MTLDataType
    pub ty: u32,
    pub bytes: Vec<u8>,
}

impl ConstantValue {
    pub fn new(ty: u32, bytes: Vec<u8>) -> ConstantValue {
        ConstantValue { ty, bytes }
    }
}

/// MTLFunctionConstantValues
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConstantValues {
    pub by_index: BTreeMap<u32, ConstantValue>,
    pub by_name: BTreeMap<String, ConstantValue>,
}

impl ConstantValues {
    pub fn with_index(mut self, index: u32, v: ConstantValue) -> Self {
        self.by_index.insert(index, v);
        self
    }
    pub fn with_name(mut self, name: impl Into<String>, v: ConstantValue) -> Self {
        self.by_name.insert(name.into(), v);
        self
    }
}

/// A function linked with a pipeline's (MTLLinkedFunctions), under its specializedName if it has one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedFunction {
    pub function: Function,
    pub constants: ConstantValues,
    pub specialized_name: Option<String>,
}

impl LinkedFunction {
    pub fn name(&self) -> &str {
        self.specialized_name.as_deref().unwrap_or(self.function.name())
    }
}

/// A pipeline stage's function with its constant values and the functions linked with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionDescriptor {
    pub function: Function,
    pub constants: ConstantValues,
    pub linked: Vec<LinkedFunction>,
}

impl FunctionDescriptor {
    pub fn new(function: Function) -> FunctionDescriptor {
        FunctionDescriptor { function, constants: ConstantValues::default(), linked: Vec::new() }
    }
}
