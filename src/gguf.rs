//! Reader for GGUF model files (little-endian, format versions 2 and 3).
//!
//! The header and tensor table are read up front; tensor data is read from disk on demand,
//! one tensor at a time, so opening a model costs almost no memory. Every length that comes
//! from the file is checked against the file size before it is used.

use crate::gpu::Res;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    /// Raw bytes: GGUF strings are usually UTF-8 but nothing guarantees it.
    Str(Vec<u8>),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Uint(v) => Some(*v),
            Value::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Uint(v) => Some(*v as f64),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(bytes) => std::str::from_utf8(bytes).ok(),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q5_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Other(u32),
}

impl TensorType {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => TensorType::F32,
            1 => TensorType::F16,
            2 => TensorType::Q4_0,
            6 => TensorType::Q5_0,
            8 => TensorType::Q8_0,
            12 => TensorType::Q4K,
            13 => TensorType::Q5K,
            14 => TensorType::Q6K,
            other => TensorType::Other(other),
        }
    }

    pub fn name(&self) -> String {
        match self {
            TensorType::F32 => "F32".into(),
            TensorType::F16 => "F16".into(),
            TensorType::Q4_0 => "Q4_0".into(),
            TensorType::Q5_0 => "Q5_0".into(),
            TensorType::Q8_0 => "Q8_0".into(),
            TensorType::Q4K => "Q4_K".into(),
            TensorType::Q5K => "Q5_K".into(),
            TensorType::Q6K => "Q6_K".into(),
            TensorType::Other(raw) => format!("type#{raw}"),
        }
    }

    /// (elements per block, bytes per block); None for a type OFA cannot size yet.
    pub fn block(&self) -> Option<(u64, u64)> {
        match self {
            TensorType::F32 => Some((1, 4)),
            TensorType::F16 => Some((1, 2)),
            TensorType::Q4_0 => Some((32, 18)),
            TensorType::Q5_0 => Some((32, 22)),
            TensorType::Q8_0 => Some((32, 34)),
            TensorType::Q4K => Some((256, 144)),
            TensorType::Q5K => Some((256, 176)),
            TensorType::Q6K => Some((256, 210)),
            TensorType::Other(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dims[0] is the row length (innermost), dims[1] the number of rows.
    pub dims: Vec<u64>,
    pub ty: TensorType,
    /// Absolute position of the data in the file.
    pub offset: u64,
    pub elements: u64,
    pub bytes: u64,
}

pub struct Gguf {
    pub path: PathBuf,
    pub version: u32,
    pub meta: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

struct Reader {
    inner: BufReader<File>,
    pos: u64,
    len: u64,
}

impl Reader {
    fn bytes(&mut self, count: u64) -> Res<Vec<u8>> {
        if count > self.len - self.pos {
            return Err(format!("the file ends early: {count} bytes wanted at position {}", self.pos));
        }
        let mut buf = vec![0u8; count as usize];
        self.inner.read_exact(&mut buf).map_err(|e| format!("read error: {e}"))?;
        self.pos += count;
        Ok(buf)
    }
    fn array<const N: usize>(&mut self) -> Res<[u8; N]> {
        let bytes = self.bytes(N as u64)?;
        Ok(bytes.try_into().unwrap())
    }
    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn string(&mut self) -> Res<Vec<u8>> {
        let len = self.u64()?;
        self.bytes(len)
    }

    fn value(&mut self, ty: u32, depth: u32) -> Res<Value> {
        Ok(match ty {
            0 => Value::Uint(u8::from_le_bytes(self.array()?) as u64),
            1 => Value::Int(i8::from_le_bytes(self.array()?) as i64),
            2 => Value::Uint(u16::from_le_bytes(self.array()?) as u64),
            3 => Value::Int(i16::from_le_bytes(self.array()?) as i64),
            4 => Value::Uint(u32::from_le_bytes(self.array()?) as u64),
            5 => Value::Int(i32::from_le_bytes(self.array()?) as i64),
            6 => Value::Float(f32::from_le_bytes(self.array()?) as f64),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth >= 4 {
                    return Err("metadata arrays are nested too deeply".into());
                }
                let item_type = self.u32()?;
                let count = self.u64()?;
                // every item takes at least one byte, so a count beyond the rest of the file is a broken file
                if count > self.len - self.pos {
                    return Err(format!("metadata array of {count} items does not fit in the file"));
                }
                let mut items = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    items.push(self.value(item_type, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.array()?)),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            other => return Err(format!("unknown metadata value type {other}")),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Res<Self> {
        let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| format!("cannot read file size: {e}"))?.len();
        let mut r = Reader { inner: BufReader::with_capacity(1 << 20, file), pos: 0, len };

        if &r.array::<4>()? != b"GGUF" {
            return Err(format!("{} is not a GGUF file", path.display()));
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("GGUF version {version} is not supported (2 and 3 are)"));
        }
        let tensor_count = r.u64()?;
        let meta_count = r.u64()?;
        if tensor_count > 1 << 20 || meta_count > 1 << 20 {
            return Err("the header claims an unreasonable number of entries".into());
        }

        let mut meta = BTreeMap::new();
        for _ in 0..meta_count {
            let key = String::from_utf8(r.string()?).map_err(|_| "a metadata key is not valid text".to_string())?;
            let ty = r.u32()?;
            let value = r.value(ty, 0)?;
            meta.insert(key, value);
        }

        let alignment = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32);
        if alignment == 0 || alignment % 8 != 0 || alignment > 1 << 20 {
            return Err(format!("invalid alignment {alignment}"));
        }

        struct Raw {
            name: String,
            dims: Vec<u64>,
            ty: TensorType,
            offset: u64,
        }
        let mut raw = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = String::from_utf8(r.string()?).map_err(|_| "a tensor name is not valid text".to_string())?;
            let n_dims = r.u32()?;
            if n_dims > 8 {
                return Err(format!("tensor {name} has {n_dims} dimensions"));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ty = TensorType::from_raw(r.u32()?);
            let offset = r.u64()?;
            raw.push(Raw { name, dims, ty, offset });
        }

        let data_start = r.pos.div_ceil(alignment) * alignment;
        let mut tensors = Vec::with_capacity(raw.len());
        let mut index = HashMap::new();
        for t in raw {
            let mut elements = 1u64;
            for d in &t.dims {
                elements = elements.checked_mul(*d).ok_or_else(|| format!("tensor {} is impossibly large", t.name))?;
            }
            let bytes = match t.ty.block() {
                Some((per_block, block_bytes)) => {
                    if elements % per_block != 0 {
                        return Err(format!("tensor {}: {elements} elements do not fill whole {} blocks", t.name, t.ty.name()));
                    }
                    elements / per_block * block_bytes
                }
                None => 0, // unknown type: listed, but cannot be read
            };
            let offset = data_start
                .checked_add(t.offset)
                .ok_or_else(|| format!("tensor {} has an invalid offset", t.name))?;
            if t.offset % alignment != 0 || offset.checked_add(bytes).is_none_or(|end| end > len) {
                return Err(format!("tensor {} lies outside the file", t.name));
            }
            index.insert(t.name.clone(), tensors.len());
            tensors.push(TensorInfo { name: t.name, dims: t.dims, ty: t.ty, offset, elements, bytes });
        }

        Ok(Self { path: path.to_path_buf(), version, meta, tensors, index })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn read(&self, info: &TensorInfo) -> Res<Vec<u8>> {
        if info.ty.block().is_none() {
            return Err(format!("tensor {}: type {} is not supported yet", info.name, info.ty.name()));
        }
        let mut file = File::open(&self.path).map_err(|e| format!("cannot open {}: {e}", self.path.display()))?;
        file.seek(SeekFrom::Start(info.offset)).map_err(|e| format!("seek error: {e}"))?;
        let mut data = vec![0u8; info.bytes as usize];
        file.read_exact(&mut data).map_err(|e| format!("tensor {}: read error: {e}", info.name))?;
        Ok(data)
    }

    pub fn text(&self, key: &str) -> Res<&str> {
        self.meta.get(key).and_then(Value::as_str).ok_or_else(|| format!("the model file has no text value {key}"))
    }
    pub fn uint(&self, key: &str) -> Res<u64> {
        self.meta.get(key).and_then(Value::as_u64).ok_or_else(|| format!("the model file has no number {key}"))
    }
    pub fn float(&self, key: &str) -> Res<f64> {
        self.meta.get(key).and_then(Value::as_f64).ok_or_else(|| format!("the model file has no number {key}"))
    }
}
