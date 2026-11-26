//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! Serialized D3D12.X descriptors are restored through the title's shader
//! pack: compute blobs are rebuilt into an ACCC container, while graphics
//! blobs identify a pack record whose full shader containers and render state
//! reconstruct the ordinary creation stream. Tessellation, fetch and other
//! unsupported stages are refused explicitly.
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

/// A pointer and byte count in a serialized D3D12.X pipeline descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
struct SerializedBlob {
    data: *const u8,
    size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SerializedStage {
    program: SerializedBlob,
    metadata: SerializedBlob,
}

/// `ID3D12DeviceX::DeserializeGraphicsPipelineStateX`, 0x108 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GraphicsDescriptor {
    root: This,
    packet: SerializedBlob,
    metadata: SerializedBlob,
    // PS, VS, GS (mesh on the console), ES, HS, LS, fetch.
    stages: [SerializedStage; 7],
}
const _: () = assert!(size_of::<GraphicsDescriptor>() == 0x108);
const _: () = assert!(offset_of!(GraphicsDescriptor, packet) == 0x08);
const _: () = assert!(offset_of!(GraphicsDescriptor, metadata) == 0x18);
const _: () = assert!(offset_of!(GraphicsDescriptor, stages) == 0x28);

/// `ID3D12DeviceX::DeserializeComputePipelineStateX`, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ComputeDescriptor {
    root: This,
    packet: SerializedBlob,
    metadata: SerializedBlob,
    program: SerializedBlob,
    program_metadata: SerializedBlob,
}
const _: () = assert!(size_of::<ComputeDescriptor>() == 0x48);
const _: () = assert!(offset_of!(ComputeDescriptor, packet) == 0x08);
const _: () = assert!(offset_of!(ComputeDescriptor, metadata) == 0x18);
const _: () = assert!(offset_of!(ComputeDescriptor, program) == 0x28);
const _: () = assert!(offset_of!(ComputeDescriptor, program_metadata) == 0x38);

/// Native programs and their metadata are at most a few MiB. This is also
/// the bound used by the FSPX payload builder.
const MAX_SERIALIZED_BLOB: usize = 64 << 20;

struct OwnedStage {
    program: Option<Vec<u8>>,
    metadata: Option<Vec<u8>>,
}

struct OwnedGraphics {
    packet: Vec<u8>,
    metadata: Vec<u8>,
    stages: [OwnedStage; 7],
}

impl OwnedGraphics {
    fn copy(desc: GraphicsDescriptor) -> Result<Self, &'static str> {
        let mut stages = Vec::with_capacity(desc.stages.len());
        for stage in desc.stages {
            let program = stage.program.copy()?;
            let metadata = stage.metadata.copy()?;
            if program.is_none() && metadata.is_some() {
                return Err("stage metadata has no program");
            }
            stages.push(OwnedStage { program, metadata });
        }
        Ok(Self {
            packet: required_blob(desc.packet, "pipeline packet")?,
            metadata: required_blob(desc.metadata, "pipeline metadata")?,
            stages: stages
                .try_into()
                .map_err(|_| "wrong graphics stage count")?,
        })
    }

    fn blobs(&self) -> victory_game::shaderpack::GraphicsBlobs<'_> {
        victory_game::shaderpack::GraphicsBlobs {
            packet: &self.packet,
            metadata: &self.metadata,
            stages: std::array::from_fn(|i| {
                self.stages[i]
                    .program
                    .as_deref()
                    .map(|program| victory_game::shaderpack::Stage {
                        program,
                        metadata: self.stages[i].metadata.as_deref(),
                    })
            }),
        }
    }
}

/// Reads a fixed-size title structure through the kernel on Windows, so a
/// stale descriptor pointer fails the call instead of faulting the process.
fn copy_title<T: Copy>(at: *const T) -> Option<T> {
    if at.is_null() {
        return None;
    }
    let mut bytes = vec![0u8; size_of::<T>()];
    #[cfg(windows)]
    if !crate::host::read_into(at.cast(), &mut bytes) {
        return None;
    }
    #[cfg(not(windows))]
    // SAFETY: the non-Windows path is used by synthetic tests, whose caller
    // supplies a live `T` for the duration of the call.
    unsafe {
        std::ptr::copy_nonoverlapping(at.cast::<u8>(), bytes.as_mut_ptr(), bytes.len());
    }
    // SAFETY: `bytes` was initialized from a whole `T`; unaligned because the
    // temporary byte buffer need not meet `T`'s alignment.
    Some(unsafe { bytes.as_ptr().cast::<T>().read_unaligned() })
}

fn clear_out(out: *mut This) {
    if !out.is_null() {
        // SAFETY: the caller supplied a writable pipeline-state out pointer.
        unsafe { out.write(std::ptr::null()) };
    }
}

fn failed(out: *mut This, hr: HRESULT, why: &str) -> HRESULT {
    clear_out(out);
    tracing::warn!(error = %why, "serialized pipeline refused");
    hr
}

impl SerializedBlob {
    fn copy(self) -> Result<Option<Vec<u8>>, &'static str> {
        if self.data.is_null() {
            return if self.size == 0 {
                Ok(None)
            } else {
                Err("blob pointer is null")
            };
        }
        if self.size > MAX_SERIALIZED_BLOB {
            return Err("serialized blob is too large");
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.size)
            .map_err(|_| "serialized blob allocation failed")?;
        bytes.resize(self.size, 0);
        #[cfg(windows)]
        if !crate::host::read_into(self.data, &mut bytes) {
            return Err("blob is not readable");
        }
        #[cfg(not(windows))]
        // SAFETY: synthetic callers supply `size` readable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data, bytes.as_mut_ptr(), self.size);
        }
        Ok(Some(bytes))
    }
}

fn required_blob(blob: SerializedBlob, what: &'static str) -> Result<Vec<u8>, &'static str> {
    blob.copy()?.ok_or(what)
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let shader = {
        let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        shaders
            .get_or_insert_with(HashMap::new)
            .entry(*full.as_bytes())
            .or_insert_with(|| {
                KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
                Arc::new(Shader {
                    stage,
                    hash: full.to_hex()[..16].to_owned(),
                    container: bytes.to_vec(),
                    #[cfg(windows)]
                    ambient: (stage == "compute")
                        .then(|| crate::ambient::role(bytes))
                        .flatten(),
                    #[cfg(windows)]
                    translated: OnceLock::new(),
                })
            })
            .clone()
    };
    #[cfg(windows)]
    known::register(&shader);
    shader
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.container);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(
                        t.host.dxil.len() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => {
            Some(cs.threads)
        }
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Ok(Translated {
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this)
        && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(
            why,
            "the ray-tracing structure builder rests for this frame and the next: its stages run all or none"
        );
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b
        .pipelines
        .iter()
        .filter(|p| !make::now(p))
        .map(|p| make::hashes(p))
        .collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name().is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            })
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// Device method 0x218. The descriptor's four FSPX blobs are copied before
/// they are validated, rebuilt into an ACCC DXBC container, and handed to the
/// ordinary compute-pipeline path.
pub(crate) extern "system" fn deserialize_compute(
    this: This,
    desc: *const ComputeDescriptor,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    clear_out(out);
    let Some(desc) = copy_title(desc) else {
        return failed(out, E_INVALIDARG, "null or unreadable compute descriptor");
    };
    let copied = (|| {
        Ok((
            required_blob(desc.packet, "compute packet")?,
            required_blob(desc.metadata, "compute pipeline metadata")?,
            required_blob(desc.program, "compute program")?,
            required_blob(desc.program_metadata, "compute program metadata")?,
        ))
    })();
    let (packet, metadata, program, program_metadata) = match copied {
        Ok(blobs) => blobs,
        Err(e) => return failed(out, E_INVALIDARG, e),
    };
    let payload =
        match victory_shader::native::build_fspx(&packet, &metadata, &program, &program_metadata) {
            Ok(payload) => payload,
            Err(e) => return failed(out, E_INVALIDARG, &e.to_string()),
        };
    let container = match victory_shader::dxbc::build_accc(&payload) {
        Ok(container) => container,
        Err(e) => return failed(out, E_INVALIDARG, &e.to_string()),
    };
    let parsed = match victory_shader::Container::parse(&container) {
        Ok(parsed) => parsed,
        Err(e) => return failed(out, E_INVALIDARG, &e.to_string()),
    };
    let programs = match parsed
        .part(victory_shader::FourCC::ACCC)
        .ok_or(victory_shader::ShaderError::Malformed("ACCC part missing"))
        .and_then(|part| victory_shader::native_programs(part.data))
    {
        Ok(programs) => programs,
        Err(e) => return failed(out, E_INVALIDARG, &e.to_string()),
    };
    if programs.len() != 1 || programs[0].stage != victory_shader::HwStage::Cs {
        return failed(
            out,
            E_INVALIDARG,
            "descriptor does not hold exactly one Cs program",
        );
    }
    let victory_shader::native::StageIo::Cs(io) = &programs[0].io else {
        return failed(out, E_INVALIDARG, "descriptor program is not compute");
    };
    if io.threads.contains(&0) {
        return failed(out, E_INVALIDARG, "compute thread-group size is zero");
    }
    let head = ComputeHead {
        root: desc.root,
        stage: Bytecode {
            code: container.as_ptr(),
            size: container.len(),
        },
    };
    create_compute(this, &head, iid, out)
}

/// Device method 0x1c8. Every descriptor blob is copied and the complete tuple
/// is looked up in the shader pack. The pack's program IDs then select the
/// original full containers, from which the ordinary 0x2b0-byte stream is
/// rebuilt and passed to [`create_stream`].
pub(crate) extern "system" fn deserialize_graphics(
    this: This,
    desc: *const GraphicsDescriptor,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    clear_out(out);
    let Some(desc) = copy_title(desc) else {
        return failed(out, E_INVALIDARG, "null or unreadable graphics descriptor");
    };
    let copied = OwnedGraphics::copy(desc);
    let copied = match copied {
        Ok(copied) => copied,
        Err(e) => return failed(out, E_INVALIDARG, e),
    };
    // ES, HS, LS and fetch have no host-pipeline representation. Check every
    // copied program, including a malformed later slot, before pack lookup.
    if copied.stages[3..].iter().any(|s| s.program.is_some()) {
        return failed(
            out,
            E_NOTIMPL,
            "ES, HS, LS and fetch stages are unsupported",
        );
    }
    #[cfg(windows)]
    {
        let Some(references) = known::references() else {
            return failed(out, E_NOTIMPL, "no shader pack and databases are available");
        };
        let Some(record) = references.lookup(&copied.blobs()) else {
            return failed(
                out,
                E_INVALIDARG,
                "descriptor blobs do not identify a shader-pack record",
            );
        };
        let first_code = copied.stages[1]
            .program
            .as_deref()
            .or(copied.stages[2].program.as_deref());
        let Some(first_code) = first_code else {
            return failed(
                out,
                E_INVALIDARG,
                "graphics descriptor has no VS or mesh program",
            );
        };
        let Some(first_id) = victory_game::shaderpack::program_id(first_code) else {
            return failed(out, E_INVALIDARG, "first graphics program has no shader ID");
        };
        let Some(first) = known::find_program(&first_id) else {
            return failed(
                out,
                E_INVALIDARG,
                "original VS or mesh container was not found",
            );
        };
        if !matches!(
            first.stage,
            victory_shader::HwStage::Vs | victory_shader::HwStage::Ms
        ) {
            return failed(out, E_INVALIDARG, "first graphics program is not VS or MS");
        }
        let pixel = match copied.stages[0].program.as_deref() {
            None => None,
            Some(code) => {
                let Some(id) = victory_game::shaderpack::program_id(code) else {
                    return failed(out, E_INVALIDARG, "pixel program has no shader ID");
                };
                let Some(pixel) = known::find_program(&id) else {
                    return failed(out, E_INVALIDARG, "original pixel container was not found");
                };
                if pixel.stage != victory_shader::HwStage::Ps {
                    return failed(out, E_INVALIDARG, "pixel program is not PS");
                }
                Some(pixel)
            }
        };
        let mesh = first.stage == victory_shader::HwStage::Ms;
        let mut stream = match victory_game::pipelines::stream(
            &record,
            &references.named,
            &first.shader.container,
            mesh,
            pixel.as_ref().map(|p| p.shader.container.as_slice()),
        ) {
            Ok(stream) => stream,
            Err(e) => {
                let why = match e {
                    victory_game::pipelines::Unnamed::DepthStencil => {
                        "depth-stencil state not named"
                    }
                    victory_game::pipelines::Unnamed::Rasterizer => "rasterizer state not named",
                    victory_game::pipelines::Unnamed::Blend => "blend state not named",
                    victory_game::pipelines::Unnamed::Metadata => "pipeline metadata is malformed",
                };
                return failed(out, E_INVALIDARG, why);
            }
        };
        stream.set_root(desc.root as u64);
        let stream_desc = StreamDesc {
            size: stream.bytes().len(),
            stream: stream.bytes().as_ptr(),
        };
        create_stream(this, &stream_desc, iid, out)
    }
    #[cfg(not(windows))]
    {
        let _ = (this, iid);
        failed(
            out,
            E_NOTIMPL,
            "graphics pipeline deserialization needs the Windows shader registry",
        )
    }
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{E_NOINTERFACE, S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    #[derive(Clone)]
    struct PackStage {
        program: Vec<u8>,
        metadata: Option<Vec<u8>>,
    }

    #[derive(Clone)]
    struct PackRecord {
        packet: Vec<u8>,
        metadata: Vec<u8>,
        stages: [Option<PackStage>; 7],
    }

    fn blob(bytes: &[u8]) -> SerializedBlob {
        SerializedBlob {
            data: bytes.as_ptr(),
            size: bytes.len(),
        }
    }

    fn no_blob() -> SerializedBlob {
        SerializedBlob {
            data: std::ptr::null(),
            size: 0,
        }
    }

    fn graphics_metadata() -> Vec<u8> {
        let mut metadata = vec![0u8; 0x54];
        metadata[0x10] = 28; // R8G8B8A8_UNORM
        metadata[0x1c..0x20].copy_from_slice(&u32::MAX.to_le_bytes());
        metadata[0x24..0x27].copy_from_slice(&[40, 1, 3]); // depth, targets, triangles
        metadata[0x28] = 1; // one sample
        metadata[0x38..0x3c].copy_from_slice(&4u32.to_le_bytes()); // empty layout
        metadata
    }

    fn state_names() -> victory_game::pipelines::Named {
        use victory_game::cityhash::city64;
        use victory_game::pipelines::{BLEND, DEPTH, RASTER};
        let mut depth = [0u8; DEPTH];
        depth[..14].copy_from_slice(&[1, 1, 4, 0, 0xff, 0xff, 1, 1, 1, 8, 1, 1, 1, 8]);
        depth[22..].copy_from_slice(&[1, 1]);
        let mut raster = [0u8; RASTER];
        raster[..3].copy_from_slice(&[3, 1, 0]);
        raster[12] = 1;
        let mut blend = [0u8; BLEND];
        for target in blend[4..].chunks_exact_mut(8) {
            target.copy_from_slice(&[0, 2, 1, 1, 2, 1, 1, 15]);
        }
        let mut named = victory_game::pipelines::Named::default();
        named.depth.insert(city64(&depth), depth);
        named.raster.insert(city64(&raster), raster);
        named.blend.insert(city64(&blend), blend);
        named
    }

    fn state_hashes() -> [u64; 3] {
        let named = state_names();
        [
            *named.depth.keys().next().unwrap(),
            *named.raster.keys().next().unwrap(),
            *named.blend.keys().next().unwrap(),
        ]
    }

    /// A minimal SGD5 database with one effect and one of each compact state.
    fn database_bytes() -> Vec<u8> {
        let named = state_names();
        let mut out = victory_game::sgd5::MAGIC.to_vec();
        out.extend(0u64.to_le_bytes()); // file header
        out.extend(0u32.to_le_bytes()); // shared parameter blocks
        out.extend(0u32.to_le_bytes()); // shared strings
        for _ in 0..6 {
            out.extend(0u32.to_le_bytes()); // shader list
        }
        out.extend(1u32.to_le_bytes()); // effects
        out.extend([2, b'E', 0]); // effect name
        out.extend(48u32.to_le_bytes()); // loaded effect size
        for _ in 0..6 {
            out.extend(0u32.to_le_bytes()); // per-stage shader indices
        }
        out.resize(out.len() + 0x50, 0);
        let states: [&[u8]; 3] = [
            named.raster.values().next().unwrap(),
            named.depth.values().next().unwrap(),
            named.blend.values().next().unwrap(),
        ];
        for bytes in states {
            out.extend(1u32.to_le_bytes());
            out.extend(bytes);
        }
        for _ in 0..4 {
            out.extend(0u32.to_le_bytes()); // samplers, techniques, passes, extra
        }
        out.extend(0x8000_0000u32.to_le_bytes()); // shared string table
        for _ in 0..4 {
            out.extend(0u32.to_le_bytes()); // two byte arrays, blocks, technique names
        }
        out
    }

    /// A synthetic pack with the same table and 256-byte program alignment as
    /// the engine's format. No game bytes are used.
    fn pack_bytes(records: &[PackRecord]) -> Vec<u8> {
        const NONE: u32 = u32::MAX;
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        let mut programs: Vec<Vec<u8>> = Vec::new();
        let mut out = victory_game::shaderpack::MAGIC.to_vec();
        out.resize(0x80, 0);
        let hashes = state_hashes();
        for (n, record) in records.iter().enumerate() {
            let packet = blobs.len() as u32;
            blobs.push(record.packet.clone());
            let metadata = blobs.len() as u32;
            blobs.push(record.metadata.clone());
            let mut stages = [(NONE, NONE); 7];
            for (i, stage) in record.stages.iter().enumerate() {
                if let Some(stage) = stage {
                    stages[i].0 = programs.len() as u32;
                    programs.push(stage.program.clone());
                    if let Some(metadata) = &stage.metadata {
                        stages[i].1 = blobs.len() as u32;
                        blobs.push(metadata.clone());
                    }
                }
            }
            out.extend((0x100 + n as u64).to_le_bytes());
            out.extend(packet.to_le_bytes());
            out.extend(metadata.to_le_bytes());
            out.extend((n as u64 + 1).to_le_bytes());
            out.extend((n as u64 + 2).to_le_bytes());
            out.extend(hashes[0].to_le_bytes());
            out.extend(hashes[1].to_le_bytes());
            out.extend(hashes[2].to_le_bytes());
            for (program, metadata) in stages {
                out.extend(program.to_le_bytes());
                out.extend(metadata.to_le_bytes());
            }
        }
        let blob_bytes: usize = blobs.iter().map(Vec::len).sum();
        let program_bytes = programs.len() * 0x100;
        for (at, value) in [
            (0x50, records.len() as u32),
            (0x54, 0),
            (0x58, blobs.len() as u32),
            (0x5c, programs.len() as u32),
            (0x60, blob_bytes as u32),
            (0x64, program_bytes as u32),
        ] {
            out[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let mut at = 0u32;
        for blob in &blobs {
            out.extend(at.to_le_bytes());
            out.extend((blob.len() as u32).to_le_bytes());
            at += blob.len() as u32;
        }
        for (i, program) in programs.iter().enumerate() {
            out.extend(((i * 0x100) as u32).to_le_bytes());
            out.extend((program.len() as u32).to_le_bytes());
        }
        for blob in blobs {
            out.extend(blob);
        }
        let program_base = out.len();
        for (i, program) in programs.into_iter().enumerate() {
            out.resize(program_base + i * 0x100, 0);
            out.extend(program);
        }
        out.resize(program_base + program_bytes, 0);
        out
    }

    fn native_code(tag: u32) -> Vec<u8> {
        let words = [
            0xd580_0000 | (tag & 0xffff),
            0x03ff_0000,
            tag,
            0xd580_0000 | (tag & 0xffff),
            0x03ff_0000,
            tag,
            0xbf81_0000, // s_endpgm
        ];
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A one-program FSSM/XBCH/DXIL container. Stage data is all-zero except
    /// for absent pixel export patches, which the native parser requires.
    fn full_container(stage: victory_shader::HwStage, tag: u32) -> Vec<u8> {
        const ABSENT: u64 = 0xdead_beef_dead_beef;
        let slot = match stage {
            victory_shader::HwStage::Vs => 0x28,
            victory_shader::HwStage::Ps => 0x30,
            victory_shader::HwStage::Ms => 0x48,
            _ => panic!("test stage"),
        };
        let code = native_code(tag);
        let stage_len = match stage {
            victory_shader::HwStage::Vs => 0x18c,
            victory_shader::HwStage::Ps => 0x14c + 8 * (4 + 10 * 10 * 4),
            victory_shader::HwStage::Ms => 0x450,
            _ => unreachable!(),
        };
        let mut payload = vec![0u8; 0x68];
        payload[..8].copy_from_slice(&6u64.to_le_bytes());
        for at in (8..0x68).step_by(8) {
            payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        let record = payload.len() as u64;
        payload[slot..slot + 8].copy_from_slice(&record.to_le_bytes());
        let code_at = record + 0x54 + stage_len as u64;
        payload.extend(code_at.to_le_bytes());
        payload.extend((code.len() as u64).to_le_bytes());
        payload.resize(record as usize + 0x14, 0);
        let flags: u32 = if stage == victory_shader::HwStage::Ps {
            1 << 5
        } else {
            0
        };
        payload.extend(flags.to_le_bytes());
        payload.resize(record as usize + 0x50, 0);
        payload.extend((28u32 | 31 << 20).to_le_bytes());
        let mut stage_data = vec![0u8; stage_len];
        if stage == victory_shader::HwStage::Ps {
            for mrt in 0..8 {
                let at = 0x14c + mrt * (4 + 10 * 10 * 4);
                stage_data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            }
        }
        payload.extend(stage_data);
        payload.extend(code);
        let mut fssm = b"FSSM".to_vec();
        fssm.extend(0x101u32.to_le_bytes());
        fssm.extend((payload.len() as u64).to_le_bytes());
        fssm.extend(payload);
        let mut packed = vec![0u8; zlib_rs::compress_bound(fssm.len())];
        let (packed, rc) =
            zlib_rs::compress_slice(&mut packed, &fssm, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let mut native = b"XBCH".to_vec();
        native.extend(3u32.to_le_bytes());
        native.extend((packed.len() as u64).to_le_bytes());
        native.extend((fssm.len() as u64).to_le_bytes());
        native.extend_from_slice(packed);
        let mut part = vec![0u8; 0x18];
        part.extend(b"XDAT");
        part.extend(1u32.to_le_bytes());
        part.extend(0x24u32.to_le_bytes());
        part.extend(0x0du32.to_le_bytes());
        part.extend(0x30u32.to_le_bytes());
        part.extend((native.len() as u32).to_le_bytes());
        part.extend(native);
        victory_shader::dxbc::build(&[(victory_shader::FourCC::DXIL, &part)])
    }

    fn pack_record(first: Vec<u8>, mesh: bool, pixel: Vec<u8>) -> PackRecord {
        let mut stages: [Option<PackStage>; 7] = std::array::from_fn(|_| None);
        stages[0] = Some(PackStage {
            program: pixel,
            metadata: Some(b"pixel metadata".to_vec()),
        });
        stages[if mesh { 2 } else { 1 }] = Some(PackStage {
            program: first,
            metadata: Some(b"first-stage metadata".to_vec()),
        });
        PackRecord {
            packet: b"pipeline packet".to_vec(),
            metadata: graphics_metadata(),
            stages,
        }
    }

    fn graphics_descriptor(record: &PackRecord) -> GraphicsDescriptor {
        GraphicsDescriptor {
            root: 0x1234 as This,
            packet: blob(&record.packet),
            metadata: blob(&record.metadata),
            stages: std::array::from_fn(|i| SerializedStage {
                program: record.stages[i]
                    .as_ref()
                    .map_or_else(no_blob, |s| blob(&s.program)),
                metadata: record.stages[i]
                    .as_ref()
                    .and_then(|s| s.metadata.as_deref())
                    .map_or_else(no_blob, blob),
            }),
        }
    }

    static REFERENCE_TESTS: Mutex<()> = Mutex::new(());

    struct ResetReferences;
    impl Drop for ResetReferences {
        fn drop(&mut self) {
            known::set_test_references(None);
        }
    }

    fn compute_parts() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut packet = vec![0u8; 0x1c];
        packet[0x0c..0x12].copy_from_slice(&[8, 0, 2, 0, 1, 0]);
        packet[0x14..0x18].copy_from_slice(&3u32.to_le_bytes());
        let pipeline_metadata = b"compute pipeline metadata".to_vec();
        let code = [0x00, 0x00, 0x81, 0xbf].to_vec();
        let mut metadata = vec![0u8; 0x38];
        metadata[..4].copy_from_slice(&0x403u32.to_le_bytes());
        let size = (metadata.len() - 0x14) as u32;
        metadata[4..8].copy_from_slice(&size.to_le_bytes());
        metadata[8..12].copy_from_slice(&1u32.to_le_bytes());
        metadata[16] = 0x40;
        metadata[0x18] = 0x43;
        (packet, pipeline_metadata, code, metadata)
    }

    #[test]
    fn compute_deserialize_slot_builds_accc_and_clears_out_on_failure() {
        type Deserialize =
            extern "system" fn(This, *const ComputeDescriptor, *const Iid, *mut This) -> HRESULT;
        let deserialize = slot::<Deserialize>(crate::device::device(), 0x218);
        let (packet, metadata, code, program_metadata) = compute_parts();
        let desc = ComputeDescriptor {
            root: std::ptr::null(),
            packet: blob(&packet),
            metadata: blob(&metadata),
            program: blob(&code),
            program_metadata: blob(&program_metadata),
        };
        let mut out = std::ptr::null();
        assert_eq!(
            deserialize(crate::device::device(), &desc, &PIPELINE_IIDS[0], &mut out),
            S_OK
        );
        assert!(!out.is_null());
        let kept = shaders(out);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].0, "compute");
        let container = victory_shader::Container::parse(&kept[0].1).unwrap();
        let part = container.part(victory_shader::FourCC::ACCC).unwrap();
        let programs = victory_shader::native_programs(part.data).unwrap();
        assert_eq!(programs.len(), 1);
        assert_eq!(programs[0].stage, victory_shader::HwStage::Cs);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(out, 0x10)(out), 0);

        let mut bad = desc;
        bad.program.data = 1usize as *const u8;
        let mut failed_out = crate::device::device();
        assert_eq!(
            deserialize(
                crate::device::device(),
                &bad,
                &PIPELINE_IIDS[0],
                &mut failed_out
            ),
            E_INVALIDARG
        );
        assert!(failed_out.is_null());
        let mut bad_metadata = program_metadata.clone();
        bad_metadata[8..12].copy_from_slice(&2u32.to_le_bytes());
        let bad = ComputeDescriptor {
            program_metadata: blob(&bad_metadata),
            ..desc
        };
        let mut failed_out = crate::device::device();
        assert_eq!(
            deserialize(
                crate::device::device(),
                &bad,
                &PIPELINE_IIDS[0],
                &mut failed_out
            ),
            E_INVALIDARG
        );
        assert!(failed_out.is_null());
        let mut failed_out = crate::device::device();
        assert_eq!(
            deserialize(
                crate::device::device(),
                std::ptr::null(),
                &PIPELINE_IIDS[0],
                &mut failed_out
            ),
            E_INVALIDARG
        );
        assert!(failed_out.is_null());
        let mut failed_out = crate::device::device();
        assert_eq!(
            deserialize(crate::device::device(), &desc, &[0; 16], &mut failed_out),
            E_NOINTERFACE
        );
        assert!(failed_out.is_null());
    }

    #[test]
    fn graphics_deserialize_slot_restores_vs_and_ms_and_rejects_bad_blobs() {
        type Deserialize =
            extern "system" fn(This, *const GraphicsDescriptor, *const Iid, *mut This) -> HRESULT;
        let deserialize = slot::<Deserialize>(crate::device::device(), 0x1c8);
        let vs_code = native_code(0x101);
        let ps_code = native_code(0x102);
        let ms_code = native_code(0x103);
        let vs_container = full_container(victory_shader::HwStage::Vs, 0x101);
        let ps_container = full_container(victory_shader::HwStage::Ps, 0x102);
        let ms_container = full_container(victory_shader::HwStage::Ms, 0x103);
        known::register_container(&vs_container);
        known::register_container(&ps_container);
        known::register_container(&ms_container);
        let vertex = pack_record(vs_code.clone(), false, ps_code.clone());
        let mesh = pack_record(ms_code.clone(), true, ps_code.clone());
        let mut no_pixel = vertex.clone();
        no_pixel.stages[0] = None;
        let pack = pack_bytes(&[vertex.clone(), mesh.clone(), no_pixel.clone()]);
        let parsed = victory_game::shaderpack::Pack::parse(&pack).unwrap();
        let parsed_records: Vec<_> = parsed.graphics().collect();
        assert_eq!(parsed_records.len(), 3);
        for (g, r) in parsed_records.iter().zip([&vertex, &mesh, &no_pixel]) {
            assert_eq!(g.packet, r.packet);
            assert_eq!(g.metadata, r.metadata);
            for (a, b) in g.stages.iter().zip(r.stages.iter()) {
                match (a, b) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        assert_eq!(a.program, b.program);
                        assert_eq!(a.metadata, b.metadata.as_deref());
                    }
                    _ => panic!("stage presence differs"),
                }
            }
        }
        let references = Arc::new(known::References::from_pack(&pack, state_names()).unwrap());
        let _reference_test = REFERENCE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        known::set_test_references(Some(references));
        let _reset = ResetReferences;

        for (record, first, stage) in [
            (&vertex, &vs_container, "vertex"),
            (&mesh, &ms_container, "mesh"),
            (&no_pixel, &vs_container, "vertex"),
        ] {
            let desc = graphics_descriptor(record);
            let copied = OwnedGraphics::copy(desc).unwrap();
            assert!(
                known::references()
                    .unwrap()
                    .lookup(&copied.blobs())
                    .is_some()
            );
            let first_code = copied.stages[1]
                .program
                .as_deref()
                .or(copied.stages[2].program.as_deref())
                .unwrap();
            let first_id = victory_game::shaderpack::program_id(first_code).unwrap();
            assert!(known::find_program(&first_id).is_some());
            let mut out = std::ptr::null();
            assert_eq!(
                deserialize(crate::device::device(), &desc, &PIPELINE_IIDS[0], &mut out),
                S_OK
            );
            let mut expected = vec![(stage, first.clone())];
            if record.stages[0].is_some() {
                expected.push(("pixel", ps_container.clone()));
            }
            assert_eq!(shaders(out), expected);
            assert_eq!(slot::<extern "system" fn(This) -> u32>(out, 0x10)(out), 0);
        }

        let mut mismatch = vertex.clone();
        mismatch.packet[0] ^= 1;
        let mut out = crate::device::device();
        assert_eq!(
            deserialize(
                crate::device::device(),
                &graphics_descriptor(&mismatch),
                &PIPELINE_IIDS[0],
                &mut out
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());

        for stage in 3..7 {
            let mut unsupported = vertex.clone();
            unsupported.stages[stage] = Some(PackStage {
                program: native_code(0x104 + stage as u32),
                metadata: None,
            });
            let mut out = crate::device::device();
            assert_eq!(
                deserialize(
                    crate::device::device(),
                    &graphics_descriptor(&unsupported),
                    &PIPELINE_IIDS[0],
                    &mut out
                ),
                E_NOTIMPL
            );
            assert!(out.is_null());
        }

        let mut unreadable = graphics_descriptor(&vertex);
        unreadable.stages[6].program.data = 1usize as *const u8;
        unreadable.stages[6].program.size = 4;
        let mut out = crate::device::device();
        assert_eq!(
            deserialize(
                crate::device::device(),
                &unreadable,
                &PIPELINE_IIDS[0],
                &mut out
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());

        let mut orphan = graphics_descriptor(&vertex);
        orphan.stages[6].metadata = blob(b"metadata without a program");
        let mut out = crate::device::device();
        assert_eq!(
            deserialize(
                crate::device::device(),
                &orphan,
                &PIPELINE_IIDS[0],
                &mut out
            ),
            E_INVALIDARG
        );
        assert!(out.is_null());
    }

    #[cfg(windows)]
    #[test]
    fn graphics_references_load_pack_databases_and_containers_from_files() {
        type Deserialize =
            extern "system" fn(This, *const GraphicsDescriptor, *const Iid, *mut This) -> HRESULT;
        let dir = tempfile::tempdir().unwrap();
        let pack_path = dir.path().join("shaders.pack");
        let database_path = dir.path().join("states.sgd5");
        let container_path = dir.path().join("containers.bin");
        let vs_container = full_container(victory_shader::HwStage::Vs, 0x201);
        let ps_container = full_container(victory_shader::HwStage::Ps, 0x202);
        let record = pack_record(native_code(0x201), false, native_code(0x202));
        std::fs::write(&pack_path, pack_bytes(&[record.clone()])).unwrap();
        std::fs::write(&database_path, database_bytes()).unwrap();
        let mut containers = vs_container.clone();
        containers.extend(ps_container.clone());
        std::fs::write(&container_path, containers).unwrap();

        let references = Arc::new(
            known::References::load(&pack_path, &[database_path], &[container_path]).unwrap(),
        );
        assert_eq!(references.named.depth.len(), 1);
        assert_eq!(references.named.raster.len(), 1);
        assert_eq!(references.named.blend.len(), 1);
        let _reference_test = REFERENCE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        known::set_test_references(Some(references));
        let _reset = ResetReferences;
        let desc = graphics_descriptor(&record);
        let deserialize = slot::<Deserialize>(crate::device::device(), 0x1c8);
        let mut out = std::ptr::null();
        assert_eq!(
            deserialize(crate::device::device(), &desc, &PIPELINE_IIDS[0], &mut out),
            S_OK
        );
        assert_eq!(
            shaders(out),
            [("vertex", vs_container), ("pixel", ps_container)]
        );
    }
}
