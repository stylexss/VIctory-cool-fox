//! End-to-end checks for title-index to physical-view-slot remapping. The
//! synthetic programs run on D3D12 (hardware and WARP where available), and
//! every emitted container is checked by dxil.dll when it is installed.

use super::super::VIEW_DYNAMIC_TAG;
use super::super::host::{Dispatch, Host, Root, Stride, View};
use super::super::shader::Shader;
use super::super::validator;
use super::super::{
    HostShader, SLOT_STRIDES, SLOT_TABLE_STRIDES, SLOT_VIEW_MAP, SLOT_VIEW_MAP_COUNT,
};
use super::{Parts, TEST_VIEW_LIMIT, TEST_VIEW_REMAP, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const HIGH: u32 = 0x10_0001;

struct Remap;

impl Remap {
    fn on() -> Self {
        TEST_VIEW_REMAP.set(Some(true));
        Self
    }

    fn off() -> Self {
        TEST_VIEW_REMAP.set(Some(false));
        Self
    }
}

impl Drop for Remap {
    fn drop(&mut self) {
        TEST_VIEW_REMAP.set(None);
    }
}

struct ViewLimit;

impl ViewLimit {
    fn at(limit: u32) -> Self {
        TEST_VIEW_LIMIT.set(Some(limit));
        Self
    }
}

impl Drop for ViewLimit {
    fn drop(&mut self) {
        TEST_VIEW_LIMIT.set(None);
    }
}

struct RawViews;

impl RawViews {
    fn at(first: u32) -> Self {
        super::super::shader::RAW_VIEWS_HERE.set(Some(first));
        Self
    }
}

impl Drop for RawViews {
    fn drop(&mut self) {
        super::super::shader::RAW_VIEWS_HERE.set(None);
    }
}

fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

fn used(kind: ResourceType, slot: u8, user_data: u8, stride: u32) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride,
        dwords: 4,
        user_data,
        slot,
    }
}

const fn load4(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0xF408_0000 | (dst as u32) << 6 | (base as u32) >> 1,
        0xFA00_0000 | offset,
    ]
}

fn validate(mut dxil: Vec<u8>) -> Vec<u8> {
    if let Ok(mut validator) =
        validator::Validator::load(validator::Validator::default_path().as_deref())
    {
        validator
            .validate(&mut dxil)
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; view-remap validation skipped");
    }
    dxil
}

fn lower_words(words: &[u32], layout: Vec<RootParam>, used: Vec<UsedResource>) -> HostShader {
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    HostShader {
        stage: HwStage::Cs,
        dxil: validate(lowered.dxil),
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    }
}

/// A table SRV at s0 and a table UAV at s1. Both accesses are scalar; the
/// output is at element zero, so all lanes write the same answer.
fn table_shader() -> HostShader {
    let mut words = vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
    ];
    words.extend(load4(8, 4, 0));
    words.extend(load4(12, 6, 0));
    words.extend([
        0xE030_2000,
        0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0
        0xE070_0000,
        0x8003_0200, // buffer_store_dword v2, v0, s[12:15], 0
        S_ENDPGM,
    ]);
    lower_words(
        &words,
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            used(ResourceType::Srv, 0, 0, 4),
            used(ResourceType::Uav, 1, 1, 4),
        ],
    )
}

/// A scalar ResourceHeap index (a root constant shifted by five) and a table
/// UAV. The indexed load asks `SLOT_STRIDES` for the picked view's element size.
fn resource_heap_shader() -> HostShader {
    let words = [
        0x8F08_8500, // s_lshl_b32 s8, s0, 5
        0xBE89_0380, // s_mov_b32 s9, 0
        0xBE84_0302, // s_mov_b32 s4, s2
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0301, // s_mov_b32 s6, s1
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF408_0302,
        0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0
        0xF408_0403,
        0x1000_0000, // s_load_dwordx4 s[16:19], s[6:7], s8
        0xE030_2000,
        0x8004_0200, // buffer_load_dword v2, v0, s[16:19], 0 idxen
        0xE070_0000,
        0x8003_0200, // buffer_store_dword v2, v0, s[12:15], 0
        S_ENDPGM,
    ];
    lower_words(
        &words,
        vec![
            root(RootType::Constants, 0, 0),
            root(RootType::ResourceHeap, 1, 1),
            root(RootType::Table, 2, 2),
        ],
        vec![used(ResourceType::Uav, 2, 2, 4)],
    )
}

/// A waterfall over two buffer descriptors: lanes below 16 choose the first,
/// lanes 16..23 the second. Each reads its own element and writes it to the
/// output descriptor, so a uniform (first-lane-only) map is not enough.
fn per_lane_table_shader() -> HostShader {
    let mut second = used(ResourceType::Srv, 0, 0, 4);
    second.table_offset_dwords = 32;
    let mut output = used(ResourceType::Uav, 0, 0, 4);
    output.table_offset_dwords = 64;
    lower_words(
        crate::resource::tests::WATERFALL_JOINED_BUFFER_WAVE32,
        vec![root(RootType::Table, 0, 0)],
        vec![used(ResourceType::Srv, 0, 0, 4), second, output],
    )
}

fn user_data(shader: &HostShader) -> Vec<u32> {
    let mut values = vec![0; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        values[u.index as usize] = match u.root {
            RootType::Table if u.slot != 0 => VIEW_DYNAMIC_TAG | 3 * 32,
            RootType::Constants => HIGH,
            _ => 0,
        };
    }
    values
}

fn set_user(values: &mut [u32], shader: &HostShader, root: RootType, slot: u8, value: u32) {
    let u = shader
        .user_data
        .iter()
        .find(|u| u.root == root && u.slot == slot)
        .unwrap_or_else(|| panic!("missing user data for {root:?} s{slot}"));
    values[u.index as usize] = value;
}

fn view_map(null: u32) -> Vec<u32> {
    vec![null; SLOT_VIEW_MAP_COUNT as usize]
}

fn placeholders(n: u32) -> Vec<View<'static>> {
    const ZEROS: [u32; 16] = [0; 16];
    (0..n)
        .map(|_| View::Buffer {
            data: &ZEROS,
            stride: Stride::Raw,
        })
        .collect()
}

struct Runner<'a> {
    host: Host,
    root: windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
    pso: windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    shader: &'a HostShader,
}

impl<'a> Runner<'a> {
    fn new(shader: &'a HostShader, warp: bool) -> Result<Self, String> {
        let host = Host::new(warp).map_err(|e| format!("warp={warp}: no device: {e}"))?;
        let (root, pso) = host
            .compute_pipeline(shader)
            .map_err(|e| format!("warp={warp}: pipeline: {e}"))?;
        Ok(Self {
            host,
            root,
            pso,
            shader,
        })
    }

    fn run(
        &self,
        values: &[u32],
        map: &[u32],
        strides: &[u32],
        views: &[View<'_>],
        output: usize,
    ) -> Vec<u32> {
        assert!(self.shader.root_cbvs.is_empty());
        assert!(self.shader.root_uavs.is_empty());
        let mut roots = vec![(0, Root::Constants(values.to_vec()))];
        let mut slots = self.shader.root_srvs.clone();
        slots.sort_unstable();
        slots.dedup();
        for (param, slot) in slots.into_iter().enumerate() {
            let data = match slot {
                SLOT_VIEW_MAP => map,
                SLOT_STRIDES | SLOT_TABLE_STRIDES => strides,
                other => panic!("unexpected internal SRV t{other}"),
            };
            roots.push((
                param as u32 + 1,
                Root::View {
                    srv: true,
                    data: data.to_vec(),
                },
            ));
        }
        self.host
            .dispatch(
                &self.root,
                &self.pso,
                &Dispatch {
                    roots,
                    views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("D3D12 dispatch")
            .remove(output)
    }
}

#[test]
fn identity_table_control() {
    let _remap = Remap::off();
    let _serial = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let shader = table_shader();
    assert!(shader.root_srvs.is_empty());
    let input = [11u32, 12, 13, 14];
    let mut views = placeholders(4);
    views[1] = View::Buffer {
        data: &input,
        stride: Stride::Raw,
    };
    views[3] = View::RawUav(8);
    let mut values = user_data(&shader);
    set_user(&mut values, &shader, RootType::Table, 0, 32);
    set_user(&mut values, &shader, RootType::Table, 1, 96);
    let Ok(runner) = Runner::new(&shader, false) else {
        return;
    };
    let got = runner.run(&values, &[], &[], &views, 0);
    assert_eq!(got[0], 11, "identity control: {got:#x?}");
}

#[test]
fn high_original_table_indices_dynamic_bypass_and_null_clamp() {
    let _remap = Remap::on();
    let _limit = ViewLimit::at(7);
    let _serial = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let shader = table_shader();
    assert!(shader.root_srvs.contains(&SLOT_VIEW_MAP));
    assert!(!shader.root_srvs.contains(&SLOT_STRIDES));
    assert!(!shader.root_srvs.contains(&SLOT_TABLE_STRIDES));

    const NULL: u32 = 7;
    const UNMAPPED: u32 = 0x10_0002;
    const BROKEN: u32 = 0x10_0003;
    let mut map = view_map(NULL);
    map[HIGH as usize] = 1;
    map[2] = 1; // A tagged dynamic index 2 must not use this mapping.
    map[UNMAPPED as usize] = NULL;
    map[BROKEN as usize] = u32::MAX; // The final physical clamp must catch this.

    let input = [11u32, 12, 13, 14, 15, 16, 17, 18];
    let dynamic = [22u32, 23, 24, 25, 26, 27, 28, 29];
    let mut views = placeholders(NULL + 1);
    views[1] = View::Buffer {
        data: &input,
        stride: Stride::Raw,
    };
    views[2] = View::Buffer {
        data: &dynamic,
        stride: Stride::Raw,
    };
    views[3] = View::RawUav(8);

    for (label, first, expected) in [
        ("high title index", HIGH * 32, 11),
        ("dynamic physical index", VIEW_DYNAMIC_TAG | 2 * 32, 22),
        ("unmapped title index", UNMAPPED * 32, 0),
        ("physical null clamp", BROKEN * 32, 0),
    ] {
        let mut values = user_data(&shader);
        set_user(&mut values, &shader, RootType::Table, 0, first);
        for warp in [false, true] {
            let runner = match Runner::new(&shader, warp) {
                Ok(runner) => runner,
                Err(e) => {
                    eprintln!("{label} warp={warp} skipped: {e}");
                    continue;
                }
            };
            let got = runner.run(&values, &map, &[], &views, 0);
            assert_eq!(
                got[0], expected,
                "{label} (warp={warp}): wrong mapped view; user={values:#x?}, map[high]={:#x}, out={got:#x?}",
                map[HIGH as usize]
            );
        }
    }
}

#[test]
fn resource_heap_stride_uses_the_physical_slot() {
    let _remap = Remap::on();
    let _limit = ViewLimit::at(15);
    let _serial = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let shader = resource_heap_shader();
    assert!(shader.root_srvs.contains(&SLOT_VIEW_MAP));
    assert!(shader.root_srvs.contains(&SLOT_STRIDES));

    const NULL: u32 = 15;
    let mut map = view_map(NULL);
    map[HIGH as usize] = 1;
    let input = [100u32, 101, 102, 103, 104, 105, 106, 107];
    let mut views = placeholders(NULL + 1);
    views[1] = View::Buffer {
        data: &input,
        stride: Stride::Raw,
    };
    views[3] = View::RawUav(8);
    let mut strides = vec![0u32; NULL as usize + 1];
    strides[1] = 8; // The title slot HIGH deliberately has no stride entry.

    for warp in [false, true] {
        let runner = match Runner::new(&shader, warp) {
            Ok(runner) => runner,
            Err(e) => {
                eprintln!("stride test skipped: {e}");
                continue;
            }
        };
        let got = runner.run(&user_data(&shader), &map, &strides, &views, 0);
        assert_eq!(got[0], 100, "element zero of the mapped 8-byte element");
    }
}

#[test]
fn table_mapping_is_per_lane() {
    let _remap = Remap::on();
    let _limit = ViewLimit::at(7);
    let _serial = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let shader = per_lane_table_shader();
    assert!(shader.root_srvs.contains(&SLOT_VIEW_MAP));
    assert!(!shader.root_srvs.contains(&SLOT_STRIDES));

    let mut map = view_map(7);
    map[HIGH as usize] = 1;
    map[(HIGH + 1) as usize] = 2;
    map[(HIGH + 2) as usize] = 3;
    let first: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let second: Vec<u32> = (0..32).map(|i| 200 + i).collect();
    let mut views = placeholders(4);
    views[1] = View::Buffer {
        data: &first,
        stride: Stride::Raw,
    };
    views[2] = View::Buffer {
        data: &second,
        stride: Stride::Raw,
    };
    views[3] = View::RawUav(32);
    let mut values = user_data(&shader);
    set_user(&mut values, &shader, RootType::Table, 0, HIGH * 32);
    let mut expected = [0u32; 32];
    for lane in 0..16 {
        expected[lane] = first[lane];
    }
    for lane in 16..24 {
        expected[lane] = second[lane];
    }

    for warp in [false, true] {
        let runner = match Runner::new(&shader, warp) {
            Ok(runner) => runner,
            Err(e) => {
                eprintln!("per-lane test warp={warp} skipped: {e}");
                continue;
            }
        };
        let got = runner.run(&values, &map, &[], &views, 0);
        assert_eq!(got, expected, "each lane used its own mapped descriptor");
    }
}

#[test]
fn raw_twins_are_selected_after_the_physical_remap() {
    let _remap = Remap::on();
    let _limit = ViewLimit::at(31);
    let _raw = RawViews::at(16);
    let _serial = super::super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let shader = table_shader();
    assert!(shader.root_srvs.contains(&SLOT_VIEW_MAP));

    const NULL: u32 = 31;
    let mut map = view_map(NULL);
    map[HIGH as usize] = 1;
    map[(HIGH + 16) as usize] = NULL; // Twins-before-remap would read this null view.
    let input = [77u32, 78, 79, 80];
    let mut views = placeholders(NULL + 1);
    views[17] = View::Buffer {
        data: &input,
        stride: Stride::Raw,
    };
    views[19] = View::RawUav(8); // Raw twin of dynamic output slot 3.
    let mut values = user_data(&shader);
    set_user(&mut values, &shader, RootType::Table, 0, HIGH * 32);

    for warp in [false, true] {
        let runner = match Runner::new(&shader, warp) {
            Ok(runner) => runner,
            Err(e) => {
                eprintln!("raw-twin test warp={warp} skipped: {e}");
                continue;
            }
        };
        let got = runner.run(&values, &map, &[], &views, 0);
        assert_eq!(got[0], 77, "the mapped slot's raw twin was read");
    }
}

#[test]
fn sampler_heaps_do_not_gain_a_view_map() {
    let sampler = || {
        let mut shader = Shader::new(false);
        let index = shader.m.i32(1_100_000);
        let entry = shader.entry;
        shader.heap_handle_at(entry, index, true, false, (14, 0), false);
        shader.m.terminate(entry, super::super::bitcode::Term::Ret);
        let srvs = shader.root_srvs.iter().map(|r| r.0).collect::<Vec<_>>();
        let dxil = shader.finish();
        (srvs, validate(dxil))
    };
    let _off = Remap::off();
    let identity = sampler();
    drop(_off);
    let _on = Remap::on();
    let remapped = sampler();
    assert!(identity.0.is_empty());
    assert!(remapped.0.is_empty());
    assert_eq!(identity.1, remapped.1, "sampler lowering must be unchanged");
}
