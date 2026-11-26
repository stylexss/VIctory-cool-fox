//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

fn with_lds(mut native: NativeProgram, bytes: u32, threads: u32) -> NativeProgram {
    let StageIo::Cs(cs) = &mut native.io else {
        unreachable!()
    };
    cs.rsrc2 = cs.rsrc2 & !(0x1ff << 15) | ((bytes / 512) & 0x1ff) << 15;
    cs.threads = [threads, 1, 1];
    native
}

fn lower_raw(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<lower::Lowered, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    lowered
}

fn analyze(
    native: &NativeProgram,
    p: &ir::Program,
) -> Result<super::lds::LdsAnalysis, ShaderError> {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let StageIo::Cs(cs) = native.io else {
        unreachable!()
    };
    super::lds::analyze(p, &st, &res, &io.inputs, cs.threads)
}

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(
        &lower::Parts {
            native,
            p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        },
        counted,
    );
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| {
        if w >> 25 == 28 {
            w & 0x01FF_FFFF | 50 << 25
        } else {
            w
        }
    }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.name() == "v_add_f16")
            .count(),
        6
    );
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide =
        |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(
        tree[0], in_a_row,
        "these terms tell the tree from another order"
    );
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!(
                "the hardware device does not take this program (waves of 32?): {e}; not run"
            );
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(
        out[0][0],
        u32::from(tree[0]),
        "tree {:#x}, in a row {in_a_row:#x}",
        tree[0]
    );
    eprintln!(
        "ran on the hardware device: the sum {:#x} of the console's tree",
        tree[0]
    );
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [
        (0, 0, 0),
        (37, 4, 0),
        (63, 4, 0),
        (64, 0, 1),
        (37, 5, 1),
        (64, 9, 1),
    ] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!(
                "the hardware device does not take this program (waves of 64?): {e}; not run"
            );
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00,      // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000,      // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A,      // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| {
        if w >> 25 == 28 {
            w & 0x01FF_FFFF | 50 << 25
        } else {
            w
        }
    }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16)
            .map(|t| {
                if u32::from(t) < from {
                    0
                } else {
                    0x3C00 + 37 * t
                }
            })
            .collect();
        while tree.len() > 1 {
            tree = tree
                .chunks(2)
                .map(|c| narrow(wide(c[0]) + wide(c[1])))
                .collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0,           // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| {
        if w >> 25 == 28 {
            w & 0x01FF_FFFF | 50 << 25
        } else {
            w
        }
    }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| {
                if t < stay {
                    (0x3C00 + 37 * t) as u16
                } else {
                    0
                }
            })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(
            got,
            u32::from(tree[0]),
            "{stay} lanes stay: got {got:#x}, the console's tree {:#x}",
            tree[0]
        );
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_add_f16")
    );
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [
        (0xBF88_0000, "s_cbranch_execz"),
        (0xBF84_0000, "s_cbranch_scc0"),
    ] {
        a_wave_or_inside(skip, name);
    }
}

struct EnvRestore(Vec<(&'static str, Option<std::ffi::OsString>)>);

impl Drop for EnvRestore {
    fn drop(&mut self) {
        for (name, value) in &self.0 {
            // SAFETY: the test holds `ONE_AT_A_TIME`, and no other test in
            // this module changes these variables without the same lock.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }
}

fn set_env(name: &'static str, value: Option<&str>) -> EnvRestore {
    let old = std::env::var_os(name);
    // SAFETY: the caller holds `ONE_AT_A_TIME`.
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
    EnvRestore(vec![(name, old)])
}

/// The public emitter on a 32-lane host, with only wave-wide widening able to
/// translate the fixture (the local and deep-skip fallbacks are off).
fn emitted_without_other_fallbacks(native: &NativeProgram) -> Result<HostShader, ShaderError> {
    let bytes = crate::dxbc::build(&[]);
    let c = crate::Container::parse(&bytes).expect("empty container");
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let emitted = super::emit(&c, native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(was);
    emitted
}

#[test]
fn forward_widen_is_auto_enabled_for_one_guest_wave() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _wide = set_env("VICTORY_WAVE_WIDE", None);
    let _local = set_env("VICTORY_WAVE_LOCAL", Some("0"));
    let _deep = set_env("VICTORY_WAVE_DEEP_SKIPS", Some("0"));
    let native = program(0xBF88_0000);
    let shader =
        emitted_without_other_fallbacks(&native).expect("forward widening translates on wave32");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

#[test]
fn wave_wide_zero_disables_automatic_widen_policy() {
    use std::ffi::OsStr;
    assert!(super::wide_enabled(false, true, None));
    assert!(!super::wide_enabled(false, true, Some(OsStr::new("0"))));
    assert!(super::wide_enabled(false, false, Some(OsStr::new("1"))));
    assert_eq!(
        super::wide_policy(Some(OsStr::new("0")), false),
        super::WidePolicy::Explicit
    );
    assert_eq!(super::wide_policy(None, false), super::WidePolicy::Acyclic);
    assert_eq!(
        super::wide_policy(None, true),
        super::WidePolicy::DriverLoop
    );
}

#[test]
fn automatic_widen_refuses_a_backward_branch() {
    let block = |exit| ir::Block {
        offset: 0,
        preds: Vec::new(),
        phis: Vec::new(),
        insts: Vec::new(),
        exit,
    };
    let p = ir::Program {
        wave64: true,
        vgprs: 1,
        blocks: vec![
            block(ir::Exit::Jump(1)),
            block(ir::Exit::Branch {
                taken: 1,
                not_taken: 2,
            }),
            block(ir::Exit::End),
        ],
        inputs: Vec::new(),
    };
    let rpo = [0, 1, 2];
    assert!(!super::forward_branch(&p, 1, &rpo));
    let forward = ir::Program {
        wave64: true,
        vgprs: 1,
        blocks: vec![
            block(ir::Exit::Branch {
                taken: 1,
                not_taken: 2,
            }),
            block(ir::Exit::End),
            block(ir::Exit::End),
        ],
        inputs: Vec::new(),
    };
    assert!(super::forward_branch(&forward, 0, &rpo));
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!(
                "the hardware device does not take this program (waves of 32?): {e}; not run"
            );
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [
        (64u32, u32::MAX),
        (40, 0x000F_FFFF),
        (33, 0x0001_FFFF),
        (10, 0x1F),
        (1, 1),
    ] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [
        (32u32, 0u32, u32::MAX),
        (10, 0, 0x3FF),
        (0, 0, 0),
        (10, 1, 5),
    ] {
        let Some(got) = on_the_card(&shader, [below, other]) else {
            return;
        };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| {
            p.blocks[b]
                .insts
                .last()
                .is_some_and(|i| i.name() == "s_cbranch_execz")
        })
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(
        lower::branches_around(&st, &lower::take_needs()),
        Some(vec![branch])
    );
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [
        (0u32, 7u32, 1u32),
        (10, 7, 2),
        (10, 3, 1),
        (32, 3, 1),
        (32, 7, 2),
    ] {
        let Some(got) = on_the_card(&shader, [below, s1]) else {
            return;
        };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!(
        "ran on the hardware device: the inner test's SCC for every lane once some lane is inside"
    );
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000,
        0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        return;
    };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants))],
                    views: &[View::RawUav(68)],
                    samplers: &[],
                    groups: [2, 1, 1],
                },
            )
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(
                word,
                u32::from(i < active) + u32::from(i + 64 < active),
                "count {count}, word {i}"
            );
        }
    }
}

#[test]
fn a_ds_returning_atomic_reserves_a_wave_total_under_the_first_lane() {
    let native = native(&[
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE88_106A, // s_bcnt1_i32_b32 s8, vcc
        0xBE90_136A, // s_ff1_i32_b32 s16, vcc
        0x7D24_0010, // v_cmpx_eq_i32 exec, s16, v0
        0x7E08_0208, // v_mov_b32 v4, s8
        0xD880_0004,
        0x0300_0403, // ds_add_rtn_u32 v3, v3, v4 offset:4
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    if let Err((offset, why)) = lower::wave_local(&p, &structure::structure(&p).unwrap()) {
        panic!("wave-local refused at {offset:#x}: {why}");
    }
}

#[test]
fn prefix_only_half_local_slots_do_not_overlap() {
    for stride in [1u32, 4, 8, 64] {
        let mut slots: Vec<_> = (0..2)
            .flat_map(|half| {
                (0..32).map(move |rank| super::lds::half_local_slot(half, rank, stride))
            })
            .collect();
        slots.sort_unstable();
        assert!(
            slots.windows(2).all(|w| w[0] + stride <= w[1]),
            "stride {stride}"
        );
    }
    let native = native(&[
        0xD765_0002,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0x3406_0481, // v_lshlrev_b32 v3, 1, v2
        0xD834_0000,
        0x0000_0303, // ds_write_b32 v3, v3
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let offsets = super::lds::prefix_address_offsets(&p);
    let site = p
        .blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| {
            block
                .insts
                .iter()
                .enumerate()
                .find_map(|(i, inst)| (inst.name() == "ds_write_b32").then_some((b, i)))
        })
        .unwrap();
    assert_eq!(offsets.get(&site), Some(&64));
}

#[test]
fn a_full_32kib_lds_allocation_borrows_and_restores_wave_base() {
    let native = with_lds(
        native(&[
            0xD765_0001,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        ]),
        32 * 1024,
        64,
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::with_local_waves_exact(|| lower_raw(&native, &p, &HashSet::new(), 32));
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.unwrap();
    assert_eq!(lowered.wave_size, Some(32));
    assert_eq!(lowered.lds_dwords, 32 * 1024 / 4);
    assert!(lowered.local_exact);
    assert!(lowered.borrow_wave_base);
    assert!(!lowered.split_lds);
    if let Ok(mut validator) =
        validator::Validator::load(validator::Validator::default_path().as_deref())
    {
        let mut copy = lowered.dxil.clone();
        validator
            .validate(&mut copy)
            .expect("DXIL validation failed");
    }
}

fn divergent_lds_body(shared: bool, read_after_write: bool) -> NativeProgram {
    let mut body = vec![
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000, // s_cbranch_execz (patched)
    ];
    if shared {
        body.push(0x7E02_0280); // v_mov_b32 v1, 0
    } else {
        body.push(0x3402_0082); // v_lshlrev_b32 v1, 2, v0
    }
    body.push(0x7E04_0281); // v_mov_b32 v2, 1
    body.push(0xD834_0000);
    body.push(0x0000_0201); // ds_write_b32 v1, v2
    if read_after_write {
        body.push(0xD8D8_0003);
        body.push(0x0300_0001); // ds_read_b32 v3, v1
    }
    body.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
    let restore = body.len() - 1;
    body[2] |= (restore - 3) as u32;
    with_lds(native(&body), 1024, 64)
}

#[test]
fn a_private_divergent_lds_access_needs_no_cross_half_fence() {
    let native = divergent_lds_body(false, false);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let analysis = analyze(&native, &p).unwrap();
    assert!(
        analysis
            .accesses
            .values()
            .all(|a| a.class == super::lds::LdsClass::Private),
        "{:?}",
        analysis.accesses
    );
    assert!(!analysis.has_shared());
    let lowered = lower_raw(&native, &p, &HashSet::new(), 32).unwrap();
    assert_eq!(lowered.wave_size, Some(32));
    assert!(!lowered.split_lds);
}

#[test]
fn a_shared_unfenced_conflict_is_refused_at_its_exact_site() {
    let native = divergent_lds_body(true, true);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let read = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "ds_read_b32")
        .unwrap();
    let error = match lower_raw(&native, &p, &HashSet::new(), 32) {
        Ok(_) => panic!("shared conflict was accepted"),
        Err(error) => error,
    };
    match error {
        ShaderError::Unsupported { offset, what } => {
            assert_eq!(offset, read.machine.offset);
            assert_eq!(what, super::lds::LDS_ANALYSIS);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_uniform_barrier_orders_shared_lds_accesses() {
    let native = with_lds(
        native(&[
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E04_0281, // v_mov_b32 v2, 1
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
            0xBF8A_0000, // s_barrier
            0xD8D8_0003,
            0x0300_0001, // ds_read_b32 v3, v1
        ]),
        1024,
        64,
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let analysis = analyze(&native, &p).unwrap();
    assert!(analysis.has_shared());
    assert!(analysis.fences.iter().any(|&(_, leave)| leave));
    let lowered = lower_raw(&native, &p, &HashSet::new(), 32).unwrap();
    assert_eq!(lowered.wave_size, Some(32));
    assert!(lowered.split_lds);
}

#[test]
fn a_uniform_lane63_source_is_the_identity() {
    let native = native(&[
        0x7E02_0200, // v_mov_b32 v1, s0
        0xD760_0002,
        0x0001_7F01, // v_readlane_b32 s2, v1, 63
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let analysis = analyze(&native, &p).unwrap();
    let read = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "v_readlane_b32")
        .unwrap();
    assert_eq!(
        analysis.lane63.get(&read.writes[0].1),
        Some(&super::lds::Lane63Source::Identity),
        "uniform {:?}, proofs {:?}",
        analysis.uniform_values,
        analysis.lane63
    );
    let lowered = lower_raw(&native, &p, &HashSet::new(), 32).unwrap();
    assert_eq!(lowered.wave_size, Some(32));
    assert_eq!(lowered.lane63_reloads, 0);
}

#[test]
fn an_lds_lane63_source_reloads_the_same_field_at_lane63_flat() {
    let native = with_lds(
        native(&[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xD8D8_0001,
            0x0100_0001, // ds_read_b32 v1, v1
            0xD760_0002,
            0x0001_7F01, // v_readlane_b32 s2, v1, 63
        ]),
        1024,
        64,
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let analysis = analyze(&native, &p).unwrap();
    let read = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "v_readlane_b32")
        .unwrap();
    assert!(matches!(
        analysis.lane63.get(&read.writes[0].1),
        Some(super::lds::Lane63Source::Reload(_))
    ));
    let lowered = lower_raw(&native, &p, &HashSet::new(), 32).unwrap();
    assert_eq!(lowered.wave_size, Some(32));
    assert_eq!(lowered.lane63_reloads, 1);
    assert_eq!(lowered.lds_dwords, 1024 / 4);
    if let Ok(mut validator) =
        validator::Validator::load(validator::Validator::default_path().as_deref())
    {
        let mut copy = lowered.dxil.clone();
        validator
            .validate(&mut copy)
            .expect("DXIL validation failed");
    }
}

#[test]
fn an_aliasing_write_refuses_the_lane63_reload_proof() {
    let native = with_lds(
        native(&[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xD8D8_0002,
            0x0200_0001, // ds_read_b32 v2, v1
            0x7E06_0281, // v_mov_b32 v3, 1
            0xD834_0000,
            0x0000_0301, // ds_write_b32 v1, v3
            0xD760_0004,
            0x0002_7F02, // v_readlane_b32 s4, v2, 63
        ]),
        1024,
        64,
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let analysis = analyze(&native, &p).unwrap();
    let read = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "v_readlane_b32")
        .unwrap();
    assert!(
        !analysis.lane63.contains_key(&read.writes[0].1),
        "proofs {:?}, accesses {:?}, origins {:?}",
        analysis.lane63,
        analysis.accesses,
        analysis.origins
    );
}

#[test]
fn a_guarded_counter_read_add_write_becomes_one_atomic() {
    let native = with_lds(
        native(&[
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBE8E_0300, // s_mov_b32 s14, s0
            0x7DA4_00BF, // v_cmpx_eq_u32 exec, 63, v0
            0xD8D8_0004,
            0x0A00_0001, // ds_read_b32 v10, v1 offset:4
            0x4A14_140E, // v_add_nc_u32 v10, s14, v10
            0xD834_0004,
            0x0000_0A01, // ds_write_b32 v1, v10 offset:4
        ]),
        1024,
        64,
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let analysis = analyze(&native, &p).unwrap();
    assert_eq!(analysis.counter_reads.len(), 1);
    assert_eq!(analysis.counter_writes.len(), 1);
    let lowered = lower_raw(&native, &p, &HashSet::new(), 32).unwrap();
    assert_eq!(lowered.counter_rewrites, 1);
    if let Ok(mut validator) =
        validator::Validator::load(validator::Validator::default_path().as_deref())
    {
        let mut copy = lowered.dxil.clone();
        validator
            .validate(&mut copy)
            .expect("DXIL validation failed");
    }
}
