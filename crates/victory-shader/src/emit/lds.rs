//! Exact LDS reasoning for a console wave64 program run in host waves of 32.
//!
//! Addresses are kept as small affine expressions over group-uniform inputs and
//! thread-id components.  Thread components may be shifted and have low bits
//! cleared, which covers the compact per-lane tables the title emits without
//! mistaking a loaded data value for an address.  A wave-prefix value is tracked
//! separately: under the allocation idiom's mask it is a unique per-lane rank.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::io::Input;
use crate::ir::{Inst, Program, Reg, Value};
use crate::resource::{Resources, Site};
use crate::structure::{Atom, LaneExit, Structured};

/// An LDS refusal names the exact guest instruction that could not be proved.
pub(super) const LDS_ANALYSIS: &str = "an LDS access whose wave32 ordering is not exact";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Term {
    Thread {
        component: u8,
        shift: u8,
        clear: u8,
    },
    Group(Value),
    /// A rank produced by `v_mbcnt`.  The allocation idiom executes the access
    /// only for lanes selected by the mask that produced the rank.
    Prefix(Value),
}

/// A wrapping 32-bit affine address expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Affine {
    constant: i64,
    terms: BTreeMap<Term, i64>,
    /// False when only the lane-dependent part of a phi is known.  Such an
    /// expression proves disjointness but cannot be re-emitted as an address.
    reloadable: bool,
}

impl Affine {
    fn constant(value: i64) -> Self {
        Self {
            constant: value,
            terms: BTreeMap::new(),
            reloadable: true,
        }
    }

    fn term(term: Term, coefficient: i64) -> Self {
        Self {
            constant: 0,
            terms: BTreeMap::from([(term, coefficient)]),
            reloadable: true,
        }
    }

    fn add(mut self, other: &Self) -> Self {
        self.reloadable &= other.reloadable;
        self.constant = self.constant.wrapping_add(other.constant);
        for (&term, &coefficient) in &other.terms {
            let slot = self.terms.entry(term).or_default();
            *slot = slot.wrapping_add(coefficient);
            if *slot == 0 {
                self.terms.remove(&term);
            }
        }
        self
    }

    fn scale(mut self, coefficient: i64) -> Option<Self> {
        if coefficient == 0 {
            return Some(Self::constant(0));
        }
        self.constant = self.constant.wrapping_mul(coefficient);
        for value in self.terms.values_mut() {
            *value = value.wrapping_mul(coefficient);
            if *value == 0 {
                return None;
            }
        }
        self.terms.retain(|_, value| *value != 0);
        Some(self)
    }

    fn sub(self, other: &Self) -> Self {
        self.add(&other.clone().scale(-1).expect("nonzero scale"))
    }

    /// Logical right shift of a nonnegative address expression.
    fn lshr(self, bits: u8) -> Option<Self> {
        if bits == 0 {
            return Some(self);
        }
        if bits >= 32 {
            return Some(Self::constant(0));
        }
        let divisor = 1i64 << bits;
        if self.constant % divisor != 0 {
            return None;
        }
        let mut out = Self::constant(self.constant / divisor);
        for (&term, &coefficient) in &self.terms {
            let term = match term {
                Term::Thread {
                    component,
                    shift,
                    clear,
                } => Term::Thread {
                    component,
                    shift: shift.saturating_add(bits),
                    clear: clear.saturating_add(bits).min(31),
                },
                _ => return None,
            };
            if coefficient % divisor != 0 {
                return None;
            }
            out.terms.insert(term, coefficient / divisor);
        }
        Some(out)
    }

    /// `x & mask`, for masks that only clear low bits.
    fn clear_low(self, mask: u32) -> Option<Self> {
        if mask == u32::MAX {
            return Some(self);
        }
        if mask == 0 {
            return Some(Self::constant(0));
        }
        let clear = mask.trailing_ones();
        if clear == 0 {
            return Some(self);
        }
        if mask != u32::MAX << clear || (self.constant as u32) & ((1u32 << clear) - 1) != 0 {
            return None;
        }
        for &term in self.terms.keys() {
            match term {
                Term::Thread { clear: had, .. } if u32::from(had) >= clear => {}
                // A prefix is an integer rank.  Clearing its low bits does not
                // in general preserve uniqueness, so do not claim it does.
                _ => return None,
            }
        }
        Some(self)
    }

    /// `x | constant`, when the set bits are known to be clear.
    fn or_constant(mut self, value: u32) -> Option<Self> {
        if value == 0 {
            return Some(self);
        }
        let clear = value.trailing_zeros();
        if clear == 32 || (self.constant as u32) & value != 0 {
            return None;
        }
        for &term in self.terms.keys() {
            match term {
                Term::Thread { clear: had, .. } if u32::from(had) >= clear => {}
                _ => return None,
            }
        }
        self.constant = self.constant.wrapping_add(i64::from(value));
        Some(self)
    }

    pub fn reloadable(&self) -> bool {
        self.reloadable
    }

    fn lane_terms(&self) -> BTreeMap<Term, i64> {
        self.terms
            .iter()
            .filter(|(term, _)| !matches!(term, Term::Group(_)))
            .map(|(&term, &coefficient)| (term, coefficient))
            .collect()
    }

    fn lane_projection(&self) -> Self {
        Self {
            constant: 0,
            terms: self.lane_terms(),
            reloadable: false,
        }
    }

    pub fn constant_value(&self) -> i64 {
        self.constant
    }

    pub fn thread_terms(&self) -> Vec<(u8, u8, u8, i64)> {
        self.terms
            .iter()
            .filter_map(|(&term, &coefficient)| match term {
                Term::Thread {
                    component,
                    shift,
                    clear,
                } => Some((component, shift, clear, coefficient)),
                _ => None,
            })
            .collect()
    }

    pub fn group_terms(&self) -> Vec<(Value, i64)> {
        self.terms
            .iter()
            .filter_map(|(&term, &coefficient)| match term {
                Term::Group(value) => Some((value, coefficient)),
                _ => None,
            })
            .collect()
    }

    pub fn has_prefix(&self) -> bool {
        self.terms
            .keys()
            .any(|term| matches!(term, Term::Prefix(_)))
    }

    fn has_thread_or_prefix(&self) -> bool {
        self.terms
            .keys()
            .any(|term| !matches!(term, Term::Group(_)))
    }

    fn eval_thread(&self, term: Term, flat: u32, threads: [u32; 3]) -> i64 {
        let Term::Thread {
            component,
            shift,
            clear,
        } = term
        else {
            unreachable!()
        };
        let [x, y, _] = threads;
        let component = match component {
            0 => flat % x,
            1 => flat / x % y,
            _ => flat / (x * y),
        };
        let value = component >> shift;
        if clear == 0 {
            i64::from(value)
        } else {
            i64::from(value & !((1u32 << clear) - 1))
        }
    }

    fn address(&self, flat: u32, threads: [u32; 3]) -> u32 {
        let mut value = self.constant as u32;
        for (&term, &coefficient) in &self.terms {
            let part = match term {
                Term::Thread { .. } => self.eval_thread(term, flat, threads) as u32,
                // Group-uniform terms are a common offset for every lane.
                Term::Group(_) => 0,
                // Prefix ranks are handled by the allocation proof, not by
                // enumerating thread ids.
                Term::Prefix(_) => 0,
            };
            value = value.wrapping_add(part.wrapping_mul(coefficient as u32));
        }
        value
    }

    /// Whether every lane of every guest wave owns a disjoint byte range.
    fn private(&self, bytes: u32, threads: [u32; 3], group: u32) -> bool {
        if !self.has_thread_or_prefix() {
            return false;
        }
        if self
            .terms
            .keys()
            .any(|term| matches!(term, Term::Prefix(_)))
        {
            return true;
        }
        if group > 4096 {
            return false;
        }
        for base in (0..group).step_by(64) {
            let mut ranges = Vec::with_capacity(64);
            for flat in base..(base + 64).min(group) {
                let start = u64::from(self.address(flat, threads));
                ranges.push((start, start + u64::from(bytes)));
            }
            ranges.sort_unstable();
            if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
                return false;
            }
        }
        true
    }

    fn may_hit(
        &self,
        bytes: u32,
        target: &Self,
        target_bytes: u32,
        threads: [u32; 3],
        group: u32,
    ) -> bool {
        if group > 4096 {
            return true;
        }
        for base in (0..group).step_by(64) {
            let target_flat = (base + 63).min(group - 1);
            let hit = u64::from(target.address(target_flat, threads));
            for flat in 0..group {
                let start = u64::from(self.address(flat, threads));
                if start < hit + u64::from(target_bytes) && hit < start + u64::from(bytes) {
                    return true;
                }
            }
        }
        false
    }

    fn may_alias(
        &self,
        bytes: u32,
        other: &Self,
        other_bytes: u32,
        threads: [u32; 3],
        group: u32,
    ) -> bool {
        if self
            .terms
            .keys()
            .any(|term| matches!(term, Term::Prefix(_)))
            || other
                .terms
                .keys()
                .any(|term| matches!(term, Term::Prefix(_)))
        {
            // Prefix queues use at least a dword stride.  Different affine
            // bases remain conservative unless they are visibly disjoint.
            return true;
        }
        if group > 4096 {
            return true;
        }
        for flat in 0..group {
            let a = u64::from(self.address(flat, threads));
            let b = u64::from(other.address(flat, threads));
            if a < b + u64::from(other_bytes) && b < a + u64::from(bytes) {
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LdsClass {
    Private,
    Shared,
}

#[derive(Debug, Clone)]
pub(super) struct LdsAccess {
    pub class: LdsClass,
    pub write: bool,
    pub atomic: bool,
    pub fields: Vec<(Affine, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LdsOrigin {
    pub address: Affine,
    pub bits: u32,
    pub signed: bool,
    pub dest_high: bool,
    pub preserve_other: bool,
    pub load: Site,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Lane63Source {
    Identity,
    Reload(LdsOrigin),
}

/// A guarded `read; add; write` counter sequence lowered as one LDS atomic.
#[derive(Debug, Clone, Copy)]
pub(super) struct CounterRewrite {
    pub read: Site,
    pub write: Site,
    pub addend: Value,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MinRewrite {
    pub write: Site,
    pub bounds: [Value; 2],
}

pub(super) struct LdsAnalysis {
    pub uniform_blocks: Vec<bool>,
    #[cfg(test)]
    pub uniform_values: HashSet<Value>,
    pub accesses: HashMap<Site, LdsAccess>,
    #[cfg(test)]
    pub origins: HashMap<Value, LdsOrigin>,
    pub lane63: HashMap<Value, Lane63Source>,
    pub counter_reads: HashMap<Site, CounterRewrite>,
    pub counter_writes: HashSet<Site>,
    pub min_reads: HashMap<Site, MinRewrite>,
    pub min_writes: HashSet<Site>,
    pub fences: Vec<(bool, bool)>,
}

impl LdsAnalysis {
    /// The inexpensive part of exact-local analysis: counter and minimum
    /// rewrites.  Programs without a lane-63 read need no address expressions.
    pub fn rewrites_only(p: &Program, st: &Structured) -> Self {
        let (counter_reads, counter_writes) = counter_rewrites(p, st);
        let (min_reads, min_writes) = min_rewrites(p, st);
        Self {
            uniform_blocks: Vec::new(),
            #[cfg(test)]
            uniform_values: HashSet::new(),
            accesses: HashMap::new(),
            #[cfg(test)]
            origins: HashMap::new(),
            lane63: HashMap::new(),
            counter_reads,
            counter_writes,
            min_reads,
            min_writes,
            fences: Vec::new(),
        }
    }

    pub fn has_shared(&self) -> bool {
        self.accesses
            .values()
            .any(|access| access.class == LdsClass::Shared)
    }
}

fn operand_value(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != crate::gfx10::NULL => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

fn constant_operand(inst: &Inst, op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(code) => crate::resource::inline(code),
        Operand::Literal(value) => Some(value),
        Operand::Scalar { code, .. } if code == crate::gfx10::NULL => Some(0),
        _ => {
            let _ = inst;
            None
        }
    }
}

fn sources(inst: &Inst) -> Vec<Operand> {
    match &inst.fields {
        Fields::Valu(v) => v.src.clone(),
        Fields::Sop { dst, src, .. } => {
            let mut src = src.clone();
            if matches!(inst.name(), "s_addk_i32" | "s_mulk_i32")
                && let Some(dst) = dst
            {
                src.push(*dst);
            }
            src
        }
        Fields::Ds { data, .. } => data.clone(),
        _ => Vec::new(),
    }
}

fn expression_step(inst: &Inst, exprs: &[Option<Affine>]) -> Option<Affine> {
    let name = inst.name();
    let src = sources(inst);
    let value = |op: &Operand| -> Option<&Affine> {
        let value = operand_value(inst, op)?;
        // Literal constants are represented without SSA values below.
        if matches!(op, Operand::Literal(_)) {
            return None;
        }
        exprs.get(value.0 as usize).and_then(Option::as_ref)
    };
    let constant =
        |op: &Operand| constant_operand(inst, op).map(|v| Affine::constant(i64::from(v)));
    let expr = |op: &Operand| -> Option<Affine> { value(op).cloned().or_else(|| constant(op)) };
    let single_output = inst
        .writes
        .iter()
        .filter(|(r, _)| !matches!(r, Reg::Scc))
        .count()
        == 1;
    if !single_output {
        return None;
    }
    if name.starts_with("v_mbcnt_") {
        let out = inst.writes.iter().find(|(r, _)| matches!(r, Reg::V(_)))?.1;
        return Some(Affine::term(Term::Prefix(out), 1));
    }
    match name {
        "v_mov_b32" | "s_mov_b32" | "s_movk_i32" => expr(src.first()?),
        "v_add_nc_u32" | "v_add_i32" | "s_add_u32" | "s_add_i32" | "s_addk_i32" => {
            Some(expr(src.get(0)?)?.add(&expr(src.get(1)?)?))
        }
        "v_sub_nc_u32" | "v_sub_i32" | "s_sub_u32" | "s_sub_i32" => {
            Some(expr(src.get(0)?)?.sub(&expr(src.get(1)?)?))
        }
        "v_subrev_nc_u32" => Some(expr(src.get(1)?)?.sub(&expr(src.get(0)?)?)),
        "v_mul_lo_u32" | "s_mul_i32" | "s_mulk_i32" => {
            let (a, b) = (expr(src.get(0)?)?, expr(src.get(1)?)?);
            if let Some(k) = constant(src.get(1)?) {
                a.scale(k.constant)
            } else if let Some(k) = constant(src.get(0)?) {
                b.scale(k.constant)
            } else if a.terms.is_empty() {
                b.scale(a.constant)
            } else if b.terms.is_empty() {
                a.scale(b.constant)
            } else {
                None
            }
        }
        "v_lshrrev_b32" => {
            let bits = constant(src.first()?)?;
            let bits = u8::try_from(bits.constant as u32 & 31).ok()?;
            expr(src.get(1)?)?.lshr(bits)
        }
        "v_lshlrev_b32" => {
            let bits = u8::try_from(constant(src.first()?)?.constant as u32 & 31).ok()?;
            expr(src.get(1)?)?.scale(1i64 << bits)
        }
        "s_lshr_b32" | "s_lshl_b32" | "s_ashr_i32" => {
            let bits = u8::try_from(constant(src.get(1)?)?.constant as u32 & 31).ok()?;
            let value = expr(src.first()?)?;
            match name {
                "s_lshr_b32" => value.lshr(bits),
                "s_lshl_b32" => value.scale(1i64 << bits),
                _ => None,
            }
        }
        "v_and_b32" | "s_and_b32" => {
            let (a, b) = (src.first()?, src.get(1)?);
            if let Some(mask) = constant(b) {
                expr(a)?.clear_low(mask.constant as u32)
            } else if let Some(mask) = constant(a) {
                expr(b)?.clear_low(mask.constant as u32)
            } else {
                None
            }
        }
        "v_or_b32" | "s_or_b32" => {
            let (a, b) = (src.first()?, src.get(1)?);
            if let Some(k) = constant(b) {
                expr(a)?.or_constant(k.constant as u32)
            } else if let Some(k) = constant(a) {
                expr(b)?.or_constant(k.constant as u32)
            } else if let (Some(a), Some(b)) = (value(a), value(b)) {
                if a == b { Some(a.clone()) } else { None }
            } else {
                None
            }
        }
        "v_lshl_add_u32" => {
            let bits = u8::try_from(constant(src.get(1)?)?.constant as u32 & 31).ok()?;
            Some(
                expr(src.first()?)?
                    .scale(1i64 << bits)?
                    .add(&expr(src.get(2)?)?),
            )
        }
        "v_add3_u32" => Some(
            expr(src.get(0)?)?
                .add(&expr(src.get(1)?)?)
                .add(&expr(src.get(2)?)?),
        ),
        "v_cndmask_b32" => {
            let (a, b) = (expr(src.get(0)?)?, expr(src.get(1)?)?);
            (a == b).then_some(a)
        }
        _ => None,
    }
}

fn expressions(
    p: &Program,
    st: &Structured,
    res: &Resources,
    io_inputs: &[(Value, Input)],
) -> Vec<Option<Affine>> {
    let max_v = p
        .inputs
        .iter()
        .map(|i| i.1.0)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis.iter().map(|phi| phi.value.0).chain(
                b.insts
                    .iter()
                    .flat_map(|inst| inst.writes.iter().map(|w| w.1.0)),
            )
        }))
        .max()
        .map_or(0, |v| v as usize + 1);
    let mut exprs = vec![None; max_v];
    let inputs: HashMap<Value, Input> = io_inputs.iter().copied().collect();
    let params: HashSet<Value> = res.params.iter().map(|&(v, _, _)| v).collect();
    for &(_, value) in &p.inputs {
        exprs[value.0 as usize] = match inputs.get(&value) {
            Some(Input::ThreadIdInGroup(component)) => Some(Affine::term(
                Term::Thread {
                    component: *component,
                    shift: 0,
                    clear: 0,
                },
                1,
            )),
            Some(Input::GroupId(_) | Input::MeshGroup) => Some(Affine::term(Term::Group(value), 1)),
            _ if params.contains(&value) => Some(Affine::term(Term::Group(value), 1)),
            _ => None,
        };
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut blocked = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order {
            for phi in &p.blocks[b].phis {
                if blocked.contains(&phi.value) {
                    continue;
                }
                let known: Vec<_> = phi
                    .args
                    .iter()
                    .filter_map(|&v| exprs[v.0 as usize].clone())
                    .collect();
                let Some(first) = known.first() else {
                    continue;
                };
                let lanes = first.lane_terms();
                if known.iter().any(|value| value.lane_terms() != lanes) {
                    exprs[phi.value.0 as usize] = None;
                    blocked.insert(phi.value);
                    changed = true;
                    continue;
                }
                let exact =
                    known.len() == phi.args.len() && known.iter().all(|value| value == first);
                let candidate = if exact {
                    first.clone()
                } else {
                    first.lane_projection()
                };
                let slot = &mut exprs[phi.value.0 as usize];
                if slot.as_ref() != Some(&candidate) {
                    *slot = Some(candidate);
                    changed = true;
                }
            }
            for inst in &p.blocks[b].insts {
                let Some(out) = expression_step(inst, &exprs) else {
                    continue;
                };
                for &(_, value) in &inst.writes {
                    if exprs[value.0 as usize].is_none() {
                        exprs[value.0 as usize] = Some(out.clone());
                        changed = true;
                    }
                }
            }
        }
    }
    // Keep the structure argument in the signature: callers use the same
    // uniformity inputs, and mask values must never become address constants.
    let _ = st;
    exprs
}

fn ds_address_value(inst: &Inst) -> Option<Value> {
    let Fields::Ds { addr, .. } = &inst.fields else {
        return None;
    };
    let Operand::Vector { reg, .. } = addr.as_ref()? else {
        return None;
    };
    inst.read(Reg::V(*reg))
}

fn ds_address(inst: &Inst, exprs: &[Option<Affine>]) -> Option<Affine> {
    let value = ds_address_value(inst)?;
    exprs.get(value.0 as usize)?.clone()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct PrefixTaint {
    /// Bytes of address movement per one step of prefix rank.
    coefficient: i64,
    /// A first-lane atomic reservation already gives this host wave a
    /// disjoint range, so the rank must stay local to that range.
    reservation: bool,
}

impl PrefixTaint {
    fn add(&self, other: &Self) -> Self {
        Self {
            coefficient: self.coefficient.wrapping_add(other.coefficient),
            reservation: self.reservation || other.reservation,
        }
    }

    fn scale(&self, coefficient: i64) -> Self {
        Self {
            coefficient: self.coefficient.wrapping_mul(coefficient),
            reservation: self.reservation,
        }
    }
}

pub(super) fn half_local_slot(half: u32, rank: u32, stride: u32) -> u32 {
    (half * 32 + rank).wrapping_mul(stride)
}

fn prefix_taint_step(inst: &Inst, taint: &[PrefixTaint]) -> PrefixTaint {
    let name = inst.name();
    let mut value = PrefixTaint::default();
    if name.starts_with("v_mbcnt_") {
        value.coefficient = 1;
    } else if name.starts_with("ds_") && name.contains("_rtn_") {
        value.reservation = true;
    } else if matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. }) {
        let ops = sources(inst);
        for op in &ops {
            if let Some(source) = operand_value(inst, op) {
                value = value.add(&taint[source.0 as usize]);
            }
        }
        match name {
            "v_mov_b32" | "s_mov_b32" => {}
            "v_lshlrev_b32" | "s_lshl_b32" => {
                if let Some(op) = ops.first()
                    && let Some(k) = constant_operand(inst, op)
                {
                    let source = ops.get(1).and_then(|op| operand_value(inst, op));
                    value = source
                        .map_or(PrefixTaint::default(), |v| taint[v.0 as usize].clone())
                        .scale(i64::from(1u32 << (k & 31)));
                } else {
                    value.coefficient = 0;
                }
            }
            "v_lshrrev_b32" | "s_lshr_b32" => {
                if let Some(op) = ops.first()
                    && let Some(k) = constant_operand(inst, op)
                {
                    let k = i64::from(1u32 << (k & 31));
                    let source = ops.get(1).and_then(|op| operand_value(inst, op));
                    value = source.map_or(PrefixTaint::default(), |v| taint[v.0 as usize].clone());
                    if value.coefficient % k != 0 {
                        value.coefficient = 0;
                    } else {
                        value.coefficient /= k;
                    }
                } else {
                    value.coefficient = 0;
                }
            }
            "v_mul_lo_u32" | "s_mul_i32" => {
                if let Some(op) = ops.get(1)
                    && let Some(k) = constant_operand(inst, op)
                {
                    let source = ops.first().and_then(|op| operand_value(inst, op));
                    value = source
                        .map_or(PrefixTaint::default(), |v| taint[v.0 as usize].clone())
                        .scale(i64::from(k));
                } else if let Some(op) = ops.first()
                    && let Some(k) = constant_operand(inst, op)
                {
                    let source = ops.get(1).and_then(|op| operand_value(inst, op));
                    value = source
                        .map_or(PrefixTaint::default(), |v| taint[v.0 as usize].clone())
                        .scale(i64::from(k));
                } else {
                    value.coefficient = 0;
                }
            }
            _ => {}
        }
    }
    value
}

/// Byte stride to add for an upper host half's prefix-only LDS allocation.
/// Prefixes remain 0..31 in exact-local mode; adding 32 ranks' stride makes
/// the upper half own the other half of the 64-rank queue.
pub(super) fn prefix_address_offsets(p: &Program) -> HashMap<Site, u32> {
    let max_v = p
        .blocks
        .iter()
        .flat_map(|b| {
            b.phis.iter().map(|phi| phi.value.0).chain(
                b.insts
                    .iter()
                    .flat_map(|inst| inst.writes.iter().map(|w| w.1.0)),
            )
        })
        .max()
        .map_or(0, |v| v as usize + 1);
    let mut taint = vec![PrefixTaint::default(); max_v];
    enum Def {
        Phi(usize, usize),
        Inst(usize, usize),
    }
    let mut defs = HashMap::new();
    let mut users: HashMap<Value, Vec<Value>> = HashMap::new();
    let mut work = VecDeque::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, phi) in block.phis.iter().enumerate() {
            defs.insert(phi.value, Def::Phi(b, i));
            for &arg in &phi.args {
                users.entry(arg).or_default().push(phi.value);
            }
            work.push_back(phi.value);
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let outputs: Vec<_> = inst.writes.iter().map(|w| w.1).collect();
            for &output in &outputs {
                defs.insert(output, Def::Inst(b, i));
                work.push_back(output);
            }
            for op in sources(inst) {
                if let Some(source) = operand_value(inst, &op) {
                    users
                        .entry(source)
                        .or_default()
                        .extend(outputs.iter().copied());
                }
            }
        }
    }
    let mut queued: HashSet<_> = work.iter().copied().collect();
    let mut visits = HashMap::<Value, u32>::new();
    let mut blocked = HashSet::new();
    while let Some(value) = work.pop_front() {
        queued.remove(&value);
        if blocked.contains(&value) {
            continue;
        }
        let seen = visits.entry(value).or_default();
        *seen += 1;
        if *seen > 64 {
            // A loop-carried rank that does not settle is not an exact
            // allocation coordinate.  Forget it rather than letting the
            // analysis oscillate or invent an unbounded stride.
            blocked.insert(value);
            taint[value.0 as usize] = PrefixTaint::default();
            for &user in users.get(&value).into_iter().flatten() {
                if queued.insert(user) {
                    work.push_back(user);
                }
            }
            continue;
        }
        let next = match defs.get(&value) {
            Some(Def::Phi(b, i)) => {
                let mut out = PrefixTaint::default();
                for &arg in &p.blocks[*b].phis[*i].args {
                    out = out.add(&taint[arg.0 as usize]);
                }
                out
            }
            Some(Def::Inst(b, i)) => prefix_taint_step(&p.blocks[*b].insts[*i], &taint),
            None => continue,
        };
        if taint[value.0 as usize] != next {
            taint[value.0 as usize] = next;
            for &user in users.get(&value).into_iter().flatten() {
                if queued.insert(user) {
                    work.push_back(user);
                }
            }
        }
    }
    let mut out = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let Some(address) = ds_address_value(inst) else {
                continue;
            };
            let value = &taint[address.0 as usize];
            if value.coefficient > 0 && !value.reservation {
                out.insert((b, i), half_local_slot(1, 0, value.coefficient as u32));
            }
        }
    }
    out
}

/// Values derived from a wave-prefix rank.  The rank's base may itself be a
/// shared counter loaded from LDS, so the full address is not affine; the
/// allocation idiom still proves that selected lanes own distinct slots.
fn prefix_values(p: &Program) -> HashSet<Value> {
    let mut out = HashSet::new();
    for block in &p.blocks {
        for inst in &block.insts {
            if inst.name().starts_with("v_mbcnt_") {
                out.extend(inst.writes.iter().map(|w| w.1));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if phi.args.iter().any(|v| out.contains(v)) && out.insert(phi.value) {
                    changed = true;
                }
            }
            for inst in &block.insts {
                if !matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. }) {
                    continue;
                }
                if sources(inst)
                    .iter()
                    .any(|op| operand_value(inst, op).is_some_and(|v| out.contains(&v)))
                {
                    for &(_, value) in &inst.writes {
                        if out.insert(value) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    out
}

fn width(name: &str) -> Option<u32> {
    Some(match name.rsplit('_').next()? {
        "b64" => 8,
        "b96" => 12,
        "b128" => 16,
        _ => 4,
    })
}

fn fields(inst: &Inst, address: &Affine) -> Option<(Vec<(Affine, u32)>, bool, bool)> {
    let name = inst.name();
    if name.starts_with("ds_swizzle") || name.contains("permute") {
        return None;
    }
    let Fields::Ds {
        offset0, offset1, ..
    } = &inst.fields
    else {
        return None;
    };
    let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
    let atomic = name.starts_with("ds_")
        && (name.contains("_add_")
            || name.contains("_sub_")
            || name.contains("_and_")
            || name.contains("_or_")
            || name.contains("_xor_")
            || name.contains("_min_")
            || name.contains("_max_")
            || name.starts_with("ds_wrxchg")
            || name.starts_with("ds_cmpst"));
    let read = name.starts_with("ds_read");
    let write = !read;
    let mut out = Vec::new();
    let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
    let sub = match base {
        "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(1u32),
        "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(2),
        _ => None,
    };
    if sub.is_some() {
        out.push((
            address.clone().add(&Affine::constant(i64::from(offset))),
            sub.unwrap(),
        ));
    } else if name.starts_with("ds_read2") || name.starts_with("ds_write2") {
        let bytes = width(name)?;
        let scale = 4 * bytes * if name.contains("st64") { 64 } else { 1 };
        out.push((
            address
                .clone()
                .add(&Affine::constant(i64::from(u32::from(*offset0) * scale))),
            bytes,
        ));
        out.push((
            address
                .clone()
                .add(&Affine::constant(i64::from(u32::from(*offset1) * scale))),
            bytes,
        ));
    } else if read || write || atomic {
        out.push((
            address.clone().add(&Affine::constant(i64::from(offset))),
            width(name)?,
        ));
    } else {
        return None;
    }
    Some((out, write, atomic))
}

fn counter_rewrites(
    p: &Program,
    st: &Structured,
) -> (HashMap<Site, CounterRewrite>, HashSet<Site>) {
    let mut reads = HashMap::new();
    let mut writes = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for i in 0..block.insts.len().saturating_sub(2) {
            let read = &block.insts[i];
            let add = &block.insts[i + 1];
            let write = &block.insts[i + 2];
            if read.name() != "ds_read_b32"
                || add.name() != "v_add_nc_u32"
                || write.name() != "ds_write_b32"
                || st.guards[b][i] != st.guards[b][i + 1]
                || st.guards[b][i] != st.guards[b][i + 2]
            {
                continue;
            }
            let (
                Fields::Ds {
                    addr: ra,
                    offset0: ro,
                    offset1: re,
                    ..
                },
                Fields::Ds {
                    addr: wa,
                    offset0: wo,
                    offset1: we,
                    ..
                },
            ) = (&read.fields, &write.fields)
            else {
                continue;
            };
            if (ra, ro, re) != (wa, wo, we) {
                continue;
            }
            let Fields::Ds { dst: read_dst, .. } = &read.fields else {
                continue;
            };
            let Some(Operand::Vector { reg, .. }) = read_dst else {
                continue;
            };
            let Some(old) = read.write(Reg::V(*reg)) else {
                continue;
            };
            let Fields::Valu(v) = &add.fields else {
                continue;
            };
            let Some(Operand::Vector { reg: dst, .. }) = v.dst else {
                continue;
            };
            let Some(new) = add.write(Reg::V(dst)) else {
                if read.machine.offset == 0x2b4 {
                    eprintln!("counter add dst missing");
                }
                continue;
            };
            let Fields::Ds { data, .. } = &write.fields else {
                continue;
            };
            let Some(Operand::Vector { reg: data, .. }) = data.first() else {
                continue;
            };
            if write.read(Reg::V(*data)) != Some(new) {
                continue;
            }
            let old_uses: Vec<_> = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|inst| inst.reads.iter().any(|(_, value)| *value == old))
                .collect();
            if old_uses.len() != 1 || !std::ptr::eq(old_uses[0], add) {
                continue;
            }
            let addend = v.src.iter().find_map(|op| {
                let value = operand_value(add, op)?;
                (value != old && !matches!(op, Operand::Const(_) | Operand::Literal(_)))
                    .then_some(value)
            });
            let Some(addend) = addend else {
                continue;
            };
            let rewrite = CounterRewrite {
                read: (b, i),
                write: (b, i + 2),
                addend,
            };
            reads.insert(rewrite.read, rewrite);
            writes.insert(rewrite.write);
        }
    }
    (reads, writes)
}

/// `read2; min; min; write2` of one fixed pair is two atomic minima.  The
/// loaded words are used only to compute the values written back.
fn min_rewrites(p: &Program, st: &Structured) -> (HashMap<Site, MinRewrite>, HashSet<Site>) {
    let mut reads = HashMap::new();
    let mut writes = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for i in 0..block.insts.len().saturating_sub(3) {
            let read = &block.insts[i];
            let min0 = &block.insts[i + 1];
            let min1 = &block.insts[i + 2];
            let write = &block.insts[i + 3];
            if read.name() != "ds_read2_b32"
                || min0.name() != "v_min_u32"
                || min1.name() != "v_min_u32"
                || write.name() != "ds_write2_b32"
                || st.guards[b][i] != st.guards[b][i + 1]
                || st.guards[b][i] != st.guards[b][i + 2]
                || st.guards[b][i] != st.guards[b][i + 3]
            {
                continue;
            }
            let (
                Fields::Ds {
                    addr,
                    offset0,
                    offset1,
                    dst,
                    ..
                },
                Fields::Ds {
                    addr: wa,
                    offset0: wo,
                    offset1: we,
                    data,
                    ..
                },
            ) = (&read.fields, &write.fields)
            else {
                continue;
            };
            if (addr, offset0, offset1) != (wa, wo, we) {
                continue;
            }
            let (
                Some(Operand::Vector { reg, .. }),
                Some(Operand::Vector { reg: data0, .. }),
                Some(Operand::Vector { reg: data1, .. }),
            ) = (dst, data.first(), data.get(1))
            else {
                continue;
            };
            let Some(old0) = read.write(Reg::V(*reg)) else {
                continue;
            };
            let Some(old1) = read.write(Reg::V(reg + 1)) else {
                continue;
            };
            if write.read(Reg::V(*data0)) != min0.write(Reg::V(*data0))
                || write.read(Reg::V(*data1)) != min1.write(Reg::V(*data1))
            {
                continue;
            }
            let bound = |inst: &Inst, old: Value| -> Option<Value> {
                let Fields::Valu(v) = &inst.fields else {
                    return None;
                };
                let a = operand_value(inst, v.src.first()?)?;
                let b = operand_value(inst, v.src.get(1)?)?;
                if a == old {
                    Some(b)
                } else if b == old {
                    Some(a)
                } else {
                    None
                }
            };
            let (Some(bound0), Some(bound1)) = (bound(min0, old0), bound(min1, old1)) else {
                continue;
            };
            let rewrite = MinRewrite {
                write: (b, i + 3),
                bounds: [bound0, bound1],
            };
            reads.insert((b, i), rewrite);
            writes.insert(rewrite.write);
        }
    }
    (reads, writes)
}

fn origins(
    p: &Program,
    st: &Structured,
    accesses: &HashMap<Site, LdsAccess>,
) -> HashMap<Value, LdsOrigin> {
    let mut out = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if !inst.name().starts_with("ds_read") || st.guards[b][i].is_some() {
                continue;
            }
            let Some(access) = accesses.get(&(b, i)) else {
                continue;
            };
            if access.atomic {
                continue;
            }
            let Fields::Ds { dst, .. } = &inst.fields else {
                continue;
            };
            let Some(Operand::Vector { reg, .. }) = dst else {
                continue;
            };
            let name = inst.name();
            let (bits, signed) = if name.contains("_i8") {
                (8, true)
            } else if name.contains("_u8") {
                (8, false)
            } else if name.contains("_i16") {
                (16, true)
            } else if name.contains("_u16") {
                (16, false)
            } else {
                (32, false)
            };
            for (k, &(_, _)) in access.fields.iter().enumerate() {
                let Some((address, _)) = access.fields.get(k) else {
                    continue;
                };
                let Some(value) = inst.write(Reg::V(reg + k as u8)) else {
                    continue;
                };
                out.insert(
                    value,
                    LdsOrigin {
                        address: address.clone(),
                        bits,
                        signed,
                        dest_high: name.ends_with("_d16_hi"),
                        preserve_other: name.ends_with("_d16") || name.ends_with("_d16_hi"),
                        load: (b, i),
                    },
                );
            }
        }
    }
    // Copies and joins of one unchanged origin keep the proof.
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                let Some(first) = phi.args.first().and_then(|v| out.get(v)) else {
                    continue;
                };
                if phi.args.iter().all(|v| out.get(v) == Some(first))
                    && !out.contains_key(&phi.value)
                {
                    out.insert(phi.value, first.clone());
                    changed = true;
                }
            }
            for inst in &block.insts {
                if !matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                    continue;
                }
                let ops = sources(inst);
                let Some(op) = ops.first() else {
                    continue;
                };
                let Some(source) = operand_value(inst, op).and_then(|v| out.get(&v).cloned())
                else {
                    continue;
                };
                for &(_, value) in &inst.writes {
                    if !out.contains_key(&value) {
                        out.insert(value, source.clone());
                        changed = true;
                    }
                }
            }
        }
    }
    out
}

fn dominates(idom: &[usize], dominator: usize, mut node: usize) -> bool {
    while node != usize::MAX {
        if node == dominator {
            return true;
        }
        if node == idom[node] {
            return false;
        }
        node = idom[node];
    }
    false
}

fn lane63_sources(
    p: &Program,
    accesses: &HashMap<Site, LdsAccess>,
    origins: &HashMap<Value, LdsOrigin>,
    uniform_values: &HashSet<Value>,
    threads: [u32; 3],
    group: u32,
) -> HashMap<Value, Lane63Source> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let mut out = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() != "v_readlane_b32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            let lane63 = match v.src.get(1) {
                Some(Operand::Const(code)) => crate::resource::inline(*code) == Some(63),
                Some(Operand::Literal(63)) => true,
                _ => false,
            };
            if !lane63 {
                continue;
            }
            let Some(Operand::Vector { reg, .. }) = v.src.first() else {
                continue;
            };
            let Some(source) = inst.read(Reg::V(*reg)) else {
                continue;
            };
            let proof = if uniform_values.contains(&source) {
                Some(Lane63Source::Identity)
            } else {
                origins
                    .get(&source)
                    .filter(|origin| {
                        origin.address.reloadable()
                            && !origin.address.has_prefix()
                            && !origin.preserve_other
                            && !origin.dest_high
                    })
                    .and_then(|origin| {
                        let (load_b, load_i) = origin.load;
                        if load_b != b && !dominates(&idom, load_b, b) {
                            return None;
                        }
                        // Every potentially aliasing write on a path from the load
                        // to this read must be excluded.  This is deliberately a
                        // may-analysis: an unknown address is an alias.
                        let mut stack = vec![load_b];
                        let mut seen = HashSet::new();
                        while let Some(q) = stack.pop() {
                            if !seen.insert(q) {
                                continue;
                            }
                            let start = if q == load_b { load_i + 1 } else { 0 };
                            let end = if q == b { i } else { p.blocks[q].insts.len() };
                            for j in start..end {
                                let Some(access) = accesses.get(&(q, j)) else {
                                    continue;
                                };
                                if !access.write {
                                    continue;
                                }
                                for (address, bytes) in &access.fields {
                                    if address.may_hit(
                                        *bytes,
                                        &origin.address,
                                        origin.bits / 8,
                                        threads,
                                        group,
                                    ) {
                                        return None;
                                    }
                                }
                            }
                            if q != b {
                                stack.extend(p.blocks[q].exit.successors());
                            }
                        }
                        Some(Lane63Source::Reload(origin.clone()))
                    })
            };
            if let Some(proof) = proof {
                for &(_, value) in &inst.writes {
                    out.insert(value, proof.clone());
                }
            }
        }
    }
    out
}

/// Group-uniform blocks and values (the useful part of the reference wave64
/// analysis, ported to this emitter's `Io` representation).
fn compute_uniformity(
    p: &Program,
    st: &Structured,
    res: &Resources,
    io_inputs: &[(Value, Input)],
) -> (Vec<bool>, HashSet<Value>) {
    let n = p.blocks.len();
    let max_v = p
        .inputs
        .iter()
        .map(|i| i.1.0)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis.iter().map(|phi| phi.value.0).chain(
                b.insts
                    .iter()
                    .flat_map(|inst| inst.writes.iter().map(|w| w.1.0)),
            )
        }))
        .max()
        .map_or(0, |v| v as usize + 1);
    let mut uniform = vec![true; max_v];
    let inputs: HashMap<Value, Input> = io_inputs.iter().copied().collect();
    let params: HashSet<Value> = res.params.iter().map(|&(v, _, _)| v).collect();
    for &(_, value) in &p.inputs {
        if !params.contains(&value)
            && !matches!(
                inputs.get(&value),
                Some(Input::GroupId(_) | Input::MeshGroup)
            )
        {
            uniform[value.0 as usize] = false;
        }
    }
    for &value in st.masks.keys().chain(st.highs.keys()) {
        uniform[value.0 as usize] = false;
    }
    if n == 0 {
        return (Vec::new(), HashSet::new());
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut forward = vec![false; n];
    for &b in &order {
        forward[b] = true;
    }
    let mut succ = vec![Vec::new(); n];
    for &b in &order {
        match st.exits[b] {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                succ[b].push(taken);
                if taken != not_taken {
                    succ[b].push(not_taken);
                }
            }
            LaneExit::End => succ[b].push(n),
            LaneExit::Indirect => {}
        }
    }
    let (rev_index, ipdom) = postdoms(n, &succ, &forward);
    let can_exit: Vec<bool> = (0..n)
        .map(|b| forward[b] && rev_index[b] != usize::MAX)
        .collect();
    let mut blocks = can_exit.clone();
    loop {
        let mut changed = false;
        for &b in &order {
            for phi in &p.blocks[b].phis {
                let value = phi.value.0 as usize;
                if uniform[value]
                    && (!blocks[b]
                        || !p.blocks[b]
                            .preds
                            .iter()
                            .filter(|&&q| forward[q])
                            .all(|&q| blocks[q])
                        || !phi.args.iter().all(|a| uniform[a.0 as usize]))
                {
                    uniform[value] = false;
                    changed = true;
                }
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let name = inst.name();
                let copy = name == "v_mov_b32"
                    && st.guards[b][i].is_none()
                    && matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_none() && v.sdwa.is_none());
                let scalar = matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. })
                    && !name.starts_with("s_getreg")
                    && !name.starts_with("s_bcnt")
                    && !name.starts_with("s_ff1")
                    && !name.contains("saveexec");
                let reads_ok = blocks[b]
                    && if copy {
                        let Fields::Valu(v) = &inst.fields else {
                            unreachable!()
                        };
                        v.src.first().is_some_and(|op| match *op {
                            Operand::Const(_) | Operand::Literal(_) => true,
                            Operand::Scalar { code, .. } if code != crate::gfx10::NULL => inst
                                .read(Reg::S(code))
                                .is_some_and(|v| uniform[v.0 as usize]),
                            Operand::Vector { reg, .. } => inst
                                .read(Reg::V(reg))
                                .is_some_and(|v| uniform[v.0 as usize]),
                            _ => false,
                        })
                    } else {
                        scalar && inst.reads.iter().all(|&(_, v)| uniform[v.0 as usize])
                    };
                for &(_, value) in &inst.writes {
                    if uniform[value.0 as usize] && !reads_ok {
                        uniform[value.0 as usize] = false;
                        changed = true;
                    }
                }
            }
        }
        let mut next = can_exit.clone();
        for &b in &order {
            if !can_exit[b] {
                continue;
            }
            if let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[b]
            {
                let branch_uniform = blocks[b]
                    && st.bools.support(when).iter().all(|atom| match atom {
                        Atom::Uniform(value) => uniform[value.0 as usize],
                        _ => false,
                    });
                if !branch_uniform {
                    let stop = ipdom[b];
                    let mut stack = vec![taken, not_taken];
                    while let Some(q) = stack.pop() {
                        if q >= n || q == stop || !next[q] {
                            continue;
                        }
                        next[q] = false;
                        for &s in &succ[q] {
                            if s < n && s != stop && next[s] {
                                stack.push(s);
                            }
                        }
                    }
                }
            }
        }
        if next != blocks {
            blocks = next;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    (
        blocks,
        uniform
            .into_iter()
            .enumerate()
            .filter_map(|(v, yes)| yes.then_some(Value(v as u32)))
            .collect(),
    )
}

fn postdoms(n: usize, succ: &[Vec<usize>], forward: &[bool]) -> (Vec<usize>, Vec<usize>) {
    let mut reverse = vec![Vec::new(); n + 1];
    for b in 0..n {
        if forward[b] {
            for &s in &succ[b] {
                reverse[s].push(b);
            }
        }
    }
    let mut post = Vec::new();
    let mut seen = vec![false; n + 1];
    let mut stack = vec![(n, 0usize)];
    seen[n] = true;
    while let Some((node, next)) = stack.last_mut() {
        if *next < reverse[*node].len() {
            let predecessor = reverse[*node][*next];
            *next += 1;
            if !seen[predecessor] {
                seen[predecessor] = true;
                stack.push((predecessor, 0));
            }
        } else {
            post.push(*node);
            stack.pop();
        }
    }
    post.reverse();
    let mut index = vec![usize::MAX; n + 1];
    for (i, &b) in post.iter().enumerate() {
        index[b] = i;
    }
    let mut idom = vec![usize::MAX; n + 1];
    idom[n] = n;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while index[a] > index[b] {
                a = idom[a];
            }
            while index[b] > index[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &post[1..] {
            let mut new = usize::MAX;
            for &s in &succ[b] {
                if idom[s] != usize::MAX {
                    new = if new == usize::MAX {
                        s
                    } else {
                        intersect(s, new, &idom)
                    };
                }
            }
            if new != usize::MAX && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    (index, idom)
}

fn plan_fences(
    p: &Program,
    uniform: &[bool],
    accesses: &HashMap<Site, LdsAccess>,
    threads: [u32; 3],
    group: u32,
) -> Result<Vec<(bool, bool)>, ShaderError> {
    let n = p.blocks.len();
    let mut meet = vec![(false, false); n];
    let mut region = vec![usize::MAX; n];
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        region[b] = b;
    }
    for b in 0..n {
        for q in p.blocks[b].exit.successors() {
            if !uniform[b] && !uniform[q] {
                let (x, y) = (find(&mut region, b), find(&mut region, q));
                region[x] = y;
            }
        }
    }
    let mut members: Vec<Vec<Site>> = vec![Vec::new(); n];
    for b in 0..n {
        if uniform[b] {
            continue;
        }
        let root = find(&mut region, b);
        region[b] = root;
        for (i, _) in p.blocks[b].insts.iter().enumerate() {
            if accesses.contains_key(&(b, i)) {
                members[root].push((b, i));
            }
        }
    }
    for list in &members {
        for (i, &(b, bi)) in list.iter().enumerate() {
            let a = &accesses[&(b, bi)];
            if a.class == LdsClass::Private {
                continue;
            }
            for &(q, qi) in &list[i + 1..] {
                let c = &accesses[&(q, qi)];
                if c.class == LdsClass::Private || a.atomic || c.atomic {
                    // LDS atomics are coherent across host waves.  They need
                    // no additional meeting; non-atomic shared accesses do.
                    continue;
                }
                if !a.write && !c.write {
                    continue;
                }
                let alias = a.fields.iter().any(|(aa, ab)| {
                    c.fields
                        .iter()
                        .any(|(ca, cb)| aa.may_alias(*ab, ca, *cb, threads, group))
                });
                if alias {
                    let inst = &p.blocks[q].insts[qi];
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: LDS_ANALYSIS,
                    });
                }
            }
        }
    }
    // A divergent region's shared accesses are fenced at every uniform edge.
    for &b in &crate::ir::reverse_postorder(&p.blocks) {
        if uniform[b] {
            let incoming = p.blocks[b].preds.iter().any(|&q| {
                region
                    .get(q)
                    .is_some_and(|&r| r != usize::MAX && !members[r].is_empty())
            });
            let own = p.blocks[b].insts.iter().enumerate().any(|(i, _)| {
                accesses
                    .get(&(b, i))
                    .is_some_and(|a| a.class == LdsClass::Shared)
            });
            meet[b] = (incoming, own);
        }
    }
    Ok(meet)
}

pub(super) fn analyze(
    p: &Program,
    st: &Structured,
    res: &Resources,
    io_inputs: &[(Value, Input)],
    threads: [u32; 3],
) -> Result<LdsAnalysis, ShaderError> {
    analyze_impl(p, st, res, io_inputs, threads, true)
}

/// Exact-local mode needs address origins and atomic rewrites, but never
/// inserts split-wave fences.  Skipping the conflict planner avoids a
/// quadratic region walk on large allocation kernels.
pub(super) fn analyze_exact(
    p: &Program,
    st: &Structured,
    res: &Resources,
    io_inputs: &[(Value, Input)],
    threads: [u32; 3],
) -> Result<LdsAnalysis, ShaderError> {
    analyze_impl(p, st, res, io_inputs, threads, false)
}

fn analyze_impl(
    p: &Program,
    st: &Structured,
    res: &Resources,
    io_inputs: &[(Value, Input)],
    threads: [u32; 3],
    plan: bool,
) -> Result<LdsAnalysis, ShaderError> {
    let group = threads.iter().product::<u32>();
    let (uniform_blocks, uniform_values) = compute_uniformity(p, st, res, io_inputs);
    let exprs = expressions(p, st, res, io_inputs);
    let (counter_reads, counter_writes) = counter_rewrites(p, st);
    let (min_reads, min_writes) = min_rewrites(p, st);
    let prefixes = prefix_values(p);
    let mut accesses = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let site = (b, i);
            if counter_writes.contains(&site) || min_writes.contains(&site) {
                continue;
            }
            let prefix_slot = ds_address_value(inst).is_some_and(|value| prefixes.contains(&value));
            let Some(address) = ds_address(inst, &exprs) else {
                if prefix_slot
                    && let Some((fields, write, atomic)) = fields(inst, &Affine::constant(0))
                {
                    accesses.insert(
                        site,
                        LdsAccess {
                            class: LdsClass::Private,
                            write,
                            atomic,
                            fields,
                        },
                    );
                    continue;
                }
                if matches!(inst.fields, Fields::Ds { .. })
                    && !inst.name().starts_with("ds_swizzle")
                    && !inst.name().contains("permute")
                {
                    return Err(ShaderError::Unsupported {
                        offset: inst.machine.offset,
                        what: LDS_ANALYSIS,
                    });
                }
                continue;
            };
            let Some((mut fields, write, atomic)) = fields(inst, &address) else {
                continue;
            };
            if let Some(rewrite) = counter_reads.get(&site) {
                // The read's destination receives the atomic's old value; the
                // following guest add computes the new value and the store is
                // elided by the lowering.
                fields = vec![(address, 4)];
                let _ = rewrite;
            }
            let counter = counter_reads.contains_key(&site);
            let minimum = min_reads.contains_key(&site);
            let class = if fields
                .iter()
                .all(|(address, bytes)| address.private(*bytes, threads, group))
            {
                LdsClass::Private
            } else {
                LdsClass::Shared
            };
            accesses.insert(
                site,
                LdsAccess {
                    class,
                    write: write || counter || minimum,
                    atomic: atomic || counter || minimum,
                    fields,
                },
            );
        }
    }
    let origins = origins(p, st, &accesses);
    let lane63 = lane63_sources(p, &accesses, &origins, &uniform_values, threads, group);
    let fences = if plan {
        plan_fences(p, &uniform_blocks, &accesses, threads, group)?
    } else {
        vec![(false, false); p.blocks.len()]
    };
    Ok(LdsAnalysis {
        uniform_blocks,
        #[cfg(test)]
        uniform_values,
        accesses,
        #[cfg(test)]
        origins,
        lane63,
        counter_reads,
        counter_writes,
        min_reads,
        min_writes,
        fences,
    })
}
