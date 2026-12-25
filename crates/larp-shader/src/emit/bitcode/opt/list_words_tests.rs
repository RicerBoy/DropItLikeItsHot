//! [`Module::hoist_list_words`]: the list reads it moves and those it leaves, the merge rounds
//! after it, DXIL the validator takes, and the values the program stores with it and without
//! (the clean-up's interpreter over every way through).

use super::super::super::{Attr, Bin, Cast, Module, Op, Term, V, pred};
use super::super::{D2_TEST, DEFAULT, LIST_WORDS};
use crate::emit::shader::{SLOT_SHIFTS, SLOT_TABLES, Shader};

/// The list dwords of `module` read in each block: (block, reads of `t<SLOT_TABLES>`).
fn list_reads(m: &Module) -> Vec<(usize, usize)> {
    m.blocks
        .iter()
        .enumerate()
        .map(|(b, blk)| (b, blk.body.iter().filter(|&&i| m.is_table_lists_read(i)).count()))
        .filter(|&(_, n)| n != 0)
        .collect()
}

/// A compute program as the lowering makes a full-screen pass's view reads: a constant (the
/// table's user-data dword, here an input) in the entry block, then three blocks behind tests
/// of it, each reading a list dword at `(base + k) >> 5 << 2` (the second and third the same
/// dword) and storing it; one read through `t<SLOT_SHIFTS>` beside them (a root view without
/// bounds); one list read whose place is made of a join; one made of a division.
fn program() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    s.wave_size = Some(32);
    let entry = s.entry;
    let (i32t, res_ret, void) = (s.t.i32, s.t.res_ret, s.t.void);
    let lists = s.root_srv_handle(SLOT_TABLES);
    let shifts = s.root_srv_handle(SLOT_SHIFTS);
    let uav = s.root_uav_handle(1);
    let undef = s.m.undef(i32t);
    let (k0, k1, k2, k3, k4, k5, m1) = (s.m.i32(0), s.m.i32(1), s.m.i32(2), s.m.i32(3), s.m.i32(4), s.m.i32(5), s.m.i8(1));
    let base = s.op(entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
    let tid = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    let read = |s: &mut Shader, b: usize, h: V, at: V| -> V {
        // (`Shader::op` clamps the place: arithmetic the pass moves with the read)
        let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, res_ret, 139, &[h, at, undef, m1, k4]);
        let x = s.m.extract(b, r, 0);
        s.m.cast(b, Cast::Bitcast, x, i32t)
    };
    let place = |s: &mut Shader, b: usize, k: u32| -> V {
        let k = s.m.i32(k);
        let at = s.m.bin(b, Bin::Add, base, k);
        let at = s.m.bin(b, Bin::LShr, at, k5);
        s.m.bin(b, Bin::Shl, at, k2)
    };
    let store = |s: &mut Shader, b: usize, at: u32, v: V| {
        let at = s.m.i32(at);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, at, undef, v, undef, undef, undef, m1, k4]);
    };
    let blocks: Vec<usize> = (0..7).map(|_| s.m.new_block()).collect();
    let [a, b2, c, d, e, join, end] = blocks[..] else { unreachable!() };
    // entry -> a (base & 1) / b2
    let bit = s.m.bin(entry, Bin::And, base, k1);
    let odd = s.m.cmp(entry, pred::NE, bit, k0);
    s.m.terminate(entry, Term::CondBr(odd, a, b2));
    let at = place(&mut s, a, 1344);
    let x = read(&mut s, a, lists, at);
    store(&mut s, a, 0, x);
    s.m.terminate(a, Term::Br(c));
    let at = place(&mut s, b2, 448);
    let x = read(&mut s, b2, lists, at);
    store(&mut s, b2, 16, x);
    s.m.terminate(b2, Term::Br(c));
    // c: the same dword as b2's, beside it (neither lies above the other)
    let two = s.m.bin(c, Bin::And, base, k2);
    let even = s.m.cmp(c, pred::EQ, two, k0);
    s.m.terminate(c, Term::CondBr(even, d, e));
    let at = place(&mut s, d, 448);
    let x = read(&mut s, d, lists, at);
    store(&mut s, d, 32, x);
    // a shift read: left where it is
    let at = place(&mut s, d, 64);
    let x = read(&mut s, d, shifts, at);
    store(&mut s, d, 48, x);
    s.m.terminate(d, Term::Br(join));
    // e: a list read at a place made of a division: left where it is
    let at = s.m.bin(e, Bin::UDiv, base, k3);
    let at = s.m.bin(e, Bin::Shl, at, k2);
    let x = read(&mut s, e, lists, at);
    store(&mut s, e, 64, x);
    s.m.terminate(e, Term::Br(join));
    // join: a list read at a place made of a join: left where it is
    let p = s.m.phi(join, i32t);
    s.m.set_phi(p, vec![(k4, d), (tid, e)]);
    let at = s.m.bin(join, Bin::Shl, p, k2);
    let x = read(&mut s, join, lists, at);
    store(&mut s, join, 80, x);
    s.m.terminate(join, Term::Br(end));
    s.m.terminate(end, Term::Ret);
    s
}

#[test]
fn the_list_reads_whose_places_the_entry_knows_move_there() {
    let mut m = program().m;
    let before = list_reads(&m);
    assert_eq!(before.iter().map(|r| r.1).sum::<usize>(), 5);
    assert!(before.iter().all(|&(b, _)| b != 0));
    assert_eq!(m.hoist_list_words(), 3);
    let after = list_reads(&m);
    assert_eq!(after.first(), Some(&(0, 3)), "{after:?}");
    // (the division's and the join's stay)
    assert_eq!(after.iter().map(|r| r.1).sum::<usize>(), 5);
    assert_eq!(after.len(), 3);
    // Nothing more to move.
    assert_eq!(m.hoist_list_words(), 0);
    // Every value an instruction reads is made above it.
    let tree = m.dominator_tree();
    let mut at = vec![(usize::MAX, 0usize); m.insts.len()];
    for (b, blk) in m.blocks.iter().enumerate() {
        for (k, &i) in blk.body.iter().enumerate() {
            at[i as usize] = (b, k);
        }
    }
    for (b, blk) in m.blocks.iter().enumerate() {
        for (k, &i) in blk.body.iter().enumerate() {
            super::super::super::for_each_operand(&m.insts[i as usize].op, |v| {
                if let V::Inst(d) = v
                    && at[d as usize].0 != usize::MAX
                {
                    let (db, dk) = at[d as usize];
                    assert!(if db == b { dk < k } else { tree.dominates(db, b) }, "%{d} is made above %{i}");
                }
            });
        }
    }
}

#[test]
fn a_shift_read_never_moves() {
    let mut m = program().m;
    m.hoist_list_words();
    let shifts = m.blocks[0]
        .body
        .iter()
        .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")))
        .count();
    assert_eq!(shifts, 3, "only the list reads in the entry block");
}

#[test]
fn the_rounds_after_it_make_one_read_of_one_dword() {
    let reads = |passes: u32| {
        let mut m = program().m;
        m.optimise(passes);
        list_reads(&m).iter().map(|r| r.1).sum::<usize>()
    };
    // without: five reads (the two of dword 448 lie side by side, neither above the other)
    assert_eq!(reads(DEFAULT), 5);
    assert_eq!(reads(DEFAULT | LIST_WORDS), 4);
}

/// Exact by construction: no instruction changes, none is made or dropped; what moves is the
/// list reads and arithmetic without any effect, into the entry block, and every reader stays.
#[test]
fn nothing_but_list_reads_and_their_arithmetic_moves() {
    let before = program().m;
    let mut after = before.clone();
    after.hoist_list_words();
    assert_eq!(before.insts.len(), after.insts.len());
    for (a, b) in before.insts.iter().zip(&after.insts) {
        assert_eq!(format!("{:?}", a.op), format!("{:?}", b.op));
    }
    let home = |m: &Module| {
        let mut at = vec![usize::MAX; m.insts.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                at[i as usize] = b;
            }
        }
        at
    };
    let (was, is) = (home(&before), home(&after));
    let effects = after.effects();
    let mut moved = 0;
    for i in 0..after.insts.len() as u32 {
        if was[i as usize] == is[i as usize] {
            continue;
        }
        moved += 1;
        assert_eq!(is[i as usize], 0, "%{i} moved into the entry block");
        let pure = match &after.insts[i as usize].op {
            Op::Call(f, _) => after.funcs[*f as usize].attr == Some(Attr::ReadNone),
            _ => after.class(&effects, i) == super::super::Effect::Pure,
        };
        assert!(after.is_table_lists_read(i) || pure, "%{i}: {:?}", after.insts[i as usize].op);
    }
    // three reads, each with its add, shift, shift and clamp (the 448 one twice: made twice)
    assert_eq!(moved, 3 * 5);
}

#[test]
fn the_validator_takes_it() {
    let finished = |passes: u32| {
        let was = crate::emit::TEST_SHADER_OPT.replace(Some(passes));
        let dxil = program().finish();
        crate::emit::TEST_SHADER_OPT.set(was);
        dxil
    };
    let (off, on) = (finished(DEFAULT), finished(DEFAULT | LIST_WORDS));
    assert_ne!(off, on);
    let Ok(mut v) = crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref()) else {
        eprintln!("no dxil.dll: not validated");
        return;
    };
    for (what, dxil) in [("off", &off), ("on", &on)] {
        let mut copy = dxil.clone();
        v.validate(&mut copy).unwrap_or_else(|e| panic!("{what}: DXIL validation failed: {e}"));
    }
}

/// The full-screen composite `7c649c422f6208e4` from the test harness's `created-shaders.bin`
/// (named by `LARP_TEST_CREATED_SHADERS`; skipped where that is unset or the program is absent;
/// the program is never in the repository): with the pass its list reads move to the entry
/// block, the DXIL differs, and both forms validate. Asked with `LARP_STATIC_VIEWS` off (the pass
/// alone: 32 reads moved) and on (its default since 1.5 RC11: 20 of the views are read through the
/// program's own table, with no list read, and the pass moves the 7 reads left).
#[test]
fn the_composite_reads_its_lists_first() {
    let Some(path) = dilih_core::env::var_os("LARP_TEST_CREATED_SHADERS") else {
        eprintln!("skipped: LARP_TEST_CREATED_SHADERS is not set");
        return;
    };
    let Ok(data) = std::fs::read(&path) else {
        eprintln!("skipped: no {}", path.to_string_lossy());
        return;
    };
    // (length-prefixed containers after `VICPSHD1`)
    let mut containers = Vec::new();
    let mut rest = data.strip_prefix(b"VICPSHD1").unwrap_or_default();
    while let Some((n, tail)) = rest.split_first_chunk::<4>() {
        let n = u32::from_le_bytes(*n) as usize;
        let Some(c) = tail.get(..n) else { break };
        containers.push(c);
        rest = &tail[n..];
    }
    const COMPOSITE: u64 = 0x7c64_9c42_2f62_08e4;
    let Some(raw) = containers
        .into_iter()
        .find(|raw| crate::dxbc::Container::parse(raw).is_ok_and(|c| crate::emit::by_hash::hash(&c) == COMPOSITE))
    else {
        eprintln!("skipped: {COMPOSITE:016x} is not in {}", path.to_string_lossy());
        return;
    };
    // (the passes a run has with the switches unset, and those with the pass)
    let unset = crate::emit::TEST_SHADER_OPT.replace(None);
    let usual = crate::emit::shader_opt();
    let translate = |passes: u32| {
        crate::emit::TEST_SHADER_OPT.set(Some(passes));
        super::MOVED.set(0);
        let shader = crate::emit::translate_with_ops(raw).expect("translates");
        (shader, super::MOVED.get())
    };
    let mut validator = crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref()).ok();
    for (static_views, least) in [(false, 16), (true, 4)] {
        let was = crate::emit::TEST_STATIC_VIEWS.replace(Some(static_views));
        let (off, none) = translate((usual | D2_TEST) & !LIST_WORDS);
        let (on, moved) = translate(usual | D2_TEST | LIST_WORDS);
        crate::emit::TEST_STATIC_VIEWS.set(was);
        eprintln!(
            "{COMPOSITE:016x} (static views {static_views}, {} of them): {moved} list reads moved to the entry block; DXIL {} -> {} bytes",
            on.static_views.len(),
            off.dxil.len(),
            on.dxil.len()
        );
        assert_eq!(none, 0);
        assert!(moved >= least, "static views {static_views}: {moved} list reads moved");
        assert_ne!(off.dxil, on.dxil);
        if let Some(v) = validator.as_mut() {
            for (what, s) in [("off", &off), ("on", &on)] {
                let mut copy = s.dxil.clone();
                v.validate(&mut copy).unwrap_or_else(|e| panic!("static views {static_views}, {what}: DXIL validation failed: {e}"));
            }
        }
    }
    crate::emit::TEST_SHADER_OPT.set(unset);
}
