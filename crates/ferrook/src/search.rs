// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The search: iterative deepening over a negamax alpha-beta search, with a
//! quiescence search at the leaves and a transposition table (CPW,
//! "Iterative Deepening", "Alpha-Beta", "Quiescence Search"). From depth
//! [`ASPIRATION_MIN_DEPTH`] on, each iteration starts with a narrow window
//! around the previous score, widened on the side that fails until the score
//! falls inside (CPW, "Aspiration Windows").
//!
//! Moves are generated, scored and tried in stages. The transposition table's
//! move comes first, then the captures that win enough by static exchange
//! evaluation (one that has often cut off may lose a little, one that seldom
//! has must win some), by most valuable victim and least valuable attacker
//! (CPW, "MVV-LVA") and by how often the same capture cut off elsewhere (CPW,
//! "History Heuristic", section "Capture History"), then queen promotions. The
//! quiet moves follow, by how often their from and to squares cut off elsewhere
//! in the search, where the opponent attacked the same ones of the two, by how
//! often their piece and destination did where the pawns stood the same, and
//! right after the opponent's last move and each of the side's own last two
//! (CPW, "History Heuristic", sections "History Heuristic" and "Continuation
//! History"), and by the threats of lesser pieces that they answer or walk
//! into. Last come the other captures. Every move after the first is searched
//! with a null window first, and again with the full window only if it beats
//! the best so far at a node of the principal variation (CPW, "Principal
//! Variation Search"). Scores are fail-soft: a node may return a value outside
//! its window.
//!
//! Draws follow the rules of chess, with one exception that is usual in
//! search (CPW, "Repetitions"): a position that repeats one reached after
//! the root scores as a draw at once, since either side could repeat it
//! again, while a position from the game before the root needs its third
//! occurrence. A side that can bring such a draw about with its next move
//! has at least a draw, and the search sees that before it searches the
//! node: see [`can_repeat`]. These rules, the fifty-move rule (checkmate
//! takes precedence) and insufficient material apply everywhere, quiescence
//! search included: its evasions of check can repeat positions too.
//!
//! Late moves are searched less deep at first, and at full depth only if
//! they beat alpha (CPW, "Late Move Reductions"): quiet moves the less the
//! better their histories, captures by a share of that. The depth that is
//! left to a quiet move decides whether it is searched at all. Near the
//! horizon, those beyond a number growing with that depth are not (late-move
//! pruning, CPW, "Futility Pruning", section "Move Count Based Pruning"),
//! nor those, other than checks, for which the static evaluation lies too
//! far below alpha for one move to make up the difference (CPW, "Futility
//! Pruning"), nor those that lose more material by static exchange
//! evaluation than a margin growing with the depth (SEE pruning), nor those
//! whose histories are bad.
//!
//! Near the horizon, a node whose static evaluation beats beta by a wide
//! enough margin fails high at once (CPW, "Reverse Futility Pruning"). Both
//! reverse futility and late-move pruning depend on whether the side to move
//! is improving: whether its static evaluation has risen since its last move
//! (CPW, "Improving"). A node whose static evaluation lies far below alpha
//! leaves the decision to the quiescence search (CPW, "Razoring").
//!
//! The static evaluation that pruning uses, and that the quiescence search
//! stands pat on, is corrected by the average error the search has found in it
//! for the same side to move and pawn structure, for the same arrangement of
//! each side's other pieces and of both sides' knights and bishops, after the
//! same last two moves, and after the same last and fourth-last move (CPW,
//! "Static Evaluation Correction History").
//!
//! The histories, quiet, capture, continuation and correction, carry over
//! from one search to the next in the same game, those of moves losing a
//! part of their weight, and start afresh in a new one: see [`Histories`].
//!
//! A node without a move from the transposition table is searched one ply
//! shallower (CPW, "Internal Iterative Reductions"). Far from the horizon,
//! the table's move is searched deeper when a reduced search without it
//! shows every other move clearly worse (CPW, "Singular Extensions"), by two
//! plies where they are much worse; when that search instead shows another
//! move reaching beta, the node fails high at once (CPW, "Multi-Cut").
//!
//! Off the principal variation, a capture that a reduced search shows
//! beating beta by a margin makes the node fail high (CPW, "ProbCut").
//!
//! Where a cutoff is expected, a side that stands well enough may pass: if the
//! opponent, moving twice in a row, still cannot bring the score below beta in
//! a reduced search, the node fails high at once (CPW, "Null Move Pruning").
//! Techniques are added on their own or in groups, and kept only if an SPRT
//! test passes.

use std::cell::OnceCell;
use std::cmp::Reverse;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI16, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ferrook_core::syzygy::{Tablebases, Wdl};
use ferrook_core::{Attacked, Bitboard, Color, List, Move, MoveList, PieceKind, Position};
use ferrook_core::{cycles, threats};

use crate::chances;
use crate::eval::{Score, is_insufficient_material, won_ending};
use crate::nnue::{self, Accumulator, Cache, Change, Network, ThreatSums};
use crate::output::say;
use crate::sample::Sample;
use crate::see;
use crate::tablebase;
use crate::time::{self, Budget, Limits, Signs};
use crate::tt::{Bound, Hit, TranspositionTable};
use crate::tune;

/// The deepest ply the search reaches, quiescence included.
pub const MAX_PLY: usize = 128;
/// The score of mating now; mating in `n` plies scores `MATE - n`.
pub const MATE: Score = 32_000;
/// Scores this far from zero are mates. The table hands on mates found at the
/// end of other lines, so one can be more plies away than the deepest ply. It
/// has to count as a mate all the same: taken for an evaluation, it would hide
/// every way to win behind one score.
pub const MATE_BOUND: Score = MATE - 1_000;
const INFINITY: Score = MATE + 1;
const DRAW: Score = 0;

/// The outcome of a search.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The move to play; `None` only if there is no legal move.
    pub best_move: Option<Move>,
    /// Its score, from the side to move's point of view.
    // Read by the tests for now; data generation will record it.
    #[allow(dead_code)]
    pub score: Score,
    /// The expected line of play, starting with `best_move`.
    // Read by the tests for now.
    #[allow(dead_code)]
    pub pv: Vec<Move>,
    pub nodes: u64,
}

/// A line of play from the root, as an info line reports it.
#[derive(Clone, Debug)]
struct Line {
    /// The iteration that found it, and the deepest ply that this reached.
    depth: u32,
    seldepth: usize,
    score: Score,
    pv: Vec<Move>,
}

pub struct Search<'a> {
    table: &'a TranspositionTable,
    stop: &'a AtomicBool,
    limits: &'a Limits,
    budget: Option<Budget>,
    /// Set while the opponent is still thinking and this search ponders on
    /// the reply it expects: the clock does not stop it then.
    pondering: Option<&'a AtomicBool>,
    /// The clock would not have started the iteration under way, so a
    /// pondering search ends as soon as the opponent has moved.
    overdue: bool,
    start: Instant,
    /// The moment from which the budget counts: `start`, but for a fixed time
    /// after pondering.
    clock: Instant,
    /// Print `info` lines.
    verbose: bool,
    nodes: u64,
    seldepth: usize,
    completed_depth: u32,
    /// The depth of the iteration under way.
    root_depth: i32,
    /// Where it stands between the shallow iterations and the deep ones: from 0
    /// up to [`SHALLOW`] to 16 from 16 plies more on.
    far: i32,
    /// The width of the window at the root in the search under way.
    root_width: Score,
    aborted: bool,
    /// The keys of the game's positions, root and search path included.
    keys: Vec<u64>,
    /// The index of the root's key in `keys`.
    root_index: usize,
    /// The index in `keys` of the position reached by the latest null move
    /// on the search path, or 0: positions before it cannot repeat.
    null_barrier: usize,
    root_moves: Vec<Move>,
    /// How many of this thread's nodes went into each of them.
    root_nodes: Vec<u64>,
    /// The last root move that raised alpha in the current iteration, with its
    /// score, for an iteration that is cut short.
    root_best: Option<(Move, Score)>,
    /// The moves that this iteration's earlier lines start with, which the
    /// line under way leaves out. Empty unless MultiPV asks for more lines
    /// than one.
    left_out: Vec<Move>,
    /// The best move of the last iteration, for the first line of the next to
    /// start with. Only set for more lines than one: with one, it is the move
    /// in the table.
    first: Option<Move>,
    pv: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_length: [usize; MAX_PLY],
    histories: &'a Histories,
    /// Per ply of the current line, the static evaluation, or `None` in
    /// check.
    evals: [Option<Score>; MAX_PLY],
    /// The key of the last position evaluated for a reduction, and its
    /// evaluation.
    known: Option<(u64, Score)>,
    /// Draws from the positions that the network evaluates, for `datagen`.
    /// In a box, as a play search carries it for nothing.
    pub sample: Option<Box<Sample>>,
    /// Per ply, the move a singular-extension search leaves out there.
    excluded: [Option<Move>; MAX_PLY],
    /// The ply at which the main search handed over to the quiescence search
    /// under way.
    quiet_from: usize,
    /// Per ply, how many plies beyond the first the extensions of the current
    /// line's moves had, up to the move searched from there.
    doubles: [i32; MAX_PLY],
    /// Per ply, how many nodes there have failed high since the last one two
    /// plies earlier was entered.
    cutoffs: [i32; MAX_PLY + 2],
    /// Per ply, how many null moves have held one ply on, after the moves
    /// searched so far.
    null_held: [i32; MAX_PLY + 2],
    /// Per ply, the number in its order of the move that led there, and whether
    /// it was the table's.
    led: [(i32, bool); MAX_PLY + 2],
    /// Per ply, the piece and destination of the move being searched from
    /// there, or `None` for a null move.
    played: [Option<(usize, usize)>; MAX_PLY],
    /// Per ply, that move's places in the quiet history and in the pawn
    /// history, if it is a quiet one.
    quiet_played: [Option<(usize, usize)>; MAX_PLY],
    /// Per ply, its place in the history of captures, if it is one.
    capture_played: [Option<usize>; MAX_PLY],
    /// Per ply of the current line, the network's accumulator for the
    /// position there, valid where `computed` says so; the root's always
    /// is. Each make of a move records its change at the next ply, and an
    /// evaluation brings the accumulators up to date from the last valid
    /// one (see [`Search::evaluate`]).
    accumulators: Box<[Accumulator]>,
    /// Per ply likewise, in a network with threat inputs, their sums (see
    /// [`ThreatSums`]); empty for any other network.
    threat_sums: Box<[ThreatSums]>,
    /// Room for the threat inputs one move changes, used for every move.
    threat_list: Box<threats::ThreatList>,
    changes: Box<[Change; MAX_PLY + 1]>,
    computed: [bool; MAX_PLY + 1],
    /// The sums kept for each king bucket, for this thread's refreshes.
    cache: Cache,
    /// The evaluation network, the current one when the search began.
    network: Arc<Network>,
    /// The Syzygy tablebases loaded when the search began, if any.
    tablebases: Option<Arc<Tablebases>>,
    /// The tablebases' rank for each of the root's moves, the best first, and
    /// their score for it; empty if they did not rank them. If they did, the
    /// search keeps to the best-ranked ones and probes no further, and the
    /// info lines report the tables' score instead of the search's own,
    /// unless that is a mate.
    root_ranks: Vec<(i32, Score)>,
    /// Tablebase probes that found a result, for the info lines' `tbhits`.
    tb_hits: u64,
    /// The points on the board at the root, which decide what a score is
    /// worth.
    root_points: u32,
    /// This thread's number: 0 for the main search, from 1 on for its helpers
    /// (see [`Search::helper`]).
    thread: usize,
    /// What the threads that search the root together tell each other; `None`
    /// for a thread that searches alone.
    company: Option<&'a Company>,
    /// How many of this helper's nodes are already in [`Company::nodes`].
    published_nodes: u64,
}

/// What the threads of one search tell each other as they go.
pub struct Company {
    /// The nodes that the helpers have searched, for the main search's
    /// reports.
    nodes: AtomicU64,
    /// The depth that each thread is at, by its number: see
    /// [`Search::depth_from`].
    depths: Box<[AtomicU32]>,
}

impl Company {
    /// For a search by `threads` threads, the main one included.
    pub fn new(threads: usize) -> Company {
        Company {
            nodes: AtomicU64::new(0),
            depths: zeros(threads),
        }
    }
}

/// What searches learn about moves and static evaluations, kept from one
/// search to the next in the same game. Each search takes over the scores
/// the last one left, as the transposition table's entries are, those of
/// moves with a part taken off (see [`Histories::age`]); a new game starts
/// from fresh histories.
///
/// The threads of a search learn together, as they do through the table: all
/// of them, or where there are very many those that run near each other (see
/// [`crate::numa`]). (By M7's reports on other engines, Stockfish shares the
/// histories by the pawns and after earlier moves, Igel and Pawnocchio the
/// one by the pawns, and these three and many others the evaluation's errors,
/// Caissa first.) Two that move a score at once may lose one of the moves,
/// which does no harm.
pub struct Histories {
    /// How well each quiet move, by side to move, whether the opponent
    /// attacks its from and its to square, and those squares, has done: see
    /// [`quiet_index`] and [`update_history`].
    quiet: Box<[AtomicI16]>,
    /// How well each quiet move, by its piece and destination, has done where
    /// the pawns stood the same: see [`quiet_places`].
    pawns: Box<[AtomicI16]>,
    /// How well each quiet move, by its piece and destination, has done
    /// right after an earlier move, by that move's piece and destination:
    /// see [`continuation_index`].
    continuation: Box<[AtomicI16]>,
    /// How well each capture, by its piece, its destination and the piece it
    /// takes, has done: see [`capture_index`].
    capture: Box<[AtomicI16]>,
    /// The static evaluation's average errors.
    corrections: Corrections,
    /// The key of the position that the last search expected at the next one:
    /// the root after its best move and the reply to it. 0 for none.
    expected: AtomicU64,
}

/// The static evaluation's average errors as the search has found them, in
/// 1/256 centipawn: see [`Search::correction`].
struct Corrections {
    /// Per side to move and pawn structure: see [`pawn_index`].
    pawns: Box<[AtomicI16]>,
    /// Per owner, side to move and arrangement of that owner's pieces other
    /// than pawns: see [`nonpawn_index`].
    pieces: Box<[AtomicI16]>,
    /// Per side to move and arrangement of both sides' knights, bishops and
    /// kings: see [`minor_index`].
    minor: Box<[AtomicI16]>,
    /// Per side to move and squares of both kings.
    kings: Box<[AtomicI16]>,
    /// Per last two moves, each by its piece and destination: see
    /// [`Search::move_correction_index`].
    moves: Box<[AtomicI16]>,
}

impl Corrections {
    fn new() -> Corrections {
        Corrections {
            pawns: zeros(2 * CORRECTION_SIZE),
            pieces: zeros(4 * CORRECTION_SIZE),
            minor: zeros(2 * CORRECTION_SIZE),
            kings: zeros(2 * 64 * 64),
            moves: zeros(CONTINUATIONS * CONTINUATIONS),
        }
    }

    #[cfg(test)]
    fn are_zero(&self) -> bool {
        let whole = |table: &[AtomicI16]| table.iter().all(|e| e.load(Ordering::Relaxed) == 0);
        whole(&self.pawns)
            && whole(&self.pieces)
            && whole(&self.minor)
            && whole(&self.kings)
            && self.moves.iter().all(|e| e.load(Ordering::Relaxed) == 0)
    }

    /// The entries for `position` itself: its pawn structure's, White's and
    /// Black's pieces', the minor pieces' and the kings'.
    fn entries(&self, position: &Position) -> [&AtomicI16; 5] {
        let side = position.side_to_move().index() * CORRECTION_SIZE;
        let pieces = |owner: Color| {
            let table = 2 * owner.index() * CORRECTION_SIZE + side;
            &self.pieces[table + nonpawn_index(position, owner)]
        };
        [
            &self.pawns[side + pawn_index(position)],
            pieces(Color::White),
            pieces(Color::Black),
            &self.minor[side + minor_index(position)],
            &self.kings[kings_index(position)],
        ]
    }
}

/// `count` atomics that hold zero.
fn zeros<T: Default, Table: FromIterator<T>>(count: usize) -> Table {
    std::iter::repeat_with(T::default).take(count).collect()
}

impl Histories {
    /// Fresh histories, for a new game.
    pub fn new() -> Histories {
        Histories {
            quiet: scores(2 * QUIET_SCORES, tune::quiet_start()),
            pawns: scores(PAWN_STRUCTURES * PAWN_SCORES, 0),
            continuation: scores(CONTINUATIONS * CONTINUATIONS, tune::continuation_start()),
            capture: scores(12 * 64 * 6, 0),
            corrections: Corrections::new(),
            expected: AtomicU64::new(0),
        }
    }

    /// Whether nothing has been learnt since they were made.
    #[cfg(test)]
    pub fn are_new(&self) -> bool {
        let new = Histories::new();
        let same = |ours: &[AtomicI16], new: &[AtomicI16]| {
            let pairs = ours.iter().zip(new);
            pairs
                .map(|(a, b)| (a.load(Ordering::Relaxed), b.load(Ordering::Relaxed)))
                .all(|(a, b)| a == b)
        };
        same(&self.quiet, &new.quiet)
            && same(&self.pawns, &new.pawns)
            && same(&self.continuation, &new.continuation)
            && same(&self.capture, &new.capture)
            && self.corrections.are_zero()
            && self.expected.load(Ordering::Relaxed) == 0
    }

    /// Takes a part off the scores of moves. To be done before every search,
    /// whose own results then count for more than the last one's (the second
    /// clean-room report of M7 found such ageing in Caissa and Stormphrax).
    /// What is learnt about evaluations stays.
    pub fn age(&mut self) {
        for history in [
            &mut self.quiet,
            &mut self.pawns,
            &mut self.continuation,
            &mut self.capture,
        ] {
            for score in history.iter_mut().map(AtomicI16::get_mut) {
                *score = (i32::from(*score) * tune::history_keep() / 64) as i16;
            }
        }
    }
}

/// `count` scores that start at `start`.
fn scores(count: usize, start: Score) -> Box<[AtomicI16]> {
    let start = || AtomicI16::new(start as i16);
    std::iter::repeat_with(start).take(count).collect()
}

impl Default for Histories {
    fn default() -> Histories {
        Histories::new()
    }
}

#[cfg(test)]
impl Search<'_> {
    /// This search with `network` in place of the current one: for tests,
    /// which must not change the network other tests' searches take.
    fn with_network(mut self, network: Arc<Network>, root: &Position) -> Self {
        self.accumulators = vec![Accumulator::new(&network, root); MAX_PLY + 1].into_boxed_slice();
        self.threat_sums = threat_sums(&network, root);
        self.cache = Cache::new(&network);
        self.network = network;
        self
    }
}

/// The search's per-ply threat sums, all the root's to begin with, in a
/// network with threat inputs; none for any other.
fn threat_sums(network: &Network, root: &Position) -> Box<[ThreatSums]> {
    if network.has_threats() {
        let root = ThreatSums::new(network, &threats::Board::from_position(root));
        vec![root; MAX_PLY + 1].into_boxed_slice()
    } else {
        Box::new([])
    }
}

impl<'a> Search<'a> {
    /// A search of `root` within `limits`, whose clock started at `start`,
    /// that learns into `table` and `histories`. `history` holds the keys of
    /// the game's earlier positions, oldest first, for spotting repetitions.
    // One argument more than Clippy's default limit, all of them needed.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        table: &'a TranspositionTable,
        histories: &'a Histories,
        stop: &'a AtomicBool,
        limits: &'a Limits,
        root: &Position,
        history: &[u64],
        start: Instant,
        verbose: bool,
    ) -> Search<'a> {
        let legal = root.legal_moves();
        let named = limits.search_moves.iter();
        let named: Vec<Move> = named.filter_map(|text| root.parse_move(text)).collect();
        let chosen: Vec<Move> = legal
            .iter()
            .copied()
            .filter(|mv| named.contains(mv))
            .collect();
        let mut root_moves = if chosen.is_empty() {
            legal.to_vec()
        } else {
            chosen
        };
        let tablebases = tablebase::current();
        let (tb_hits, root_ranks) = tablebases
            .as_deref()
            .and_then(|tablebases| {
                rank_root_moves(tablebases, root, history, limits, &mut root_moves)
            })
            .unwrap_or_default();
        let mut keys = history.to_vec();
        keys.push(root.key());
        let network = nnue::current();
        Search {
            table,
            stop,
            limits,
            budget: limits.budget(root.side_to_move()),
            pondering: None,
            overdue: false,
            start,
            clock: start,
            verbose,
            nodes: 0,
            seldepth: 0,
            completed_depth: 0,
            root_depth: 0,
            far: 0,
            root_width: 2 * INFINITY,
            aborted: false,
            keys,
            root_index: history.len(),
            null_barrier: 0,
            root_nodes: vec![0; root_moves.len()],
            root_moves,
            root_best: None,
            left_out: Vec::new(),
            first: None,
            pv: Box::new([[Move::default(); MAX_PLY]; MAX_PLY]),
            pv_length: [0; MAX_PLY],
            histories,
            evals: [None; MAX_PLY],
            known: None,
            sample: None,
            excluded: [None; MAX_PLY],
            quiet_from: usize::MAX,
            doubles: [0; MAX_PLY],
            cutoffs: [0; MAX_PLY + 2],
            null_held: [0; MAX_PLY + 2],
            led: [(0, false); MAX_PLY + 2],
            played: [None; MAX_PLY],
            quiet_played: [None; MAX_PLY],
            capture_played: [None; MAX_PLY],
            accumulators: vec![Accumulator::new(&network, root); MAX_PLY + 1].into_boxed_slice(),
            threat_sums: threat_sums(&network, root),
            threat_list: threats::ThreatList::new(),
            changes: Box::new([Change::NONE; MAX_PLY + 1]),
            computed: std::array::from_fn(|ply| ply == 0),
            cache: Cache::new(&network),
            network,
            tablebases,
            root_ranks,
            tb_hits,
            root_points: chances::points(root),
            thread: 0,
            company: None,
            published_nodes: 0,
        }
    }

    /// Makes this search the helper thread `number`, from 1 on, of a main
    /// search (Lazy SMP, CPW "Lazy SMP"): it searches the same root through
    /// the shared table, prints nothing, has no clock, and stops when the stop
    /// flag is set; it adds its nodes to those of `company`. The main search
    /// decides the move.
    pub fn helper(mut self, number: usize, company: &'a Company) -> Search<'a> {
        self.thread = number;
        self.company = Some(company);
        self.verbose = false;
        self.budget = None;
        self
    }

    /// Makes this main search, if it is to ponder, do so until `flag` is
    /// cleared because the opponent has played the expected move. No limit of
    /// time ends it before that. From then on it does what a search on the
    /// clock would do that had started when the pondering did: with the time
    /// that a move got while the opponent was thinking taken off its own,
    /// every move gets about as much in all, and what is saved goes to the
    /// moves to come. Only a fixed time for the move starts anew.
    pub fn pondering(mut self, flag: &'a AtomicBool) -> Search<'a> {
        if self.limits.ponder {
            self.pondering = Some(flag);
            // Without any limit nothing tells how long to go on after that.
            self.overdue = self.limits.unlimited();
        }
        self
    }

    /// Whether the opponent is still thinking.
    fn is_pondering(&mut self) -> bool {
        let pondering = self
            .pondering
            .is_some_and(|flag| flag.load(Ordering::Relaxed));
        if self.pondering.is_some() && !pondering {
            self.pondering = None;
            if self.budget.is_some_and(|budget| budget.fixed) {
                self.clock = Instant::now();
                self.overdue = false;
            }
        }
        pondering
    }

    /// Makes this the main search of the other threads in `company`, if there
    /// are any: it reports their nodes with its own.
    pub fn with_helpers(mut self, company: &'a Company) -> Search<'a> {
        self.company = (company.depths.len() > 1).then_some(company);
        self
    }

    /// Whether this is a helper thread of a main search.
    fn is_helper(&self) -> bool {
        self.thread > 0
    }

    /// What to add to a reduction, in 1/1024 ply, before the fraction of a ply
    /// is dropped, so that threads searching together do not all search the
    /// same tree: up to half a ply more or less by chance, which makes the
    /// fraction a probability (the second clean-room report of M7 found a
    /// smaller noise from the node count in Reckless), and up to a quarter by
    /// the helper's number (the third found the like in Stockfish). Nothing
    /// for a thread that searches alone.
    fn spread(&self) -> i32 {
        if self.company.is_none() {
            return 0;
        }
        let chance = (self.nodes % 1024) as i32 - 512;
        let habit = match self.thread {
            0 => 0,
            number => 128 * ((number % 5) as i32 - 2),
        };
        chance + habit
    }

    /// The depth to search at next, when it is `depth`'s turn: that one, or
    /// for a helper the one after it, if half of the threads have got as far
    /// as `depth` already (a rule of Ethereal's, described by its author:
    /// TalkChess, "Lazy SMP and 44 cores", 7 August 2018; Winter uses it too).
    fn depth_from(&self, depth: u32, max_depth: u32) -> u32 {
        let Some(company) = self.company else {
            return depth;
        };
        let there = company.depths.iter();
        let there = there.filter(|at| at.load(Ordering::Relaxed) >= depth);
        let skip =
            self.is_helper() && depth < max_depth && 2 * there.count() >= company.depths.len();
        let depth = depth + u32::from(skip);
        company.depths[self.thread].store(depth, Ordering::Relaxed);
        depth
    }

    /// All nodes searched so far: this search's, and its helpers' when it
    /// is a main search.
    fn total_nodes(&self) -> u64 {
        match self.company {
            Some(company) if !self.is_helper() => {
                self.nodes + company.nodes.load(Ordering::Relaxed)
            }
            _ => self.nodes,
        }
    }

    /// Adds this helper's nodes since the last call to the shared count.
    fn publish_nodes(&mut self) {
        if let (true, Some(company)) = (self.is_helper(), self.company) {
            let new = self.nodes - self.published_nodes;
            company.nodes.fetch_add(new, Ordering::Relaxed);
            self.published_nodes = self.nodes;
        }
    }

    /// Searches deeper and deeper until a limit is reached, and returns the
    /// best move of the last completed iteration, or a better one that the
    /// iteration cut short by the limit had already found.
    pub fn run(&mut self, root: &Position) -> Outcome {
        // Once per search: the main thread marks it, not its helpers.
        if !self.is_helper() {
            self.table.new_search();
        }
        let predicted =
            !self.is_helper() && self.histories.expected.swap(0, Ordering::Relaxed) == root.key();
        let mut outcome = Outcome {
            best_move: self.root_moves.first().copied(),
            score: if self.root_moves.is_empty() && root.in_check() {
                -MATE
            } else {
                DRAW
            },
            pv: Vec::new(),
            nodes: 0,
        };
        if self.root_moves.is_empty() {
            if self.verbose {
                // Nothing to search: report the result of the game.
                let score = if root.in_check() { "mate 0" } else { "cp 0" };
                say!("info depth 0 score {score}");
            }
            return outcome;
        }
        let max_depth = self
            .limits
            .depth
            .unwrap_or(u32::MAX)
            .clamp(1, MAX_PLY as u32 - 1);
        let mut last_end = Duration::ZERO;
        let mut last_length = None;
        let mut previous = DRAW;
        // The mean of the iterations' scores, the last ones counting most.
        let mut average = None;
        // How many lines to find, and the last iteration's, the best first.
        let count = self.limits.multi_pv.clamp(1, self.root_moves.len());
        let mut lines = Vec::new();
        // How many iterations in a row kept the best move, and how much of
        // the soft limit to use (see time::time_scale).
        let mut best = None;
        let mut stable = 0;
        let mut scale = 1.0;
        let mut next_depth = 1;
        while next_depth <= max_depth {
            let depth = self.depth_from(next_depth, max_depth);
            next_depth = depth + 1;
            self.seldepth = 0;
            self.begin_iteration(depth as i32);
            self.root_best = None;
            // The window opens around a mean of the last scores (as in
            // Stockfish since November 2021, then Viridithas, Caissa, Berserk
            // and Reckless). A mate score stands by itself.
            let usual = average
                .filter(|_| previous.abs() < MATE_BOUND)
                .unwrap_or(previous);
            let middle = previous + (usual - previous) * tune::asp_average() / 64;
            let score = self.aspiration(root, depth as i32, middle);
            if !self.aborted && score.abs() < MATE_BOUND {
                average = Some(average.map_or(score, |usual: Score| (usual + score) / 2));
            }
            if self.aborted {
                // The root starts with the table's move, nearly always the
                // last iteration's best. A move that raised alpha after it is
                // better, although the rest of the iteration is missing (CPW,
                // "Iterative Deepening", section "How it Works").
                if let Some((mv, score)) = self.root_best
                    && outcome.best_move != Some(mv)
                {
                    if self.pv_length[0] == 0 || self.pv[0][0] != mv {
                        self.pv[0][0] = mv;
                        self.pv_length[0] = 1;
                    }
                    let line = self.line(depth, score);
                    outcome = Outcome {
                        best_move: Some(mv),
                        score,
                        pv: line.pv.clone(),
                        nodes: self.nodes,
                    };
                    self.report(&completed(vec![line], &lines, count));
                }
                break;
            }
            lines = self.other_lines(root, depth, self.line(depth, score), &lines, count);
            let Line { score, ref pv, .. } = lines[0];
            let drop = if depth > 1 && previous.abs() < MATE_BOUND && score.abs() < MATE_BOUND {
                previous - score
            } else {
                0
            };
            previous = score;
            if best == Some(pv[0]) {
                stable += 1;
            } else {
                best = Some(pv[0]);
                stable = 0;
            }
            if depth >= time::TIME_SCALE_MIN_DEPTH {
                scale = time::time_scale(Signs {
                    stable,
                    drop,
                    doubt: self.evals[0].map(|eval| score - eval),
                    effort: self.effort(pv[0]),
                    predicted,
                });
            }
            self.completed_depth = depth;
            self.first = best.filter(|_| count > 1);
            outcome = Outcome {
                best_move: best,
                score,
                pv: pv.clone(),
                nodes: self.nodes,
            };
            self.report(&lines);
            if self.aborted
                || self
                    .limits
                    .soft_nodes
                    .is_some_and(|soft| self.nodes >= soft)
            {
                break;
            }
            if let Some(mate) = self.limits.mate
                && score >= MATE_BOUND
                && (MATE - score + 1) / 2 <= mate as Score
            {
                break;
            }
            if let Some(budget) = self.budget {
                let pondering = self.is_pondering();
                let elapsed = self.clock.elapsed();
                let length = elapsed.saturating_sub(last_end);
                self.overdue = !budget.starts_another(elapsed, length, last_length, scale);
                if self.overdue && !pondering {
                    break;
                }
                last_end = elapsed;
                last_length = Some(length);
            }
        }
        outcome.nodes = self.nodes;
        if let [best, reply, ..] = outcome.pv[..]
            && !self.is_helper()
        {
            let mut next = root.clone();
            next.play(best);
            next.play(reply);
            let expected = &self.histories.expected;
            expected.store(next.key(), Ordering::Relaxed);
        }
        self.publish_nodes();
        if self.verbose {
            // The protocol asks for the final statistics before bestmove.
            let millis = self.start.elapsed().as_millis();
            let nodes = self.total_nodes();
            let nps = (u128::from(nodes) * 1000) / millis.max(1);
            say!("info nodes {nodes} nps {nps} time {millis}");
        }
        outcome
    }

    /// The line that the search of the root to `depth` has just found.
    fn line(&self, depth: u32, score: Score) -> Line {
        Line {
            depth,
            seldepth: self.seldepth.max(depth as usize),
            score,
            pv: self.pv[0][..self.pv_length[0]].to_vec(),
        }
    }

    /// This iteration's lines, the best first: `first`, and the next best
    /// ones up to `count`, each from a search without the moves that those
    /// before it start with. `last` holds the last iteration's lines, whose
    /// scores are the guesses for these, and which take the place of those
    /// that a limit cuts off.
    fn other_lines(
        &mut self,
        root: &Position,
        depth: u32,
        first: Line,
        last: &[Line],
        count: usize,
    ) -> Vec<Line> {
        let mut lines = vec![first];
        while lines.len() < count {
            let (guess, before) = (lines[0].score, &lines[lines.len() - 1]);
            self.left_out.push(before.pv[0]);
            self.seldepth = 0;
            let guess = last.get(lines.len()).map_or(guess, |line| line.score);
            let score = self.aspiration(root, depth as i32, guess);
            if self.aborted {
                break;
            }
            lines.push(self.line(depth, score));
            // In a long search every line counts as soon as it is there.
            if lines.len() < count && self.start.elapsed() >= LONG_SEARCH {
                self.report(&completed(self.in_order(lines.clone()), last, count));
            }
        }
        self.left_out.clear();
        // The last iteration's lines come after this one's, whatever their
        // scores: this one's first line has searched their moves too.
        completed(self.in_order(lines), last, count)
    }

    /// The lines with the best first, which need not be the first found: the
    /// table has learned more since. Where the tablebases have ranked the
    /// moves, their rank comes before the search's score.
    fn in_order(&self, mut lines: Vec<Line>) -> Vec<Line> {
        lines.sort_by_key(|line| {
            let rank = self.ranked(line.pv[0]).map(|(rank, _)| rank);
            Reverse((rank, line.score))
        });
        lines
    }

    /// The tablebases' rank and score for a move at the root, if they ranked
    /// the root's moves.
    fn ranked(&self, mv: Move) -> Option<(i32, Score)> {
        let index = self.root_moves.iter().position(|&other| other == mv)?;
        self.root_ranks.get(index).copied()
    }

    /// The root's moves for the line under way: those that no earlier line
    /// starts with, and of these only the best-ranked, if the tablebases have
    /// ranked them.
    fn candidates(&self) -> MoveList {
        let mut list = MoveList::new();
        let mut best = None;
        for (index, mv) in self.root_moves.iter().enumerate() {
            if self.left_out.contains(mv) {
                continue;
            }
            let rank = self.root_ranks.get(index).map(|&(rank, _)| rank);
            // The ranks fall from the first move to the last.
            if list.is_empty() || rank == best {
                best = rank;
                list.push(*mv);
            }
        }
        list
    }

    /// The share of this thread's nodes that went into the root move `best`.
    fn effort(&self, best: Move) -> f64 {
        let nodes = self
            .root_moves
            .iter()
            .position(|&mv| mv == best)
            .map_or(0, |index| self.root_nodes[index]);
        nodes as f64 / self.root_nodes.iter().sum::<u64>().max(1) as f64
    }

    /// Searches the root to `depth` in a window around `guess`, by the
    /// iterations before it, the wider the further that lies from zero: large
    /// scores change more from one iteration to the next. A score at or below
    /// the window's lower end moves that end down past it, and the upper end
    /// down towards it; a score at or above the upper end moves that end up
    /// past it, and the next search is a ply shallower, by a few plies in a row
    /// at most: the move that did better than expected is then likely to be
    /// played, and the next iteration searches it in full (the M4 clean-room
    /// report found this in Stockfish, Reckless, Viridithas, Ethereal and
    /// Weiss). Each failure widens the next step, until the score lies inside.
    /// The helper threads open wider windows, by their numbers, up to almost
    /// twice the main thread's (the third clean-room report of M7 found this in
    /// Stockfish).
    fn aspiration(&mut self, root: &Position, depth: i32, guess: Score) -> Score {
        if depth < ASPIRATION_MIN_DEPTH || guess.abs() >= MATE_BOUND {
            return self.negamax(root, depth, 0, -INFINITY, INFINITY, false);
        }
        let square = guess.abs().min(2_000).pow(2);
        let mut delta = tune::aspiration_window() + square * tune::aspiration_width() / (1 << 20);
        // Narrower the deeper the iteration, as its scores change less (as in
        // Laser, Minic and Molybdenum).
        delta = (delta + tune::asp_deep() * (depth - 12).clamp(0, 12) / 16).max(2);
        delta += delta * (self.thread % 8) as Score / 8;
        let mut alpha = (guess - delta).max(-INFINITY);
        let mut beta = (guess + delta).min(INFINITY);
        let mut shallower = 0;
        loop {
            let score = self.negamax(root, depth - shallower, 0, alpha, beta, false);
            if self.aborted {
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - delta).max(-INFINITY);
                shallower = 0;
            } else if score >= beta {
                beta = (score + delta).min(INFINITY);
                if score < MATE_BOUND {
                    shallower = (shallower + 1).min(3);
                }
            } else {
                return score;
            }
            delta += delta * tune::aspiration_growth() / 64;
        }
    }

    /// Searches `position` to `depth` in the window from `alpha` to `beta`.
    ///
    /// `cut_node` says that the node is expected to fail high: in a search
    /// off the principal variation, cut nodes, which one good move settles,
    /// and all nodes, where every move fails low, alternate (CPW, "Node
    /// Types"; Knuth and Moore, 1975). A node searched at a reduced depth is
    /// expected to refute its move, so it is a cut node; the principal
    /// variation's nodes are neither.
    fn negamax(
        &mut self,
        position: &Position,
        mut depth: i32,
        ply: usize,
        mut alpha: Score,
        beta: Score,
        cut_node: bool,
    ) -> Score {
        self.pv_length[ply] = ply;
        if depth <= 0 {
            self.quiet_from = ply;
            let score = self.quiescence(position, ply, alpha, beta);
            self.quiet_from = usize::MAX;
            return score;
        }
        self.nodes += 1;
        if self.should_abort() {
            return 0;
        }
        let root = ply == 0;
        if root {
            self.root_width = beta - alpha;
        }
        if !root && (self.is_repetition(position) || is_insufficient_material(position)) {
            return DRAW;
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(position, ply);
        }

        // Set when this is the search of a singular extension, which leaves
        // the table's move out: it takes no cutoff from the table.
        let excluded = self.excluded[ply];
        // How many moves of the line that led here were extended by two plies.
        let doubles = ply.checked_sub(1).map_or(0, |parent| self.doubles[parent]);
        self.doubles[ply] = doubles;
        self.cutoffs[ply + 2] = 0;
        // What the node's score cannot fall below, where that is known. If the
        // side to move can repeat a position with its next move, it gets at
        // least a draw, and an evaluation below that was too low.
        let mut floor = -INFINITY;
        if !root && excluded.is_none() && alpha < DRAW && self.can_repeat(position) {
            if beta <= DRAW {
                if !position.in_check() {
                    let hit = self.table.probe(position.key(), ply);
                    let eval = self.network_eval(position, ply, hit);
                    let eval = self.corrected(position, eval, self.correction(position, ply));
                    self.learn_from_repetition(position, ply, eval, depth);
                }
                return DRAW;
            }
            alpha = DRAW;
            floor = DRAW;
        }
        // A search of only some of the root's moves does not tell what the
        // position is worth: it has a table entry of its own, as has each
        // further line of several, and corrects no evaluation.
        let line = if root { self.left_out.len() as u64 } else { 0 };
        let restricted = root && (line > 0 || !self.limits.search_moves.is_empty());
        let key = if restricted {
            (!position.key()).wrapping_add(line.wrapping_mul(LINE_KEYS))
        } else {
            position.key()
        };
        let clock = position.halfmove_clock();
        let hit = self
            .table
            .probe(key, ply)
            .map(|hit| hit.believed(clock, ply));
        // Whether the position is on the principal variation, or has been.
        let was_pv = beta - alpha > 1 || hit.is_some_and(|hit| hit.was_pv);
        if let Some(hit) = hit
            && !root
            && excluded.is_none()
            && i32::from(hit.depth) >= depth
            && position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK
        {
            // An exact score inside the window does not cut off, so that the
            // principal variation stays whole. Nor, off it, does a fail-high
            // where none is expected: the reductions that led here went by
            // that expectation, so a search is worth more than the entry.
            // (The second clean-room report of M7 found this in Hobbes and
            // Berserk.)
            let unexpected = beta - alpha == 1 && !cut_node && hit.score >= beta;
            // And one needs an entry a ply deeper than the node (as in
            // Stockfish since version 17; the third clean-room report of M7
            // found this in Caissa, Obsidian, PlentyChess and Viridithas).
            let too_shallow =
                beta - alpha == 1 && hit.score >= beta && i32::from(hit.depth) == depth;
            if hit.fails(alpha, beta) && !unexpected && !too_shallow {
                return hit.score.max(floor);
            }
        }

        // A position the tablebases know needs no search. They are probed
        // only after a capture or a pawn move, where the fifty-move counter
        // is 0 and the table's result stands, without castling rights, and
        // with few enough pieces. A draw is exact; a win is a lower bound
        // and a loss an upper one, since a mate may be nearer. A bound that
        // does not cut off still holds: a win becomes the floor of the
        // node's result, a loss its ceiling.
        let mut tablebase_ceiling = None;
        if !root
            && self.root_ranks.is_empty()
            && excluded.is_none()
            && position.halfmove_clock() == 0
            && position.castling_rights().is_empty()
            && let Some(wdl) = self.probe_tablebases(position, depth)
        {
            self.tb_hits += 1;
            let score = tablebase::score(wdl, self.limits.syzygy_rule50);
            let bound = if score >= tablebase::WIN {
                Bound::Lower
            } else if score <= -tablebase::WIN {
                Bound::Upper
            } else {
                Bound::Exact
            };
            let cutoff = match bound {
                Bound::Exact => true,
                Bound::Lower => score >= beta,
                Bound::Upper => score <= alpha,
            };
            if cutoff {
                let found = Hit {
                    best_move: None,
                    score,
                    depth: (depth + TABLEBASE_DEPTH).clamp(0, i32::from(u8::MAX)) as u8,
                    bound,
                    eval: None,
                    was_pv,
                };
                self.table.store(key, ply, found);
                return score;
            }
            match bound {
                Bound::Lower => {
                    floor = score;
                    alpha = alpha.max(score);
                }
                Bound::Upper => tablebase_ceiling = Some(score),
                Bound::Exact => {}
            }
        }

        // The moves are generated only when needed. In check they are needed
        // at once, as no pruning below returns without them; elsewhere the
        // pruning returns from many nodes first, and until a node survives it,
        // all that matters is whether there is a move, as a side without one
        // is stalemated.
        let in_check = position.in_check();
        let generated = if root {
            Some(self.candidates())
        } else {
            in_check.then(|| position.legal_moves())
        };
        let none = match &generated {
            Some(moves) => moves.is_empty(),
            None => !position.has_legal_move(),
        };
        if none {
            return if in_check { -MATE + ply as Score } else { DRAW };
        }
        // Fifty moves without a capture or pawn move draw, unless the last
        // of them mated, which the empty move list above has caught.
        if !root && position.halfmove_clock() >= 100 {
            return DRAW;
        }

        let pv_node = beta - alpha > 1;
        // The static evaluation, never taken in check, where it means
        // little. It is kept per ply to tell whether the side to move is
        // improving: whether it beats the evaluation two plies earlier, or
        // four if the side was in check then (CPW, "Improving").
        //
        // The table's move will most likely be searched first, so the entry of
        // the position after it is asked for now, and comes from memory in the
        // meantime.
        if let Some(mv) = hit.and_then(|hit| hit.best_move) {
            self.table.prefetch(position.likely_key_after(mv));
        }
        let network_eval = (!in_check).then(|| self.network_eval(position, ply, hit));
        // The network's evaluation goes into the table at once, as the pruning
        // below returns from many nodes without a result to store.
        if hit.is_none()
            && excluded.is_none()
            && let Some(eval) = network_eval
        {
            self.table.store_eval(key, eval, was_pv);
        }
        let correction = if in_check {
            0
        } else {
            self.correction(position, ply)
        };
        let eval_here = network_eval.map(|eval| self.corrected(position, eval, correction));
        if excluded.is_none() {
            self.evals[ply] = eval_here;
            if depth < tune::teach_depth() || hit.is_none() {
                self.learn_from_evaluation(ply);
            }
        }
        if floor == DRAW
            && let Some(eval) = eval_here
        {
            self.learn_from_repetition(position, ply, eval, depth);
        }
        let gain = eval_here.map_or(0, |eval| {
            [2, 4]
                .into_iter()
                .find_map(|back| {
                    ply.checked_sub(back)
                        .and_then(|earlier| self.evals[earlier])
                })
                .map_or(0, |earlier| eval - earlier)
        });
        let improving = gain > 0;
        // Whether the opponent's last move left it worse off than it thought
        // before: the evaluation for the side to move is better than the last
        // one was bad.
        let worsening = ply > 0
            && matches!((eval_here, self.evals[ply - 1]), (Some(here), Some(before)) if here > -before);
        // Whether the table remembers the node on the principal variation,
        // which it is not on now.
        let marked = was_pv && !pv_node;
        // Nodes on the principal variation are not pruned on it.
        let static_eval = eval_here.filter(|_| !pv_node);
        // What the pruning of whole nodes goes by, up to the null move: the
        // table's score instead, where it knows better. Near the fifty-move
        // limit neither says how the game will end: a won position may be
        // drawn, and a drawn one lost by the move that starts the count anew.
        let node_eval = static_eval
            .filter(|_| position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK)
            .map(|eval| hit.map_or(eval, |hit| hit.refine(eval)));

        // Reverse futility pruning: near the horizon, an evaluation that
        // beats beta by more than a margin growing with the depth is taken
        // to hold, and the node fails high without a search. The margin is
        // smaller for a side that is improving, as in Stockfish.
        // For an improving side it goes some plies further from the horizon
        // (the third clean-room report of M7 found this in Hobbes).
        // The score returned lies between beta and the evaluation, which may
        // not hold in full.
        if let Some(eval) = node_eval
            && excluded.is_none()
            && depth <= tune::rfp_depth() + tune::rfp_improve_depth() * i32::from(improving)
            && beta.abs() < MATE_BOUND
        {
            // The margin is another at an expected cut node that the table does
            // not hold (as in Stockfish from version 16.1 to 17.1; since
            // version 18 Stockfish has such a term at every node that the table
            // does not hold, and so has Caissa).
            let margin = self.by_depth(tune::rfp_margin(), tune::rfp_margin_deep()) * depth
                + tune::rfp_quadratic() * depth * depth / 8
                - tune::rfp_improving() * i32::from(improving)
                - tune::rfp_fresh() * depth * i32::from(cut_node && hit.is_none())
                // More where the evaluation needed a large correction (as in
                // Stockfish, Reckless, Viridithas and Stormphrax).
                + tune::rfp_correction() * correction.abs() / 64;
            // Below zero, a node could fail high with less than beta.
            if eval - margin.max(0) >= beta {
                // The tablebases' word is no evaluation: a win stays one.
                if eval >= tablebase::WIN {
                    return eval;
                }
                return beta + (eval - beta) * tune::rfp_blend() / 64;
            }
        }

        // In check there is no evaluation, but a score from the table that is
        // exact or a lower bound stands in for it, with a margin of its own
        // (the third clean-room report of M7 found this in PlentyChess and
        // Quanticade).
        if in_check
            && !pv_node
            && excluded.is_none()
            && depth <= tune::rfp_check_depth()
            && beta.abs() < MATE_BOUND
            && position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK
            && let Some(hit) = hit
            && hit.bound != Bound::Upper
            && hit.score.abs() < MATE_BOUND
            && hit.score - tune::rfp_check_margin() * depth >= beta
        {
            if hit.score >= tablebase::WIN {
                return hit.score;
            }
            let blend = tune::rfp_check_blend();
            return (hit.score * blend + beta * (64 - blend)) / 64;
        }

        // Razoring: near the horizon, an evaluation this far below alpha (by
        // the square of the depth, too, as in Stockfish, Reckless, Hobbes and
        // Pawnocchio) is unlikely to be lifted by a quiet move, so the
        // quiescence search decides, and if it fails low too, the node fails
        // low with it (CPW, "Razoring").
        if let Some(eval) = node_eval
            && excluded.is_none()
            && depth <= tune::razor_depth()
            && alpha.abs() < MATE_BOUND
            && eval + tune::razor_margin() * depth + tune::razor_quadratic() * depth * depth < alpha
        {
            let score = self.quiescence(position, ply, alpha, alpha + 1);
            if self.aborted {
                return 0;
            }
            if score <= alpha {
                return score.max(floor);
            }
        }

        // Null-move pruning, never twice in a row, never in check, and only
        // with a knight, bishop, rook or queen to move: with pawns and king
        // alone, passing could be the best move (zugzwang) and the test would
        // mislead.
        let mut near_miss = false;
        // After several of the parent's moves passing has held already, so it
        // probably does here (as in Stockfish).
        let held = ply
            .checked_sub(1)
            .map_or(0, |parent| self.null_held[parent]);
        let easier = tune::null_siblings() * held.min(4);
        if let Some(eval) = node_eval
            && excluded.is_none()
            && depth >= tune::null_depth()
            && self.null_barrier != self.keys.len() - 1
            && beta.abs() < MATE_BOUND
            && has_pieces(position)
            // Only where a cutoff is expected (as in Stockfish since July 2024,
            // Reckless, Viridithas and Obsidian).
            && cut_node
            && eval >= beta
            // The evaluation itself, without the table's word (as in
            // Stockfish, PlentyChess, Stormphrax and Obsidian), must clear a
            // bar that falls with the depth (these and Reckless) and for a side
            // that is improving (Stockfish, Reckless, Stormphrax and
            // Viridithas).
            && static_eval.is_some_and(|plain| {
                let bar = tune::null_bar() - 4 * depth - 25 * i32::from(improving) - easier;
                plain >= beta + bar
            })
        {
            let mut child = position.clone();
            child.play_null();
            self.table.prefetch(child.key());
            self.record_change(ply + 1, Change::NONE);
            self.played[ply] = None;
            self.quiet_played[ply] = None;
            self.capture_played[ply] = None;
            self.keys.push(child.key());
            let barrier = std::mem::replace(&mut self.null_barrier, self.keys.len() - 1);
            // A ply less deep where the table's move is a capture: a side with
            // something to take can more easily afford to pass (the third
            // clean-room report of M7 found this in Viridithas).
            let captures = hit
                .and_then(|hit| hit.best_move)
                .is_some_and(|mv| mv.is_capture());
            // It is less shallow for a side that is improving.
            let further = tune::null_deep_improving() * i32::from(improving);
            let reduced =
                depth - 1 - null_move_reduction(depth, eval - beta, further) - i32::from(captures);
            let score = -self.negamax(&child, reduced, ply + 1, -beta, -beta + 1, !cut_node);
            self.null_barrier = barrier;
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            if score >= beta {
                if let Some(parent) = ply.checked_sub(1) {
                    self.null_held[parent] += 1;
                }
                // A mate found after passing is not a proof of mate.
                return if score >= MATE_BOUND { beta } else { score };
            }
            near_miss = score > beta - tune::null_move_near_miss();
        }

        let table_move = self
            .first
            .filter(|_| root && self.left_out.is_empty())
            .or_else(|| hit.and_then(|hit| hit.best_move));

        // ProbCut: off the principal variation, a capture that wins enough
        // material to lift the evaluation past a raised beta, and that a
        // quiescence search and then a search four plies shallower confirm
        // against that raised beta, makes the node fail high (CPW,
        // "ProbCut", after Buro, here with captures only). The further the
        // evaluation lies above beta, the shallower that search, by up to
        // three plies more (the second clean-room report of M7 found this
        // in Reckless and Viridithas), and one more for a side that is
        // improving, which needs less proof (the third found this in Reckless
        // and Stockfish). Skipped when the table already shows the node short
        // of the raised beta.
        if let Some(eval) = static_eval
            && excluded.is_none()
            && depth >= tune::probcut_depth()
            && beta.abs() < MATE_BOUND
        {
            // The raised beta lies higher the deeper the node: there the search
            // that is saved is the larger one, and so is the harm of a wrong
            // cut.
            let raised = beta + tune::probcut_margin() + tune::probcut_per_depth() * (depth - 6)
                // Lower for a side that is improving (as in Stockfish,
                // Reckless, Viridithas and Stormphrax).
                - tune::prob_improving() * i32::from(improving);
            let short = hit.is_some_and(|hit| {
                i32::from(hit.depth) >= depth - tune::probcut_reduction()
                    && hit.score < raised
                    && hit.bound != Bound::Lower
            });
            if !short {
                debug_assert!(!root, "a static evaluation at a root");
                let surplus = ((eval - beta) / tune::probcut_surplus()).clamp(0, 3);
                let shallower = tune::probcut_reduction() + surplus + i32::from(improving);
                self.quiet_played[ply] = None;
                self.capture_played[ply] = None;
                let mut captures = MoveList::new();
                for &mv in &position.legal_captures() {
                    if see::reaches(position, mv, raised - eval) {
                        captures.push(mv);
                    }
                }
                let first = table_move.filter(|mv| captures.contains(mv));
                let mut picker = Picker::new(Some(&captures), first);
                while let Some((mv, _)) = picker.pick(position, &self.histories.capture, || None) {
                    self.table.prefetch(position.likely_key_after(mv));
                    let mut child = position.clone();
                    child.play(mv);
                    self.table.prefetch(child.key());
                    self.record_change(ply + 1, Change::of(position, mv));
                    self.played[ply] = Some(piece_and_destination(position, mv));
                    self.keys.push(child.key());
                    let mut score = -self.quiescence(&child, ply + 1, -raised, -raised + 1);
                    if score >= raised && !self.aborted {
                        score = -self.negamax(
                            &child,
                            depth - 1 - shallower,
                            ply + 1,
                            -raised,
                            -raised + 1,
                            !cut_node,
                        );
                    }
                    self.keys.pop();
                    if self.aborted {
                        return 0;
                    }
                    if score >= raised {
                        let found = Hit {
                            best_move: Some(mv),
                            score,
                            depth: (depth - shallower).max(1) as u8,
                            bound: Bound::Lower,
                            eval: network_eval,
                            was_pv,
                        };
                        self.table.store(key, ply, found);
                        // It is a bound from a shallower search, so a part of
                        // what lies above beta is taken off (as in Reckless),
                        // but never of a tablebase win.
                        if score < tablebase::WIN {
                            return score - (score - beta).max(0) * tune::prob_draw() / 64;
                        }
                        return score;
                    }
                }
            }
        }

        // Internal iterative reduction: without a move from the table, the
        // moves are searched in a poorer order, and the node is searched one
        // ply shallower instead of first searching to find a good move
        // (CPW, "Internal Iterative Reductions"). The same where the table's
        // move comes from a much shallower search (the third clean-room report
        // of M7 found this in Quanticade, Hobbes and Stormphrax). Not at the
        // root. The same where the null move failed by very little: one ply
        // less then suffices to show that a move reaches beta.
        let poor = table_move.is_none()
            || hit.is_some_and(|hit| {
                i32::from(hit.depth) + self.by_depth(tune::iir_gap(), tune::iir_gap_deep()) <= depth
            });
        if near_miss || !root && depth >= tune::iir_depth() && poor {
            depth -= 1;
        }

        // The table's move, unless it is one of another position with the same
        // key.
        let table_move_here = table_move.filter(|&mv| match &generated {
            Some(moves) => moves.contains(&mv),
            None => position.is_legal(mv),
        });

        // Singular extension: when the table's move scored at least so much
        // from nearly this depth, the node is searched again without it, at a
        // share of the depth, on a null window a margin below that score. If
        // every other move fails low there, the table's move is singular and is
        // searched one ply deeper (CPW, "Singular Extensions"), two off the
        // principal variation, or on it if the others fall short by a further
        // margin, and a quiet one three off it if they do by far (the M4
        // clean-room report found the third ply in Reckless; only for quiet
        // moves, as here, it is in Berserk, Hobbes, Integral, Renegade, Sirius
        // and Tarnished). A line gets only so many of these further plies. If
        // instead another move reaches beta too, the node fails high at once
        // with that move's score (CPW, "Multi-Cut"; the second clean-room
        // report of M7 found this score returned in Hobbes). Failing that,
        // where the table's move is not alone, it is searched three plies
        // shallower if its score reaches beta, two on the principal variation,
        // and one if only a cutoff is expected. Not at the root, nor past twice
        // the iteration's depth, nor near the fifty-move limit, where the
        // table's score says little and a search at a share of the depth may
        // not see the draw.
        let mut extension = 0;
        if let Some(hit) = hit
            && let Some(table_move) = table_move_here
            && !root
            && excluded.is_none()
            && depth >= tune::se_min_depth()
            && (ply as i32) < 2 * self.root_depth
            && hit.bound != Bound::Upper
            && i32::from(hit.depth)
                >= depth - self.by_depth(tune::se_table_depth(), tune::se_table_depth_deep())
            && hit.score.abs() < MATE_BOUND
            && position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK
        {
            // What else moves the score that the others must reach, in 1/16 of
            // a centipawn: it lies closer to it the deeper the table's search
            // was, from three plies less than the node on.
            let further = tune::se_deeper() * (i32::from(hit.depth) - depth + 3).clamp(0, 8);
            let singular_beta = hit.score - tune::se_margin() * depth / 16 - further / 16;
            self.excluded[ply] = Some(table_move);
            let score = self.negamax(
                position,
                (depth - 1) * tune::se_depth() / 64,
                ply,
                singular_beta - 1,
                singular_beta,
                cut_node,
            );
            self.excluded[ply] = None;
            // Its line is not this node's.
            self.pv_length[ply] = ply;
            if self.aborted {
                return 0;
            }
            if score < singular_beta {
                if is_quiet(table_move) {
                    // It gains as if by a cutoff at half the depth
                    // (Black Marlin does so, too, by the whole depth).
                    let attacked = position.attacked(!position.side_to_move()).by_any;
                    let bonus = history_bonus((depth - 1) / 2);
                    self.update_quiet(position, attacked, table_move, ply, bonus);
                }
                // Easier where the evaluation needed a large correction (as in
                // Stockfish, Reckless and Stormphrax).
                let easier = tune::se_corr() * correction.abs().min(300) / 64;
                let clearly = score < singular_beta + easier - tune::se_double_margin();
                let by_far = score < singular_beta + easier - tune::se_triple_margin();
                // On the principal variation two plies need more (as in Stockfish,
                // Reckless, PlentyChess, Stormphrax, Hobbes, Pawnocchio and
                // Quanticade), and there are never three.
                let on_pv = tune::se_double_margin() + tune::se_pv_two();
                let twice = doubles < tune::se_most_doubles();
                extension = if pv_node && twice && score < singular_beta + easier - on_pv {
                    2
                } else if clearly && !pv_node && twice {
                    2 + i32::from(by_far && is_quiet(table_move))
                } else {
                    1
                };
            } else if score >= beta {
                return score;
            } else if hit.score >= beta || cut_node {
                extension = if hit.score >= beta {
                    // Two on the principal variation (as in Viridithas,
                    // Obsidian and Hobbes).
                    -3 + i32::from(pv_node)
                } else {
                    -1
                };
            }
        }

        // The squares the opponent attacks: moving away from one, or onto
        // one, a move is a different one for its history. Found when the first
        // history needs them.
        let attacked = OnceCell::new();
        let attacked = || attacked.get_or_init(|| position.attacked(!position.side_to_move()));
        let mut picker = Picker::new(generated.as_ref(), table_move_here);
        let mut quiets_tried = MoveList::new();
        let mut captures_tried = MoveList::new();
        // The nodes that each of the quiet moves tried took.
        let mut costs: List<u64, 256> = List::new();
        let original_alpha = alpha;
        let mut best_score = floor;
        let mut best_move = None;
        let mut raises = 0;
        // The most by which a reduced quiet move has improved the evaluation.
        let mut record = None;
        let deep_hit = hit.is_some_and(|hit| i32::from(hit.depth) >= depth);
        let table_capture = table_move.is_some_and(|mv| mv.is_capture());
        // What the kind of the node adds to the reductions of its late moves,
        // in 1/1024 ply: more at an expected cut node, where the opponent's
        // last move left it worse off, and with an entry at least as deep as
        // the node; less on the principal variation. Less, too, where the table
        // remembers the node there (as in Stockfish, Reckless and PlentyChess),
        // less again if its search was deep (Stockfish, Reckless) or a cutoff
        // is expected (Stockfish); a part is given back if its score lies at or
        // below alpha (PlentyChess, Viridithas, Stormphrax).
        let by_kind = tune::lmr_cut_node() * i32::from(cut_node)
            + tune::lmr_worsening() * i32::from(worsening)
            + tune::lmr_hit_depth() * i32::from(deep_hit)
            - tune::lmr_pv() * i32::from(pv_node)
            + if marked {
                let low = hit.is_some_and(|hit| hit.has_score() && hit.score <= alpha);
                tune::lmr_marked_low() * i32::from(low)
                    - tune::lmr_marked()
                    - tune::lmr_marked_deep() * i32::from(deep_hit)
                    - tune::lmr_marked_cut() * i32::from(cut_node)
            } else {
                0
            };
        // The pruning of quiet moves goes by a reduction of its own, to which
        // the kind of the node matters less (as in Stockfish and PlentyChess).
        let by_kind_pruned = tune::prune_cut_node() * i32::from(cut_node)
            + tune::prune_worsening() * i32::from(worsening)
            + tune::prune_hit_depth() * i32::from(deep_hit)
            - tune::prune_pv() * i32::from(pv_node);
        // A large correction of the evaluation is a sign of doubt (as in
        // Stockfish, Reckless, PlentyChess, Viridithas, Stormphrax and
        // Obsidian).
        let doubt = tune::lmr_correction() * correction.abs().min(128) / 16;
        self.null_held[ply] = 0;
        // How many moves the order has before the next one.
        let mut next = 0;
        while let Some((mv, order)) = picker.pick(position, &self.histories.capture, || {
            Some(self.quiet_order(position, attacked(), ply))
        }) {
            let i = next;
            next += 1;
            if Some(mv) == excluded {
                continue;
            }
            // Where the table's move is singular, the node is critical, and the
            // others are searched a ply deeper too (clean-room reports found this
            // in Stockfish, PlentyChess and Tarnished, and for a while in
            // Reckless).
            let extension = if Some(mv) == table_move {
                extension
            } else {
                i32::from(extension > 0)
            };
            let mut new_depth = depth - 1 + extension;
            self.doubles[ply] = doubles + (extension - 1).max(0);
            // Late-move pruning: near the horizon and out of check, once
            // enough quiet moves have failed, all the remaining ones are
            // skipped, though they still count in the order.
            // Not at the root, and only after a move that does not lose to
            // mate, so that a way out is never cut.
            if !root
                && !in_check
                && depth <= tune::lmp_depth()
                && best_score > -MATE_BOUND
                && is_quiet(mv)
                && {
                    // More of them are searched at an expected cut node.
                    let count = late_move_count(depth, improving) as i32;
                    let count = if cut_node {
                        count * tune::lmp_cut() / 64
                    } else {
                        count
                    };
                    quiets_tried.len() as i32 >= count
                }
            {
                next += picker.skip_quiets();
                continue;
            }
            // The reduction a late move gets, in 1/1024 ply, but for what a
            // check it gives takes off: less on the principal variation, and
            // there less still the more of the root's window is left; less in
            // check, where every move answers the same threat; more when the
            // side to move is not improving and at an expected cut node; more
            // the further it lies below alpha (see [`reduction_by_eval`]); less
            // or more as a move's history is good or bad, a quiet one's being
            // its ordering score; and less for a capture that does not lose
            // material. Rounded only once summed, small parts of it count
            // together. Only the reductions below ask for it, and the pruning
            // of quiet moves.
            let reduces = depth >= tune::lmr_depth() && i >= tune::lmr_index() as usize;
            let (reduction, taken_off) = if reduces || is_quiet(mv) && best_score > -MATE_BOUND {
                let window = if pv_node {
                    tune::lmr_window() * (beta - alpha) / self.root_width
                } else {
                    0
                };
                let alike = tune::lmr_not_improving() * i32::from(!improving)
                    - window
                    - tune::lmr_in_check() * i32::from(in_check)
                    + tune::lmr_table_capture() * i32::from(table_capture && is_quiet(mv))
                    + tune::lmr_no_move() * i32::from(cut_node && table_move.is_none())
                    + tune::lmr_raise() * raises
                    + tune::lmr_cutoffs() * i32::from(self.cutoffs[ply + 1] > tune::many_cutoffs())
                    - doubt
                    - tune::lmr_passed() * i32::from(is_quiet(mv) && passes(position, mv))
                    - tune::lmr_escape()
                        * if is_quiet(mv) {
                            escape(position, &threats(attacked()), mv).signum()
                        } else {
                            0
                        }
                    - tune::lmr_improvement() * gain.clamp(-256, 256) / 16
                    + static_eval.map_or(0, |eval| reduction_by_eval(alpha - eval))
                    - if is_quiet(mv) {
                        // Without the order's bonus for an escape, which counts
                        // by itself, and with less of its history with these
                        // pawns (Stockfish and Reckless have neither in their
                        // reductions).
                        let part = if order < TABLE_MOVE_ORDER {
                            escape(position, &threats(attacked()), mv) * tune::threat_order_weight()
                                / 64
                        } else {
                            0
                        };
                        let pawns = if order < TABLE_MOVE_ORDER {
                            let (_, place) = quiet_places(position, attacked().by_any, mv);
                            let known = self.histories.pawns[place].load(Ordering::Relaxed);
                            Score::from(known) * tune::order_pawns() / 64
                        } else {
                            0
                        };
                        let kept = order - part - pawns * tune::lmr_pawns_less() / 64;
                        kept * 1024 / tune::lmr_history_divisor()
                    } else {
                        let history = &self.histories.capture[capture_index(position, mv)];
                        tune::lmr_good_capture() * i32::from(order > 0)
                            + Score::from(history.load(Ordering::Relaxed)) * 1024
                                / tune::lmr_capture_divisor()
                    };
                (
                    late_move_reduction(depth, i) + by_kind + alike,
                    pruning_reduction(depth, i) + by_kind_pruned + alike,
                )
            } else {
                (0, 0)
            };
            // The depth a quiet move is then searched to, plus one.
            let quiet_depth = (depth - (taken_off >> 10)).clamp(1, depth);
            // History pruning: near the horizon and out of check, a quiet move
            // whose history is worse than a bound that falls with the depth is
            // skipped. Again not at the root, and only after a move that does
            // not lose to mate. The bound is lower for a side that is
            // improving.
            if !root
                && !in_check
                && quiet_depth <= HISTORY_PRUNING_MAX_DEPTH
                && best_score > -MATE_BOUND
                && is_quiet(mv)
                && order
                    < -tune::history_pruning_margin() * depth
                        - tune::history_pruning_base()
                        - tune::prune_improving() * i32::from(improving)
            {
                // Those after it have a worse history yet (as in Viridithas,
                // Stormphrax, Obsidian and Berserk).
                next += picker.skip_quiets();
                continue;
            }
            // Futility pruning: near the horizon, a quiet move cannot lift a
            // static evaluation this far below alpha above it, so it is not
            // searched, unless it gives check. How near the horizon is goes
            // by the depth the move would be searched to, which may count as
            // below it here (the third clean-room report of M7 found this in
            // PlentyChess). Again only after a move that does not lose to mate.
            let futility_depth = (depth - (taken_off >> 10)).clamp(-1, depth);
            if let Some(eval) = static_eval
                && futility_depth <= tune::futility_depth()
                && best_score > -MATE_BOUND
                && is_quiet(mv)
                && eval
                    + futility_margin(futility_depth)
                    // Less where the table has only an upper bound (as in
                    // Hobbes).
                    - tune::fut_upper()
                        * i32::from(
                            hit.is_some_and(|hit| hit.has_score() && hit.bound == Bound::Upper),
                        )
                    // More for a move with a good history (as in Stockfish,
                    // Reckless and PlentyChess).
                    + tune::fut_history() * order.clamp(-HISTORY_MAX, HISTORY_MAX) / HISTORY_MAX
                    <= alpha
                && !position.gives_check(mv)
            {
                // The quiet moves after it have a worse history: they are
                // futile too (as in Minic).
                next += picker.skip_quiets_without_check(position);
                continue;
            }
            // The same for a capture that does not win enough by exchange,
            // whatever it takes: the exchange has already said that little of
            // this will stay won (the third clean-room report of M7 found this
            // in PlentyChess, Quanticade, Sirius, Reckless and Hobbes).
            if let Some(eval) = static_eval
                && depth <= tune::futility_depth()
                && best_score > -MATE_BOUND
                && mv.is_capture()
                && order < 0
                && eval + futility_margin(depth) * tune::losing_futility() / 64 <= alpha
                && !position.gives_check(mv)
            {
                continue;
            }
            // What is left to do before the move is made takes about as long as
            // the entry of the position after it needs to come from memory.
            self.table.prefetch(position.likely_key_after(mv));
            // SEE pruning: near the horizon and out of check, a move that loses
            // more material by static exchange evaluation than a margin growing
            // with the depth is not searched, unless it gives check. For a
            // quiet move, that depth too is the one it would be searched to,
            // and one that gives check is spared only up to a wider margin,
            // like that of the captures (the third clean-room report of M7
            // found this in Viridithas, Serendipity and Stockfish). Not at the
            // root, and again only after a move that does not lose to mate. A
            // capture ordered among the good ones has passed a test of its own.
            let see_depth = if is_quiet(mv) { quiet_depth } else { depth };
            if !root
                && !in_check
                && see_depth <= self.by_depth(tune::see_depth(), tune::see_depth_deep())
                && best_score > -MATE_BOUND
                && !(mv.is_capture() && order > 0 && order < TABLE_MOVE_ORDER)
                && {
                    // A quiet move may lose more the better its history is (as
                    // in Ethereal, Reckless, Stormphrax and many others; the M4
                    // clean-room report and the second of M7 describe it). A
                    // move may lose more at an expected cut node, and where the
                    // opponent's last move left it worse off.
                    let further = if is_quiet(mv) {
                        order.clamp(-HISTORY_MAX, HISTORY_MAX) * tune::see_history() / 65_536
                    } else {
                        0
                    } + tune::see_cut_node() * i32::from(cut_node)
                        + tune::see_worsening() * i32::from(worsening);
                    let least = see_pruning_margin(see_depth, is_quiet(mv)) - further;
                    if is_quiet(mv) {
                        !see::quiet_reaches(position, mv, least, attacked().by_any)
                    } else {
                        !see::reaches(position, mv, least)
                    }
                }
                && (!position.gives_check(mv)
                    || is_quiet(mv) && !see::reaches(position, mv, see_check_margin(depth)))
            {
                continue;
            }
            let mut child = position.clone();
            child.play(mv);
            self.table.prefetch(child.key());
            self.record_change(ply + 1, Change::of(position, mv));
            self.played[ply] = Some(piece_and_destination(position, mv));
            self.quiet_played[ply] =
                is_quiet(mv).then(|| quiet_places(position, attacked().by_any, mv));
            self.capture_played[ply] = mv.is_capture().then(|| capture_index(position, mv));
            self.keys.push(child.key());
            self.led[ply + 1] = (i as i32, Some(mv) == table_move_here);
            let nodes_before = self.nodes;
            // Principal variation search: after the first move, a move only
            // has to be shown no better than alpha, which a null window
            // proves more cheaply. One that beats alpha at a node of the
            // principal variation is searched again with the full window,
            // for its exact score.
            let next_cuts = !pv_node && !cut_node;
            let mut searches = 1;
            // On the principal variation, a later move must beat alpha by a
            // little more than nothing, or it counts as no better: that saves
            // the searches which only tell two moves of nearly equal worth
            // apart.
            let bar = if pv_node {
                (alpha + tune::pv_step()).min(beta - 1)
            } else {
                alpha
            };
            let mut score = if i == 0 {
                -self.negamax(&child, new_depth, ply + 1, -beta, -alpha, next_cuts)
            } else {
                // Late-move reductions: less for a move that gives check, less
                // for a quiet one that improves the evaluation by more than
                // any reduced before it (the second clean-room report of M7
                // found this in Stockfish and Anvil), and for a capture only a
                // share of what a quiet move would get.
                let reduction = if reduces {
                    let reduction =
                        reduction - tune::lmr_gives_check() * i32::from(child.in_check());
                    let reduction = if is_quiet(mv)
                        && !child.in_check()
                        && let Some(here) = eval_here
                    {
                        let hit = self.table.probe(child.key(), ply + 1);
                        let eval = self.network_eval(&child, ply + 1, hit);
                        self.known = Some((child.key(), eval));
                        let gain =
                            -self.corrected(&child, eval, self.correction(&child, ply + 1)) - here;
                        let beaten = record.is_some_and(|record| gain > record);
                        record = record.max(Some(gain));
                        reduction - tune::lmr_record() * i32::from(beaten)
                    } else {
                        reduction
                    };
                    let reduction = if is_quiet(mv) {
                        reduction
                    } else {
                        // With a base of its own (as in Reckless and
                        // PlentyChess), more at an expected cut node (as in
                        // Berserk), and less the more it takes (as in Stockfish
                        // and PlentyChess).
                        let taken = see::value(victim(position, mv));
                        reduction * tune::lmr_capture_share() / 64
                            + tune::cap_base()
                            + tune::cap_cut() * i32::from(cut_node)
                            - tune::cap_taken() * taken / 1000
                    };
                    ((reduction + self.spread()) >> 10).clamp(0, depth - 2)
                } else {
                    0
                };
                let mut score = -self.negamax(
                    &child,
                    new_depth - reduction,
                    ply + 1,
                    -bar - 1,
                    -bar,
                    reduction > 0 || !cut_node,
                );
                // A move that beats alpha is searched again, but one ply less
                // deep if it hardly beats the best score so far: with the
                // null window if it was reduced, and below with the full one
                // on the principal variation. (The clean-room reports found
                // the first in Stockfish, Reckless, Viridithas and Ethereal,
                // and the second, for a move that was not reduced, in
                // Stockfish.)
                if score > bar && !self.aborted {
                    let reduced = new_depth - reduction;
                    if score < best_score + tune::lmr_shallower_margin()
                        && (reduction > 0 || pv_node && new_depth > 1)
                    {
                        new_depth -= 1;
                    }
                    if reduction > 0 && new_depth > reduced {
                        searches += 1;
                        score =
                            -self.negamax(&child, new_depth, ply + 1, -bar - 1, -bar, !cut_node);
                    }
                }
                score
            };
            if i > 0 && pv_node && score > bar && score < beta && !self.aborted {
                score = -self.negamax(&child, new_depth, ply + 1, -beta, -alpha, false);
            } else if i > 0 && pv_node && score <= bar {
                score = score.min(alpha);
            }
            self.keys.pop();
            // Only the first line's: the others' say nothing about how sure
            // its move is.
            if root
                && self.left_out.is_empty()
                && let Some(index) = self.root_moves.iter().position(|&m| m == mv)
            {
                self.root_nodes[index] += self.nodes - nodes_before;
            }
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = Some(mv);
                if score > alpha {
                    alpha = score;
                    self.update_pv(ply, mv);
                    if root {
                        self.root_best = Some((mv, score));
                    }
                    if score >= beta {
                        self.cutoffs[ply] += 1;
                        // Where the table's move was another, its expectation was
                        // wrong, and the histories learn as if a ply deeper (the
                        // third clean-room report of M7 found this in Hobbes).
                        let wrong = excluded.is_none() && table_move.is_some_and(|m| m != mv);
                        let taught = depth + i32::from(wrong);
                        if is_quiet(mv) {
                            // The cutoff move gains, for each time that it
                            // failed high here (the clean-room reports of M7
                            // found this in Renegade and PlentyChess), and up
                            // to twice as much the more moves were tried
                            // before it, as it was then
                            // harder to find (the second clean-room report of
                            // M7 found this in Stormphrax and Stockfish), and
                            // as if a ply deeper where the static evaluation
                            // had not promised the score (as in Viridithas and
                            // Stockfish). It gains nothing as the first quiet
                            // one tried near the horizon, which says little
                            // (the reports found this in Ethereal). The quiet
                            // moves tried before it, which did not cut off,
                            // lose.
                            let surprise = eval_here.is_some_and(|eval| eval <= best_score);
                            let bonus = history_bonus(taught + i32::from(surprise));
                            if depth > tune::trivial_depth() || !quiets_tried.is_empty() {
                                let tried = quiets_tried.len() + captures_tried.len();
                                let harder =
                                    bonus * (16 + (tried as Score).min(tune::tried_most())) / 16;
                                let harder = (harder * searches).min(HISTORY_MAX);
                                self.update_quiet(position, attacked().by_any, mv, ply, harder);
                            }
                            let most = self.by_depth(
                                tune::history_malus_max(),
                                tune::history_malus_max_deep(),
                            );
                            // Each loses less the more of them there are (as in
                            // Reckless and Berserk), and the later ones less
                            // than the first (as in Stockfish and Reckless).
                            let less = tune::malus_by_count() * quiets_tried.len().min(16) as i32;
                            let malus = history_malus(taught, most) * (1024 - less) / 1024;
                            // And each loses the more the more nodes it took,
                            // from half as much to half as much again.
                            let usual = costs.iter().sum::<u64>() / costs.len().max(1) as u64;
                            for (nth, (&tried, &cost)) in (0..).zip(quiets_tried.iter().zip(&costs))
                            {
                                let malus =
                                    malus * (1024 - tune::malus_later() * i32::min(nth, 10)) / 1024;
                                let share = (32 * cost / usual.max(1)).min(64) as Score;
                                let malus = malus * (32 + share) / 64;
                                self.update_quiet(position, attacked().by_any, tried, ply, -malus);
                            }
                        } else if mv.is_capture() {
                            self.update_capture(position, mv, capture_bonus(taught));
                            // The quiet moves tried before it lose, too (as in
                            // Rodent, Midnight and Renegade).
                            let most = self.by_depth(
                                tune::history_malus_max(),
                                tune::history_malus_max_deep(),
                            );
                            let malus = history_malus(taught, most);
                            for &tried in &quiets_tried {
                                self.update_quiet(position, attacked().by_any, tried, ply, -malus);
                            }
                        }
                        // The captures tried before it lose whatever cut off,
                        // and more than a cutoff gives (as in Stockfish,
                        // Reckless and PlentyChess).
                        let malus = capture_bonus(taught) * tune::capture_malus() / 64;
                        for &tried in &captures_tried {
                            self.update_capture(position, tried, -malus);
                        }
                        break;
                    }
                    raises += 1;
                    // The best move for now has not lost, even if another one
                    // cuts off later (the fourth clean-room report of M7 found
                    // this in Calvin; Stockfish has had it since version 7, and
                    // Reckless, Stormphrax and Obsidian have it, too).
                    continue;
                }
            }
            if is_quiet(mv) {
                costs.push(self.nodes - nodes_before);
                quiets_tried.push(mv);
            } else if mv.is_capture() {
                captures_tried.push(mv);
            }
        }

        if excluded.is_some() {
            // The search tells only about the other moves, so it neither
            // stores nor corrects anything. If the left-out move was the only
            // one, it fails low.
            return if best_score == -INFINITY {
                alpha
            } else {
                best_score
            };
        }

        // Where no move beats alpha, the move that led here was a good one.
        // That is news above all where a move was expected to. (The second
        // clean-room report of M7 found this in Stockfish, Reckless,
        // Viridithas, Hobbes, Halogen, Stormphrax, Integral and Caissa;
        // Reckless does it only there.)
        if best_score <= original_alpha {
            let expected = cut_node || pv_node;
            let share = if expected {
                tune::prior_bonus()
            } else {
                tune::prior_all()
            };
            // What else says that the move was a good one counts anywhere.
            let share = share + self.prior_share(ply, best_score);
            if share > 0 {
                self.reward_last_move(ply, history_bonus(depth) * share.min(384) / 64);
            }
            // A capture that led here gains, too (as in Stockfish, Reckless and
            // Stormphrax).
            if expected
                && let Some(last) = ply.checked_sub(1)
                && let Some(place) = self.capture_played[last]
            {
                update_history(&self.histories.capture[place], capture_bonus(depth) / 2);
            }
        }

        // A score above beta is a bound, found by a search that looked no
        // further: the shallower that was, the closer to beta the score is
        // taken to lie (the clean-room reports found such blends in Stockfish,
        // Viridithas and PlentyChess, among others).
        if best_score > beta && best_score < tablebase::WIN && beta > -tablebase::WIN {
            let weight = tune::temper_main();
            best_score = (best_score * depth * 64 + beta * weight) / (depth * 64 + weight);
        }
        if let Some(ceiling) = tablebase_ceiling {
            best_score = best_score.min(ceiling);
        }
        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        // The result corrects the static evaluation of positions that share the
        // pawns, pieces or last moves when it says something about it: out of
        // check, with a quiet move as the best one or a capture that loses
        // material, without a mate score, and only in the direction its bound
        // allows.
        if let Some(eval) = eval_here
            && !restricted
            // A capture that loses material says as much as a quiet move (as in
            // Pawnocchio, Viridithas, Hobbes and Caissa).
            && best_move.is_none_or(|mv| {
                is_quiet(mv) || !see::reaches(position, mv, 0)
            })
            && best_score.abs() < MATE_BOUND
            && match bound {
                Bound::Exact => true,
                Bound::Lower => best_score > eval,
                Bound::Upper => best_score < eval,
            }
        {
            self.update_correction(position, ply, best_score - eval, depth);
        }
        let found = Hit {
            best_move,
            score: best_score,
            depth: depth as u8,
            bound,
            eval: network_eval,
            was_pv,
        };
        self.table.store(key, ply, found);
        best_score
    }

    /// Searches captures and queen promotions until the position is quiet,
    /// or every move when in check, so that the evaluation is taken only in
    /// quiet positions. The side to move may also stand pat on the static
    /// evaluation when not in check, and then skips captures that lose
    /// material by static exchange evaluation. Its results go into the
    /// transposition table at depth 0, and off the principal variation any
    /// result there that fails high or low saves the search (CPW,
    /// "Transposition Table", section "Quiescence Search").
    fn quiescence(
        &mut self,
        position: &Position,
        ply: usize,
        mut alpha: Score,
        beta: Score,
    ) -> Score {
        self.pv_length[ply] = ply;
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);
        if self.should_abort() {
            return 0;
        }
        if self.is_repetition(position) || is_insufficient_material(position) {
            return DRAW;
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(position, ply);
        }
        let in_check = position.in_check();
        let fifty_moves = position.halfmove_clock() >= 100;
        // As in the main search, a repetition within reach is worth a draw.
        let mut best_score = -INFINITY;
        if alpha < DRAW && !fifty_moves && self.can_repeat(position) {
            if beta <= DRAW {
                return DRAW;
            }
            alpha = DRAW;
            best_score = DRAW;
        }
        let key = position.key();
        let clock = position.halfmove_clock();
        let hit = self
            .table
            .probe(key, ply)
            .map(|hit| hit.believed(clock, ply));
        let was_pv = beta - alpha > 1 || hit.is_some_and(|hit| hit.was_pv);
        if let Some(hit) = hit
            && beta - alpha == 1
            && position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK
            && hit.fails(alpha, beta)
        {
            return hit.score.max(best_score);
        }
        let original_alpha = alpha;
        let mut network_eval = None;
        if !in_check {
            if fifty_moves {
                return DRAW;
            }
            let eval = self.network_eval(position, ply, hit);
            network_eval = Some(eval);
            let evaluation = self.corrected(position, eval, self.correction(position, ply));
            let mut stand_pat = evaluation;
            // A search's score tells more than the evaluation where its bound
            // puts the true value beyond it.
            if let Some(hit) = hit
                && hit.score.abs() < MATE_BOUND
                && match hit.bound {
                    Bound::Exact => true,
                    Bound::Lower => hit.score > stand_pat,
                    Bound::Upper => hit.score < stand_pat,
                }
            {
                stand_pat = hit.score;
            }
            if stand_pat >= beta {
                // The evaluation alone, which no search has confirmed, is drawn
                // back towards beta (as in Stockfish, Reckless and
                // PlentyChess).
                if stand_pat == evaluation && stand_pat < tablebase::WIN && beta > -tablebase::WIN {
                    stand_pat = (stand_pat * 37 + beta * 27) / 64;
                }
                if hit.is_none_or(|hit| !hit.has_score()) {
                    let found = Hit {
                        best_move: None,
                        score: stand_pat,
                        depth: 0,
                        bound: Bound::Lower,
                        eval: network_eval,
                        was_pv,
                    };
                    self.table.store(key, ply, found);
                }
                return stand_pat;
            }
            alpha = alpha.max(stand_pat);
            best_score = best_score.max(stand_pat);
        }
        // In check every evasion; otherwise only the captures and the pushes
        // to a queen, generated alone, and whether there is any other move
        // only when there are none of those (a stalemate).
        let moves = if in_check {
            position.legal_moves()
        } else {
            position.legal_captures()
        };
        if moves.is_empty() && (in_check || !position.has_legal_move()) {
            return if in_check { -MATE + ply as Score } else { DRAW };
        }
        if fifty_moves {
            // In check, and not mated.
            return DRAW;
        }
        let table_move = hit
            .and_then(|hit| hit.best_move)
            .filter(|mv| moves.contains(mv));
        let mut picker = Picker::new(Some(&moves), table_move);
        let mut best_move = None;
        let last_move = ply.checked_sub(1).and_then(|before| self.played[before]);
        let last_to = last_move.map(|(_, to)| to);
        let mut tried = 0;
        // What a capture may lose by exchange, or, below zero, what it must
        // win.
        let given = tune::qs_give_first() * i32::from(self.quiet_from == ply);
        // How many captures are searched, beside the exceptions below: some
        // more at the ply where the main search hands over, as what is missed
        // there is missed for its whole last ply.
        let most = tune::qs_moves() + tune::qs_first() * i32::from(self.quiet_from == ply);
        while let Some((mv, order)) = picker.pick(position, &self.histories.capture, || None) {
            // Out of check, only captures and queen promotions are here, and
            // the order gives negative scores to the captures that lose
            // material, and puts them last. One that does not win enough is not
            // searched, unless the table named it.
            if !in_check && order < 0 && given <= 0 {
                break;
            }
            if !in_check
                && (order < 0 || given < 0 && Some(mv) != table_move)
                && !see::reaches(position, mv, -given)
            {
                continue;
            }
            // The best captures come first, so after a few of them only those
            // are searched that take on the square where the last move went,
            // or that give check (the second clean-room report of M7 found
            // this in Stockfish and Quanticade).
            if !in_check
                && tried >= most
                && last_to != Some(mv.to().index())
                && !position.gives_check(mv)
            {
                continue;
            }
            tried += 1;
            self.table.prefetch(position.likely_key_after(mv));
            let mut child = position.clone();
            child.play(mv);
            self.table.prefetch(child.key());
            self.record_change(ply + 1, Change::of(position, mv));
            self.played[ply] = Some(piece_and_destination(position, mv));
            self.keys.push(child.key());
            let score = -self.quiescence(&child, ply + 1, -beta, -alpha);
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = Some(mv);
                    self.update_pv(ply, mv);
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        let found = Hit {
            best_move,
            score: best_score,
            depth: 0,
            bound,
            eval: network_eval,
            was_pv,
        };
        self.table.store(key, ply, found);
        best_score
    }

    /// Notes that the iteration to `depth` begins.
    fn begin_iteration(&mut self, depth: i32) {
        self.root_depth = depth;
        self.far = (depth - SHALLOW).clamp(0, 16);
    }

    /// A setting that goes with the depth of the iteration under way: `short`
    /// up to depth [`SHALLOW`], where games with little time are decided,
    /// `long` from 16 plies more on, and in proportion between them, rounded.
    /// Forerunners, by the clean-room reports: in ShashChess three settings of
    /// the singular extensions went by the iteration's depth in steps (2022),
    /// in Stockfish the least depth of the singular test was lower in deep
    /// iterations (15.1 to 17.1), and in Cosette the depth limits of two
    /// pruning rules grow with the iteration's depth. Nearest is Coda, where
    /// the margins of reverse futility pruning and ProbCut and the reductions
    /// have gone with that depth in a line since June 2026, and two more rules
    /// since September.
    fn by_depth(&self, short: i32, long: i32) -> i32 {
        short + (((long - short) * self.far + 8) >> 4)
    }

    /// The network's evaluation of `position`, from the table if `hit`, what
    /// it holds for the position, has it.
    fn network_eval(&mut self, position: &Position, ply: usize, hit: Option<Hit>) -> Score {
        if let Some((key, eval)) = self.known
            && key == position.key()
        {
            return eval;
        }
        hit.and_then(|hit| hit.eval)
            .unwrap_or_else(|| self.evaluate(position, ply))
    }

    /// The network's evaluation `eval` of `position` plus the `correction`
    /// learnt for it (see [`Search::correction`]), short of a mate. The sum
    /// fades as the fifty-move counter rises, to about half at the draw: a side
    /// that has made no progress for long is less likely to win than its
    /// position says (the clean-room reports found this in Stockfish, Weiss and
    /// Viridithas, and in PlentyChess, which also applies it after the stored
    /// evaluation is read).
    fn corrected(&self, position: &Position, eval: Score, correction: Score) -> Score {
        let officers_worth = self.by_depth(tune::eval_officers(), tune::eval_officers_deep());
        let eval = eval * (8192 + officers_worth * (officers(position) - 35)) / 8192;
        // The more pawns are left, too, the more the evaluation counts (as in
        // Stockfish, Reckless and PlentyChess).
        let pawns = position.by_kind(PieceKind::Pawn).count() as Score;
        let eval = eval * (8192 + tune::eval_pawns() * (pawns - 10)) / 8192;
        let eval = calibrated(position, eval);
        let clock = Score::from(position.halfmove_clock().min(100));
        let scale = tune::fifty_scale();
        ((eval + correction) * (scale - clock) / scale).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// The correction learnt for `position` at `ply`, in centipawns: the
    /// weighted sum of what the tables hold for its side to move and its pawn
    /// structure, each side's other pieces, both sides' knights and bishops,
    /// the squares of both kings (as in Leorik), the last two moves, and the
    /// last and fourth-last move (as in Stockfish, Reckless and PlentyChess)
    /// (CPW, "Static Evaluation Correction History"; the M4 clean-room report
    /// found keys for the pieces other than pawns, one per colour, and for the
    /// last moves in Weiss, Stockfish, Reckless and Viridithas, and for the
    /// minor pieces in Weiss, Stockfish and Viridithas). Each table learns from
    /// the error left after the correction, so together they settle where it is
    /// right, whatever their weights.
    fn correction(&self, position: &Position, ply: usize) -> Score {
        let corrections = &self.histories.corrections;
        let [pawns, white, black, minor, kings] = corrections
            .entries(position)
            .map(|entry| Score::from(entry.load(Ordering::Relaxed)));
        let after = |back: usize| {
            self.move_correction_index(ply, back).map_or(0, |index| {
                Score::from(corrections.moves[index].load(Ordering::Relaxed))
            })
        };
        let moves = after(2);
        let fourth = after(4);
        let sum = tune::correction_pawns() * pawns
            + self.by_depth(tune::correction_pieces(), tune::correction_pieces_deep())
                * (white + black)
            + tune::correction_minor() * minor
            + tune::correction_kings() * kings
            + tune::correction_moves() * moves
            + tune::correction_fourth() * fourth;
        sum / (64 * CORRECTION_GRAIN)
    }

    /// The place in the correction history of the last move before `ply` after
    /// the one `back` plies before it, if both were moves and not passes.
    fn move_correction_index(&self, ply: usize, back: usize) -> Option<usize> {
        let earlier = |back: usize| ply.checked_sub(back).and_then(|ply| self.played[ply]);
        let (piece, to) = earlier(1)?;
        Some(continuation_index(earlier(back)?, piece, to))
    }

    /// The network's evaluation of `position`, the position at `ply` of the
    /// current line, for the side to move. A position where neither side
    /// can mate is a draw.
    fn evaluate(&mut self, position: &Position, ply: usize) -> Score {
        if is_insufficient_material(position) {
            return DRAW;
        }
        if let Some(score) = won_ending(position) {
            return score;
        }
        if let Some(sample) = &mut self.sample {
            sample.offer(position);
        }
        let mut valid = ply;
        while !self.computed[valid] {
            valid -= 1;
        }
        if valid < ply && !self.threat_sums.is_empty() {
            // The board at `valid`, the one at `ply` with the later moves
            // taken back, played forward again ply by ply.
            let mut board = threats::Board::from_position(position);
            for change in self.changes[valid + 1..=ply].iter().rev() {
                change.undo_board(&mut board);
            }
            for next in valid + 1..=ply {
                let (before, after) = self.threat_sums.split_at_mut(next);
                after[0].apply_from(
                    &before[next - 1],
                    &self.network,
                    &mut board,
                    &self.changes[next],
                    &mut self.threat_list,
                );
            }
        }
        for next in valid + 1..=ply {
            let (before, after) = self.accumulators.split_at_mut(next);
            let refresh =
                after[0].apply_from(&before[next - 1], &self.network, &self.changes[next]);
            if refresh.contains(&true) {
                // A king changed bucket: that side is summed again from the
                // board at `next`, the one at `ply` with the later moves
                // taken back.
                let mut pieces = nnue::pieces(position);
                for change in self.changes[next + 1..=ply].iter().rev() {
                    change.undo(&mut pieces);
                }
                for perspective in Color::ALL {
                    if refresh[perspective.index()] {
                        after[0].refresh(&self.network, &mut self.cache, perspective, &pieces);
                    }
                }
            }
            self.computed[next] = true;
        }
        let (side, pieces) = (position.side_to_move(), position.occupied().count());
        let accumulator = &self.accumulators[ply];
        let rearranged = self.limits.rearranged;
        let score = match self.threat_sums.get(ply) {
            Some(sums) => {
                #[cfg(test)]
                assert_eq!(
                    *sums,
                    ThreatSums::new(&self.network, &threats::Board::from_position(position)),
                    "threat sums at ply {ply}: {}",
                    position.to_fen()
                );
                accumulator.evaluate_with(&self.network, sums, side, pieces, rearranged)
            }
            None => accumulator.evaluate(&self.network, side, pieces, rearranged),
        };
        score.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Notes that the position at `ply` arises from the one before it by
    /// `change`, so its accumulator needs updating before it is used.
    fn record_change(&mut self, ply: usize, change: Change) {
        self.changes[ply] = change;
        self.computed[ply] = false;
    }

    /// Moves the corrections for `position` at `ply` towards the error that a
    /// search to `depth` found in its corrected static evaluation: `error` is
    /// the search's score minus that evaluation. Each table's entry becomes a
    /// moving average of the static evaluation's error, in which deeper
    /// searches weigh more.
    fn update_correction(&self, position: &Position, ply: usize, error: Score, depth: i32) {
        let weight = depth * tune::correction_per_depth() / 64 + 1;
        let weight = weight.min(tune::correction_weight_max());
        let largest = tune::correction_error_limit();
        let step = error.clamp(-largest, largest) * weight;
        // One downwards counts for more (as in Stockfish since October 2025).
        let step = if error < 0 {
            step * tune::corr_down() / 64
        } else {
            step
        };
        let limit = self.by_depth(tune::correction_limit(), tune::correction_limit_deep())
            * CORRECTION_GRAIN;
        let corrections = &self.histories.corrections;
        // Each table has a step of its own (as in Stockfish, Pawnocchio and
        // Hobbes).
        let (pieces, minor) = (tune::corr_rate_pieces(), tune::corr_rate_minor());
        let rates = [64, pieces, pieces, minor, 64];
        for (entry, rate) in corrections.entries(position).into_iter().zip(rates) {
            let moved = Score::from(entry.load(Ordering::Relaxed)) + step * rate / 64;
            entry.store(moved.clamp(-limit, limit) as i16, Ordering::Relaxed);
        }
        for back in [2, 4] {
            if let Some(index) = self.move_correction_index(ply, back) {
                let entry = &corrections.moves[index];
                let moved = Score::from(entry.load(Ordering::Relaxed)) + step;
                let limit = Score::from(i16::MAX);
                entry.store(moved.clamp(-limit, limit) as i16, Ordering::Relaxed);
            }
        }
    }

    /// Corrects the static evaluation `eval` of a position whose side to move
    /// can repeat an earlier one, if it is worse than the draw that this side
    /// has for certain (the second clean-room report of M7 found this in
    /// Hobbes, Integral and Viridithas).
    fn learn_from_repetition(&mut self, position: &Position, ply: usize, eval: Score, depth: i32) {
        if eval < DRAW {
            self.update_correction(position, ply, DRAW - eval, depth);
        }
    }

    /// The two earlier moves whose continuation histories learn in full at
    /// `ply`: the one just played and the one before it.
    fn earlier_moves(&self, ply: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        let one = ply.checked_sub(1).and_then(|back| self.played[back]);
        let two = ply.checked_sub(2).and_then(|back| self.played[back]);
        one.into_iter().chain(two)
    }

    /// What scores the quiet moves of `position` at `ply`, where the opponent
    /// attacks the squares `attacked`.
    fn quiet_order(&self, position: &Position, attacked: &Attacked, ply: usize) -> QuietOrder<'_> {
        let own = QUIET_SCORES * position.side_to_move().index();
        let after = |back: usize| {
            ply.checked_sub(back)
                .and_then(|earlier| self.played[earlier])
                .map_or(&NO_CONTINUATION[..], |earlier| {
                    &self.histories.continuation[continuation_index(earlier, 0, 0)..]
                })
                .first_chunk()
                .expect("a move's continuations end with the table")
        };
        QuietOrder {
            history: self.histories.quiet[own..]
                .first_chunk()
                .expect("a side's scores end with the table"),
            pawns: self.histories.pawns[PAWN_SCORES * pawn_structure(position)..]
                .first_chunk()
                .expect("a structure's scores end with the table"),
            after_last: after(1),
            after_second: after(2),
            after_fourth: after(4),
            attacked: attacked.by_any,
            threats: threats(attacked),
        }
    }

    /// Adds `bonus` (a malus if negative) to the history and continuation
    /// histories of the quiet move `mv` at `ply`.
    fn update_quiet(
        &mut self,
        position: &Position,
        attacked: Bitboard,
        mv: Move,
        ply: usize,
        bonus: Score,
    ) {
        let (quiet, pawns) = quiet_places(position, attacked, mv);
        let before = self.histories.quiet[quiet].load(Ordering::Relaxed).into();
        update_history(&self.histories.quiet[quiet], bonus);
        update_history(&self.histories.pawns[pawns], bonus);
        self.update_continuations(piece_and_destination(position, mv), ply, before, bonus);
    }

    /// Adds `bonus` (a malus if negative) to the history of the capture `mv`.
    fn update_capture(&mut self, position: &Position, mv: Move, bonus: Score) {
        let place = capture_index(position, mv);
        update_history(&self.histories.capture[place], bonus);
    }

    /// Adds `bonus` to the same histories of the move that led to `ply`, if it
    /// was a quiet one.
    fn reward_last_move(&mut self, ply: usize, bonus: Score) {
        if let Some(last) = ply.checked_sub(1)
            && let Some((quiet, pawns)) = self.quiet_played[last]
            && let Some(played) = self.played[last]
        {
            let before = self.histories.quiet[quiet].load(Ordering::Relaxed).into();
            update_history(&self.histories.quiet[quiet], bonus);
            update_history(&self.histories.pawns[pawns], bonus);
            self.update_continuations(played, last, before, bonus);
        }
    }

    /// What more of a cutoff's bonus the quiet move that led to `ply` gets
    /// where nothing beat alpha and the score is `score`, in 1/64.
    fn prior_share(&self, ply: usize, score: Score) -> Score {
        let Some(last) = ply.checked_sub(1) else {
            return 0;
        };
        if self.quiet_played[last].is_none() {
            return 0;
        }
        // The later it came in its order, the more (as in Stockfish, Reckless
        // and Stormphrax), and more if the table had named it (as in Reckless
        // and Stormphrax).
        let (place, named) = self.led[ply];
        let share = tune::prior_late() * place.min(16) / 8 + tune::prior_table() * i32::from(named);
        // More where the score is worse for the side to move than its own
        // evaluation, or than what the opponent's had promised (as in
        // Stockfish, Reckless and Stormphrax).
        let below = self.evals[ply].is_some_and(|eval| score < eval - 35);
        let short = self.evals[last].is_some_and(|before| score < -before - 35);
        share + tune::prior_below() * i32::from(below) + tune::prior_promised() * i32::from(short)
    }

    /// Lets the quiet move that led to the node at `ply` learn from how it
    /// changed the evaluation for the side that played it (Stockfish since
    /// December 2020, and many engines; that only nodes near the horizon or
    /// without an entry teach is Reckless's, by the clean-room reports of M7).
    fn learn_from_evaluation(&self, ply: usize) {
        if let Some(last) = ply.checked_sub(1)
            && let (Some(here), Some(before)) = (self.evals[ply], self.evals[last])
            && let Some((quiet, _)) = self.quiet_played[last]
        {
            let most = tune::teach_most();
            // A move gains a little for having been made at all (as in
            // Stockfish and PlentyChess).
            let gain = (tune::teach_bias() - here - before).clamp(-most, most);
            // A change for the worse teaches less than one for the better (as
            // in Stockfish, Reckless and PlentyChess, in each in its own form).
            let gain = if gain < 0 {
                gain * tune::teach_loss() / 64
            } else {
                gain
            };
            update_history(&self.histories.quiet[quiet], gain * tune::eval_teach());
        }
    }

    /// Adds `bonus` to the continuation histories, after the earlier moves that
    /// count at `ply`, of a move by its piece and destination. `quiet` is its
    /// score in the quiet history before the update.
    fn update_continuations(
        &mut self,
        (piece, to): (usize, usize),
        ply: usize,
        quiet: Score,
        bonus: Score,
    ) {
        let bonus = bonus * tune::continuation_bonus() / 64;
        let bonus = if bonus < 0 {
            bonus * tune::continuation_malus() / 64
        } else {
            bonus
        };
        // They decay in part by what they say together, with half of what the
        // quiet history says, and in part each by its own score: a move that
        // the histories already agree on learns less. The clean-room reports of
        // M7 found a decay by the common base alone in PlentyChess, the first,
        // and in Stormphrax, Sirius, Tarnished, Viridithas, Integral,
        // Quanticade, Stash, Hobbes and Icarus, and the half of the quiet
        // history in Potential, Sirius, Stormphrax and Integral.
        let together = self
            .earlier_moves(ply)
            .map(|earlier| {
                let index = continuation_index(earlier, piece, to);
                Score::from(self.histories.continuation[index].load(Ordering::Relaxed))
            })
            .sum::<Score>()
            + quiet / 2;
        // Each learns two thirds as much if neither it nor one before it holds a
        // positive score, and up to all of it the more of them do (the fifth
        // clean-room report of M7 found this in Stockfish, there by their
        // number).
        let mut agreed = 0;
        for (nth, earlier) in (1..).zip(self.earlier_moves(ply)) {
            let entry = &self.histories.continuation[continuation_index(earlier, piece, to)];
            agreed += i32::from(entry.load(Ordering::Relaxed) > 0);
            decay_history(entry, bonus * (128 + 64 * agreed / nth) / 192, together);
        }
        // The one after the side's own move two turns ago learns half as much
        // (as in Obsidian).
        if let Some(earlier) = ply.checked_sub(4).and_then(|back| self.played[back]) {
            let index = continuation_index(earlier, piece, to);
            decay_history(&self.histories.continuation[index], bonus / 2, together);
        }
    }

    fn update_pv(&mut self, ply: usize, mv: Move) {
        self.pv[ply][ply] = mv;
        let end = self.pv_length[ply + 1].max(ply + 1);
        for i in ply + 1..end {
            self.pv[ply][i] = self.pv[ply + 1][i];
        }
        self.pv_length[ply] = end;
    }

    /// Whether the position at the end of the search path draws by
    /// repetition; see [`is_repetition`].
    fn is_repetition(&self, position: &Position) -> bool {
        is_repetition(
            &self.keys,
            self.root_index,
            self.null_barrier,
            position.halfmove_clock(),
        )
    }

    /// Whether the side to move can draw by repetition with its next move; see
    /// [`can_repeat`].
    fn can_repeat(&self, position: &Position) -> bool {
        can_repeat(position, &self.keys, self.root_index, self.null_barrier)
    }

    /// Checks the node limit and, every 1,024 nodes, the clock and the stop
    /// flag.
    fn should_abort(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if self.limits.nodes.is_some_and(|limit| self.reached(limit)) {
            self.aborted = true;
        } else if self.nodes.is_multiple_of(1024) {
            self.look_at_the_clock();
        }
        self.aborted
    }

    /// Whether `limit` nodes have been searched, by all threads together (the
    /// helpers' count in steps of 1,024). A helper goes on until the main
    /// search stops it; that one counts the others only from its second
    /// iteration on, so that there is a searched move to play.
    fn reached(&self, limit: u64) -> bool {
        let searched = if self.completed_depth >= 1 {
            self.total_nodes()
        } else {
            self.nodes
        };
        !self.is_helper() && searched >= limit
    }

    /// Ends the search if its time is up or the stop flag is set. The clock
    /// cannot stop the first iteration, so that there is always a searched move
    /// to play.
    fn look_at_the_clock(&mut self) {
        self.publish_nodes();
        let out_of_time = self.completed_depth >= 1
            && !self.is_pondering()
            && (self.overdue
                || self
                    .budget
                    .is_some_and(|budget| self.clock.elapsed() >= budget.hard));
        if out_of_time || self.stop.load(Ordering::Relaxed) {
            self.aborted = true;
        }
    }

    /// The tablebases' result for `position` at `depth`, if they are
    /// loaded, cover it and the probe limits allow: at most
    /// SyzygyProbeLimit pieces, and at exactly that many only from
    /// SyzygyProbeDepth on.
    fn probe_tablebases(&mut self, position: &Position, depth: i32) -> Option<Wdl> {
        let tablebases = self.tablebases.as_deref()?;
        let limit = tablebases
            .max_pieces()
            .min(self.limits.syzygy_probe_limit as usize);
        let pieces = position.occupied().count() as usize;
        if pieces > limit || (pieces == limit && depth < self.limits.syzygy_probe_depth as i32) {
            return None;
        }
        let result = tablebases.probe_wdl(position);
        // Tables that lie on a slow disk may take longer than a thousand nodes.
        self.look_at_the_clock();
        result
    }

    fn report(&self, lines: &[Line]) {
        if !self.verbose {
            return;
        }
        let elapsed = self.start.elapsed();
        let millis = elapsed.as_millis();
        let nodes = self.total_nodes();
        let nps = (u128::from(nodes) * 1000) / millis.max(1);
        let hashfull = self.table.hashfull();
        // This thread's tablebase hits, when tables are loaded.
        let tb_hits = match self.tablebases {
            Some(_) => format!(" tbhits {}", self.tb_hits),
            None => String::new(),
        };
        for (index, line) in lines.iter().enumerate() {
            let Line {
                depth,
                seldepth,
                score,
                ref pv,
            } = *line;
            let number = if self.limits.multi_pv > 1 {
                format!(" multipv {}", index + 1)
            } else {
                String::new()
            };
            // With the root in the tables, their verdict, unless the search has
            // found a mate, which says more.
            let (shown, [win, draw, loss]) = match self.ranked(pv[0]) {
                Some((_, tables)) if score.abs() < MATE_BOUND => {
                    (tables, chances::of_verdict(tables))
                }
                _ => (
                    chances::centipawns(score, self.root_points),
                    chances::win_draw_loss(score, self.root_points),
                ),
            };
            let wdl = if self.limits.show_wdl {
                format!(" wdl {win} {draw} {loss}")
            } else {
                String::new()
            };
            let pv: Vec<String> = pv
                .iter()
                .map(|mv| mv.to_uci(self.limits.chess960))
                .collect();
            say!(
                "info depth {depth} seldepth {seldepth}{number} score {}{wdl} nodes {nodes} nps {nps} hashfull {hashfull}{tb_hits} time {millis} pv {}",
                uci_score(shown),
                pv.join(" ")
            );
        }
    }
}

/// `lines`, filled up to `count` with those of the last iteration that start
/// with other moves.
fn completed(mut lines: Vec<Line>, last: &[Line], count: usize) -> Vec<Line> {
    for line in last {
        if lines.len() < count && lines.iter().all(|other| other.pv[0] != line.pv[0]) {
            lines.push(line.clone());
        }
    }
    lines
}

/// A search with several lines reports each one as soon as it is found,
/// not all of an iteration's together, after this time (as Stockfish did up
/// to version 16.1).
const LONG_SEARCH: Duration = Duration::from_secs(3);

/// Keeps the table entries of the root's several lines apart: any large odd
/// number.
const LINE_KEYS: u64 = 0x9e37_79b9_7f4a_7c15;

/// How much deeper than its node a tablebase result is stored in the
/// table: it is exact, and should outlast ordinary entries.
const TABLEBASE_DEPTH: i32 = 6;

/// Puts `root_moves` in the order of the tablebases' ranks for `root`, the
/// best first, if they cover it and the probe limit allows: by DTZ where the
/// DTZ tables are there, which also makes progress towards a win, else by
/// WDL. Returns how many moves they ranked, and each root move's rank and
/// score (see [`tablebase::root_score`]), or `None` if they did not rank
/// them.
fn rank_root_moves(
    tablebases: &Tablebases,
    root: &Position,
    history: &[u64],
    limits: &Limits,
    root_moves: &mut Vec<Move>,
) -> Option<(u64, Vec<(i32, Score)>)> {
    let limit = tablebases
        .max_pieces()
        .min(limits.syzygy_probe_limit as usize);
    if root.occupied().count() as usize > limit || !root.castling_rights().is_empty() {
        return None;
    }
    // Whether a position since the last capture or pawn move has occurred
    // twice: the root and the positions before it that the fifty-move
    // counter covers.
    let recent: Vec<u64> = history
        .iter()
        .rev()
        .take(usize::from(root.halfmove_clock()))
        .copied()
        .chain([root.key()])
        .collect();
    let has_repeated = recent
        .iter()
        .enumerate()
        .any(|(i, key)| recent[i + 1..].contains(key));
    let ranked = tablebases
        .root_probe_dtz(root, has_repeated, limits.syzygy_rule50)
        .or_else(|| tablebases.root_probe_wdl(root, limits.syzygy_rule50))?;
    let of = |mv: &Move| ranked.iter().find(|ranked| ranked.mv == *mv);
    root_moves.retain(|mv| of(mv).is_some());
    root_moves.sort_by_key(|mv| Reverse(of(mv).map(|ranked| ranked.rank)));
    let ranks = root_moves
        .iter()
        .filter_map(of)
        .map(|ranked| (ranked.rank, tablebase::root_score(ranked.score)))
        .collect();
    Some((ranked.len() as u64, ranks))
}

/// Whether the last of `keys` draws by repetition. It does if it repeats a
/// position after the root, `keys[root]`, or if it is the third occurrence
/// of a position, counting those before the root. Only the last
/// `halfmove_clock` positions can be the same, every second one, and none
/// before `keys[barrier]`, the position a null move reached: a line through
/// a null move is not a game.
fn is_repetition(keys: &[u64], root: usize, barrier: usize, halfmove_clock: u16) -> bool {
    let last = keys.len() - 1;
    let current = keys[last];
    let reach = usize::from(halfmove_clock).min(last - barrier);
    let mut earlier = 0;
    for back in (4..=reach).step_by(2) {
        let index = last - back;
        if keys[index] == current {
            if index > root {
                return true;
            }
            earlier += 1;
            if earlier == 2 {
                return true;
            }
        }
    }
    false
}

/// Whether some move in `position`, the last of the line with the given keys,
/// draws by repetition, by the rules of [`is_repetition`].
fn can_repeat(position: &Position, keys: &[u64], root: usize, barrier: usize) -> bool {
    let last = keys.len() - 1;
    let reach = usize::from(position.halfmove_clock()).min(last - barrier);
    cycles::can_repeat(position, keys, reach, |index| {
        // Once is enough for a position after the root; an earlier one must
        // have occurred before.
        index > root
            || (last - reach..index)
                .rev()
                .skip(1)
                .step_by(2)
                .any(|earlier| keys[earlier] == keys[index])
    })
}

/// A score as UCI writes it: `cp` in centipawns, or `mate` in moves,
/// negative when being mated.
pub fn uci_score(score: Score) -> String {
    if score >= MATE_BOUND {
        format!("mate {}", (MATE - score + 1) / 2)
    } else if score <= -MATE_BOUND {
        format!("mate -{}", (MATE + score) / 2)
    } else {
        format!("cp {score}")
    }
}

/// The least depth searched with an aspiration window.
const ASPIRATION_MIN_DEPTH: i32 = 4;

/// round(1024 · ln n) for n below 64, written out so that reductions come
/// out the same on every machine, whatever its maths library.
const LN_1024: [i32; 64] = [
    0, 0, 710, 1125, 1420, 1648, 1835, 1993, 2129, 2250, 2358, 2455, 2545, 2627, 2702, 2773, 2839,
    2901, 2960, 3015, 3068, 3118, 3165, 3211, 3254, 3296, 3336, 3375, 3412, 3448, 3483, 3516, 3549,
    3580, 3611, 3641, 3670, 3698, 3725, 3751, 3777, 3803, 3827, 3851, 3875, 3898, 3921, 3943, 3964,
    3985, 4006, 4026, 4046, 4066, 4085, 4104, 4122, 4140, 4158, 4175, 4193, 4210, 4226, 4243,
];

/// The reduction of the move at `index` (from 0) at `depth`, before
/// adjustments, in 1/1024 ply: `lmr_base` + 1024 · ln(depth) · ln(index + 1) ·
/// 100 / `lmr_divisor` + `lmr_by_depth` · ln(depth). It grows slowly with both,
/// so that a late move at a deep node loses a few plies. (That the depth's
/// logarithm counts by itself, too, is so in Pawnocchio and Cinder.)
fn late_move_reduction(depth: i32, index: usize) -> i32 {
    reduction_by_number(depth, index, tune::lmr_base(), tune::lmr_divisor())
}

/// The same for the reduction that the pruning of quiet moves goes by, which
/// has a base and a divisor of its own.
fn pruning_reduction(depth: i32, index: usize) -> i32 {
    reduction_by_number(depth, index, tune::prune_base(), tune::prune_divisor())
}

#[inline]
fn reduction_by_number(depth: i32, index: usize, base: i32, divisor: i32) -> i32 {
    let depth = LN_1024[depth.clamp(1, 63) as usize];
    let number = LN_1024[(index + 1).min(63)];
    // At most 4243 * 4243 * 100 < 2^31.
    let both = (depth * number * 100 / divisor) >> 10;
    base + both + ((tune::lmr_by_depth() * depth) >> 10)
}

/// How much more a late move is reduced off the principal variation, in 1/1024
/// ply, where the static evaluation lies `gap` centipawns below alpha: the more
/// the wider the gap, up to ten pawns, as no move is then likely to close it.
fn reduction_by_eval(gap: Score) -> Score {
    tune::lmr_far() * gap.clamp(0, 1024) / 1024
}

/// Up to this depth of an iteration, settings that go with it stand at their
/// first value (see [`Search::by_depth`]).
const SHALLOW: i32 = 17;

/// The greatest depth at which history pruning applies, for the depth a move
/// would be searched to, plus one.
const HISTORY_PRUNING_MAX_DEPTH: i32 = 4;

/// How far below alpha the static evaluation must lie, at `depth`, for
/// futility pruning to skip quiet moves: a base plus a margin per ply.
fn futility_margin(depth: i32) -> Score {
    tune::futility_base() + tune::futility_per_depth() * depth
}

/// The least static exchange value a move must have at `depth` to escape SEE
/// pruning: a quiet move may lose some centipawns per ply of depth and some per
/// ply squared (the square as in Stockfish, Reckless, Stormphrax and Obsidian),
/// a capture or promotion some per ply squared. So near the horizon, where most
/// nodes are, a capture at depth 2 has a number of its own.
fn see_pruning_margin(depth: i32, quiet: bool) -> Score {
    if quiet {
        -tune::see_quiet_margin() * depth - tune::see_quiet_square() * depth * depth / 4
    } else {
        -tune::see_capture_margin() * depth * depth
            - tune::see_capture_two() * i32::from(depth == 2)
    }
}

/// What a quiet move that gives check may lose at `depth`, as a negative
/// number: a share of what a capture may.
fn see_check_margin(depth: i32) -> Score {
    see_pruning_margin(depth, false) * tune::see_check_share() / 64
}

/// How many quiet moves are searched at `depth` before late-move pruning
/// skips the rest: a few plus so many times the square of the depth, or a
/// share of that when the side to move is not `improving`.
fn late_move_count(depth: i32, improving: bool) -> usize {
    let count = tune::lmp_base() + depth * depth * tune::lmp_per_depth() / 16;
    let share = if improving {
        64
    } else {
        tune::lmp_not_improving()
    };
    (count * share / 64) as usize
}

/// The count of the fifty-move counter, in plies, from which on no score of
/// the table ends a node, and outside quiescence no evaluation: an entry does
/// not say at what count its score was found, and what was won at a low one
/// may be drawn now (the clean-room report of M4 found such a limit in
/// Stockfish, Reckless and Viridithas, for the table).
const TABLE_CUTOFF_MAX_CLOCK: u16 = 90;

/// The number of arrangements (of the pawns, or of a side's other pieces)
/// per side to move that each correction table tells apart.
const CORRECTION_SIZE: usize = 16_384;
/// Corrections are kept in 1/256 of a centipawn, in 16 bits: so the largest
/// one, [`tune::correction_limit`] or [`tune::correction_limit_deep`], must be
/// less than 128 centipawns.
const CORRECTION_GRAIN: Score = 256;
const _: () = assert!(CORRECTION_SIZE.is_power_of_two());

/// The network's evaluation `eval` of `position`, scaled and shifted by the
/// number of pieces: each stack of the network's output layers serves four
/// numbers of them, and games said that not all stacks speak on the same scale.
fn calibrated(position: &Position, eval: Score) -> Score {
    let (scale, shift) = match position.occupied().count().saturating_sub(2) / 4 {
        0 => (256, tune::stack_shift0()),
        4 => (tune::stack_scale4(), 0),
        7 => (tune::stack_scale7(), 0),
        _ => (256, 0),
    };
    eval * scale / 256 + shift
}

/// The points of both sides' pieces other than pawns and kings: three for a
/// knight or a bishop, five for a rook and nine for a queen.
fn officers(position: &Position) -> Score {
    let count = |kind| position.by_kind(kind).count() as Score;
    3 * (count(PieceKind::Knight) + count(PieceKind::Bishop))
        + 5 * count(PieceKind::Rook)
        + 9 * count(PieceKind::Queen)
}

/// The slot of `position`'s pawn structure in the correction history: the
/// top bits of a multiplicative hash of both sides' pawns.
fn pawn_index(position: &Position) -> usize {
    let white = position.pieces(Color::White, PieceKind::Pawn).0;
    let black = position.pieces(Color::Black, PieceKind::Pawn).0;
    let hash = white
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(black.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    (hash >> (64 - CORRECTION_SIZE.trailing_zeros())) as usize
}

/// The slot of `owner`'s pieces other than pawns, king included, in its
/// correction history: the top bits of a multiplicative hash of their
/// bitboards.
fn nonpawn_index(position: &Position, owner: Color) -> usize {
    const KINDS: [(PieceKind, u64); 5] = [
        (PieceKind::Knight, 0x9E37_79B9_7F4A_7C15),
        (PieceKind::Bishop, 0xBF58_476D_1CE4_E5B9),
        (PieceKind::Rook, 0x94D0_49BB_1331_11EB),
        (PieceKind::Queen, 0xD6E8_FEB8_6659_FD93),
        (PieceKind::King, 0xA076_1D64_78BD_642F),
    ];
    let hash = KINDS.iter().fold(0u64, |hash, &(kind, multiplier)| {
        hash.wrapping_add(position.pieces(owner, kind).0.wrapping_mul(multiplier))
    });
    (hash >> (64 - CORRECTION_SIZE.trailing_zeros())) as usize
}

/// The slot of both sides' knights and bishops, kings included, in their
/// correction history: the top bits of a multiplicative hash of their
/// bitboards.
fn minor_index(position: &Position) -> usize {
    const PIECES: [(Color, PieceKind, u64); 6] = [
        (Color::White, PieceKind::Knight, 0x9E37_79B9_7F4A_7C15),
        (Color::White, PieceKind::Bishop, 0xBF58_476D_1CE4_E5B9),
        (Color::White, PieceKind::King, 0x94D0_49BB_1331_11EB),
        (Color::Black, PieceKind::Knight, 0xD6E8_FEB8_6659_FD93),
        (Color::Black, PieceKind::Bishop, 0xA076_1D64_78BD_642F),
        (Color::Black, PieceKind::King, 0xE703_7ED1_A0B4_28DB),
    ];
    let hash = PIECES
        .iter()
        .fold(0u64, |hash, &(color, kind, multiplier)| {
            hash.wrapping_add(position.pieces(color, kind).0.wrapping_mul(multiplier))
        });
    (hash >> (64 - CORRECTION_SIZE.trailing_zeros())) as usize
}

// At the least depth of a singular extension, the search without the table's
// move is not yet a quiescence search, which would not leave it out.
#[cfg(not(feature = "tune"))]
const _: () = assert!((tune::se_min_depth() - 1) * tune::se_depth() >= 64);

/// The slot of `position`'s side to move and kings in their correction table.
fn kings_index(position: &Position) -> usize {
    let [white, black] = Color::ALL.map(|side| position.king(side).index());
    (position.side_to_move().index() * 64 + white) * 64 + black
}

/// How much shallower the search after a null move is than a normal one: a few
/// plies, more with the depth, and up to three more the further the evaluation
/// lies above beta (CPW, "Null Move Pruning", on adaptive reductions; the M4
/// clean-room report found the last term in Stockfish, Reckless, Viridithas,
/// Ethereal and Weiss). `further` is what the node adds, in 1/1024 ply.
fn null_move_reduction(depth: i32, lead: Score, further: i32) -> i32 {
    let lead = (lead * 1024 / tune::null_move_lead()).min(3 * 1024);
    (tune::null_move_base() + tune::null_move_per_depth() * depth + lead + further) >> 10
}

/// Whether the side to move has a piece other than pawns and the king.
fn has_pieces(position: &Position) -> bool {
    let us = position.by_color(position.side_to_move());
    (us & !(position.by_kind(PieceKind::Pawn) | position.by_kind(PieceKind::King))).any()
}

/// What a piece of the kind `kind` is worth in the order of captures.
fn order_value(kind: PieceKind) -> Score {
    match kind {
        PieceKind::Pawn => 100,
        PieceKind::Knight => tune::order_knight(),
        PieceKind::Bishop => tune::order_bishop(),
        PieceKind::Rook => tune::order_rook(),
        PieceKind::Queen => tune::order_queen(),
        PieceKind::King => 10_000,
    }
}

/// The kind of the piece that the capture `mv` takes. Only en passant finds
/// its destination empty, and takes a pawn.
fn victim(position: &Position, mv: Move) -> PieceKind {
    position
        .piece_at(mv.to())
        .map_or(PieceKind::Pawn, |piece| piece.kind())
}

/// The place in the capture history of the capture `mv` (CPW, "History
/// Heuristic", section "Capture History").
fn capture_index(position: &Position, mv: Move) -> usize {
    let (piece, to) = piece_and_destination(position, mv);
    (piece * 64 + to) * 6 + victim(position, mv).index()
}

/// What the exchange that the capture `mv` begins must win, in centipawns, for
/// it to stand among the good ones: one that has often failed high may lose
/// some material, and one that seldom has must win some (as in Halogen,
/// Integral and Renegade).
fn least_win(position: &Position, capture_history: &[AtomicI16], mv: Move) -> Score {
    let history = capture_history[capture_index(position, mv)].load(Ordering::Relaxed);
    -Score::from(history) * tune::capture_trust() / HISTORY_MAX
}

/// Whether a move neither captures nor promotes.
fn is_quiet(mv: Move) -> bool {
    !mv.is_capture() && mv.promotion().is_none()
}

/// The largest magnitude a history score reaches: it fits in 16 bits, which
/// keep the tables small in the processor's caches.
const HISTORY_MAX: Score = 16_384;

/// The index of the piece that makes `mv`, and of its destination.
fn piece_and_destination(position: &Position, mv: Move) -> (usize, usize) {
    let piece = position
        .piece_at(mv.from())
        .map_or(0, |piece| piece.index());
    (piece, mv.to().index())
}

/// How many scores the quiet history holds for a side: one for each pair of
/// squares, four times (see [`quiet_index`]).
const QUIET_SCORES: usize = 4 * 64 * 64;

/// How many scores the continuation history holds after a move: one for each
/// piece and destination.
const CONTINUATIONS: usize = 12 * 64;

/// The continuation history where there is no earlier move.
static NO_CONTINUATION: [AtomicI16; CONTINUATIONS] = [const { AtomicI16::new(0) }; CONTINUATIONS];

/// For each kind of piece, the squares where a lesser one attacks it, and what
/// that is worth to a quiet move (see [`escape`]).
type Threats = [(Bitboard, Score); 6];

fn threats(attacked: &Attacked) -> Threats {
    let minor = (attacked.by_pawns, tune::escape_minor());
    let mut threats = [(Bitboard::EMPTY, 0); 6];
    threats[PieceKind::Knight.index()] = minor;
    threats[PieceKind::Bishop.index()] = minor;
    threats[PieceKind::Rook.index()] = (attacked.by_minors, tune::escape_rook());
    threats[PieceKind::Queen.index()] = (attacked.by_rooks, tune::escape_queen());
    threats
}

/// Scores a node's quiet moves for their order: with what is the same for all
/// of them, looked up once.
struct QuietOrder<'a> {
    /// The quiet history of the side to move.
    history: &'a [AtomicI16; QUIET_SCORES],
    /// The pawn history of the position's pawn structure.
    pawns: &'a [AtomicI16; PAWN_SCORES],
    /// The continuation history after the last move, after the one before, and
    /// after the side's own move before that one (as in Stockfish, Reckless,
    /// PlentyChess, Stormphrax, Obsidian and Berserk).
    after_last: &'a [AtomicI16; CONTINUATIONS],
    after_second: &'a [AtomicI16; CONTINUATIONS],
    after_fourth: &'a [AtomicI16; CONTINUATIONS],
    /// The squares the opponent attacks.
    attacked: Bitboard,
    threats: Threats,
}

impl QuietOrder<'_> {
    /// The ordering score of the quiet move `mv`: its history, its history with
    /// these pawns, its continuation histories after the opponent's last move
    /// and the side's own last two, and what it does about a threat to its
    /// piece.
    fn score(&self, position: &Position, mv: Move) -> Score {
        let (piece, to) = piece_and_destination(position, mv);
        let continuation = piece * 64 + to;
        let own = quiet_index(Color::White, self.attacked, mv);
        let score = |entry: &AtomicI16| Score::from(entry.load(Ordering::Relaxed));
        let history = tune::order_quiet() * score(&self.history[own])
            + tune::order_pawns() * score(&self.pawns[continuation])
            + tune::order_last() * score(&self.after_last[continuation])
            + tune::order_second() * score(&self.after_second[continuation])
            + tune::order_fourth() * score(&self.after_fourth[continuation]);
        history / 64 + escape(position, &self.threats, mv) * tune::threat_order_weight() / 64
    }
}

/// The place in the quiet history of `side`'s move `mv`, where the opponent
/// attacks the squares `attacked`: a piece leaving an attacked square, or
/// entering one, has a history of its own (the M4 clean-room report found this
/// in Ethereal, Reckless and Viridithas).
fn quiet_index(side: Color, attacked: Bitboard, mv: Move) -> usize {
    let (from, to) = (mv.from(), mv.to());
    let kind = 2 * usize::from(attacked.contains(from)) + usize::from(attacked.contains(to));
    ((side.index() * 4 + kind) * 64 + from.index()) * 64 + to.index()
}

/// How many pawn structures the pawn history tells apart, by a hash, and how
/// many scores it holds for each: one for each piece and destination.
const PAWN_STRUCTURES: usize = 512;
const PAWN_SCORES: usize = 12 * 64;

/// Which of the pawn history's structures `position` has.
fn pawn_structure(position: &Position) -> usize {
    pawn_index(position) % PAWN_STRUCTURES
}

/// The places of the quiet move `mv` in the quiet history, where the opponent
/// attacks the squares `attacked`, and in the pawn history: by the pawns of
/// `position`, the moving piece and its destination (the M4 clean-room report
/// found such a history in Stockfish, Reckless, Viridithas and Weiss).
fn quiet_places(position: &Position, attacked: Bitboard, mv: Move) -> (usize, usize) {
    let (piece, to) = piece_and_destination(position, mv);
    (
        quiet_index(position.side_to_move(), attacked, mv),
        PAWN_SCORES * pawn_structure(position) + piece * 64 + to,
    )
}

/// The place in the continuation history of a move of the piece with index
/// `piece` to the square with index `to`, played right after a move given by
/// its piece and destination, `earlier` (CPW, "History Heuristic", section
/// "Continuation History").
fn continuation_index(earlier: (usize, usize), piece: usize, to: usize) -> usize {
    let (earlier_piece, earlier_to) = earlier;
    ((earlier_piece * 64 + earlier_to) * 12 + piece) * 64 + to
}

/// The change to a move's history score after a cutoff at `depth`: deeper
/// cutoffs say more, in proportion to the depth up to a cap.
fn history_bonus(depth: i32) -> Score {
    (tune::history_bonus_per_ply() * depth - tune::history_bonus_offset())
        .clamp(0, tune::history_bonus_max())
}

/// What a quiet move tried before a cutoff at `depth` loses, as it did not cut
/// off itself: `most` at the greatest depths.
fn history_malus(depth: i32, most: Score) -> Score {
    (tune::history_malus_per_ply() * depth - tune::history_malus_offset()).clamp(0, most)
}

/// What a capture gains by a cutoff at `depth`; what one tried before it loses
/// goes by it, too.
fn capture_bonus(depth: i32) -> Score {
    (tune::capture_bonus_per_ply() * depth).min(tune::capture_bonus_max())
}

/// Adds `bonus` (or a malus, if negative) to a history score, scaled down
/// as the score nears [`HISTORY_MAX`] in the same direction, so that scores
/// stay within it and recent results keep their weight. A larger bonus than
/// that, which a tune can try, counts as much.
fn update_history(entry: &AtomicI16, bonus: Score) {
    decay_history(entry, bonus, entry.load(Ordering::Relaxed).into());
}

/// The same, scaled down as `together` nears [`HISTORY_MAX`], for
/// [`tune::base_share`] in 64 parts of the decay, and as the score itself does
/// for the rest.
fn decay_history(entry: &AtomicI16, bonus: Score, together: Score) {
    let bonus = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
    let together = together.clamp(-HISTORY_MAX, HISTORY_MAX);
    let score = Score::from(entry.load(Ordering::Relaxed));
    let base = (together * tune::base_share() + score * (64 - tune::base_share())) / 64;
    let updated = score + bonus - base * bonus.abs() / HISTORY_MAX;
    let updated = updated.clamp(-HISTORY_MAX, HISTORY_MAX);
    entry.store(updated as i16, Ordering::Relaxed);
}

/// What the quiet move `mv` gains in the ordering by taking its piece off a
/// square where a lesser one attacks it, or loses by putting it on one (the
/// second clean-room report of M7 found this in Stockfish, Viridithas,
/// Reckless, Integral and Caissa).
fn escape(position: &Position, threats: &Threats, mv: Move) -> Score {
    let (by_lesser, worth) = position
        .piece_at(mv.from())
        .map_or((Bitboard::EMPTY, 0), |piece| threats[piece.kind().index()]);
    let threatened = |square| Score::from(by_lesser.contains(square));
    worth * (threatened(mv.from()) - threatened(mv.to()))
}

/// Whether `mv` takes a pawn to the sixth or seventh rank of its side.
fn passes(position: &Position, mv: Move) -> bool {
    let rank = mv.to().rank();
    let far = match position.side_to_move() {
        Color::White => rank >= 5,
        Color::Black => rank <= 2,
    };
    far && position
        .piece_at(mv.from())
        .is_some_and(|piece| piece.kind() == PieceKind::Pawn)
}

/// The ordering score of the table's move, above every other.
const TABLE_MOVE_ORDER: Score = 1_000_000;

/// The ordering score of a capture that wins enough (see [`least_win`]), before
/// what sets such captures apart; less twice this for one that does not.
const CAPTURE_ORDER: Score = 100_000;

/// The ordering score of a push that promotes to a queen: behind the captures
/// that lose no material.
const QUEEN_ORDER: Score = 90_000;

/// Moves and their ordering scores, taken best first.
struct Ranking {
    moves: MoveList,
    /// For each move, its score times 256, plus 255 less its place in the
    /// list, or [`TAKEN`]. The largest key belongs to the best move left, and
    /// of equal ones to the first, and finding it takes nothing but a maximum,
    /// which compiles to vector instructions: for their sake, the keys are
    /// filled up to a multiple of eight.
    keys: List<i32, 256>,
}

/// The key of a move that is not to be taken, or no longer.
const TAKEN: i32 = i32::MIN;

impl Ranking {
    const fn new() -> Ranking {
        Ranking {
            moves: List::new(),
            keys: List::new(),
        }
    }

    /// Gives the moves, but for `without`, their scores.
    fn rank(&mut self, without: Option<Move>, score: impl Fn(Move) -> Score) {
        for (&mv, place) in self.moves.iter().zip(0..) {
            self.keys.push(if Some(mv) == without {
                TAKEN
            } else {
                score(mv) * 256 + (255 - place)
            });
        }
        while !self.keys.len().is_multiple_of(8) {
            self.keys.push(TAKEN);
        }
    }

    /// The best move left, with its place and its score.
    fn best(&self) -> Option<(usize, Move, Score)> {
        let (eights, _) = self.keys.as_chunks::<8>();
        let mut best = [TAKEN; 8];
        for eight in eights {
            for (best, &key) in best.iter_mut().zip(eight) {
                *best = key.max(*best);
            }
        }
        let key = best.into_iter().fold(TAKEN, i32::max);
        (key != TAKEN).then(|| {
            let place = 255 - (key & 255) as usize;
            (place, self.moves[place], key >> 8)
        })
    }

    /// Takes the best move left, with its score.
    fn take_best(&mut self) -> Option<(Move, Score)> {
        let (place, mv, score) = self.best()?;
        self.keys[place] = TAKEN;
        Some((mv, score))
    }
}

/// What a [`Picker`] turns to next.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    TableMove,
    Generation,
    Captures,
    Quiets,
    LosingCaptures,
}

/// The moves of a node, picked one after the other in the order to search them:
/// the table's move first, then the captures that win enough (see
/// [`least_win`]), by victim, attacker and history, then queen promotions, then
/// the quiet moves by their histories, then the other captures. Captures and
/// quiet moves are generated and scored only when their turn comes, as many
/// nodes cut off before (CPW, "Move Generation", section "Staged Move
/// Generation").
struct Picker<'a> {
    stage: Stage,
    /// The table's move, if it is one of the moves.
    table_move: Option<Move>,
    /// The moves, where they were generated before.
    known: Option<&'a MoveList>,
    /// The captures and queen promotions.
    captures: Ranking,
    /// The other moves: quiet ones, and promotions to lesser pieces.
    quiets: Ranking,
}

impl<'a> Picker<'a> {
    /// For the moves `known`, or for all legal moves. `table_move` must be one
    /// of them.
    #[inline]
    fn new(known: Option<&'a MoveList>, table_move: Option<Move>) -> Picker<'a> {
        Picker {
            stage: Stage::TableMove,
            table_move,
            known,
            captures: Ranking::new(),
            quiets: Ranking::new(),
        }
    }

    /// Picks the next move of `position`, and gives its score too.
    /// `capture_history` is the one of [`Histories`], and `quiet_order` makes
    /// what scores the quiet moves, once their turn has come; without it, they
    /// come in the order of their generation. A capture stands among those that
    /// lose nothing until its own turn comes. Only then is its exchange
    /// evaluated, and if it wins less than its history asks for (see
    /// [`least_win`]), it goes among the others that do.
    fn pick<'b>(
        &mut self,
        position: &Position,
        capture_history: &[AtomicI16],
        quiet_order: impl FnOnce() -> Option<QuietOrder<'b>>,
    ) -> Option<(Move, Score)> {
        if self.stage == Stage::TableMove {
            self.stage = Stage::Generation;
            if let Some(mv) = self.table_move {
                return Some((mv, TABLE_MOVE_ORDER));
            }
        }
        if self.stage == Stage::Generation {
            self.stage = Stage::Captures;
            let moves = &mut self.captures.moves;
            match self.known {
                Some(known) => moves.extend(known.iter().copied().filter(|&mv| is_noisy(mv))),
                None => position.add_legal_captures(moves),
            }
            self.captures.rank(self.table_move, |mv| {
                capture_score(position, capture_history, mv)
            });
        }
        if self.stage == Stage::Captures {
            while let Some((place, mv, score)) = self.captures.best()
                && score > 0
            {
                if !mv.is_capture()
                    || see::reaches(position, mv, least_win(position, capture_history, mv))
                {
                    self.captures.keys[place] = TAKEN;
                    return Some((mv, score));
                }
                self.captures.keys[place] -= 2 * CAPTURE_ORDER * 256;
            }
            self.stage = Stage::Quiets;
            let moves = &mut self.quiets.moves;
            match self.known {
                Some(known) => moves.extend(known.iter().copied().filter(|&mv| !is_noisy(mv))),
                None => position.add_legal_quiets(moves),
            }
            let order = quiet_order();
            self.quiets.rank(self.table_move, |mv| {
                order.as_ref().map_or(0, |order| order.score(position, mv))
            });
        }
        if self.stage == Stage::Quiets {
            if let Some(best) = self.quiets.take_best() {
                return Some(best);
            }
            self.stage = Stage::LosingCaptures;
        }
        self.captures.take_best()
    }

    /// Leaves out the quiet moves left that neither promote nor give check, and
    /// returns how many it has left out.
    fn skip_quiets_without_check(&mut self, position: &Position) -> usize {
        if self.stage != Stage::Quiets {
            return 0;
        }
        let mut left = 0;
        for (&mv, key) in self.quiets.moves.iter().zip(self.quiets.keys.iter_mut()) {
            if *key != TAKEN && mv.promotion().is_none() && !position.gives_check(mv) {
                *key = TAKEN;
                left += 1;
            }
        }
        left
    }

    /// Leaves out all the quiet moves left, and returns how many there are. It
    /// does nothing, and returns 0, before their turn has come, and where a
    /// promotion to a lesser piece than a queen is among them.
    fn skip_quiets(&mut self) -> usize {
        if self.stage != Stage::Quiets {
            return 0;
        }
        let mut left = 0;
        for (mv, &key) in self.quiets.moves.iter().zip(&self.quiets.keys) {
            if key != TAKEN {
                if mv.promotion().is_some() {
                    return 0;
                }
                left += 1;
            }
        }
        self.stage = Stage::LosingCaptures;
        left
    }
}

/// Whether `mv` is one of those that [`Position::legal_captures`] gives: a
/// capture, or a promotion to a queen.
fn is_noisy(mv: Move) -> bool {
    mv.is_capture() || mv.promotion() == Some(PieceKind::Queen)
}

/// The ordering score of a capture, as one that loses no material, or of a push
/// that promotes to a queen.
fn capture_score(position: &Position, capture_history: &[AtomicI16], mv: Move) -> Score {
    if !mv.is_capture() {
        return QUEEN_ORDER;
    }
    let victim = victim(position, mv);
    let attacker = position
        .piece_at(mv.from())
        .map_or(PieceKind::Pawn, |piece| piece.kind());
    let history = &capture_history[capture_index(position, mv)];
    let history = Score::from(history.load(Ordering::Relaxed));
    CAPTURE_ORDER + 10 * order_value(victim) - order_value(attacker)
        + history * tune::capture_history_weight() / 1024
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::rng::SplitMix64;

    fn search(fen: &str, depth: u32) -> Outcome {
        search_with(fen, depth, &[])
    }

    fn search_with(fen: &str, depth: u32, history: &[u64]) -> Outcome {
        let position = Position::from_fen(fen).unwrap();
        let table = TranspositionTable::new(4);
        let stop = AtomicBool::new(false);
        let limits = Limits {
            depth: Some(depth),
            ..Limits::default()
        };
        Search::new(
            &table,
            &Histories::new(),
            &stop,
            &limits,
            &position,
            history,
            Instant::now(),
            false,
        )
        .run(&position)
    }

    #[test]
    fn threads_in_company_spread_their_reductions() {
        let position = Position::startpos();
        let (table, stop) = (TranspositionTable::new(1), AtomicBool::new(false));
        let (limits, histories) = (Limits::default(), Histories::new());
        let mut search = Search::new(
            &table,
            &histories,
            &stop,
            &limits,
            &position,
            &[],
            Instant::now(),
            false,
        );
        let company = Company::new(6);
        // By node count.
        let mut spreads = |thread, company| -> Vec<i32> {
            (search.thread, search.company) = (thread, company);
            let mut at = |nodes| {
                search.nodes = nodes;
                search.spread()
            };
            (0..1024).map(&mut at).collect()
        };
        assert_eq!(spreads(0, None), [0; 1024]);
        // By chance half a ply less or more, the one as often as the other.
        let main = spreads(0, Some(&company));
        assert_eq!(main, (-512..512).collect::<Vec<_>>());
        // The helpers' the same around middles of their own, which are never
        // further off than a quarter of a ply and cancel each other out.
        let mut middles = Vec::new();
        for thread in 1..=5 {
            let spreads = spreads(thread, Some(&company));
            middles.push(spreads[512]);
            let shifted = main.iter().map(|spread| spread + spreads[512]);
            assert!(spreads.iter().copied().eq(shifted));
        }
        assert_eq!(middles.iter().sum::<i32>(), 0);
        middles.sort_unstable();
        assert_eq!(middles, [-256, -128, 0, 128, 256]);
    }

    #[test]
    fn a_limit_of_nodes_counts_those_of_all_threads() {
        let position = Position::startpos();
        let (table, stop) = (TranspositionTable::new(1), AtomicBool::new(false));
        let histories = Histories::new();
        let limits = Limits {
            nodes: Some(50_000),
            depth: Some(6),
            ..Limits::default()
        };
        let search = || {
            Search::new(
                &table,
                &histories,
                &stop,
                &limits,
                &position,
                &[],
                Instant::now(),
                false,
            )
        };
        let company = Company::new(2);
        // Helpers that have searched enough stop the main search after its
        // first iteration, but not before.
        company.nodes.store(50_000, Ordering::Relaxed);
        let mut main = search().with_helpers(&company);
        assert!(main.run(&position).best_move.is_some());
        assert_eq!(main.completed_depth, 1);
        // A helper goes on, however many nodes it has searched.
        let mut helper = search().helper(1, &company);
        helper.nodes = 60_000;
        helper.run(&position);
        assert_eq!(helper.completed_depth, 6);
    }

    #[test]
    fn an_iteration_ends_when_a_mate_comes_into_sight() {
        // The root's window once went back and forth here for ever, after depth
        // 9: each of two rules undid what the other had done.
        for fen in [
            "8/1K6/8/7k/8/8/6Q1/8 b - - 0 1",
            "8/k7/8/8/1Q6/8/7K/8 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            let (table, stop) = (TranspositionTable::new(4), AtomicBool::new(false));
            let histories = Histories::new();
            let limits = Limits {
                depth: Some(12),
                nodes: Some(300_000),
                ..Limits::default()
            };
            let start = Instant::now();
            let mut search = Search::new(
                &table,
                &histories,
                &stop,
                &limits,
                &position,
                &[],
                start,
                false,
            );
            search.run(&position);
            assert_eq!(search.completed_depth, 12, "{fen}");
        }
    }

    #[test]
    fn helpers_go_past_a_depth_that_half_have_reached() {
        let position = Position::startpos();
        let (table, stop) = (TranspositionTable::new(1), AtomicBool::new(false));
        let (limits, histories) = (Limits::default(), Histories::new());
        let search = || {
            Search::new(
                &table,
                &histories,
                &stop,
                &limits,
                &position,
                &[],
                Instant::now(),
                false,
            )
        };
        let company = Company::new(4);
        let main = search().with_helpers(&company);
        let [one, two, three] = [1, 2, 3].map(|number| search().helper(number, &company));
        // Two of four threads are at depth 5, then a third is past it.
        assert_eq!(main.depth_from(5, 20), 5);
        assert_eq!(one.depth_from(5, 20), 5);
        assert_eq!(two.depth_from(5, 20), 6);
        assert_eq!(three.depth_from(5, 20), 6);
        // One of them alone holds nobody back or up.
        assert_eq!(three.depth_from(7, 20), 7);
        assert_eq!(two.depth_from(7, 20), 7);
        // The main search leaves no depth out, and none goes past the limit.
        assert_eq!(main.depth_from(6, 20), 6);
        assert_eq!(one.depth_from(6, 6), 6);
        // A thread that searches alone goes from depth to depth.
        let alone = Company::new(1);
        assert!((1..9).all(|depth| search().with_helpers(&alone).depth_from(depth, 9) == depth));
    }

    #[test]
    fn scores_of_moves_age_and_errors_do_not() {
        let mut histories = Histories::new();
        let corrections = &histories.corrections.pawns[7];
        corrections.store(6_400, Ordering::Relaxed);
        let ours = |histories: &Histories| {
            let tables = [&histories.quiet, &histories.pawns];
            let more = [&histories.continuation, &histories.capture];
            tables
                .into_iter()
                .chain(more)
                .map(|table| table[5].load(Ordering::Relaxed))
                .collect::<Vec<_>>()
        };
        for table in [
            &histories.quiet,
            &histories.pawns,
            &histories.continuation,
            &histories.capture,
        ] {
            table[5].store(6_400, Ordering::Relaxed);
        }
        histories.age();
        let aged = (6_400 * tune::history_keep() / 64) as i16;
        assert_eq!(ours(&histories), [aged; 4]);
        assert_eq!(
            histories.corrections.pawns[7].load(Ordering::Relaxed),
            6_400
        );
    }

    /// Searches the position after `moves` to `depth`, as a node expected to
    /// fail high, in the window from `alpha` to `beta`: what it returns does
    /// not hang on the network, as a whole search's result may. The table can
    /// know a bound for it, with its depth: a lower one with its move, or an
    /// upper one without ("").
    fn search_node(
        line: (&str, &str),
        depth: i32,
        window: (Score, Score),
        known: Option<(&str, Score, u8)>,
    ) -> Score {
        search_node_without(line, depth, window, known, None)
    }

    /// The same, as a singular extension searches a node: without one move.
    fn search_node_without(
        (fen, moves): (&str, &str),
        depth: i32,
        (alpha, beta): (Score, Score),
        known: Option<(&str, Score, u8)>,
        without: Option<&str>,
    ) -> Score {
        let named = |position: &Position, name: &str| {
            let moves = position.legal_moves();
            moves.iter().copied().find(|mv| mv.to_string() == name)
        };
        let root = Position::from_fen(fen).unwrap();
        let table = TranspositionTable::new(1);
        let histories = Histories::new();
        let stop = AtomicBool::new(false);
        let limits = Limits::default();
        let start = Instant::now();
        let mut search = Search::new(&table, &histories, &stop, &limits, &root, &[], start, false);
        search.root_depth = depth;
        let (mut position, mut ply) = (root.clone(), 0);
        for name in moves.split(' ') {
            let mv = named(&position, name).unwrap();
            ply += 1;
            search.record_change(ply, Change::of(&position, mv));
            position.play(mv);
            search.keys.push(position.key());
        }
        if let Some((best, score, depth)) = known {
            let best_move = (!best.is_empty()).then(|| named(&position, best).unwrap());
            let found = Hit {
                best_move,
                score,
                depth,
                bound: best_move.map_or(Bound::Upper, |_| Bound::Lower),
                eval: None,
                was_pv: false,
            };
            table.store(position.key(), ply, found);
        }
        search.excluded[ply] = without.map(|name| named(&position, name).unwrap());
        search.negamax(&position, depth, ply, alpha, beta, true)
    }

    #[test]
    fn a_win_from_the_tablebases_stays_one() {
        // The table holds it from a shallower search, and reverse futility
        // pruning ends the node on it, in check too: no evaluation comes of it.
        let quiet = ("4k3/8/8/8/8/8/5R2/R3K3 b - - 0 1", "e8d8");
        let in_check = ("3rk3/8/8/8/8/8/5R2/R3K3 b - - 0 1", "d8d1");
        for (node, best) in [(quiet, "a1a8"), (in_check, "a1d1")] {
            let known = Some((best, tablebase::WIN, 1));
            assert_eq!(search_node(node, 4, (49, 50), known), tablebase::WIN);
        }
    }

    #[test]
    fn a_repetition_within_reach_is_a_draw_wherever_the_node_ends() {
        // White, a queen down, can play Nc3 again, and that is a draw. No
        // score of the table below it, no razoring and no quiescence search
        // may forget that.
        let again = ("3qk3/8/8/8/8/8/8/1N2K3 w - - 10 40", "b1c3 e8f7 c3b1 f7e8");
        let lost = Some(("", -300, 9));
        for (depth, window, known) in [
            (5, (-100, 100), lost),
            (2, (-100, DRAW + 1), None),
            (0, (-100, DRAW + 1), lost),
        ] {
            assert_eq!(search_node(again, depth, window, known), DRAW);
        }
        // The search that asks what White has besides that move must not
        // answer with it.
        let window = (DRAW - 1, DRAW);
        let others = search_node_without(again, 3, window, None, Some("b1c3"));
        assert!(others < DRAW, "{others}");
    }

    #[test]
    fn threat_sums_stay_right_through_a_search() {
        // Searches with a network that has threat inputs: in tests, every
        // evaluation checks its threat sums, brought up to date from the
        // last valid ply, against sums taken afresh (see
        // `Search::evaluate`). Castling, captures, en passant, promotions,
        // null moves and kings crossing the middle all occur.
        let network = Arc::new(nnue::test_network_with_threats(81));
        let depth = if cfg!(debug_assertions) { 4 } else { 7 };
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/1P6/8/2pP4/8/8/6p1/4K3 w - c6 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            let table = TranspositionTable::new(4);
            let stop = AtomicBool::new(false);
            let limits = Limits {
                depth: Some(depth),
                ..Limits::default()
            };
            let outcome = Search::new(
                &table,
                &Histories::new(),
                &stop,
                &limits,
                &position,
                &[],
                Instant::now(),
                false,
            )
            .with_network(Arc::clone(&network), &position)
            .run(&position);
            assert!(outcome.best_move.is_some(), "{fen}");
        }
    }

    #[test]
    fn a_repetition_one_move_away_is_one_the_next_move_makes() {
        // Random games of a few pieces, with random roots and null moves
        // behind them: `can_repeat` must say just what trying every move
        // does.
        let mut rng = ferrook_core::rng::SplitMix64::new(22);
        let games = if cfg!(debug_assertions) { 40 } else { 2_000 };
        let mut seen = [0; 2];
        for fen in [
            "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
            "3qk3/8/8/8/8/8/8/3QK3 w - - 0 1",
            "1n2kb2/7p/8/8/8/8/P7/1N2KB2 w - - 0 1",
        ] {
            for _ in 0..games {
                let mut position = Position::from_fen(fen).unwrap();
                let mut keys = vec![position.key()];
                for _ in 0..40 {
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let root = rng.below(keys.len() as u64) as usize;
                    let barrier = rng.below(root as u64 + 1) as usize;
                    let expected = moves.iter().any(|&mv| {
                        let mut child = position.clone();
                        child.play(mv);
                        keys.push(child.key());
                        let repeats = is_repetition(&keys, root, barrier, child.halfmove_clock());
                        keys.pop();
                        repeats
                    });
                    assert_eq!(
                        can_repeat(&position, &keys, root, barrier),
                        expected,
                        "in {} with root {root} and barrier {barrier}",
                        position.to_fen()
                    );
                    seen[usize::from(expected)] += 1;
                    let back = moves.iter().copied().find(|&mv| {
                        let mut child = position.clone();
                        child.play(mv);
                        keys.contains(&child.key())
                    });
                    position.play(match back {
                        Some(mv) if rng.below(3) == 0 => mv,
                        _ => moves[rng.below(moves.len() as u64) as usize],
                    });
                    keys.push(position.key());
                }
            }
        }
        assert!(seen[0] > 100 && seen[1] > 100, "{seen:?}");
    }

    #[test]
    fn finds_a_mate_in_one() {
        let outcome = search("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 3);
        assert_eq!(outcome.best_move.unwrap().to_string(), "d1d8");
        assert_eq!(outcome.score, MATE - 1);
        assert_eq!(uci_score(outcome.score), "mate 1");
    }

    #[test]
    fn bishop_and_knight_mate_within_fifty_moves() {
        // Without a build that is optimised, a few moves have to do.
        let moves = if cfg!(debug_assertions) { 6 } else { 100 };
        for start in [
            "8/8/3B4/1k1K4/8/4N3/8/8 w - - 0 1",
            "7k/8/8/8/8/8/N7/KB6 w - - 0 1",
        ] {
            let mut position = Position::from_fen(start).unwrap();
            for _ in 0..moves {
                if position.legal_moves().is_empty() {
                    break;
                }
                let best = search(&position.to_fen(), 12).best_move.unwrap();
                position.play(best);
            }
            let mated = position.in_check() && position.legal_moves().is_empty();
            assert!(mated || moves < 100, "{start}: {}", position.to_fen());
        }
    }

    #[test]
    fn a_queen_wins_against_one_piece() {
        // Without a build that is optimised, a few moves have to do.
        let moves = if cfg!(debug_assertions) { 6 } else { 100 };
        for start in [
            "8/3k4/8/3n4/8/8/8/KQ6 w - - 0 1",
            "8/8/3k4/3r4/8/8/8/KQ6 w - - 0 1",
        ] {
            let mut position = Position::from_fen(start).unwrap();
            let mut played = 0;
            while position.by_color(Color::Black).count() > 1 && played < moves {
                let best = search(&position.to_fen(), 11).best_move.unwrap();
                position.play(best);
                played += 1;
            }
            let queens = position.pieces(Color::White, PieceKind::Queen).count();
            let won = queens == 1 && position.by_color(Color::Black).count() == 1;
            assert!(won || moves < 100, "{start}: {}", position.to_fen());
        }
    }

    #[test]
    fn no_mate_hides_behind_the_largest_other_score() {
        // Multi-cut, which finds two mating moves in these endings, used to
        // lower their score to just below every mate's, and with it the
        // root's.
        for (fen, depth) in [
            ("8/6k1/3R4/8/6K1/8/8/8 w - - 0 1", 11),
            ("8/6k1/3R4/8/6K1/8/8/8 w - - 0 1", 14),
            ("8/8/8/6R1/8/k2K4/3p4/8 w - - 0 1", 11),
            ("8/8/8/6R1/8/k2K4/3p4/8 w - - 0 1", 14),
            ("8/8/8/6R1/8/k2K4/3p4/8 w - - 0 1", 17),
            ("8/8/8/3k4/8/8/4K3/Q7 w - - 0 1", 19),
        ] {
            let score = search(fen, depth).score;
            assert!(!(20_000..MATE_BOUND).contains(&score), "{fen}: {score}");
        }
        // Here it was mates more plies away than the deepest ply, which were
        // taken for evaluations. That needs a million nodes.
        if !cfg!(debug_assertions) {
            let score = search("8/8/3k4/8/8/8/8/RN2K3 w - - 0 1", 28).score;
            assert!(!(20_000..MATE_BOUND).contains(&score), "{score}");
        }
    }

    #[test]
    fn multi_cut_ends_a_node_with_the_score_it_found() {
        // Either rook mates. The table knows one of the moves, with a score
        // above every evaluation but short of a mate's; the search without it
        // finds the other move's mate, and that is the node's score. Lowered
        // to the largest score below every mate's, it would be no fail-high.
        let known = ("a1a8", MATE_BOUND - 1, 9);
        let mate = MATE - 2;
        let score = search_node(
            ("6k1/8/6K1/8/8/8/8/RR6 b - - 0 1", "g8h8"),
            10,
            (mate - 1, mate),
            Some(known),
        );
        assert_eq!(score, mate);
    }

    #[test]
    fn scores_from_the_table_do_not_count_near_the_fifty_move_limit() {
        // The table promises White nine pawns. That ends the node while the
        // game still has time; at a count of 98 it is drawn after two more
        // plies, as White has no mate in one and there is nothing to take.
        let after = |count: u32| {
            let root = format!("7k/8/8/8/8/8/8/KR6 b - - {} 120", count - 1);
            let known = Some(("b1b7", 900, 12));
            search_node((&root, "h8g8"), 6, (DRAW, DRAW + 1), known)
        };
        assert_eq!(after(10), 900);
        assert_eq!(after(98), DRAW);
    }

    #[test]
    fn no_lead_counts_near_the_fifty_move_limit() {
        // White is a queen and a rook up. That ends the node while the game
        // still has time; at a count of 98 it is drawn after two more plies,
        // as White has no mate in one and can force no capture.
        let after = |count: u32| {
            let root = format!("7k/8/8/8/8/8/8/KQ1R4 b - - {} 120", count - 1);
            search_node((&root, "h8g8"), 6, (DRAW, DRAW + 1), None)
        };
        assert!(after(10) > 100);
        assert_eq!(after(98), DRAW);
    }

    #[test]
    fn the_expected_reply_is_remembered() {
        let table = TranspositionTable::new(1);
        let histories = Histories::new();
        let stop = AtomicBool::new(false);
        let limits = Limits {
            depth: Some(6),
            ..Limits::default()
        };
        let mut position = Position::startpos();
        let outcome = Search::new(
            &table,
            &histories,
            &stop,
            &limits,
            &position,
            &[],
            Instant::now(),
            false,
        )
        .run(&position);
        position.play(outcome.pv[0]);
        position.play(outcome.pv[1]);
        assert_eq!(histories.expected.into_inner(), position.key());
    }

    #[test]
    fn finds_legals_mate_in_two() {
        // 1. Bxf7+ Ke7 2. Nd5#. At depth 4, razoring leaves the position
        // after 1. Bxf7+ Ke7, a queen down, to the quiescence search, which
        // does not see the quiet 2. Nd5#; a few plies more find it, however
        // much is pruned near the horizon.
        let fen = "r2qkbnr/ppp2ppp/2np4/4N3/2B1P3/2N5/PPPP1PPP/R1BbK2R w KQkq - 0 6";
        let outcome = search(fen, 8);
        assert_eq!(outcome.best_move.unwrap().to_string(), "c4f7");
        assert_eq!(uci_score(outcome.score), "mate 2");
    }

    #[test]
    fn sees_being_mated() {
        // Black's only move, Kb8, allows Rh8 mate. Near the horizon, late-move
        // pruning may skip that quiet move among White's others, and once a
        // longer mate is found (Rc1, Rc8), futility pruning too.
        let outcome = search("k7/8/1K6/8/8/8/8/7R b - - 0 1", 10);
        assert!(["mate -1", "mate -2"].contains(&&*uci_score(outcome.score)));
    }

    #[test]
    fn mate_beats_the_fifty_move_rule() {
        // The clock reaches 100 with the mating move, which still mates.
        // There are several mates (Qg7, Qh6, Qh5, Qg8); any will do.
        let fen = "7k/5K2/6Q1/8/8/8/8/8 w - - 99 120";
        let outcome = search(fen, 2);
        assert_eq!(outcome.score, MATE - 1);
        let mut after = Position::from_fen(fen).unwrap();
        after.play(outcome.best_move.unwrap());
        assert!(after.in_check() && after.legal_moves().is_empty());
        // Without a mate in one, every move is quiet and draws.
        let outcome = search("7k/8/8/8/8/8/8/K5Q1 w - - 99 120", 2);
        assert_eq!(outcome.score, DRAW);
    }

    #[test]
    fn stalemate_and_checkmate_at_the_root() {
        let stalemate = search("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 3);
        assert_eq!((stalemate.best_move, stalemate.score), (None, DRAW));
        let mated = search("R6k/8/6K1/8/8/8/8/8 b - - 0 1", 3);
        assert_eq!((mated.best_move, mated.score), (None, -MATE));
    }

    /// The keys of the positions from the start through `moves`.
    fn keys_after(moves: &[&str]) -> Vec<u64> {
        let mut position = Position::startpos();
        let mut keys = vec![position.key()];
        for uci in moves {
            position.play(position.parse_move(uci).unwrap());
            keys.push(position.key());
        }
        keys
    }

    #[test]
    fn repetitions_after_the_root_draw_at_once() {
        // 1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3, searched from the start: the
        // position after 1. Nf3 is the first to come back after the root.
        let keys = keys_after(&["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]);
        assert!(is_repetition(&keys, 0, 0, 5));
        // The start itself, back after 2...Ng8, is the root's repetition,
        // which needs a third occurrence like any position of the game.
        assert!(!is_repetition(&keys[..5], 0, 0, 4));
        // Only positions since the last capture or pawn move count.
        assert!(!is_repetition(&keys, 0, 0, 3));
    }

    #[test]
    fn the_logarithms_are_right() {
        for (n, &value) in LN_1024.iter().enumerate().skip(1) {
            assert!(
                (f64::from(value) - 1024.0 * (n as f64).ln()).abs() <= 0.5,
                "{n}"
            );
        }
        // The reduction follows its formula, up to the rounding of the table,
        // where a depth or a move has no number of its own.
        for (depth, index) in [(6, 5), (10, 19), (63, 200)] {
            let by_depth = f64::from(depth).ln();
            let by_number = ((index + 1).min(63) as f64).ln();
            let exact = (f64::from(tune::lmr_base()) + f64::from(tune::lmr_by_depth()) * by_depth)
                / 1024.0
                + by_depth * by_number * 100.0 / f64::from(tune::lmr_divisor());
            let reduction = f64::from(late_move_reduction(depth, index)) / 1024.0;
            assert!((reduction - exact).abs() < 0.01, "{depth} {index}");
        }
    }

    #[test]
    fn repetitions_do_not_reach_across_a_null_move() {
        // Two moves after the root, a null move; two more plies bring back
        // the position after the root's first move.
        let keys = [10, 11, 12, 13, 14, 11];
        assert!(is_repetition(&keys, 0, 0, 10));
        assert!(!is_repetition(&keys, 0, 3, 10));
    }

    #[test]
    fn repetitions_of_the_game_draw_on_the_third_occurrence() {
        // The game went 1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6, and the search
        // starts there: the root is the second occurrence of its position.
        let moves = [
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ];
        let keys = keys_after(&moves);
        let root = 6;
        // 4. Ng1 repeats a position of the game for the second time only.
        assert!(!is_repetition(&keys[..8], root, 0, 7));
        // 4...Ng8 brings the start back a third time.
        assert!(is_repetition(&keys, root, 0, 8));
    }

    #[test]
    fn the_fifty_move_rule_holds_in_quiescence() {
        let mut table = TranspositionTable::new(1);
        let stop = AtomicBool::new(false);
        let limits = Limits::default();
        let quiescence = |table: &mut TranspositionTable, fen: &str| {
            let position = Position::from_fen(fen).unwrap();
            let histories = Histories::new();
            let mut search = Search::new(
                table,
                &histories,
                &stop,
                &limits,
                &position,
                &[],
                Instant::now(),
                false,
            );
            search.quiescence(&position, 1, -INFINITY, INFINITY)
        };
        // A queen up, but the clock has run out.
        assert_eq!(
            quiescence(&mut table, "7k/8/8/8/8/8/8/K5Q1 w - - 100 120"),
            DRAW
        );
        // In check with a way out: still a draw.
        assert_eq!(
            quiescence(&mut table, "6Qk/8/6K1/8/8/8/8/8 b - - 100 120"),
            DRAW
        );
        // Mated by the hundredth halfmove: the mate stands.
        assert_eq!(
            quiescence(&mut table, "7k/6Q1/7K/8/8/8/8/8 b - - 100 120"),
            -MATE + 1
        );
    }

    /// Checks that `outcome` describes a legal line from `fen` and, for a
    /// mate, one that ends in checkmate after exactly the plies its score
    /// says.
    fn check_line(fen: &str, outcome: &Outcome) {
        let mut position = Position::from_fen(fen).unwrap();
        assert_eq!(outcome.pv.first().copied(), outcome.best_move);
        for &mv in &outcome.pv {
            assert!(position.legal_moves().contains(&mv), "{mv} in {fen}");
            position.play(mv);
        }
        if outcome.score >= MATE_BOUND {
            assert_eq!(outcome.pv.len() as Score, MATE - outcome.score, "{fen}");
            assert!(position.in_check() && position.legal_moves().is_empty());
        }
    }

    #[test]
    fn mates_found_in_quiescence_keep_their_line() {
        // 1. Rd8+ Rxd8 2. Rxd8#: at depth 1 the evasion and the mating
        // capture both belong to the quiescence search.
        let fen = "2r3k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - - 0 1";
        let outcome = search(fen, 1);
        assert_eq!(uci_score(outcome.score), "mate 2");
        check_line(fen, &outcome);
    }

    /// Checks that `pv`, played from `position` after a game whose earlier
    /// positions have the keys `history`, stops at the first position that
    /// occurs for the third time.
    fn assert_stops_at_threefold(history: &[u64], position: &Position, pv: &[Move]) {
        let mut keys = history.to_vec();
        let mut position = position.clone();
        keys.push(position.key());
        for (ply, &mv) in pv.iter().enumerate() {
            position.play(mv);
            keys.push(position.key());
            let occurrences = keys.iter().filter(|&&key| key == position.key()).count();
            assert!(
                occurrences < 3 || ply + 1 == pv.len(),
                "the line goes on after a threefold repetition at ply {}: {pv:?}",
                ply + 1
            );
        }
    }

    #[test]
    fn lines_stop_at_a_threefold_repetition() {
        // A game of the M2 gate. King and rook had been shuffling; at depth
        // 1, 1...Rc3+ reached the horizon, the quiescence search's evasion
        // 2. Kb4 brought a position back for the third time, and the line
        // went on with 2...Rxe3.
        let fen = "r1bqkb1r/pp3ppp/2n5/1NppP2n/5B2/P7/1PPQPPPP/R3KBNR w KQkq - 1 8";
        let moves = "b5d6 f8d6 e5d6 d8f6 d2e3 c8e6 g1h3 e8d7 c2c3 d5d4 e3f3 h5f4 h3f4 d7d6 \
                     f3g3 f6e5 e2e3 g7g5 f4e6 f7e6 e1c1 e5g3 f2g3 a8c8 b2b4 c5b4 a3b4 c6b4 \
                     d1d4 b4d5 c3c4 b7b5 h2h4 g5h4 g3h4 h7h5 c1d2 b5c4 f1c4 c8f8 d2d3 h8g8 \
                     h1a1 g8g2 a1a6 d6c5 c4d5 e6d5 a6a5 c5b6 d4d5 f8f2 d5h5 f2d2 d3c3 d2c2 \
                     c3b4 g2g4 b4b3 g4c4 a5e5 c4c3 b3b4 a7a5 e5a5 c3c4 b4b3 c4c3 b3b4 c3c4 \
                     b4b3";
        let mut position = Position::from_fen(fen).unwrap();
        let mut history = Vec::new();
        for text in moves.split_whitespace() {
            history.push(position.key());
            position.play(position.parse_move(text).unwrap());
        }
        for depth in 1..=4 {
            let outcome = search_with(&position.to_fen(), depth, &history);
            assert_stops_at_threefold(&history, &position, &outcome.pv);
        }
    }

    #[test]
    fn mating_lines_survive_a_deeper_table() {
        // Searching again with what a deeper search left in the table used
        // to cut the line short: the table had the score but not the moves.
        let fen = "r2qkbnr/ppp2ppp/2np4/4N3/2B1P3/2N5/PPPP1PPP/R1BbK2R w KQkq - 0 6";
        let position = Position::from_fen(fen).unwrap();
        let table = TranspositionTable::new(4);
        let stop = AtomicBool::new(false);
        let deep = Limits {
            depth: Some(9),
            ..Limits::default()
        };
        let outcome = Search::new(
            &table,
            &Histories::new(),
            &stop,
            &deep,
            &position,
            &[],
            Instant::now(),
            false,
        )
        .run(&position);
        check_line(fen, &outcome);
        for depth in 1..=9 {
            let limits = Limits {
                depth: Some(depth),
                ..Limits::default()
            };
            let outcome = Search::new(
                &table,
                &Histories::new(),
                &stop,
                &limits,
                &position,
                &[],
                Instant::now(),
                false,
            )
            .run(&position);
            check_line(fen, &outcome);
            if depth >= 3 {
                assert_eq!(uci_score(outcome.score), "mate 2");
            }
        }
    }

    #[test]
    fn quiescence_scores_stalemate_as_a_draw() {
        // Black, not in check, has no legal move; the static evaluation
        // would say Black is a queen down.
        let position = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let table = TranspositionTable::new(1);
        let histories = Histories::new();
        let stop = AtomicBool::new(false);
        let limits = Limits::default();
        let mut search = Search::new(
            &table,
            &histories,
            &stop,
            &limits,
            &position,
            &[],
            Instant::now(),
            false,
        );
        assert_eq!(search.quiescence(&position, 1, -INFINITY, INFINITY), DRAW);
    }

    #[test]
    fn the_correction_history_learns_an_evaluations_error() {
        let start = Position::startpos();
        let table = TranspositionTable::new(1);
        let histories = Histories::new();
        let stop = AtomicBool::new(false);
        let limits = Limits::default();
        let search = Search::new(
            &table,
            &histories,
            &stop,
            &limits,
            &start,
            &[],
            Instant::now(),
            false,
        );
        assert_eq!(search.correction(&start, 0), 0);
        // Searches that keep finding the position 50 centipawns better than
        // its evaluation move the correction there.
        for _ in 0..200 {
            let left = 50 - search.correction(&start, 0);
            search.update_correction(&start, 0, left, 15);
        }
        assert_eq!(search.correction(&start, 0), 50);
        // Knights moved out, with the same pawns, share what the pawn table
        // learnt, its part of the weights; the other side to move has its own.
        let knights_out =
            Position::from_fen("r1bqkbnr/pppppppp/2n5/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 2 2")
                .unwrap();
        // So do the kings, which have not moved.
        let kept = tune::correction_pawns() + tune::correction_kings();
        let weights = kept + 2 * tune::correction_pieces() + tune::correction_minor();
        let shared = 50 * kept / weights;
        assert!((search.correction(&knights_out, 0) - shared).abs() <= 1);
        let black =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(search.correction(&black, 0), 0);
        // Each table's entry stops at a limit.
        for _ in 0..200 {
            search.update_correction(&start, 0, 1_000, 15);
        }
        assert_eq!(
            search.correction(&start, 0),
            tune::correction_limit() * weights / 64
        );
    }

    #[test]
    fn settings_go_with_the_depth_of_the_iteration() {
        let start = Position::startpos();
        let table = TranspositionTable::new(1);
        let histories = Histories::new();
        let stop = AtomicBool::new(false);
        let limits = Limits::default();
        let mut search = Search::new(
            &table,
            &histories,
            &stop,
            &limits,
            &start,
            &[],
            Instant::now(),
            false,
        );
        for (depth, up, down) in [
            (1, 50, 81),
            (17, 50, 81),
            (18, 52, 79),
            (25, 66, 66),
            (33, 81, 50),
            (99, 81, 50),
        ] {
            search.begin_iteration(depth);
            assert_eq!(search.by_depth(50, 81), up, "depth {depth}");
            assert_eq!(search.by_depth(81, 50), down, "depth {depth}");
        }
    }

    #[test]
    fn takes_a_free_queen() {
        let outcome = search("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 3);
        assert_eq!(outcome.best_move.unwrap().to_string(), "d1d5");
    }

    #[test]
    fn respects_search_moves_and_node_limits() {
        let position = Position::startpos();
        let table = TranspositionTable::new(1);
        let stop = AtomicBool::new(false);
        let limits = Limits {
            depth: Some(3),
            search_moves: vec!["a2a3".into()],
            ..Limits::default()
        };
        let outcome = Search::new(
            &table,
            &Histories::new(),
            &stop,
            &limits,
            &position,
            &[],
            Instant::now(),
            false,
        )
        .run(&position);
        assert_eq!(outcome.best_move.unwrap().to_string(), "a2a3");
        // What that search found for a2a3 is not the position's score.
        assert!(table.probe(position.key(), 0).is_none());

        let limits = Limits {
            nodes: Some(1_000),
            ..Limits::default()
        };
        let outcome = Search::new(
            &table,
            &Histories::new(),
            &stop,
            &limits,
            &position,
            &[],
            Instant::now(),
            false,
        )
        .run(&position);
        assert!(outcome.best_move.is_some());
        assert!(outcome.nodes <= 1_000);
    }

    #[test]
    fn several_lines_can_be_cut_short_anywhere() {
        let position =
            Position::from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9")
                .unwrap();
        let stop = AtomicBool::new(false);
        // An unoptimised build is some thirty times slower.
        let steps = if cfg!(debug_assertions) { 15 } else { 39 };
        for nodes in (1..=steps).map(|step| step * step * 25) {
            let table = TranspositionTable::new(1);
            let limits = Limits {
                nodes: Some(nodes),
                multi_pv: 4,
                ..Limits::default()
            };
            let outcome = Search::new(
                &table,
                &Histories::new(),
                &stop,
                &limits,
                &position,
                &[],
                Instant::now(),
                false,
            )
            .run(&position);
            assert!(position.is_legal(outcome.best_move.unwrap()));
            // Empty if not even the first iteration's first line is there.
            let first = outcome.pv.first().copied();
            assert!(first.is_none() || first == outcome.best_move);
            assert!(outcome.nodes <= nodes);
        }
    }

    #[test]
    fn a_stop_before_the_first_iteration_still_gives_a_legal_move() {
        let position = Position::startpos();
        let table = TranspositionTable::new(1);
        let stop = AtomicBool::new(true);
        let limits = Limits {
            infinite: true,
            ..Limits::default()
        };
        // The stop flag is read every 1,024 nodes, so depth 1 finishes or
        // the first move is played; either way the move is legal.
        let outcome = Search::new(
            &table,
            &Histories::new(),
            &stop,
            &limits,
            &position,
            &[],
            Instant::now(),
            false,
        )
        .run(&position);
        let best = outcome.best_move.unwrap();
        assert!(position.legal_moves().contains(&best));
    }

    #[test]
    fn the_search_is_deterministic() {
        let fen = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";
        let first = search(fen, 5);
        let second = search(fen, 5);
        assert_eq!(first.nodes, second.nodes);
        assert_eq!(first.best_move, second.best_move);
        assert_eq!(first.score, second.score);
    }

    /// Positions of random games from a few starts, among them ones with
    /// promotions, castling, en passant and checks.
    fn random_positions(seed: u64) -> Vec<Position> {
        let mut rng = SplitMix64::new(seed);
        let mut positions = Vec::new();
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        ] {
            for _ in 0..if cfg!(debug_assertions) { 3 } else { 40 } {
                let mut position = Position::from_fen(fen).unwrap();
                for _ in 0..40 {
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    positions.push(position.clone());
                    position.play(moves[rng.below(moves.len() as u64) as usize]);
                }
            }
        }
        positions
    }

    #[test]
    fn moves_are_picked_in_their_order() {
        // Against sorting all legal moves by the scores they should have,
        // equal ones in the order of their generation, whether the moves are
        // generated in stages or known before.
        let mut rng = SplitMix64::new(5);
        let mut histories = Histories::new();
        for table in [
            &mut histories.pawns,
            &mut histories.quiet,
            &mut histories.continuation,
            &mut histories.capture,
        ] {
            for entry in table.iter_mut() {
                *entry.get_mut() = (rng.below(64) as i16 - 32) * 512;
            }
        }
        let (mut skipped, mut losing) = (0, 0);
        for position in random_positions(3) {
            let moves = position.legal_moves();
            let attacked = position.attacked(!position.side_to_move());
            let after = |start: usize| histories.continuation[start..].first_chunk().unwrap();
            let start = CONTINUATIONS * rng.below(12 * 64) as usize;
            let order = || QuietOrder {
                history: histories.quiet.first_chunk().unwrap(),
                pawns: histories.pawns.first_chunk().unwrap(),
                after_last: after(start),
                after_second: after(0),
                after_fourth: after(0),
                attacked: attacked.by_any,
                threats: threats(&attacked),
            };
            let table_move =
                (rng.below(2) == 0).then(|| moves[rng.below(moves.len() as u64) as usize]);
            let mut expected: Vec<(Move, Score)> = moves
                .iter()
                .map(|&mv| {
                    let score = if Some(mv) == table_move {
                        TABLE_MOVE_ORDER
                    } else if is_noisy(mv) {
                        let least = |mv| least_win(&position, &histories.capture, mv);
                        let loses = mv.is_capture() && !see::reaches(&position, mv, least(mv));
                        capture_score(&position, &histories.capture, mv)
                            - 2 * CAPTURE_ORDER * i32::from(loses)
                    } else {
                        order().score(&position, mv)
                    };
                    (mv, score)
                })
                .collect();
            let stage = |mv: Move| {
                let least = |mv| least_win(&position, &histories.capture, mv);
                let loses = || mv.is_capture() && !see::reaches(&position, mv, least(mv));
                match is_noisy(mv) {
                    _ if Some(mv) == table_move => 0,
                    true if !loses() => 1,
                    false => 2,
                    true => 3,
                }
            };
            expected.sort_by_key(|&(mv, score)| (stage(mv), -score));
            for known in [None, Some(&moves)] {
                let mut picker = Picker::new(known, table_move);
                let mut picked = Vec::new();
                while let Some(next) = picker.pick(&position, &histories.capture, || Some(order()))
                {
                    picked.push(next);
                }
                assert_eq!(picked, expected, "{}", position.to_fen());

                // The same, but skipping the quiet moves after the third pick
                // that is one: then the others come in the same places.
                let mut picker = Picker::new(known, table_move);
                let (mut quiets, mut place) = (0, 0);
                while let Some(next) = picker.pick(&position, &histories.capture, || Some(order()))
                {
                    assert_eq!(next, expected[place], "{}", position.to_fen());
                    place += 1;
                    quiets += i32::from(is_quiet(next.0));
                    if quiets >= 3 && is_quiet(next.0) {
                        let left = picker.skip_quiets();
                        assert!(
                            expected[place..place + left]
                                .iter()
                                .all(|(mv, _)| is_quiet(*mv))
                        );
                        place += left;
                        skipped += left;
                    }
                }
                assert_eq!(place, expected.len(), "{}", position.to_fen());
            }
            losing += usize::from(expected.last().is_some_and(|(mv, _)| mv.is_capture()));
        }
        assert!(
            skipped > 1000 && losing > 50,
            "{skipped} skipped, {losing} with a losing capture"
        );
    }
}
