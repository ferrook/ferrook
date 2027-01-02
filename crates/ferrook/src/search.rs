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
//! has must win some), by what they take (CPW, "MVV-LVA", its first half) and
//! by how often the same capture cut off elsewhere (CPW,
//! "History Heuristic", section "Capture History"), then queen promotions. The
//! quiet moves follow, by how often their from and to squares cut off elsewhere
//! in the search, where the opponent attacked the same ones of the two, by how
//! often their piece and destination did where the pawns stood the same, and
//! right after each of the last four moves and the last but five (CPW, "History
//! Heuristic", sections "History Heuristic" and "Continuation History"), by the
//! threats of lesser pieces that they answer or walk into, and first those that
//! give check and lose little. Then come the other captures, and last the quiet
//! moves with a bad record. Every move after the first is searched with a null
//! window first, and again with the full window only if it beats the best so far
//! at a node of the principal variation (CPW, "Principal Variation Search").
//! Scores are fail-soft: a node may return a value outside its window.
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
//! better their histories, captures the less the more they take. The depth that
//! is left to a move decides whether it is searched at all. Not the quiet moves
//! beyond a number growing with the node's depth (late-move pruning, CPW,
//! "Futility Pruning", section "Move Count Based Pruning"), nor moves, other
//! than checks, for which the static evaluation lies too far below alpha for
//! one move to make up the difference (CPW, "Futility Pruning"), nor those that
//! lose more material by static exchange evaluation than a margin growing with
//! the depth (SEE pruning), nor quiet ones whose histories are bad.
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
//! from one search to the next in the same game, those of quiet moves by their
//! squares losing a part of their weight, and start afresh in a new one: see
//! [`Histories`].
//!
//! A node without a move from the transposition table is searched one ply
//! shallower (CPW, "Internal Iterative Reductions"). Far from the horizon,
//! the table's move is searched deeper when a reduced search without it
//! shows every other move clearly worse (CPW, "Singular Extensions"), by up to
//! three plies; when that search instead shows another move reaching beta, the
//! node fails high at once (CPW, "Multi-Cut").
//!
//! A capture that a reduced search shows beating beta by a margin makes the
//! node fail high (CPW, "ProbCut").
//!
//! Where a cutoff is expected, a side that stands well enough may pass: if the
//! opponent, moving twice in a row, still cannot bring the score below beta in
//! a reduced search, the node fails high at once (CPW, "Null Move Pruning").
//!
//! How these parts fit together, and the first values of most of their numbers,
//! come from Stockfish 19, by the descriptions of M7's clean-room reports; the
//! code is Ferrook's own, and most of the numbers were then tuned in its games.
//! Where a comment names engines, a report found the same there.

use std::cell::OnceCell;
use std::cmp::Reverse;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI16, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ferrook_core::attacks::{bishop_attacks, knight_attacks, pawn_attacks, rook_attacks};
use ferrook_core::syzygy::{Tablebases, Wdl};
use ferrook_core::{Attacked, Bitboard, Color, List, Move, MoveList, PieceKind, Position};
use ferrook_core::{cycles, threats};

use crate::chances;
use crate::checks::Checks;
use crate::eval::{Score, is_insufficient_material, won_ending};
use crate::nnue::{self, Change, Evaluator};
use crate::output::say;
use crate::sample::Sample;
use crate::see;
use crate::simd::Scores;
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
const _: () = assert!(MATE - MATE_BOUND > 4 * MAX_PLY as Score);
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
    /// The index in `keys` of the position whose search under way confirms a
    /// null move: none is tried there again.
    confirming: Option<usize>,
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
    /// Per ply, how many nodes there have failed high since the last one two
    /// plies earlier was entered.
    cutoffs: [i32; MAX_PLY + 2],
    /// Per ply, by how many plies the search under way there was reduced.
    reduced: [i32; MAX_PLY + 2],
    /// How often the table's move has turned out best of late, on the scale of
    /// the histories: see [`Search::learn_habit`].
    habit: i32,
    /// Per ply, what is known of the move that led there.
    led: [Led; MAX_PLY + 2],
    /// Per ply, whether the node there is on the principal variation, or was.
    marks: [bool; MAX_PLY + 2],
    /// The last finished iteration's line.
    last_line: Vec<Move>,
    /// Per ply, the piece and destination of the move being searched from
    /// there, or `None` for a null move.
    played: [Option<(usize, usize)>; MAX_PLY],
    /// Per ply, the kind of that move, by which the continuation histories are
    /// split: two for one made in check, and one for a capture.
    kinds: [usize; MAX_PLY],
    /// Per ply, that move's places in the quiet history and in the pawn
    /// history, if it is a quiet one.
    quiet_played: [Option<(usize, usize)>; MAX_PLY],
    /// Per ply, its place in the history of captures, if it is one.
    capture_played: [Option<usize>; MAX_PLY],
    /// The evaluation network at work on the current line, the one chosen when
    /// the search began. Each make of a move records its change at the next
    /// ply, and an evaluation brings the accumulators up to date from the last
    /// valid one, as `computed` says (see [`nnue::Line`]); the root's always is.
    evaluator: Evaluator,
    /// Room for the threat inputs one move changes, used for every move.
    threat_list: Box<threats::ThreatList>,
    changes: Box<[Change; MAX_PLY + 1]>,
    computed: [bool; MAX_PLY + 1],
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

/// What a node knows of the move that led to it. Nothing after a null move, nor
/// after one that ProbCut tries.
#[derive(Clone, Copy, Default)]
struct Led {
    /// Its number in the order of the node before.
    number: i32,
    /// What the histories said of it: see [`Known::three`] and
    /// [`Search::record_of_capture`].
    record: Score,
    /// Whether it was the first after the table's in that order, or the first
    /// where the table had none.
    after_table: bool,
    /// Whether the last finished iteration's line leads to the node.
    follows: bool,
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
/// the last one left, as the transposition table's entries are, those of quiet
/// moves by their squares with a part taken off (see [`Histories::age`]); a new
/// game starts from fresh histories.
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
    quiet: Scores,
    /// How well each quiet move, by its piece and destination, has done where
    /// the pawns stood the same: see [`quiet_places`].
    pawns: Scores,
    /// How well each quiet move, by its piece and destination, has done
    /// right after an earlier move, by that move's piece and destination:
    /// see [`continuation_index`].
    continuation: Scores,
    /// How well each capture, by its piece, its destination and the piece it
    /// takes, has done: see [`capture_index`].
    capture: Scores,
    /// How well each quiet move of a search's first position has done, by
    /// side, from and to square (as in Alexandria and Potential, and in
    /// Stockfish in September 2024, which now has such a table for the first
    /// five plies).
    by_root: Scores,
    /// The static evaluation's average errors.
    corrections: Corrections,
    /// The key of the position that the last search expected at the next one:
    /// the root after its best move and the reply to it. 0 for none.
    expected: AtomicU64,
}

/// Where the errors of one position's evaluation are kept: by its pawns, each
/// side's other pieces and both sides' minor pieces, each with the sign that the
/// arrangement has there (see [`signed_place`]), and after its last moves.
#[derive(Clone, Copy)]
struct ErrorPlaces<'a> {
    by_men: [(&'a AtomicI16, Score); 4],
    after_moves: [Option<&'a AtomicI16>; 2],
}

/// The static evaluation's average errors as the search has found them, in
/// 1/256 centipawn: see [`Search::correction`].
struct Corrections {
    /// Per side to move and pawn structure: see [`pawn_index`].
    pawns: Scores,
    /// Per owner, side to move and arrangement of that owner's pieces other
    /// than pawns: see [`nonpawn_index`].
    pieces: Scores,
    /// Per side to move and arrangement of both sides' knights, bishops and
    /// kings: see [`minor_index`].
    minor: Scores,
    /// Per last two moves, each by its piece and destination: see
    /// [`Search::move_correction_index`].
    moves: Scores,
}

impl Corrections {
    fn new() -> Corrections {
        Corrections {
            pawns: scores(2 * CORRECTION_SIZE, 0),
            pieces: scores(4 * CORRECTION_SIZE, 0),
            minor: scores(2 * CORRECTION_SIZE, 0),
            moves: scores(CONTINUATIONS * CONTINUATIONS, 0),
        }
    }

    #[cfg(test)]
    fn are_zero(&self) -> bool {
        let whole = |table: &[AtomicI16]| table.iter().all(|e| e.load(Ordering::Relaxed) == 0);
        whole(&self.pawns)
            && whole(&self.pieces)
            && whole(&self.minor)
            && self.moves.iter().all(|e| e.load(Ordering::Relaxed) == 0)
    }

    /// The entries for `position` itself, with their signs: its pawn structure's,
    /// White's and Black's pieces' and the minor pieces'.
    fn entries(&self, position: &Position) -> [(&AtomicI16, Score); 4] {
        let side = position.side_to_move().index() * CORRECTION_SIZE;
        let pieces = |owner: Color| {
            let table = 2 * owner.index() * CORRECTION_SIZE + side;
            let (place, sign) = nonpawn_index(position, owner);
            (&self.pieces[table + place], sign)
        };
        let (pawns, pawns_sign) = pawn_index(position);
        let (minor, minor_sign) = minor_index(position);
        [
            (&self.pawns[side + pawns], pawns_sign),
            pieces(Color::White),
            pieces(Color::Black),
            (&self.minor[side + minor], minor_sign),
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
            pawns: scores(PAWN_STRUCTURES * PAWN_SCORES, tune::pawns_start()),
            continuation: scores(
                4 * CONTINUATIONS * CONTINUATIONS,
                tune::continuation_start(),
            ),
            capture: scores(12 * 64 * 6, 0),
            by_root: scores(2 * 64 * 64, 0),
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
            && same(&self.by_root, &new.by_root)
            && self.corrections.are_zero()
            && self.expected.load(Ordering::Relaxed) == 0
    }

    /// Takes a part off the quiet moves' scores by their squares. To be done
    /// before every search, whose own results then count for more than the last
    /// one's (M7's reports found such ageing in Caissa and Stormphrax, and of
    /// this history alone in Stockfish and PlentyChess). The histories that tell
    /// more moves and positions apart, and what is learnt about evaluations,
    /// stay.
    pub fn age(&mut self) {
        let keep = 64 - tune::main_keep_less();
        for score in self.quiet.iter_mut().map(AtomicI16::get_mut) {
            *score = (i32::from(*score) * keep / 64) as i16;
        }
    }
}

/// `count` scores that start at `start`.
fn scores(count: usize, start: Score) -> Scores {
    Scores::new(count, start as i16)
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
    fn with_network(mut self, network: Arc<nnue::Network>, root: &Position) -> Self {
        self.evaluator = nnue::at_work(network, root, MAX_PLY + 1);
        self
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
        let budget = limits.budget(root.side_to_move());
        Search {
            table,
            stop,
            limits,
            budget,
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
            confirming: None,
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
            cutoffs: [0; MAX_PLY + 2],
            reduced: [0; MAX_PLY + 2],
            habit: 0,
            led: [Led::default(); MAX_PLY + 2],
            last_line: Vec::new(),
            marks: [false; MAX_PLY + 2],
            played: [None; MAX_PLY],
            kinds: [0; MAX_PLY],
            quiet_played: [None; MAX_PLY],
            capture_played: [None; MAX_PLY],
            evaluator: nnue::for_root(
                root,
                MAX_PLY + 1,
                budget.map(|budget| budget.soft * limits.threads.max(1) as u32),
                limits.rearranged,
            ),
            threat_list: threats::ThreatList::new(),
            changes: Box::new([Change::NONE; MAX_PLY + 1]),
            computed: std::array::from_fn(|ply| ply == 0),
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
            self.last_line.clone_from(&outcome.pv);
            self.led[0].follows = true;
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
    /// down to it; a score at or above the upper end moves that end up past it,
    /// and the next search is a ply shallower, by a few plies in a row at most:
    /// the move that did better than expected is then likely to be played, and
    /// the next iteration searches it in full (the M4 clean-room report found
    /// this in Stockfish, Reckless, Viridithas, Ethereal and Weiss). Each
    /// failure widens the next step, until the score lies inside. The helper
    /// threads open wider windows, by their numbers, up to almost twice the
    /// main thread's (the third clean-room report of M7 found this in
    /// Stockfish).
    fn aspiration(&mut self, root: &Position, depth: i32, guess: Score) -> Score {
        if depth < ASPIRATION_MIN_DEPTH || guess.abs() >= MATE_BOUND {
            return self.negamax(root, depth, 0, -INFINITY, INFINITY, false);
        }
        let square = guess.abs().min(2_000).pow(2);
        let mut delta = tune::aspiration_window() + square * tune::aspiration_width() / (1 << 20);
        delta = delta.max(1);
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
                // The score is no less than the true one, so there is little to
                // look for above it: the new window ends there, a step above its
                // lower end (Reckless since May 2026).
                alpha = (score - delta).max(-INFINITY);
                beta = (alpha + delta).max(alpha + 1);
                shallower = 0;
            } else if score >= beta {
                // The lower end follows to a step below the old upper one (as
                // in Stockfish and Reckless since October 2025). Every failure
                // widens the step, so this comes to an end. But not after a
                // mate score: the table's word of a far mate often fails to be
                // confirmed, and the search would go back and forth between
                // both ends.
                if score < MATE_BOUND {
                    alpha = alpha.max(beta - delta);
                }
                beta = (score + delta).min(INFINITY);
                if score < MATE_BOUND {
                    let most = (depth - 1).min(6);
                    shallower = (shallower + 1).min(most);
                }
            } else {
                return score;
            }
            delta += (delta * tune::aspiration_growth() / 64).max(1);
        }
    }

    /// Searches `position` to `depth` in the window from `alpha` to `beta`.
    ///
    /// `cut_node` says that the node is expected to fail high: in a search
    /// off the principal variation, cut nodes, which one good move settles,
    /// and all nodes, where every move fails low, alternate (CPW, "Node
    /// Types"; Knuth and Moore, 1975). The node after any but the first move
    /// is expected to refute it, so it is a cut node, whatever its depth (as in
    /// Viridithas, and in Stockfish from depth 2 on); the principal variation's
    /// nodes are neither.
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
            return self.quiescence(position, ply, alpha, beta);
        }
        self.nodes += 1;
        if self.should_abort() {
            return 0;
        }
        // By how many plies the move that led here was reduced.
        let parent_reduced = self.reduced[ply];
        let root = ply == 0;
        if root {
            self.root_width = beta - alpha;
        }
        if !root && (self.is_repetition(position) || is_insufficient_material(position)) {
            return self.draw();
        }
        // Nothing here can be worse than being mated on the spot, or better than
        // mating with the next move: where a nearer mate is known already, the
        // node's result does not matter any more (CPW, "Mate Distance Pruning").
        if !root {
            let (worst, best) = (-MATE + ply as Score, MATE - ply as Score - 1);
            if worst >= beta {
                return worst;
            }
            if best <= alpha {
                return best;
            }
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(position, ply);
        }

        // Set when this is the search of a singular extension, which leaves
        // the table's move out: it takes no cutoff from the table.
        let excluded = self.excluded[ply];
        self.cutoffs[ply + 2] = 0;
        // What the node's score cannot fall below, where that is known. If the
        // side to move can repeat a position with its next move, it gets at
        // least a draw, and an evaluation below that was too low.
        let mut floor = -INFINITY;
        if !root && excluded.is_none() && alpha < DRAW && self.can_repeat(position) {
            if beta <= DRAW {
                if !position.in_check() {
                    let hit = self.table.probe(position.key(), ply);
                    let places = self.error_places(position, ply);
                    let eval = self.network_eval(position, ply, hit);
                    let eval = self.corrected(position, eval, self.correction_at(&places));
                    self.learn_from_repetition(&places, eval, depth);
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
        // Whether the position is on the principal variation, or has been. The
        // search of a singular extension takes that from the node it is for.
        let was_pv = if excluded.is_some() {
            self.marks[ply]
        } else {
            beta - alpha > 1 || hit.is_some_and(|hit| hit.was_pv)
        };
        self.marks[ply] = was_pv;
        // Where the evaluation's errors are kept, and what they ask for, once
        // it has been looked up. A node in check has neither.
        let mut errors = None;
        // The evaluations before and after a move that was much reduced tell
        // whether that was right (Stockfish first, then Berserk, Reckless,
        // Viridithas and Stormphrax; PlentyChess in part): see [`hindsight`]. In
        // check the last ones before stand in, as in Stockfish.
        if !root
            && excluded.is_none()
            && self.reduced[ply] >= tune::hind_deeper_from().min(tune::hind_shallower_from())
            && let Some(before) = self.evals[ply - 1].or_else(|| self.last_evaluation(ply - 1))
            && let Some(here) = if position.in_check() {
                self.last_evaluation(ply)
            } else {
                let places = self.error_places(position, ply);
                let eval = self.network_eval(position, ply, hit);
                self.known = Some((position.key(), eval));
                let correction = self.correction_at(&places);
                errors = Some((places, correction));
                Some(self.corrected(position, eval, correction))
            }
        {
            // Once only: not again in the search that confirms a null move.
            let reduced = std::mem::take(&mut self.reduced[ply]);
            // Each evaluation is its own mover's, so the sum is what the move has
            // cost the side that made it.
            depth = (depth + hindsight(reduced, before + here)).max(1);
        }
        // The table's entry may end the node, but never on the principal
        // variation, so that this one stays whole.
        if let Some(hit) = hit
            && beta - alpha == 1
            && excluded.is_none()
            && i32::from(hit.depth) >= depth
            && position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK
        {
            let high = hit.score >= beta;
            // One above beta does not where the node was expected to stay below
            // it: the reductions that led here went by that expectation, so a
            // search is worth more than the entry (as in Ethereal, Berserk, Hobbes
            // and Stormphrax; near the horizon in Stockfish and Reckless, too).
            let unexpected = high && !cut_node;
            // A score above beta needs an entry a ply deeper than the node (as
            // in Stockfish since version 17; the third clean-room report of M7
            // found this in Caissa, Obsidian, PlentyChess and Viridithas), unless
            // it lies clearly above beta (Caissa).
            let too_shallow = i32::from(hit.depth) == depth
                && hit.score > beta
                && hit.score < beta + tune::equal_deep();
            // Further from the horizon the entry of the position after the
            // table's move, if there is one, must agree (as in Stockfish).
            let disputed = |search: &Search<'_>| {
                depth >= tune::dispute_depth()
                    && hit
                        .best_move
                        .filter(|mv| position.piece_at(mv.from()).is_some())
                        .and_then(|mv| search.table.probe(position.likely_key_after(mv), ply + 1))
                        .is_some_and(|next| next.has_score() && (-next.score >= beta) != high)
            };
            if hit.fails(alpha, beta) && !unexpected && !too_shallow && !disputed(self) {
                if high {
                    // The table's quiet move learns as from a cutoff here (as in
                    // Stockfish, Reckless, Viridithas and Stormphrax).
                    if let Some(mv) = hit.best_move
                        && is_quiet(mv)
                        && position.piece_at(mv.from()).is_some()
                    {
                        let bonus = tune::table_lesson_per_ply() * depth;
                        let bonus = bonus.min(tune::table_lesson_most());
                        let attacked = position.attacked(!position.side_to_move()).by_any;
                        self.update_quiet(position, attacked, mv, ply, bonus);
                    }
                    // The move that led here is refuted at once: it loses, the
                    // same at every depth, if it was one of the first of its node
                    // (as in Stockfish).
                    if hit.best_move.is_some() && self.led[ply].number < tune::refuted_places() {
                        let malus = tune::history_malus_max() * tune::refuted_by_table() / 64;
                        self.blame_last_move(ply, malus);
                    }
                }
                return hit.score.max(floor);
            }
            // An entry deep enough whose bound says nothing here loses a ply, so
            // that what the search finds takes its place (as in Stockfish).
            let idle = match hit.bound {
                Bound::Lower => !high,
                Bound::Upper => high && !too_shallow,
                Bound::Exact => false,
            };
            if idle && depth >= tune::weaken_depth() && hit.has_score() {
                self.table.weaken(key);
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
            return self.draw();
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
        let places = (!in_check)
            .then(|| errors.map_or_else(|| self.error_places(position, ply), |(places, _)| places));
        let network_eval = (!in_check).then(|| self.network_eval(position, ply, hit));
        // The network's evaluation goes into the table at once, as the pruning
        // below returns from many nodes without a result to store.
        if hit.is_none()
            && excluded.is_none()
            && let Some(eval) = network_eval
        {
            self.table.store_eval(key, eval, was_pv);
        }
        let correction = places.map_or(0, |places| {
            errors.map_or_else(|| self.correction_at(&places), |(_, correction)| correction)
        });
        let eval_here = network_eval.map(|eval| self.corrected(position, eval, correction));
        if excluded.is_none() {
            self.evals[ply] = eval_here;
            self.learn_from_evaluation(ply, hit.is_none());
        }
        if floor == DRAW
            && let Some(eval) = eval_here
            && let Some(places) = places
        {
            self.learn_from_repetition(&places, eval, depth);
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
        let mut marked = was_pv && !pv_node;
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
        // smaller for a side that is improving, as in Stockfish. The score
        // returned lies between beta and the evaluation, which may not hold in
        // full. In the search of a singular extension the table's score, that of
        // the move left out, does not count. Nowhere where the table remembers
        // the principal variation (as in Stockfish, Reckless and Viridithas) or
        // names a quiet move (as in Stockfish).
        let judged = if excluded.is_some() {
            node_eval.and(static_eval)
        } else {
            node_eval
        };
        if let Some(eval) = judged
            && depth <= tune::rfp_depth()
            && beta.abs() < MATE_BOUND
            && !marked
            && !hit.and_then(|hit| hit.best_move).is_some_and(is_quiet)
        {
            // It grows with the square of the depth up to depth 6, and evenly
            // from there on.
            let square = depth.min(6).pow(2) + 12 * (depth - 6).max(0);
            let margin = tune::rfp_margin() * depth + tune::rfp_quadratic() * square / 8
                - tune::rfp_improving() * i32::from(improving)
                - tune::rfp_worsening() * i32::from(worsening)
                // Less at a node that the table does not hold (as in Stockfish
                // and Caissa).
                - tune::rfp_fresh() * depth * i32::from(hit.is_none())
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

        // Razoring: an evaluation this far below alpha for each ply of depth is
        // unlikely to be lifted by a quiet move, so the quiescence search decides
        // alone (CPW, "Razoring"), but only where every move is expected to fail.
        // This condition and the even margin are as in Stockfish since September
        // 2026.
        if let Some(eval) = node_eval
            && excluded.is_none()
            && alpha.abs() < MATE_BOUND
            && !cut_node
            && eval + tune::razor_linear() * depth < alpha
        {
            let score = self.quiescence(position, ply, alpha, alpha + 1);
            if self.aborted {
                return 0;
            }
            return score.max(floor);
        }

        // Null-move pruning, never twice in a row, never in check, and only
        // with a knight, bishop, rook or queen to move: with pawns and king
        // alone, passing could be the best move (zugzwang) and the test would
        // mislead.
        if let Some(eval) = node_eval.and(static_eval)
            && excluded.is_none()
            && depth >= tune::null_depth()
            && ![Some(self.null_barrier), self.confirming].contains(&Some(self.keys.len() - 1))
            && beta.abs() < MATE_BOUND
            && has_pieces(position)
            // Only where a cutoff is expected (as in Stockfish since July 2024,
            // Reckless, Viridithas and Obsidian).
            && cut_node
            && {
                // The evaluation itself, without the table's word (as in
                // Stockfish, PlentyChess, Stormphrax and Obsidian), must clear a
                // bar that falls with the depth (these and Reckless) and for a
                // side that is improving (Stockfish, Reckless, Stormphrax and
                // Viridithas).
                let bar = tune::null_line_base()
                    - tune::null_line_ply() * depth
                    - tune::null_improving() * i32::from(improving);
                eval >= beta + bar
            }
        {
            let mut child = position.clone();
            child.play_null();
            self.table.prefetch(child.key());
            self.led[ply + 1] = Led::default();
            self.record_change(ply + 1, Change::NONE);
            self.played[ply] = None;
            self.quiet_played[ply] = None;
            self.capture_played[ply] = None;
            self.keys.push(child.key());
            self.ask_for_errors(&child, ply + 1);
            let barrier = std::mem::replace(&mut self.null_barrier, self.keys.len() - 1);
            let reduced = depth - 1 - null_move_reduction(depth, (eval - beta).max(0));
            let score = -self.negamax(&child, reduced, ply + 1, -beta, -beta + 1, !cut_node);
            self.null_barrier = barrier;
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            // Far from the horizon a search of the node itself, as deep and
            // without a null move at first, must confirm it: a side in zugzwang
            // would gladly pass (as in Stockfish).
            let mut held = score >= beta;
            if held && depth >= tune::null_verify() {
                let before = self.confirming.replace(self.keys.len() - 1);
                held = self.negamax(position, reduced, ply, beta - 1, beta, false) >= beta;
                self.confirming = before;
                if self.aborted {
                    return 0;
                }
            }
            if held {
                // A mate found after passing is not a proof of mate.
                return if score >= MATE_BOUND { beta } else { score };
            }
            // Had passing failed by much, the node would need its full depth. This
            // close to beta one of the moves should reach it, and a ply less will
            // do to find it (as in Anvil, and in Stockfish since November 2026).
            if score < beta && score > beta - tune::null_near() {
                depth = (depth - 1).max(1);
            }
        }

        // A side whose evaluation already reaches beta counts as improving from
        // here on (as in Stockfish).
        let improving = improving || eval_here.is_some_and(|eval| eval >= beta);
        let table_move = self
            .first
            .filter(|_| root && self.left_out.is_empty())
            .or_else(|| hit.and_then(|hit| hit.best_move));

        // Internal iterative reduction: without a move from the table, the
        // moves are searched in a poorer order, and the node is searched one
        // ply shallower instead of first searching to find a good move
        // (CPW, "Internal Iterative Reductions"). Not at the root, nor in check,
        // nor along the last iteration's line, nor where every move is expected
        // to fail; and before ProbCut, whose search is then shallower, too (all
        // five as in Stockfish). Nor where the last move was much reduced: the node
        // is shallow enough by that (Stockfish until May 2026).
        let all_node = !pv_node && !cut_node;
        if table_move.is_none()
            && !root
            && !all_node
            && !in_check
            && !self.led[ply].follows
            && depth >= tune::iir_depth()
            && parent_reduced <= tune::iir_fresh()
        {
            depth -= 1;
        }

        // ProbCut: a capture that wins enough material to lift the evaluation
        // past a raised beta, or that the table names, and that a quiescence
        // search and then a shallower search confirm against that raised beta,
        // makes the node fail high (CPW, "ProbCut", after Buro, here with
        // captures only). That search is two plies less deep again for a side
        // that is improving, which needs less proof (M7's reports found this in
        // Reckless and Stockfish). Skipped where the table holds a score below
        // the raised beta. The captures are kept for the order below.
        let mut noisy = None;
        if let Some(eval) = eval_here
            && !root
            && excluded.is_none()
            && depth >= tune::probcut_depth()
            && beta.abs() < MATE_BOUND
        {
            // It lies lower for a side that is improving (as in Stockfish,
            // Reckless, Viridithas and Stormphrax).
            let raised =
                beta + tune::probcut_margin() - tune::prob_improving() * i32::from(improving);
            if !hit.is_some_and(|hit| hit.has_score() && hit.score < raised) {
                let shallower =
                    tune::probcut_reduction() + tune::probcut_improving() * i32::from(improving);
                self.led[ply + 1] = Led::default();
                self.quiet_played[ply] = None;
                self.capture_played[ply] = None;
                let needed = in_exchange(raised - eval);
                let captures = noisy.insert(position.legal_captures());
                let first = table_move.filter(|mv| captures.contains(mv));
                let mut picker = Picker::new(Some(captures), first);
                picker.one_order = true;
                while let Some((mv, _)) = picker.pick(position, &self.histories.capture, || None) {
                    if Some(mv) != first && !see::reaches(position, mv, needed) {
                        continue;
                    }
                    self.table.prefetch(position.likely_key_after(mv));
                    let child = self.make(position, mv, ply);
                    let mut score = -self.quiescence(&child, ply + 1, -raised, -raised + 1);
                    if score >= raised && !self.aborted && depth - 1 - shallower > 0 {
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
                        // A shallower search has found that bound, so only what it
                        // has beyond the raised beta counts beyond beta (as in
                        // Stockfish and Viridithas; Reckless takes off a part),
                        // unless it is a tablebase win.
                        return if score >= tablebase::WIN {
                            score
                        } else {
                            beta + (score - raised)
                        };
                    }
                }
            }
        }

        // A lower bound far above beta ends the node although its search was
        // some plies shallower (as in Stockfish).
        let far = beta + tune::table_far();
        if let Some(hit) = hit
            && !root
            && excluded.is_none()
            && beta.abs() < MATE_BOUND
            && position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK
            && hit.has_score()
            && hit.bound != Bound::Upper
            && i32::from(hit.depth) >= depth - tune::table_far_depth()
            && hit.score >= far
            && hit.score.abs() < MATE_BOUND
        {
            return far;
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
        // searched deeper (CPW, "Singular Extensions"; see
        // [`Search::singular_plies`]). If instead another move reaches beta too,
        // the node fails high at once with that move's score (CPW, "Multi-Cut";
        // the second clean-room report of M7 found this score returned in
        // Hobbes). Failing that, where the table's move is not alone, it is
        // searched three plies shallower if it should fail high. A ply later on
        // the principal variation, or where the table remembers it. Not at the
        // root, nor near the fifty-move limit, where the table's score says
        // little and a search at a share of the depth may not see the draw.
        let mut extension = 0;
        if let Some(hit) = hit
            && let Some(table_move) = table_move_here
            && !root
            && excluded.is_none()
            && depth >= tune::se_min_depth() + tune::se_marked_later() * i32::from(was_pv)
            && hit.bound != Bound::Upper
            && i32::from(hit.depth) >= depth - tune::se_table_depth()
            && hit.score.abs() < MATE_BOUND
            && position.halfmove_clock() < TABLE_CUTOFF_MAX_CLOCK
            && !self.shuffles(position, table_move, ply)
        {
            // The others must reach less where the table remembers the principal
            // variation.
            let margin = tune::se_margin() + tune::se_margin_marked() * i32::from(marked);
            let singular_beta = hit.score - margin * depth / 64;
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
                // A node of one good move takes over the mark of the principal
                // variation from the one before (as in Stockfish).
                if !pv_node && self.marks[ply - 1] {
                    marked = true;
                    self.marks[ply] = true;
                }
                // The others count as weaker where the evaluation needed a large
                // correction (as in Stockfish, Reckless and Stormphrax).
                let doubt = tune::se_correction() * correction.abs().min(300) / 64;
                let short = singular_beta - score + doubt;
                extension = self.singular_plies(short, ply, is_quiet(table_move), pv_node, marked);
            } else if score >= beta {
                self.learn_habit(-tune::habit_multi() - tune::habit_multi_ply() * depth);
                if let (Some(here), Some(places)) = (eval_here, places)
                    && score > here
                    && score < tablebase::WIN
                {
                    // It says as much about the evaluation as a search three
                    // quarters as deep as the node (that it says something is so
                    // in PlentyChess and Stockfish, too).
                    self.update_correction(&places, score - here, depth * 3 / 4);
                }
                return score;
            } else if hit.score >= beta || cut_node {
                extension = -3;
            }
        }
        // Where the table's move is singular, the whole node becomes a ply
        // deeper (as in Stockfish), and the move itself as many more as are left.
        if extension > 0 {
            depth += 1;
            extension -= 1;
        }
        // Too near the horizon for that test, three signs together stand in for it: the
        // table's move held, the evaluation puts the side at least a little below alpha,
        // and it is not in check (Koivisto's idea, in Renegade, Horsie, Stormphrax, Hobbes
        // and Quanticade, too; Reckless has another form of it).
        if !root
            && excluded.is_none()
            && table_move_here.is_some()
            && depth < tune::se_min_depth() + tune::se_marked_later() * i32::from(was_pv)
            && hit.is_some_and(|hit| hit.bound == Bound::Lower && hit.score.abs() < MATE_BOUND)
            && eval_here.is_some_and(|eval| eval <= alpha - tune::se_low())
        {
            extension = 1;
        }

        // The squares the opponent attacks: moving away from one, or onto
        // one, a move is a different one for its history. Found when the first
        // history needs them.
        let attacked = OnceCell::new();
        let attacked = || attacked.get_or_init(|| position.attacked(!position.side_to_move()));
        let checks = OnceCell::new();
        let checks = || checks.get_or_init(|| Checks::of(position));
        let mut picker = Picker::new(generated.as_ref(), table_move_here);
        picker.noisy = noisy.as_ref();
        picker.bar = (!in_check).then(tune::quiet_bar);
        let mut quiets_tried = MoveList::new();
        let mut captures_tried = MoveList::new();
        let original_alpha = alpha;
        let mut best_score = floor;
        let mut best_move = None;
        let table_capture = table_move.is_some_and(|mv| mv.is_capture());
        // Less reduction where the table remembers the node on the principal
        // variation (as in Stockfish, Reckless and PlentyChess), less again if
        // its search was deep (Stockfish, Reckless) or a cutoff is expected
        // (Obsidian and Quanticade; Stockfish asks for both at once); a part is
        // given back if its score lies at or below alpha (PlentyChess,
        // Viridithas, Stormphrax). In 1/1024 ply, as all of these sums.
        let by_mark = if marked {
            let low = hit.is_some_and(|hit| hit.has_score() && hit.score <= alpha);
            let deep = hit.is_some_and(|hit| i32::from(hit.depth) >= depth);
            tune::lmr_marked_low() * i32::from(low)
                - tune::lmr_marked()
                - tune::lmr_marked_deep() * i32::from(deep)
                - tune::lmr_marked_cut() * i32::from(cut_node)
        } else {
            0
        };
        // What the node adds to the reduction of any of its moves: more at an
        // expected cut node, and where the table's move is a capture; less where
        // the evaluation needed a large correction, a sign of doubt (as in
        // Stockfish, Reckless, PlentyChess, Viridithas, Stormphrax and Obsidian).
        let by_node = tune::lmr_cut_node() * i32::from(cut_node)
            + tune::lmr_table_capture() * i32::from(table_capture)
            + by_mark
            - tune::lmr_correction() * correction.abs().min(128) / 16;
        // No move is skipped at the root, nor for a side that has only its king
        // and pawns.
        let may_skip = !root && has_pieces(position);
        // How many moves the order has had so far.
        let mut next = 0;
        while let Some((mv, order)) = picker.pick(position, &self.histories.capture, || {
            Some(self.quiet_order(position, attacked(), checks(), ply))
        }) {
            if Some(mv) == excluded {
                continue;
            }
            let i = next;
            next += 1;
            let quiet = is_quiet(mv);
            let checking = || checks().given_by(position, mv);
            let extension = if Some(mv) == table_move { extension } else { 0 };
            let mut new_depth = depth - 1 + extension;
            // On the principal variation the table's move does not drop into
            // quiescence where the table's search went deeper.
            if pv_node
                && !root
                && Some(mv) == table_move
                && (ply as i32) < 2 * self.root_depth
                && hit.is_some_and(|hit| hit.depth > 1)
            {
                new_depth = new_depth.max(1);
            }
            // No move is skipped before one that does not lose to mate is found,
            // so that a way out is never cut.
            let skips = may_skip && best_score > -MATE_BOUND;
            // Late-move pruning: near the horizon and out of check, once enough
            // moves have been tried, all the quiet ones left are skipped (the
            // count of all moves as in Stockfish).
            if skips
                && quiet
                && !in_check
                && depth <= tune::lmp_depth()
                && i >= late_move_count(depth, improving)
            {
                picker.skip_quiets();
                continue;
            }
            // What the histories hold for a quiet move, and for any other.
            let known = quiet.then(|| self.known_of(position, attacked().by_any, mv, ply));
            let known_taking = (!quiet).then(|| {
                let history = &self.histories.capture[capture_index(position, mv)];
                Score::from(history.load(Ordering::Relaxed))
            });
            // The more of the root's window is left on the principal variation,
            // the less a move is reduced there.
            let window = if pv_node {
                tune::lmr_window() * (beta - alpha) / self.root_width
            } else {
                0
            };
            // Along the last iteration's line a quiet move without check is never
            // skipped for itself (as in Stockfish).
            let spared = quiet && pv_node && self.led[ply].follows && !checking();
            // History pruning: a quiet move whose record is worse than a bound
            // that falls with the depth is skipped, unless it gives check. Those
            // after it may have a better one of this kind.
            if skips
                && !spared
                && known.is_some_and(|known| known.lately() < -tune::history_own() * depth)
                && !checking()
            {
                continue;
            }
            // About the depth that the move would be searched to, by which the
            // rest of the pruning goes: less a reduction simpler than the one
            // below, to which the kind of the node matters less (as in Stockfish
            // and PlentyChess), and more or less by a quiet move's record, which
            // decides much more here than there (as in Stockfish).
            let planned = if skips && !spared {
                let marked = tune::prune_marked() * i32::from(marked);
                depth - (pruning_reduction(depth, i, improving) + marked - window) / 1024
                    + known.map_or(0, |known| known.plies_earned())
            } else {
                depth
            };
            // Futility pruning: near the horizon a move is not searched, unless it
            // gives check, that cannot lift the evaluation to alpha with all that
            // it takes, or gains by a promotion, and a margin for what the
            // evaluation does not see. A quiet one leaves the node what it might
            // have reached (both as in Stockfish, but for the promotion).
            if skips
                && !spared
                && let Some(hope) = self.hope(planned, eval_here, alpha, ply, known_taking)
                // More where the evaluation needed a large correction.
                && let doubt = tune::fut_doubt() * correction.abs() * i32::from(quiet) / 64
                && let most = hope + doubt + worth(taken(position, mv) + promoted(mv))
                && most <= alpha
                && !checking()
                // And a little more for a quiet move that attacks something greater
                // (Reckless orders such moves earlier).
                && !(quiet
                    && most + tune::fut_attacks() > alpha
                    && attacks_more(position, mv))
            {
                if quiet && best_score.abs() < tablebase::WIN {
                    best_score = best_score.max(most);
                }
                continue;
            }
            // A capture that the order puts among the losing ones stands by a quiet
            // move's margin, whatever it takes: little of that will stay won (the
            // third clean-room report of M7 found this in Quanticade, Sirius,
            // Reckless and Hobbes).
            if skips
                && !spared
                && mv.is_capture()
                && order < 0
                && depth <= tune::futility_depth()
                && let Some(eval) = eval_here
                && eval + futility_margin(depth) * tune::losing_fut() / 64 <= alpha
                && !checking()
            {
                continue;
            }
            // What is left to do before the move is made takes about as long as
            // the entry of the position after it needs to come from memory.
            self.table.prefetch(position.likely_key_after(mv));
            // SEE pruning: a move that loses more material by static exchange
            // evaluation than a margin growing with the depth is not searched.
            // For a quiet move that depth is the one planned; one that gives check
            // may lose more, like a capture (the third clean-room report of M7
            // found this in Viridithas, Serendipity and Stockfish). A capture may
            // lose more the better its history is (Ethereal first, then Stockfish
            // and Reckless), but one that loses nothing is never skipped; one that
            // the order put among the good ones has passed a test of its own.
            if skips
                && !spared
                && if quiet && !checking() {
                    let least = -(tune::see_quiet_square() * planned.max(0).pow(2) / 4);
                    !see::quiet_reaches(position, mv, least, attacked().by_any)
                } else if quiet {
                    !see::reaches(position, mv, see_check_margin(depth))
                } else {
                    let good = mv.is_capture() && order > 0 && order < TABLE_MOVE_ORDER;
                    let trusted = known_taking.filter(|_| mv.is_capture()).unwrap_or(0);
                    let further = trusted * tune::see_cap_hist() / HISTORY_MAX;
                    let least = -tune::see_capture_line() * depth - further;
                    !good && !see::reaches(position, mv, least.min(0))
                }
            {
                continue;
            }
            let child = self.make(position, mv, ply);
            self.quiet_played[ply] = known.map(|known| known.places);
            self.capture_played[ply] = mv.is_capture().then(|| capture_index(position, mv));
            let record = known.map_or_else(
                || self.record_of_capture(position, mv),
                |known| known.three(),
            );
            self.led[ply + 1] = Led {
                number: i as i32,
                record,
                after_table: i == usize::from(hit.is_some()),
                follows: self.led[ply].follows && self.last_line.get(ply) == Some(&mv),
            };
            let nodes_before = self.nodes;
            // What the reduction holds whatever the move's number, for the first
            // one, too: more where the nodes one ply on keep failing high, and for
            // a quiet move the further the evaluation lies below alpha.
            let failing = self.cutoffs[ply + 1];
            let alike = by_node
                + tune::lmr_cutoffs() * i32::from(failing > tune::many_cutoffs())
                + tune::lmr_cutoffs_two() * i32::from(failing > 1)
                + if quiet {
                    self.gap_term(eval_here, hit, alpha, ply)
                } else {
                    0
                };
            // Principal variation search: after the first move, a move only
            // has to be shown no better than alpha, which a null window
            // proves more cheaply. One that beats alpha at a node of the
            // principal variation is searched again with the full window,
            // for its exact score.
            let mut score = if i == 0 {
                if !pv_node {
                    // The first move is searched a ply or two less deep where
                    // much speaks against it, and one that beats alpha then is not
                    // searched again (as in Stockfish).
                    let named = table_move == Some(mv) && failing <= 1;
                    let sum = tune::lmr_base()
                        + alike
                        + tune::first_no_move() * i32::from(table_move.is_none())
                        - tune::first_named() * i32::from(named)
                        - record * 1024 / tune::lmr_three();
                    // A ply for each step beyond the bar, begun ones too.
                    let step = tune::first_less_two();
                    let steps = (sum - tune::first_less() + step - 1) / step;
                    new_depth -= steps.clamp(0, if new_depth > 2 { 2 } else { 1 });
                }
                -self.negamax(&child, new_depth, ply + 1, -beta, -alpha, all_node)
            } else {
                // Lines may be searched deeper than the iteration only so far (as in
                // Stockfish since September 2026, there for the reductions alone).
                // The root's late moves may go deeper, too (as there since
                // September 2024).
                let within = (ply as i32) < 2 * self.root_depth;
                // Late-move reduction: by the depth, the move's number, and all
                // that is summed here. Rounded only once summed, small parts of it
                // count together.
                let reduces = depth >= tune::lmr_depth() && i >= tune::lmr_index() as usize;
                let reduction = if reduces {
                    let no_move = tune::lmr_no_move() * i32::from(cut_node && table_move.is_none());
                    let sum = late_move_reduction(depth, i, improving) + alike + no_move
                        - window
                        - tune::lmr_pv() * i32::from(pv_node)
                        - tune::lmr_linear() * i.min(63) as i32
                        + tune::lmr_cutoffs_all() * i32::from(all_node && failing > 1)
                        - match known {
                            Some(known) => known.three() * 1024 / tune::lmr_three(),
                            // A capture is reduced the less the more it takes (as
                            // in Stockfish and PlentyChess).
                            None => {
                                known_taking.unwrap_or(0) * 1024 / tune::lmr_capture_divisor()
                                    + tune::cap_taken() * see::value(victim(position, mv)) / 1000
                            }
                        };
                    // It grows by a share where every move is expected to fail
                    // (as in Stockfish), and more so near the horizon.
                    let sum = if all_node {
                        sum + sum * tune::lmr_all_grows() / (1024 * (depth + 1))
                    } else {
                        sum
                    };
                    // One with a very good record goes deeper instead (as in
                    // Reckless, PlentyChess, Hobbes and Viridithas), by up to two
                    // plies (as in Stockfish and Reckless).
                    let least = if within { -tune::lmr_deeper_most() } else { 0 };
                    ((sum + self.spread()) / 1024).clamp(least, depth - 2)
                } else {
                    0
                };
                // A ply deeper on the principal variation (as in Stockfish,
                // Reckless, PlentyChess and Stormphrax).
                let reduced = new_depth - reduction + i32::from(pv_node && reduces && within);
                self.reduced[ply + 1] = reduction.max(0);
                let mut score = -self.negamax(&child, reduced, ply + 1, -alpha - 1, -alpha, true);
                self.reduced[ply + 1] = 0;
                if score > alpha && !self.aborted {
                    // A move that beats alpha is searched again if it was reduced,
                    // but one ply less deep if it hardly beats the best score so
                    // far, and one more if it beats it clearly; on the principal
                    // variation it is searched with the full window below, also
                    // one ply less deep in that first case where it was not
                    // reduced. (The clean-room reports found the first in
                    // Stockfish, Reckless, Viridithas and Ethereal, the second in
                    // Stockfish, Reckless and PlentyChess, and the last in
                    // Stockfish.)
                    if score < best_score + tune::lmr_shallower_margin() {
                        new_depth -= i32::from(reduction > 0 || pv_node && new_depth > 1);
                    } else if reduction > 0
                        && new_depth > reduced
                        && within
                        && score > best_score + tune::deeper_from()
                    {
                        new_depth += 1;
                    }
                    if reduction > 0 && new_depth > reduced {
                        score = -self.negamax(
                            &child,
                            new_depth,
                            ply + 1,
                            -alpha - 1,
                            -alpha,
                            !cut_node,
                        );
                    }
                    // It gains whatever that second search says (as in Stockfish).
                    if depth >= 2 && !self.aborted {
                        let place = piece_and_destination(position, mv);
                        self.update_continuations(place, ply, in_check, tune::reduced_gain());
                    }
                }
                score
            };
            if i > 0 && pv_node && score > alpha && !self.aborted {
                score = -self.negamax(&child, new_depth, ply + 1, -beta, -alpha, false);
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
                        // The node before counts the cutoffs after its moves, but
                        // off the principal variation none by a move that was
                        // searched deeper (as in Stockfish).
                        if pv_node || extension <= 0 {
                            self.cutoffs[ply] += 1;
                        }
                        break;
                    }
                    // What comes after a move that raised alpha is searched
                    // shallower, and counts for less (as in Stockfish).
                    let near = tune::raise_from()..=tune::raise_to();
                    if near.contains(&depth) && score.abs() < tablebase::WIN {
                        depth = (depth - tune::raise_less()).max(1);
                    }
                    // It is the best move for now, and has lost nothing.
                    continue;
                }
            }
            if quiet {
                quiets_tried.push(mv);
            } else if mv.is_capture() {
                captures_tried.push(mv);
            }
        }

        // Without any other move than the one left out the node fails low.
        if best_score == -INFINITY {
            return alpha;
        }
        let best_move = best_move.filter(|_| best_score > original_alpha);
        if let Some(mv) = best_move {
            // The move that failed high gains, and those tried before it lose. So
            // does one that raised alpha on the principal variation, and that
            // none beat (as in Stockfish, Reckless, Viridithas and Stormphrax).
            let named = table_move == Some(mv);
            if !pv_node {
                self.learn_habit(if named {
                    tune::habit_gain()
                } else {
                    -tune::habit_loss()
                });
            }
            let attacked = attacked().by_any;
            if is_quiet(mv) {
                let bonus = history_bonus(depth)
                    + tune::bonus_table() * i32::from(named)
                    + self.led[ply].record * tune::bonus_parent() / 1024;
                self.update_quiet(position, attacked, mv, ply, bonus);
                // The earlier it was tried, the more a move loses (as in
                // Stockfish).
                let most = self.by_depth(tune::history_malus_max(), tune::history_malus_max_deep());
                let mut malus = history_malus(depth, most);
                for &tried in &quiets_tried {
                    self.update_quiet(position, attacked, tried, ply, -malus);
                    malus = malus * tune::malus_each() / 1024;
                }
            } else if mv.is_capture() {
                let bonus = capture_bonus(depth) + tune::capture_bonus_table() * i32::from(named);
                self.update_capture(position, mv, bonus);
            }
            // The captures lose whatever the best move is.
            let malus = capture_malus(depth);
            for &tried in &captures_tried {
                self.update_capture(position, tried, -malus);
            }
            // The move that led here is refuted if it was the first after the
            // table's (as in Stockfish and Reckless).
            if self.led[ply].after_table {
                self.blame_last_move(ply, refuted_malus(depth));
            }
        } else {
            // Where no move beats alpha, the move that led here was a good one
            // (the second clean-room report of M7 found this in Stockfish,
            // Reckless, Viridithas, Hobbes, Halogen, Stormphrax, Integral and
            // Caissa), and where the others alone do not, too (as in
            // Viridithas and Stockfish).
            self.reward_last_move(ply, depth, best_score);
        }

        // A score above beta is a bound, found by a search that looked no
        // further: the shallower that was, the closer to beta the score is
        // taken to lie (the clean-room reports found such blends in Stockfish,
        // Viridithas and PlentyChess, among others).
        if best_score > beta && best_score < tablebase::WIN && beta > -tablebase::WIN {
            best_score = (best_score * depth + beta) / (depth + 1);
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
        // The result corrects the static evaluation of positions that share
        // the pawns, pieces or last moves when it says something about it:
        // out of check, where the best move, if there is one, is quiet or a
        // capture that loses material, without a mate score, and only in the
        // direction its bound allows.
        if let (Some(eval), Some(places)) = (eval_here, places)
            && !restricted
            && best_move.is_none_or(|mv| {
                // A capture that loses material and is still the best move says that
                // the evaluation was wrong, not that something hung (Viridithas,
                // Caissa, Hobbes and Pawnocchio).
                is_quiet(mv) || mv.is_capture() && !see::reaches(position, mv, 0)
            })
            && best_score.abs() < MATE_BOUND
            && match bound {
                Bound::Exact => true,
                Bound::Lower => best_score > eval,
                Bound::Upper => best_score < eval,
            }
        {
            self.update_correction(&places, best_score - eval, depth);
        }
        // The search for a singular extension tells only about the other moves,
        // so the table gets nothing from it. What it has taught the histories
        // and the corrections above stays.
        if excluded.is_some() {
            return best_score;
        }
        // Where no move beats alpha, the node takes over the mark of the principal
        // variation from the one before it (as in Stockfish).
        let handed_on =
            best_move.is_none() && ply.checked_sub(1).is_some_and(|parent| self.marks[parent]);
        let found = Hit {
            best_move,
            score: best_score,
            depth: depth as u8,
            bound,
            eval: network_eval,
            was_pv: was_pv || handed_on || marked,
        };
        self.table.store(key, ply, found);
        best_score
    }

    /// Searches captures and queen promotions until the position is quiet,
    /// or every move when in check, so that the evaluation is taken only in
    /// quiet positions. The side to move may also stand pat on the static
    /// evaluation when not in check, and then looks only at the first two
    /// captures, but for some kinds, and searches those that may lift the
    /// evaluation to alpha and lose at most a little by static exchange
    /// evaluation. In check one answer that holds is enough, but for captures.
    /// Its results go into the transposition table at depth 0, and off the
    /// principal variation any result there that fails high or low saves the
    /// search (CPW, "Transposition Table", section "Quiescence Search").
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
            return self.draw();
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
        let mut plain = None;
        if !in_check {
            if fifty_moves {
                return self.draw();
            }
            let eval = self.network_eval(position, ply, hit);
            network_eval = Some(eval);
            let evaluation = self.corrected(position, eval, self.correction(position, ply));
            plain = Some(evaluation);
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
                // No search of this node has confirmed that score, so it is drawn
                // back towards beta (as in Stockfish, Reckless and PlentyChess).
                if stand_pat < tablebase::WIN && beta > -tablebase::WIN {
                    let kept = tune::qs_pat_share();
                    stand_pat = (stand_pat * kept + beta * (64 - kept)) / 64;
                }
                // No search has found that score, so the table gets the
                // evaluation alone (as in PlentyChess, Obsidian, Stormphrax and
                // Stockfish).
                if hit.is_none() {
                    self.table.store_eval(key, eval, was_pv);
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
            return self.draw();
        }
        let table_move = hit
            .and_then(|hit| hit.best_move)
            .filter(|mv| moves.contains(mv));
        let mut picker = Picker::new(Some(&moves), table_move);
        picker.one_order = true;
        let mut best_move = None;
        let last_move = ply.checked_sub(1).and_then(|before| self.played[before]);
        let last_to = last_move.map(|(_, to)| to);
        // The moves that the order has given so far, skipped ones, too.
        let mut seen = 0;
        // Whether one of those searched is not mated.
        let mut held = false;
        // What the evaluation may come to without winning anything.
        let hope = plain.map(|plain| plain + tune::qs_fut_margin());
        let attacked: OnceCell<Attacked> = OnceCell::new();
        let attacked = || attacked.get_or_init(|| position.attacked(!position.side_to_move()));
        let checks = OnceCell::new();
        let checks = || checks.get_or_init(|| Checks::of(position));
        while let Some((mv, _)) = picker.pick(position, &self.histories.capture, || {
            // The quiet answers to a check come in the order of the main
            // search (as in Stockfish, Reckless, PlentyChess, Viridithas and
            // Stormphrax).
            in_check.then(|| self.quiet_order(position, attacked(), checks(), ply))
        }) {
            // In check, once a move holds, the other quiet ones are not needed
            // (as in Stockfish, Reckless and PlentyChess).
            if in_check && held && is_quiet(mv) {
                picker.skip_quiets();
                continue;
            }
            seen += 1;
            if best_score > -MATE_BOUND && !is_quiet(mv) {
                // A move that takes where the last one went, gives check or
                // promotes has more to it than the evaluation can tell. Of the
                // others only the first two of the order are searched (as in
                // Stockfish).
                let hope = hope.filter(|_| {
                    last_to != Some(mv.to().index())
                        && mv.promotion().is_none()
                        && !checks().given_by(position, mv)
                });
                if hope.is_some() && seen > tune::qs_moves() {
                    continue;
                }
                // It may lose the more the better its history is (Reckless).
                let known = &self.histories.capture[capture_index(position, mv)];
                let known = Score::from(known.load(Ordering::Relaxed));
                let trust = known * tune::qs_trust() / HISTORY_MAX;
                let (bar, without) = quiet_enough(position, mv, hope, alpha, trust);
                if !see::reaches(position, mv, bar) {
                    best_score = best_score.max(without);
                    continue;
                }
            }
            self.table.prefetch(position.likely_key_after(mv));
            let child = self.make(position, mv, ply);
            let score = -self.quiescence(&child, ply + 1, -beta, -alpha);
            self.keys.pop();
            if self.aborted {
                return 0;
            }
            held |= score > -MATE_BOUND;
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
        // A capture's score above beta is drawn half-way back to it (as in
        // Stockfish, Reckless and PlentyChess, each by its own measure).
        if best_move.is_some()
            && best_score >= beta
            && best_score < tablebase::WIN
            && beta > -tablebase::WIN
        {
            let kept = tune::qs_won_share();
            best_score = (best_score * kept + beta * (64 - kept)) / 64;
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

    /// Makes the move `mv` in `position`, the one at `ply`, notes it for what
    /// comes after, and asks for what the position that arises, which it
    /// returns, will soon need from memory. `keys` must lose its last one when
    /// that position is done with.
    #[inline]
    fn make(&mut self, position: &Position, mv: Move, ply: usize) -> Position {
        let mut child = position.clone();
        child.play(mv);
        self.table.prefetch(child.key());
        self.record_change(ply + 1, Change::of(position, mv));
        self.played[ply] = Some(piece_and_destination(position, mv));
        self.kinds[ply] = 2 * usize::from(position.in_check()) + usize::from(mv.is_capture());
        self.keys.push(child.key());
        self.ask_for_errors(&child, ply + 1);
        child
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

    /// The score of a draw on the board: nothing, or a little less or more by
    /// the count of nodes, so that lines that all end in one do not look alike
    /// (Stockfish first, in October 2018; with four such scores Berserk).
    fn draw(&self) -> Score {
        DRAW + ((self.nodes & 3) as Score - 1)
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
    /// the last two moves, and the last and fourth-last move (as in Stockfish,
    /// Reckless and PlentyChess)
    /// (CPW, "Static Evaluation Correction History"; the M4 clean-room report
    /// found keys for the pieces other than pawns, one per colour, and for the
    /// last moves in Weiss, Stockfish, Reckless and Viridithas, and for the
    /// minor pieces in Weiss, Stockfish and Viridithas). Each table learns from
    /// the error left after the correction, so together they settle where it is
    /// right, whatever their weights.
    fn correction(&self, position: &Position, ply: usize) -> Score {
        self.correction_at(&self.error_places(position, ply))
    }

    /// Where the errors of the evaluation of `position` are kept, the position
    /// at `ply`.
    fn error_places(&self, position: &Position, ply: usize) -> ErrorPlaces<'a> {
        let histories: &'a Histories = self.histories;
        let after = |back: usize| {
            self.move_correction_index(ply, back)
                .map(|index| &histories.corrections.moves[index])
        };
        ErrorPlaces {
            by_men: histories.corrections.entries(position),
            after_moves: [after(2), after(4)],
        }
    }

    /// The correction that the errors kept at `places` ask for: see
    /// [`Search::correction`].
    fn correction_at(&self, places: &ErrorPlaces<'_>) -> Score {
        let load = |entry: &AtomicI16| Score::from(entry.load(Ordering::Relaxed));
        let [pawns, white, black, minor] = places.by_men.map(|(entry, sign)| sign * load(entry));
        let [moves, fourth] = places.after_moves.map(|entry| entry.map_or(0, load));
        let sum = tune::correction_pawns() * pawns
            + tune::correction_pieces() * (white + black)
            + tune::correction_minor() * minor
            + tune::correction_moves() * moves
            + tune::correction_fourth() * fourth;
        sum / (64 * CORRECTION_GRAIN)
    }

    /// Asks for the errors of the evaluation of `position`, the one at `ply`,
    /// which will soon be needed (see [`Search::correction`]).
    #[inline]
    fn ask_for_errors(&self, position: &Position, ply: usize) {
        let corrections = &self.histories.corrections;
        for (entry, _) in corrections.entries(position) {
            crate::simd::prefetch(std::ptr::from_ref(entry).cast());
        }
        for index in [2, 4].map(|back| self.move_correction_index(ply, back)) {
            if let Some(entry) = index.and_then(|index| corrections.moves.get(index)) {
                crate::simd::prefetch(std::ptr::from_ref(entry).cast());
            }
        }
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
        let score = self.evaluator.evaluate(
            position,
            ply,
            &self.changes[..],
            &mut self.computed,
            &mut self.threat_list,
        );
        score.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Notes that the position at `ply` arises from the one before it by
    /// `change`, so its accumulator needs updating before it is used.
    fn record_change(&mut self, ply: usize, change: Change) {
        self.changes[ply] = change;
        self.computed[ply] = false;
    }

    /// How many plies deeper a singular move is searched: one, and a second and
    /// a third if the others fall `short` of the bar by enough. How much is
    /// enough goes by the kind of the move and of the node (as in Stockfish): a
    /// quiet move off the principal variation gets all three at once.
    fn singular_plies(
        &self,
        short: Score,
        ply: usize,
        quiet: bool,
        pv_node: bool,
        marked: bool,
    ) -> i32 {
        let (two, three) = match (pv_node, quiet) {
            (true, true) => (tune::se_pv_quiet_two(), tune::se_pv_quiet_three()),
            (true, false) => (tune::se_pv_capture_two(), tune::se_pv_capture_three()),
            (false, true) => (tune::se_quiet_two(), tune::se_quiet_three()),
            (false, false) => (tune::se_capture_two(), tune::se_capture_three()),
        };
        let three = three + tune::se_marked_three() * i32::from(marked);
        // The second comes more easily where the table's move has often turned
        // out best of late, and both do past the depth of the iteration's
        // ordinary lines (as in Stockfish).
        let beyond = i32::from(ply as i32 > self.root_depth);
        let habit = tune::se_habit() * self.habit / HISTORY_MAX;
        let two = two - habit - tune::se_beyond_two() * beyond;
        let three = three - tune::se_beyond_three() * beyond;
        let enough = |bar: Score| short > bar + tune::se_shift();
        1 + i32::from(enough(two)) + i32::from(enough(three))
    }

    /// Takes in whether the table's move turned out best, or a multi-cut said
    /// that others are as good: the nearer the record is to an end, the less a
    /// lesson moves it there.
    fn learn_habit(&mut self, lesson: i32) {
        let lesson = lesson.clamp(-HISTORY_MAX, HISTORY_MAX);
        self.habit += lesson - self.habit * lesson.abs() / HISTORY_MAX;
    }

    /// Whether, deep in a line without captures and moves of pawns, the quiet
    /// move `mv` is made by the piece that made the side's last two moves, with
    /// no null move since: such a line goes to and fro, and no ply more is worth
    /// it (as in Stockfish).
    fn shuffles(&self, position: &Position, mv: Move, ply: usize) -> bool {
        let squares = |back: usize| {
            let (place, _) = self.quiet_played[ply.checked_sub(back)?]?;
            Some((place / 64 % 64, place % 64))
        };
        ply >= tune::shuffle_ply() as usize
            && i32::from(position.halfmove_clock()) >= tune::shuffle_clock()
            && self.keys.len() - self.null_barrier > 5
            && is_quiet(mv)
            && squares(2).is_some_and(|(from, to)| {
                to == mv.from().index() && squares(4).is_some_and(|(_, before)| before == from)
            })
    }

    /// What the distance of the evaluation below alpha adds to the reductions
    /// of quiet moves, in 1/1024 ply (Reckless first, then Stockfish, both in
    /// 2026): in check that of the evaluation two plies before.
    fn gap_term(
        &self,
        eval_here: Option<Score>,
        hit: Option<Hit>,
        alpha: Score,
        ply: usize,
    ) -> i32 {
        eval_here
            .map(|eval| match hit {
                Some(hit) => hit.refine(eval),
                _ => eval,
            })
            .or_else(|| ply.checked_sub(2).and_then(|back| self.evals[back]))
            .map_or(0, |eval| {
                let least = -tune::lmr_gap_least();
                (tune::lmr_gap() * (alpha - eval) / 64).clamp(least, tune::lmr_gap_most())
            })
    }

    /// The last evaluation of the line for the side to move, before `ply`.
    fn last_evaluation(&self, ply: usize) -> Option<Score> {
        (2..=ply).step_by(2).find_map(|back| self.evals[ply - back])
    }

    /// Moves the corrections for `position` at `ply` towards the error that a
    /// search to `depth` found in its corrected static evaluation: `error` is
    /// the search's score minus that evaluation. Each table's entry moves by a
    /// step that grows with the error and the depth, and shrinks as the entry
    /// comes near its end.
    fn update_correction(&self, places: &ErrorPlaces<'_>, error: Score, depth: i32) {
        let limit = tune::correction_limit() * CORRECTION_GRAIN;
        let weight = depth * tune::correction_per_depth() / 64 + 1;
        // One downwards counts for more (as in Stockfish since October 2025).
        let down = if error < 0 { tune::corr_down() } else { 64 };
        let step = error.clamp(-2_000, 2_000) * weight * down / 64;
        let step = step.clamp(-limit / 4, limit / 4);
        // The nearer an entry is to its end, the less it moves there (as in
        // Stockfish, Reckless, PlentyChess, Viridithas and Weiss).
        let learn = |entry: &AtomicI16, step: Score, limit: Score| {
            let before = Score::from(entry.load(Ordering::Relaxed));
            let moved = before + step - before * step.abs() / limit;
            entry.store(moved.clamp(-limit, limit) as i16, Ordering::Relaxed);
        };
        // Each table has a step of its own (as in Stockfish, Pawnocchio and
        // Hobbes).
        let (pieces, minor) = (tune::corr_rate_pieces(), tune::corr_rate_minor());
        for ((entry, sign), rate) in places.by_men.into_iter().zip([64, pieces, pieces, minor]) {
            learn(entry, sign * (step * rate / 64), limit);
        }
        for entry in places.after_moves.into_iter().flatten() {
            learn(entry, step, Score::from(i16::MAX));
        }
    }

    /// Corrects the static evaluation `eval` of a position whose side to move
    /// can repeat an earlier one, if it is worse than the draw that this side
    /// has for certain (the second clean-room report of M7 found this in
    /// Hobbes, Integral and Viridithas).
    fn learn_from_repetition(&self, places: &ErrorPlaces<'_>, eval: Score, depth: i32) {
        if eval < DRAW {
            self.update_correction(places, DRAW - eval, depth);
        }
    }

    /// The move played at `ply`, by its piece, raised by twelve for each step of
    /// its kind (see [`Search::kinds`]), and its destination.
    fn split_played(&self, ply: usize) -> Option<(usize, usize)> {
        self.played[ply].map(|(piece, to)| (piece + 12 * self.kinds[ply], to))
    }

    /// What scores the quiet moves of `position` at `ply`, where the opponent
    /// attacks the squares `attacked` and `checks` says what gives check.
    fn quiet_order(
        &self,
        position: &Position,
        attacked: &Attacked,
        checks: &Checks,
        ply: usize,
    ) -> QuietOrder<'_> {
        let own = QUIET_SCORES * position.side_to_move().index();
        let after = |back: usize| {
            ply.checked_sub(back)
                .and_then(|earlier| self.split_played(earlier))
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
            after_third: after(3),
            after_fourth: after(4),
            after_sixth: after(6),
            attacked: attacked.by_any,
            threats: threats(attacked),
            checks: checks.squares,
            by_root: (ply == 0).then(|| {
                self.histories.by_root[64 * 64 * position.side_to_move().index()..]
                    .first_chunk()
                    .expect("a side's scores end with the table")
            }),
        }
    }

    /// What the histories say of the capture `mv` where they are asked together
    /// (see [`Known::three`]): what it takes, and its own record.
    fn record_of_capture(&self, position: &Position, mv: Move) -> Score {
        let known = &self.histories.capture[capture_index(position, mv)];
        let known = Score::from(known.load(Ordering::Relaxed));
        (taken(position, mv) * tune::record_taken() + known * tune::record_capture()) / 64
    }

    /// What the evaluation may come to with a move that is searched to the depth
    /// `planned`, but for what the move takes: a capture, whose history is
    /// `known_taking`, or a quiet move, which has none. `None` where the horizon
    /// is too far to tell, or without an evaluation.
    fn hope(
        &self,
        planned: i32,
        eval_here: Option<Score>,
        alpha: Score,
        ply: usize,
        known_taking: Option<Score>,
    ) -> Option<Score> {
        let Some(known) = known_taking else {
            let eval = eval_here.filter(|_| planned <= tune::futility_depth())?;
            let above = tune::fut_above() * i32::from(eval > alpha);
            return Some(eval + futility_margin(planned) + above);
        };
        if planned >= tune::cap_fut_depth() {
            return None;
        }
        let eval = eval_here.or_else(|| self.last_evaluation(ply))?;
        let margin = tune::cap_fut_base() + tune::cap_fut_ply() * planned;
        let record = tune::cap_fut_history() * known / HISTORY_MAX;
        Some(eval + margin + record)
    }

    /// What the histories hold for the quiet move `mv` of `position` at `ply`,
    /// where the opponent attacks the squares `attacked`.
    fn known_of(&self, position: &Position, attacked: Bitboard, mv: Move, ply: usize) -> Known {
        let places = quiet_places(position, attacked, mv);
        let (piece, to) = piece_and_destination(position, mv);
        let load = |entry: &AtomicI16| Score::from(entry.load(Ordering::Relaxed));
        let after = |back: usize| {
            ply.checked_sub(back)
                .and_then(|earlier| self.split_played(earlier))
                .map_or(0, |earlier| {
                    load(&self.histories.continuation[continuation_index(earlier, piece, to)])
                })
        };
        Known {
            places,
            main: load(&self.histories.quiet[places.0]),
            pawns: load(&self.histories.pawns[places.1]),
            one: after(1),
            two: after(2),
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
        update_history(
            &self.histories.quiet[quiet],
            bonus * tune::quiet_lesson() / 64,
        );
        let share = if bonus < 0 {
            tune::pawns_malus()
        } else {
            tune::pawns_bonus()
        };
        update_history(&self.histories.pawns[pawns], bonus * share / 64);
        if ply == 0 {
            let place = (position.side_to_move().index() * 64 + mv.from().index()) * 64;
            update_history(&self.histories.by_root[place + mv.to().index()], bonus);
        }
        let place = piece_and_destination(position, mv);
        self.update_continuations(place, ply, position.in_check(), bonus);
    }

    /// Adds `bonus` (a malus if negative) to the history of the capture `mv`.
    fn update_capture(&mut self, position: &Position, mv: Move, bonus: Score) {
        let place = capture_index(position, mv);
        update_history(&self.histories.capture[place], bonus);
    }

    /// Rewards the move that led to the node at `ply`, where no move beat alpha
    /// in a search `depth` plies deep and the score is `score`.
    fn reward_last_move(&mut self, ply: usize, depth: i32, score: Score) {
        let Some(last) = ply.checked_sub(1) else {
            return;
        };
        // A capture, the same at every depth (as in Stockfish; Reckless and
        // Stormphrax reward it, too).
        if let Some(place) = self.capture_played[last] {
            update_history(&self.histories.capture[place], tune::prior_capture_flat());
        }
        let (Some((quiet, pawns)), Some(played)) = (self.quiet_played[last], self.played[last])
        else {
            return;
        };
        // A quiet move gets a share of a cutoff's bonus, in 1/64, by how much of
        // a surprise it is: more the deeper the search; if the side to move did
        // worse than its evaluation, and worse than what the opponent's
        // evaluation had promised (both as in Stockfish, Reckless and
        // Stormphrax); if it was the tenth move of its node or a later one; and
        // the worse its record is (both as in Stockfish).
        let below = self.evals[ply].is_some_and(|eval| score < eval - tune::prior_below_from());
        let short =
            self.evals[last].is_some_and(|before| score < -before - tune::prior_promised_from());
        let record = self.led[ply].record;
        let record = record.clamp(-2 * HISTORY_MAX, 2 * HISTORY_MAX);
        let share = tune::prior_bonus()
            + (tune::prior_by_depth() * depth).min(tune::prior_depth_most())
            + tune::prior_below() * i32::from(below)
            + tune::prior_promised() * i32::from(short)
            + tune::prior_tenth() * i32::from(self.led[ply].number >= 9)
            - record * tune::prior_record() / HISTORY_MAX;
        if share > 0 {
            let bonus = history_bonus(depth).min(tune::prior_bonus_most());
            let bonus = bonus * share.min(tune::prior_most()) / 64;
            let main = bonus * tune::prior_main() / 64 * tune::quiet_lesson() / 64;
            update_history(&self.histories.quiet[quiet], main);
            let by_pawns = bonus * tune::prior_pawns() / 64;
            update_history(&self.histories.pawns[pawns], by_pawns);
            let in_check = self.evals[last].is_none();
            self.update_continuations(played, last, in_check, bonus * tune::prior_after() / 64);
        }
    }

    /// Takes `malus` from the histories after earlier moves of the quiet move
    /// that led to `ply`.
    fn blame_last_move(&mut self, ply: usize, malus: Score) {
        if let Some(last) = ply.checked_sub(1)
            && self.quiet_played[last].is_some()
            && let Some(played) = self.played[last]
        {
            self.update_continuations(played, last, self.evals[last].is_none(), -malus);
        }
    }

    /// Lets the quiet move that led to the node at `ply` learn from how it
    /// changed the evaluation for the side that played it (Stockfish since
    /// December 2020, and many engines).
    fn learn_from_evaluation(&self, ply: usize, unknown: bool) {
        if let Some(last) = ply.checked_sub(1)
            && let (Some(here), Some(before)) = (self.evals[ply], self.evals[last])
            && let Some((quiet, pawns)) = self.quiet_played[last]
        {
            // A move gains a little for having been made at all (as in
            // Stockfish and PlentyChess), and a change for the worse teaches less
            // than one for the better (as in Stockfish, Reckless and PlentyChess).
            let gain = (tune::teach_bias() - here - before)
                .clamp(-tune::teach_floor(), tune::teach_most());
            update_history(&self.histories.quiet[quiet], gain * tune::eval_teach());
            // The history by the pawns' structure learns it, too, from a piece's
            // move to a node that the table does not know (as in Stockfish).
            if unknown && self.played[last].is_some_and(|(piece, _)| piece % 6 != 0) {
                update_history(&self.histories.pawns[pawns], gain * tune::teach_by_pawns());
            }
        }
    }

    /// Adds `bonus` to the continuation histories, after the earlier moves that
    /// count at `ply`, of a move by its piece and destination, played `in_check`
    /// or not.
    fn update_continuations(
        &mut self,
        (piece, to): (usize, usize),
        ply: usize,
        in_check: bool,
        bonus: Score,
    ) {
        let bonus = bonus * tune::continuation_bonus() / 64;
        let bonus = if bonus < 0 {
            bonus * tune::continuation_malus() / 64
        } else {
            bonus
        };
        // Where the side to move is in check, only those after the last two
        // moves learn.
        let reach = if in_check { 2 } else { 6 };
        let mut agreed = 0;
        for (back, share, lift) in [
            (1, 64, tune::cont_lift()),
            (2, tune::cont_second(), 0),
            (3, tune::cont_third(), 0),
            (4, tune::cont_fourth(), 0),
            (5, tune::cont_fifth(), 0),
            (6, tune::cont_sixth(), 0),
        ]
        .into_iter()
        .take(reach)
        {
            let Some(earlier) = ply.checked_sub(back).and_then(|at| self.split_played(at)) else {
                continue;
            };
            let entry = &self.histories.continuation[continuation_index(earlier, piece, to)];
            // Each learns a little more for each of them so far that holds a
            // positive score (as in Stockfish).
            agreed += i32::from(entry.load(Ordering::Relaxed) > 0);
            let bonus = bonus * share / 64 + lift;
            update_history(entry, bonus * (12 + agreed.min(4)) / 16);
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
/// 100 / `lmr_divisor`, the second part larger for a side that is not
/// `improving` (as in Stockfish). It grows slowly with both, so that a late
/// move at a deep node loses a few plies.
fn late_move_reduction(depth: i32, index: usize, improving: bool) -> i32 {
    tune::lmr_base() + by_logarithms(depth, index, improving, tune::lmr_divisor())
}

/// The same for the reduction that the pruning of single moves goes by, which
/// has a base and a divisor of its own.
fn pruning_reduction(depth: i32, index: usize, improving: bool) -> i32 {
    tune::prune_base() + by_logarithms(depth, index, improving, tune::prune_divisor())
}

/// The product of the logarithms of the depth and of the move's number in the
/// order, and a share more for a side that is not improving, in 1/1024 ply.
#[inline]
fn by_logarithms(depth: i32, index: usize, improving: bool, divisor: i32) -> i32 {
    let depth = LN_1024[depth.clamp(1, 63) as usize];
    let number = LN_1024[(index + 1).min(63)];
    // At most 4243 * 4243 * 100 < 2^31.
    let product = (depth * number * 100 / divisor) >> 10;
    product + product * tune::not_improving_share() * i32::from(!improving) / 1024
}

/// Up to this depth of an iteration, settings that go with it stand at their
/// first value (see [`Search::by_depth`]).
const SHALLOW: i32 = 17;

/// What the quiet move that led to a node loses when a search from there finds
/// an answer: less at the last two plies (as in Stockfish).
fn refuted_malus(depth: i32) -> Score {
    tune::history_malus_max() * tune::refuted_by_search() / 64 * depth.min(3) / 3
}

/// By how much deeper a node is searched for what the move that led there has
/// `cost` its own side's evaluation, if it was reduced by `reduced` plies: a ply
/// if nothing, as it deserved a better look, and a ply less if clearly much.
fn hindsight(reduced: i32, cost: Score) -> i32 {
    match cost {
        ..=0 => i32::from(reduced >= tune::hind_deeper_from()),
        _ if cost > tune::hind_shallower() => -i32::from(reduced >= tune::hind_shallower_from()),
        _ => 0,
    }
}

/// How far below alpha the static evaluation must lie, at `depth`, for
/// futility pruning to skip quiet moves: a base plus a margin per ply.
fn futility_margin(depth: i32) -> Score {
    tune::futility_base() + tune::futility_per_depth() * depth
}

/// What a quiet move that gives check may lose at `depth` and escape SEE
/// pruning, as a negative number: a share of what a capture may.
fn see_check_margin(depth: i32) -> Score {
    -tune::see_capture_line() * depth * tune::see_check_share() / 64
}

/// How many moves are searched at `depth` before late-move pruning skips the
/// quiet ones left: a few plus so many times the square of the depth, or a
/// share of that when the side to move is not `improving`.
fn late_move_count(depth: i32, improving: bool) -> usize {
    let count = tune::lmp_base() + depth * depth * tune::lmp_per_depth() / 16;
    let share = if improving {
        64
    } else {
        tune::lmp_not_improving()
    };
    ((count * share + 32) / 64) as usize
}

/// The count of the fifty-move counter, in plies, from which on no score of
/// the table ends a node, and outside quiescence no evaluation: an entry does
/// not say at what count its score was found, and what was won at a low one
/// may be drawn now (the clean-room report of M4 found such a limit in
/// Stockfish, Reckless and Viridithas, for the table).
const TABLE_CUTOFF_MAX_CLOCK: u16 = 90;

/// The number of arrangements (of the pawns, or of a side's other pieces)
/// per side to move that each correction table tells apart.
const CORRECTION_SIZE: usize = 65_536;

/// Corrections are kept in 1/256 of a centipawn, in 16 bits: so the largest
/// one, [`tune::correction_limit`], must be less than 128 centipawns.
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

/// The slot in a correction history that a multiplicative hash of an arrangement
/// gives, its top bits, and by the next bit a sign: an arrangement with a minus keeps
/// its errors there turned round. Two that share a slot then do not always push it
/// the same way (Viridithas; the signed hashes of Weinberger, Dasgupta, Attenberg,
/// Langford and Smola, "Feature Hashing for Large Scale Multitask Learning", 2009).
fn signed_place(hash: u64) -> (usize, Score) {
    let place = hash >> (64 - CORRECTION_SIZE.trailing_zeros());
    let turned = hash >> (63 - CORRECTION_SIZE.trailing_zeros()) & 1 != 0;
    (place as usize, if turned { -1 } else { 1 })
}

/// The slot of `position`'s pawn structure in the correction history, and its
/// sign, by a hash of both sides' pawns: see [`signed_place`].
fn pawn_index(position: &Position) -> (usize, Score) {
    let white = position.pieces(Color::White, PieceKind::Pawn).0;
    let black = position.pieces(Color::Black, PieceKind::Pawn).0;
    let hash = white
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(black.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    signed_place(hash)
}

/// The slot of `owner`'s pieces other than pawns, king included, in its
/// correction history, and its sign, by a hash of their bitboards: see
/// [`signed_place`].
fn nonpawn_index(position: &Position, owner: Color) -> (usize, Score) {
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
    signed_place(hash)
}

/// The slot of both sides' knights and bishops, kings included, in their
/// correction history, and its sign, by a hash of their bitboards: see
/// [`signed_place`].
fn minor_index(position: &Position) -> (usize, Score) {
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
    signed_place(hash)
}

// At the least depth of a singular extension, the search without the table's
// move is not yet a quiescence search, which would not leave it out.
#[cfg(not(feature = "tune"))]
const _: () = assert!((tune::se_min_depth() - 1) * tune::se_depth() >= 64);

/// How much shallower the search after a null move is than a normal one: a few
/// plies, more with the depth, and the more the further the evaluation lies
/// above beta (CPW, "Null Move Pruning", on adaptive reductions; the M4
/// clean-room report found the last term in Stockfish, Reckless, Viridithas,
/// Ethereal and Weiss).
fn null_move_reduction(depth: i32, lead: Score) -> i32 {
    let lead = lead * 1024 / tune::null_move_lead();
    (tune::null_move_base() + tune::null_move_per_depth() * depth + lead) >> 10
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

/// What `mv` takes, as an exchange counts.
fn taken(position: &Position, mv: Move) -> Score {
    if mv.is_capture() {
        see::value(victim(position, mv))
    } else {
        0
    }
}

/// What `mv` gains by a promotion, as an exchange counts.
fn promoted(mv: Move) -> Score {
    mv.promotion()
        .map_or(0, |kind| see::value(kind) - see::value(PieceKind::Pawn))
}

/// What so much in an exchange, where a pawn is 100, is worth to the evaluation:
/// more.
fn worth(won: Score) -> Score {
    won * tune::worth_share() / 64
}

/// What the capture `mv` has to win by exchanges to be searched in quiescence,
/// and what the node's score may count on without it. Where the evaluation
/// tells nothing of the move, that is nothing, and the move may lose a little,
/// the more the higher `trust` in it is. Else `hope`, what the evaluation may
/// come to without it, and all that it wins must lie above `alpha`.
fn quiet_enough(
    position: &Position,
    mv: Move,
    hope: Option<Score>,
    alpha: Score,
    trust: Score,
) -> (Score, Score) {
    let small_loss = -tune::qs_bar_base() - trust;
    let Some(hope) = hope else {
        return (small_loss, -INFINITY);
    };
    let most = hope + worth(taken(position, mv));
    if most <= alpha {
        (NEVER_WON, most)
    } else {
        (in_exchange(alpha - hope).max(small_loss), hope.min(alpha))
    }
}

/// More than any exchange wins.
const NEVER_WON: Score = 100_000;

/// The evaluation's `gap` as an exchange counts: see [`worth`].
fn in_exchange(gap: Score) -> Score {
    gap.clamp(-3_000, 3_000) * 64 / tune::worth_share()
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
/// Integral and Renegade); and it may lose the more the more it takes (as in
/// Stockfish).
fn least_win(position: &Position, capture_history: &[AtomicI16], mv: Move) -> Score {
    let history = capture_history[capture_index(position, mv)].load(Ordering::Relaxed);
    let taken = see::value(victim(position, mv));
    let trust = Score::from(history) * tune::capture_trust() / HISTORY_MAX;
    -trust - taken * tune::taken_trust() / 64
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
    /// The continuation history after the last move, and after the one before.
    after_last: &'a [AtomicI16; CONTINUATIONS],
    after_second: &'a [AtomicI16; CONTINUATIONS],
    /// After the third last, the fourth last (the side's own before the second
    /// last) and the sixth last move (as in Stockfish, Reckless and PlentyChess).
    after_third: &'a [AtomicI16; CONTINUATIONS],
    after_fourth: &'a [AtomicI16; CONTINUATIONS],
    after_sixth: &'a [AtomicI16; CONTINUATIONS],
    /// The squares the opponent attacks.
    attacked: Bitboard,
    threats: Threats,
    /// For each kind of piece, the squares from which it gives check.
    checks: [Bitboard; 6],
    /// At the root, how well its own moves have done.
    by_root: Option<&'a [AtomicI16; 64 * 64]>,
}

/// Whether the quiet move `mv` gives check with the piece that moves, from one
/// of the squares `checks`, and loses no more than a third of a pawn (the
/// eighth clean-room report of M7 found this in Stockfish, Viridithas and
/// Stormphrax). `attacked` are the squares that the opponent attacks.
fn checks_cheaply(
    position: &Position,
    checks: &[Bitboard; 6],
    attacked: Bitboard,
    mv: Move,
) -> bool {
    let piece = position.piece_at(mv.from());
    piece.is_some_and(|piece| checks[piece.kind().index()].contains(mv.to()))
        && mv.promotion().is_none()
        && see::quiet_reaches(position, mv, -tune::check_loss(), attacked)
}

impl QuietOrder<'_> {
    /// The ordering score of the quiet move `mv`: its history, its history
    /// with these pawns, its continuation histories after each of the last four
    /// moves and the last but five, what it does about a threat to its piece,
    /// and more if it gives check and loses little.
    fn score(&self, position: &Position, mv: Move) -> Score {
        let (piece, to) = piece_and_destination(position, mv);
        let continuation = piece * 64 + to;
        let own = quiet_index(Color::White, self.attacked, mv);
        let score = |entry: &AtomicI16| Score::from(entry.load(Ordering::Relaxed));
        let history = tune::order_quiet() * score(&self.history[own])
            + tune::order_pawns() * score(&self.pawns[continuation])
            + tune::order_last() * score(&self.after_last[continuation])
            + tune::order_second() * score(&self.after_second[continuation])
            + tune::order_third() * score(&self.after_third[continuation])
            + tune::order_fourth() * score(&self.after_fourth[continuation])
            + tune::order_sixth() * score(&self.after_sixth[continuation])
            + self.by_root.map_or(0, |table| {
                tune::order_root() * score(&table[mv.from().index() * 64 + mv.to().index()])
            });
        let check = checks_cheaply(position, &self.checks, self.attacked, mv);
        tune::check_order() * i32::from(check)
            + history / 64
            + escape(position, &self.threats, mv) * tune::threat_order_weight() / 64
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
    pawn_index(position).0 % PAWN_STRUCTURES
}

/// What the histories hold for a quiet move: by its squares, and by its piece
/// and destination with these pawns and after the last move and the one before.
#[derive(Clone, Copy)]
struct Known {
    /// Its places in the first two (see [`quiet_places`]).
    places: (usize, usize),
    main: Score,
    pawns: Score,
    one: Score,
    two: Score,
}

impl Known {
    /// The three that the reductions listen to, together: all but the one with
    /// these pawns.
    fn three(&self) -> Score {
        (tune::order_quiet() * self.main
            + tune::order_last() * self.one
            + tune::order_second() * self.two)
            / 64
    }

    /// Those with these pawns and after the last moves, together: they tell most
    /// of whether the move is worth a search at all (as in Stockfish).
    fn lately(&self) -> Score {
        self.one + self.two + self.pawns * tune::prune_own_pawns() / 64
    }

    /// How many plies the record adds to the depth that the pruning plans for
    /// the move, or takes off it.
    fn plies_earned(&self) -> i32 {
        (self.lately() + self.main * tune::prune_own_main() / 64) / tune::prune_own()
    }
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

/// What a capture gains by a cutoff at `depth`.
fn capture_bonus(depth: i32) -> Score {
    (tune::capture_bonus_per_ply() * depth - tune::capture_bonus_offset())
        .clamp(0, tune::capture_bonus_max())
}

/// What a capture that failed before a cutoff at `depth` loses.
fn capture_malus(depth: i32) -> Score {
    (tune::capture_malus_per_ply() * depth - tune::capture_malus_offset())
        .clamp(0, tune::capture_malus_max())
}

/// Adds `bonus` (or a malus, if negative) to a history score, scaled down
/// as the score nears [`HISTORY_MAX`] in the same direction, so that scores
/// stay within it and recent results keep their weight. A larger bonus than
/// that, which a tune can try, counts as much.
fn update_history(entry: &AtomicI16, bonus: Score) {
    let bonus = bonus.clamp(-HISTORY_MAX, HISTORY_MAX);
    let score = Score::from(entry.load(Ordering::Relaxed));
    let updated = score + bonus - score * bonus.abs() / HISTORY_MAX;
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

/// Whether the quiet move `mv` of `position` attacks, from where it goes, a piece
/// of the opponent that is worth more than the one that moves. The square that it
/// leaves still counts as taken: what lies behind that it attacked before, too.
fn attacks_more(position: &Position, mv: Move) -> bool {
    let Some(piece) = position.piece_at(mv.from()) else {
        return false;
    };
    let (us, to) = (piece.color(), mv.to());
    let of = |kind| position.pieces(!us, kind);
    let (rooks, queens) = (of(PieceKind::Rook), of(PieceKind::Queen));
    let minors = of(PieceKind::Knight) | of(PieceKind::Bishop);
    let occupied = position.occupied();
    let attacked = match piece.kind() {
        PieceKind::Pawn => pawn_attacks(us, to) & (minors | rooks | queens),
        PieceKind::Knight => knight_attacks(to) & (rooks | queens),
        PieceKind::Bishop => bishop_attacks(to, occupied) & (rooks | queens),
        PieceKind::Rook => rook_attacks(to, occupied) & queens,
        PieceKind::Queen | PieceKind::King => return false,
    };
    !attacked.is_empty()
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
    LateQuiets,
    End,
}

/// The moves of a node, picked one after the other in the order to search them:
/// the table's move first, then the captures that win enough (see
/// [`least_win`]), by victim and history, then queen promotions, then the quiet
/// moves by their histories, then the other captures, and last the quiet moves
/// with a poor record. Captures and
/// quiet moves are generated and scored only when their turn comes, as many
/// nodes cut off before (CPW, "Move Generation", section "Staged Move
/// Generation").
struct Picker<'a> {
    stage: Stage,
    /// The table's move, if it is one of the moves.
    table_move: Option<Move>,
    /// The moves, where they were generated before.
    known: Option<&'a MoveList>,
    /// The captures and queen promotions among them, where only those were.
    noisy: Option<&'a MoveList>,
    /// The captures and queen promotions.
    captures: Ranking,
    /// The other moves: quiet ones, and promotions to lesser pieces.
    quiets: Ranking,
    /// Quiet moves with a lower score than this come behind the losing
    /// captures (as in Stockfish).
    bar: Option<Score>,
    /// Whether all captures come in one order, whatever their exchange loses.
    one_order: bool,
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
            noisy: None,
            captures: Ranking::new(),
            quiets: Ranking::new(),
            bar: None,
            one_order: false,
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
                None => match self.noisy {
                    Some(noisy) => moves.extend(noisy.iter().copied()),
                    None => position.add_legal_captures(moves),
                },
            }
            self.captures.rank(self.table_move, |mv| {
                capture_score(position, capture_history, mv)
            });
        }
        if self.stage == Stage::Captures {
            while let Some((place, mv, score)) = self.captures.best()
                && score > 0
            {
                if self.one_order {
                    self.captures.keys[place] = TAKEN;
                    return Some((mv, score));
                }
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
            if let Some((place, mv, score)) = self.quiets.best()
                && self.bar.is_none_or(|bar| score >= bar)
            {
                self.quiets.keys[place] = TAKEN;
                return Some((mv, score));
            }
            self.stage = Stage::LosingCaptures;
        }
        if self.stage == Stage::LosingCaptures {
            let best = self.captures.take_best();
            if best.is_some() || self.bar.is_none() {
                return best;
            }
            self.stage = Stage::LateQuiets;
        }
        if self.stage == Stage::End {
            return None;
        }
        self.quiets.take_best()
    }

    /// Leaves out all the quiet moves left. It does nothing before their turn has
    /// come, and where a promotion to a lesser piece than a queen is among them.
    fn skip_quiets(&mut self) {
        if !matches!(self.stage, Stage::Quiets | Stage::LateQuiets) {
            return;
        }
        let promotes = |mv: &Move| mv.promotion().is_some();
        let moves = &self.quiets.moves;
        if moves.iter().fold(false, |any, mv| any | promotes(mv)) {
            let mut left = moves.iter().zip(&self.quiets.keys);
            if left.any(|(mv, &key)| key != TAKEN && promotes(mv)) {
                return;
            }
        }
        self.stage = if self.stage == Stage::Quiets {
            // None comes behind the losing captures either.
            self.bar = None;
            Stage::LosingCaptures
        } else {
            Stage::End
        };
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
    let history = &capture_history[capture_index(position, mv)];
    let history = Score::from(history.load(Ordering::Relaxed));
    CAPTURE_ORDER + 10 * order_value(victim) + history * tune::capture_history_weight() / 1024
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
    fn scores_by_squares_age_and_others_do_not() {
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
        let aged = (6_400 * (64 - tune::main_keep_less()) / 64) as i16;
        assert_eq!(ours(&histories), [aged, 6_400, 6_400, 6_400]);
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
        let quiet = ("n3k3/8/8/8/8/8/5R2/R3K3 b - - 0 1", "e8d8");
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
            while position.by_color(Color::Black).count() > 1
                && !position.legal_moves().is_empty()
                && played < moves
            {
                let best = search(&position.to_fen(), 13).best_move.unwrap();
                position.play(best);
                played += 1;
            }
            // Mate may come before the piece falls.
            let black_to_move = position.side_to_move() == Color::Black;
            let mated = position.in_check() && position.legal_moves().is_empty();
            let queens = position.pieces(Color::White, PieceKind::Queen).count();
            let alone = queens == 1 && position.by_color(Color::Black).count() == 1;
            let won = alone || mated && black_to_move;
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
            let product = by_depth * by_number * 100.0 / f64::from(tune::lmr_divisor());
            let more = f64::from(tune::not_improving_share()) / 1024.0;
            for (improving, share) in [(true, 1.0), (false, 1.0 + more)] {
                let exact = f64::from(tune::lmr_base()) / 1024.0 + product * share;
                let reduction = late_move_reduction(depth, index, improving);
                let reduction = f64::from(reduction) / 1024.0;
                assert!((reduction - exact).abs() < 0.01, "{depth} {index}");
            }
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
            search.update_correction(&search.error_places(&start, 0), left, 15);
        }
        assert_eq!(search.correction(&start, 0), 50);
        // Knights moved out, with the same pawns, share what the pawn table
        // learnt, a part of it; the other side to move has its own.
        let knights_out =
            Position::from_fen("r1bqkbnr/pppppppp/2n5/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 2 2")
                .unwrap();
        let shared = search.correction(&knights_out, 0);
        assert!(0 < shared && shared < 50, "{shared}");
        let black =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(search.correction(&black, 0), 0);
        // Each table's entry comes close to a limit, and no further.
        for _ in 0..200 {
            search.update_correction(&search.error_places(&start, 0), 1_000, 15);
        }
        let weights =
            tune::correction_pawns() + 2 * tune::correction_pieces() + tune::correction_minor();
        let limit = tune::correction_limit() * weights / 64;
        let most = search.correction(&start, 0);
        assert!(limit * 9 / 10 < most && most <= limit + 1, "{most} {limit}");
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
                after_third: after(0),
                after_fourth: after(0),
                after_sixth: after(0),
                attacked: attacked.by_any,
                threats: threats(&attacked),
                by_root: None,
                checks: Checks::of(&position).squares,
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
            // Quiet moves below the bar come behind the losing captures.
            let bar = (rng.below(2) == 0).then_some(0);
            let stage = |mv: Move, score: Score| {
                let least = |mv| least_win(&position, &histories.capture, mv);
                let loses = || mv.is_capture() && !see::reaches(&position, mv, least(mv));
                match is_noisy(mv) {
                    _ if Some(mv) == table_move => 0,
                    true if !loses() => 1,
                    false if bar.is_none_or(|bar| score >= bar) => 2,
                    true => 3,
                    false => 4,
                }
            };
            expected.sort_by_key(|&(mv, score)| (stage(mv, score), -score));
            for known in [None, Some(&moves)] {
                let mut picker = Picker::new(known, table_move);
                picker.bar = bar;
                let mut picked = Vec::new();
                while let Some(next) = picker.pick(&position, &histories.capture, || Some(order()))
                {
                    picked.push(next);
                }
                assert_eq!(picked, expected, "{}", position.to_fen());

                // The same, but skipping the quiet moves after the third pick
                // that is one: then the others come in the same places.
                let mut picker = Picker::new(known, table_move);
                picker.bar = bar;
                let mut expected = expected.clone();
                let (mut quiets, mut place) = (0, 0);
                while let Some(next) = picker.pick(&position, &histories.capture, || Some(order()))
                {
                    assert_eq!(next, expected[place], "{}", position.to_fen());
                    place += 1;
                    quiets += i32::from(is_quiet(next.0));
                    if quiets >= 3 && is_quiet(next.0) {
                        picker.skip_quiets();
                        // All are left out, unless a promotion to a lesser piece
                        // than a queen is among them.
                        let (other, left): (Vec<_>, Vec<_>) =
                            expected[place..].iter().partition(|(mv, _)| is_noisy(*mv));
                        if left.iter().all(|(mv, _)| is_quiet(*mv)) {
                            skipped += left.len();
                            expected.truncate(place);
                            expected.extend(other);
                        }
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
