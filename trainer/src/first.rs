// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The first layer on an NVIDIA card, in kernels of the trainer's own
//! (`first.cu`), with `--own-kernels`.
//!
//! bullet makes a network of general operations. For this layer they take
//! two thirds of a training step: every unit of every position gathers the
//! weights of the position's inputs, some fifty, and sends its gradient back
//! to each of them by an atomic addition. The kernels here give the same
//! numbers up to the rounding of sums, and in a fraction of the time, as they
//! use what is known of this layer:
//!
//! - *Its weights are whole numbers*, as the training sees them as the engine
//!   has them (`--rounded`). Two of the piece squares' and four of the
//!   threats' fit into a word and are added at once.
//! - *Most of the gradient is zero*: a unit has one only where it lies
//!   between 0 and 1 and its counterpart above 0, some tenth of them in a
//!   trained network. These are packed together first.
//! - *Positions have inputs in common.* The lists of the positions' inputs are
//!   turned into lists of the inputs' positions, so that a few threads can
//!   add up in memory of their own what an input's weights get, and write it
//!   once, as PyTorch's `coalesce` sums the values that a sparse tensor has
//!   for the same place. (tatara, a trainer for shogi, turns its lists round
//!   in the same way and adds up its weights as whole numbers, too;
//!   nnue-pytorch and rustduck sum over groups of positions.)
//!
//! bullet compiles and launches whatever kernels stand in its graph, so the
//! layer is one operation there, with a gradient of its own. A model graph
//! can only be built with bullet's own operations as far as its nodes go;
//! therefore an input stands in for the layer ([`products`]) until the graph
//! is complete, and then the operation takes its place ([`put_in`]).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    rc::Rc,
};

use bullet_compiler::{
    ir::NodeId,
    model::{Layout, MType, ModelBuilder, ModelIR, ModelNode, ModelOperation, Shape},
    tensor::{
        DType, IRTrace, TNode, TType, TensorIR,
        operation::autograd::{CustomAutograd, CustomAutogradOp},
    },
};
use bullet_gpu::{kernel::KernelSrc, runtime::Dim3};

use crate::netfile::QA;

/// The name of the input that stands for the layer while the graph is built.
const PRODUCTS: &str = "the first layer's products";

/// What the layer reads, by name: the piece squares' weights, each column's
/// own and what the king buckets share, the threats', the bias; then the
/// lists of both sides' inputs, the piece squares' first.
const INPUTS: [&str; 8] = [
    "l0w",
    "l0f",
    "l0t",
    "l0b",
    "stm",
    "nstm",
    "stm_threats",
    "nstm_threats",
];

/// The columns that the king buckets' weights have in common.
const SHARED: usize = 768;

/// The largest number of a threat's weight, in steps of 1 / (2 * QA), with
/// room for one more that rounding may bring.
pub const MOST_THREAT: usize = 126;

/// The products of the pairs of both sides' hidden units, `units` in all, as
/// the stacks read them; [`put_in`] must follow when the graph is complete.
pub fn products<'a>(builder: &'a ModelBuilder, units: usize) -> ModelNode<'a> {
    builder.new_dense_input(PRODUCTS, Shape::new(units, 1))
}

/// Puts the layer where [`products`] stands in the graph of `builder`.
pub fn put_in(builder: &ModelBuilder) {
    let old = builder.inner();
    let mut new = ModelIR::default();
    let mut named = BTreeMap::new();
    for operation in old.inner().operations() {
        let node = operation.outputs()[0];
        let kind = old.node(node).ty();
        let shape = kind.shape();
        let made = if let Some((name, start)) = old.weights().get(&node) {
            named.insert(name.as_str(), (node, kind));
            new.add_weight(name, shape.rows(), shape.cols(), start.clone())
        } else if let Some(name) = old.inputs().get(&node) {
            if name == PRODUCTS {
                let inputs = INPUTS.map(|name| named[name]);
                let layer = Layer {
                    inputs: inputs.map(|(_, kind)| kind),
                    output: kind,
                };
                new.add_op(inputs.map(|(node, _)| node), layer)
                    .expect("the layer's inputs come before it")
            } else {
                named.insert(name.as_str(), (node, kind));
                let batched = kind.is_batched();
                new.add_input(name, batched, shape.rows(), shape.cols(), kind.layout())
            }
        } else {
            new.add_op(operation.inputs(), Again(Rc::clone(&operation.data().0)))
                .expect("the operation stood in the graph before")
        };
        // The nodes that the caller holds go on naming the same things.
        assert_eq!(made, node, "the graph numbers its nodes in order");
    }
    *builder.ir() = new;
}

/// An operation of a graph, for its copy.
#[derive(Debug)]
struct Again(Rc<dyn ModelOperation>);

impl ModelOperation for Again {
    fn opname(&self) -> String {
        self.0.opname()
    }

    fn inputs(&self) -> Vec<MType> {
        self.0.inputs()
    }

    fn output(&self) -> MType {
        self.0.output()
    }

    fn lower(
        &self,
        batch: usize,
        graph: &mut TensorIR,
        inputs: Vec<NodeId>,
    ) -> Result<NodeId, IRTrace> {
        self.0.lower(batch, graph, inputs)
    }
}

/// The layer as an operation of the model: from [`INPUTS`] to the products.
#[derive(Debug)]
struct Layer {
    inputs: [MType; 8],
    output: MType,
}

impl ModelOperation for Layer {
    fn opname(&self) -> String {
        "first_layer".into()
    }

    fn inputs(&self) -> Vec<MType> {
        self.inputs.to_vec()
    }

    fn output(&self) -> MType {
        self.output
    }

    fn lower(
        &self,
        batch: usize,
        graph: &mut TensorIR,
        inputs: Vec<NodeId>,
    ) -> Result<NodeId, IRTrace> {
        let columns = |input: usize| self.inputs[input].shape().cols();
        let room = |input: usize| match self.inputs[input].layout() {
            Layout::Sparse(room) => room,
            Layout::Dense(_) => unreachable!("the lists are sparse inputs"),
        };
        let sizes = Sizes {
            batch,
            units: self.output.shape().rows(),
            squares: columns(0),
            threats: columns(2),
            square_room: room(4),
            threat_room: room(6),
        };
        // The backward pass needs what the forward pass has clipped, and an
        // operation's gradient sees its inputs only. So the layer is two: one
        // does the forward pass, and the other, which passes the products on,
        // has the gradient of both.
        let forward = graph.add_op(&inputs, CustomAutogradOp::new(Forward(sizes)))?;
        let inputs = [forward, inputs].concat();
        let backward = graph.add_op(inputs, CustomAutogradOp::new(Backward(sizes)))?;
        Ok(backward[0])
    }
}

/// The sizes of a layer and a batch.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    /// The positions.
    batch: usize,
    /// The hidden units a side.
    units: usize,
    /// The columns of the piece squares, and of the threats.
    squares: usize,
    threats: usize,
    /// The room of a position's list of either.
    square_room: usize,
    threat_room: usize,
}

/// How many parts a batch comes in when the sums are made: so many that the
/// card's processors all have work, and so few that each finds columns again
/// that it has read.
const PARTS: usize = 8;
/// How many listed rows a warp adds up at a time.
const SHARE: usize = 256;
/// Up to how many rows of a column are added to its gradient one by one.
const FEW: usize = 4;

impl Sizes {
    /// The rows: both sides of all positions.
    fn rows(&self) -> usize {
        2 * self.batch
    }

    /// The warps of a block that adds up, each with room for a row's sums in
    /// the 48 KiB that a block may share.
    fn warps(&self) -> usize {
        (8 * 1024 / self.units).clamp(1, 8)
    }

    /// The columns of all lists, with the bias, which is a column that every
    /// row has, and one more, in whole blocks of 256.
    fn columns(&self) -> usize {
        (self.squares + self.threats + 2).next_multiple_of(256)
    }

    /// How many entries the lists have at most, the bias's with them.
    fn entries(&self) -> usize {
        self.rows() * (self.square_room + self.threat_room + 1)
    }

    /// The types of [`INPUTS`] for a batch.
    fn inputs(&self) -> Vec<TType> {
        let weights = [self.squares, SHARED, self.threats, 1];
        let rooms = [self.square_room, self.threat_room];
        let weights = weights.map(|columns| numbers(columns * self.units));
        let lists = rooms.map(|room| [words(self.batch * room); 2]);
        [&weights[..], &lists.concat()].concat()
    }

    /// The kernel `name` of `first.cu`, in so many blocks of so many threads.
    /// The outputs that `sums` names start at zero.
    fn kernel(
        &self,
        name: &str,
        inputs: &[TType],
        outputs: &[TType],
        sums: &[usize],
        blocks: usize,
        threads: usize,
    ) -> Result<KernelSrc, IRTrace> {
        let unit_bits = (self.units - 1).ilog2() + 1;
        let sizes = [
            ("BATCH", self.batch),
            ("UNITS", self.units),
            ("HALF", self.units / 2),
            ("SQUARES", self.squares),
            ("THREATS", self.threats),
            ("SHARED", SHARED),
            ("SQUARE_ROOM", self.square_room),
            ("THREAT_ROOM", self.threat_room),
            ("QA", QA as usize),
            ("PART", self.batch.div_ceil(PARTS)),
            ("UNIT_BITS", unit_bits as usize),
            ("BIAS", self.squares + self.threats),
            ("COLUMNS", self.columns()),
            ("SHARE", SHARE),
            ("FEW", FEW),
            ("WARPS", self.warps()),
        ];
        let mut source = String::new();
        for (size, value) in sizes {
            writeln!(source, "#define {size} {value}").expect("a string takes what is written");
        }
        source.push_str(include_str!("first.cu"));
        let blocks = u32::try_from(blocks).map_err(|_| format!("{name}: {blocks} blocks"))?;
        let threads = u32::try_from(threads).map_err(|_| format!("{name}: {threads} threads"))?;
        let arguments = (0..inputs.len())
            .map(|input| (input, true))
            .chain((0..outputs.len()).map(|output| (output, false)));
        // SAFETY: the kernels of `first.cu` read and write within buffers of
        // the types given here and in `Forward` and `Backward`, as they are
        // made for the sizes above, as long as every column in a list is one
        // of the weights'; `threat_batches` writes such lists.
        #[allow(unsafe_code)]
        let kernel = unsafe {
            KernelSrc::new(
                inputs.to_vec(),
                outputs.to_vec(),
                name.into(),
                source,
                arguments.collect(),
                sums.iter().copied().collect::<BTreeSet<_>>(),
                Dim3 {
                    x: blocks,
                    y: 1,
                    z: 1,
                },
                threads,
                0,
            )
        };
        Ok(kernel)
    }
}

/// So many floats.
fn numbers(count: usize) -> TType {
    TType::new(count, DType::F32)
}

/// So many whole numbers of 32 bits.
fn words(count: usize) -> TType {
    TType::new(count, DType::I32)
}

/// The forward pass: the products, and the clipped units of each pair.
#[derive(Debug)]
struct Forward(Sizes);

impl CustomAutograd for Forward {
    fn opname(&self) -> String {
        "first-layer.forward".into()
    }

    fn inputs(&self) -> Vec<TType> {
        self.0.inputs()
    }

    fn forward<'a>(&self, inputs: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        let sizes = &self.0;
        let [squares, shared, threats, bias, ref lists @ ..] = inputs[..] else {
            return Err("the first layer's inputs".into());
        };
        let builder = squares.builder();
        let half = sizes.units / 2;
        let pairs = words(sizes.squares * half);
        let round = sizes.kernel(
            "round_squares",
            &[squares.ty(), shared.ty()],
            &[pairs],
            &[],
            pairs.size().get().div_ceil(256),
            256,
        )?;
        let rounded = builder.add_op([squares, shared], round)?[0];
        let bytes = words(sizes.threats * half / 2);
        let round = sizes.kernel(
            "round_threats",
            &[threats.ty()],
            &[bytes],
            &[],
            bytes.size().get().div_ceil(256),
            256,
        )?;
        let threats = builder.add_op([threats], round)?[0];
        let inputs = [lists, &[rounded, threats, bias]].concat();
        let kinds: Vec<_> = inputs.iter().map(TNode::ty).collect();
        let pairs = sizes.rows() * half;
        let sum = sizes.kernel(
            "sum_up",
            &kinds,
            &[numbers(pairs), words(pairs)],
            &[],
            half / 32 * 2 * PARTS,
            1024,
        )?;
        builder.add_op(inputs, sum)
    }

    fn backward<'a>(
        &self,
        inputs: Vec<TNode<'a>>,
        _: Vec<TNode<'a>>,
    ) -> Result<Vec<TNode<'a>>, IRTrace> {
        // All of it comes from `Backward`.
        Ok(inputs.into_iter().map(TNode::zeros_like).collect())
    }

    fn equals(&self, _: &CustomAutogradOp) -> bool {
        false
    }
}

/// The products passed on, with the gradient of the whole layer: its inputs
/// are what [`Forward`] gives and reads.
#[derive(Debug)]
struct Backward(Sizes);

impl CustomAutograd for Backward {
    fn opname(&self) -> String {
        "first-layer.backward".into()
    }

    fn inputs(&self) -> Vec<TType> {
        let pairs = self.0.batch * self.0.units;
        [vec![numbers(pairs), words(pairs)], self.0.inputs()].concat()
    }

    fn forward<'a>(&self, inputs: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        Ok(vec![inputs[0].copy()?])
    }

    fn backward<'a>(
        &self,
        inputs: Vec<TNode<'a>>,
        gradients: Vec<TNode<'a>>,
    ) -> Result<Vec<TNode<'a>>, IRTrace> {
        let sizes = &self.0;
        let (&[products, clipped, squares, _, threats, bias, ref lists @ ..], &[gradient]) =
            (&inputs[..], &gradients[..])
        else {
            return Err("the first layer's gradient".into());
        };
        let builder = gradient.builder();
        let kinds = |nodes: &[TNode]| nodes.iter().map(TNode::ty).collect::<Vec<_>>();

        let rows = sizes.rows();
        let pack = sizes.kernel(
            "pack",
            &[gradient.ty(), clipped.ty()],
            &[words(rows * sizes.units), words(rows)],
            &[],
            rows.div_ceil(8),
            256,
        )?;
        let packed = builder.add_op([gradient, clipped], pack)?;

        let columns = words(sizes.columns());
        let blocks = sizes.columns() / 256;
        let threads = 4 * sizes.batch;
        let count = sizes.kernel(
            "count_rows",
            &kinds(lists),
            &[columns],
            &[0],
            threads.div_ceil(256),
            256,
        )?;
        let counts = builder.add_op(lists, count)?;
        let begin = sizes.kernel(
            "begin_in_block",
            &[columns],
            &[columns, words(blocks)],
            &[],
            blocks,
            256,
        )?;
        let in_block = builder.add_op(counts, begin)?;
        let begin = sizes.kernel(
            "begin_blocks",
            &[words(blocks)],
            &[words(blocks)],
            &[],
            1,
            1024,
        )?;
        let of_blocks = builder.add_op([in_block[1]], begin)?[0];
        let begin = sizes.kernel(
            "begin_columns",
            &[columns, words(blocks)],
            &[columns],
            &[],
            blocks,
            256,
        )?;
        let begins = builder.add_op([in_block[0], of_blocks], begin)?[0];
        let read = [lists, &[begins]].concat();
        let list = sizes.kernel(
            "list_rows",
            &kinds(&read),
            &[columns, words(sizes.entries())],
            &[0],
            threads.div_ceil(256),
            256,
        )?;
        let listed = builder.add_op(read, list)?[1];

        let read = [begins, listed, packed[1], packed[0]];
        let warps = sizes.warps();
        let add = sizes.kernel(
            "add_up",
            &kinds(&read),
            &[squares.ty(), threats.ty(), bias.ty()],
            &[0, 1, 2],
            sizes.entries().div_ceil(SHARE).div_ceil(warps),
            32 * warps,
        )?;
        let [squares, threats, bias] = builder.add_op(read, add)?[..] else {
            return Err("three gradients".into());
        };
        // Every bucket's column has the shared part of its kind once.
        let buckets = [sizes.squares / SHARED, SHARED * sizes.units];
        let shared = squares.reduce_sum(buckets, 0)?;
        let nothing = |node: &TNode<'a>| node.zeros_like();
        let mut all = vec![nothing(&products), nothing(&clipped)];
        all.extend([squares, shared, threats, bias]);
        all.extend(lists.iter().map(nothing));
        Ok(all)
    }

    fn equals(&self, _: &CustomAutogradOp) -> bool {
        false
    }
}

/// These run where the kernels do: `cargo test --release --features cuda`.
#[cfg(all(test, feature = "cuda"))]
mod tests {
    use bullet_compiler::tensor::TValue;
    use bullet_gpu::{buffer::Buffer, function::Function, runtime::Device};
    use bullet_lib::nn::ExecutionContext;
    use bullet_trainer::model::{ModelDefinition, ModelFunctionDefinition};
    use ferrook_core::rng::SplitMix64;

    use super::*;
    use crate::{Hidden, THREAT_LISTS, parse};

    const SQUARE_ROOM: usize = 32;

    /// A network's first layer and a batch of invented positions.
    struct Case {
        units: usize,
        batch: usize,
        buckets: &'static str,
    }

    /// Numbers by name.
    type Named = BTreeMap<String, TValue>;

    impl Case {
        /// The graph: the products, each times a number of its own, added up.
        /// The first layer is bullet's or `own`.
        fn definition(&self, own: bool) -> ModelDefinition {
            let line = format!(
                "--id x --out x --data x --outputs 8 --stacks 16x32 --threats --threat-clip 63 --rounded --own-kernels --hidden {} --buckets {}",
                self.units, self.buckets
            );
            let words: Vec<String> = line.split(' ').map(String::from).collect();
            let options = parse(&words).expect("a network that the kernels know");
            let builder = ModelBuilder::default();
            let columns = Shape::new(768 * options.layout.buckets, 1);
            let lists =
                ["stm", "nstm"].map(|name| builder.new_sparse_input(name, columns, SQUARE_ROOM));
            let layer = Hidden::new(&builder, &options);
            let made = if own {
                products(&builder, self.units)
            } else {
                layer
                    .pairwise(0, lists[0])
                    .concat(layer.pairwise(1, lists[1]))
            };
            let factors = builder.new_dense_input("factors", Shape::new(self.units, 1));
            let loss = (made * factors).reduce_sum_rows().reduce_sum_batch();
            if own {
                put_in(&builder);
            }
            let graph = builder.inner();
            ModelDefinition::new(graph, Some(loss.node()), [(made.node(), "products".into())])
        }

        /// Weights and lists such as training meets: columns that many
        /// positions have and columns that none has, lists that are empty or
        /// full, and numbers behind a list's end that mean nothing.
        fn values(&self, definition: &ModelDefinition, seed: u64) -> Named {
            let mut random = SplitMix64::new(seed);
            let mut draw = move || random.next_u64() as f64 / 2f64.powi(64);
            let mut values = Named::new();
            for (node, (name, _)) in definition.ir().weights() {
                let bound = match name.as_str() {
                    "l0t" => 63.0 / 255.0,
                    "l0b" => 0.5,
                    _ => 0.25,
                };
                let size = definition.ir().node(*node).ty().single_size();
                let weights = (0..size).map(|_| ((2.0 * draw() - 1.0).powi(3) * bound) as f32);
                values.insert(name.clone(), TValue::F32(weights.collect()));
            }
            for (node, name) in definition.ir().inputs() {
                let kind = definition.ir().node(*node).ty();
                let Layout::Sparse(room) = kind.layout() else {
                    let numbers = (0..self.batch * self.units).map(|_| draw() as f32 - 0.5);
                    values.insert(name.clone(), TValue::F32(numbers.collect()));
                    continue;
                };
                let columns = kind.shape().rows() as f64;
                let mut all = Vec::with_capacity(self.batch * room);
                for _ in 0..self.batch {
                    let count = ((draw() * 1.2 - 0.1).clamp(0.0, 1.0) * room as f64) as usize;
                    let mut list: Vec<i32> = (0..room)
                        .map(|_| (draw().powi(6) * columns) as i32)
                        .collect();
                    if count < room {
                        list[count] = -1;
                    }
                    all.extend(list);
                }
                values.insert(name.clone(), TValue::I32(all));
            }
            values
        }
    }

    /// Runs a compiled graph: `given` are the numbers it reads, by its nodes,
    /// and `wanted` those that it should give back.
    fn run(
        graph: &ModelFunctionDefinition,
        given: Vec<(NodeId, &TValue)>,
        wanted: Vec<(String, NodeId)>,
    ) -> BTreeMap<String, Vec<f32>> {
        let device = Device::<ExecutionContext>::new(0).expect("a card");
        let mut function = Function::new(device.clone(), graph.ir().clone()).expect("kernels");
        function.prealloc().expect("memory");
        let mut buffers = BTreeMap::new();
        for (node, value) in given {
            buffers.insert(node, Buffer::from_host(&device, value).expect("memory"));
        }
        for (_, node) in &wanted {
            let kind = graph
                .ir()
                .get_node(*node)
                .expect("a node of the graph")
                .ty();
            let buffer = Buffer::zeroed(&device, kind.dtype(), kind.size().get());
            buffers.insert(*node, buffer.expect("memory"));
        }
        let stream = device.new_stream().expect("a stream");
        let done = function.execute(stream, &buffers).expect("a run");
        done.value().expect("a finished run");
        let read = |node| match buffers[node].to_host() {
            Ok(TValue::F32(numbers)) => numbers,
            _ => panic!("floats"),
        };
        wanted
            .iter()
            .map(|(name, node)| (name.clone(), read(node)))
            .collect()
    }

    /// The products, the loss and the weights' gradients that the graph gives.
    fn outcome(
        case: &Case,
        definition: &ModelDefinition,
        values: &Named,
    ) -> BTreeMap<String, Vec<f32>> {
        let named = || {
            let weights = definition.ir().weights().iter();
            let weights = weights.map(|(node, (name, _))| (*node, name));
            weights.chain(
                definition
                    .ir()
                    .inputs()
                    .iter()
                    .map(|(node, name)| (*node, name)),
            )
        };
        let graph = definition
            .lower_forward(case.batch)
            .expect("a forward pass");
        let given = |graph: &ModelFunctionDefinition| {
            let map = graph.map().clone();
            named()
                .map(|(node, name)| (map[&node], &values[name]))
                .collect::<Vec<_>>()
        };
        let products = graph.map()[&definition.outputs()[0].0];
        let mut all = run(&graph, given(&graph), vec![("products".into(), products)]);
        let (graph, gradients, _) = definition
            .lower_backward(&BTreeSet::new(), case.batch, false, false)
            .expect("a backward pass");
        let loss = graph.map()[&definition.loss().expect("a loss")];
        let mut wanted = vec![("loss".into(), loss)];
        for (node, (name, _)) in definition.ir().weights() {
            wanted.push((name.clone(), gradients[node]));
        }
        all.extend(run(&graph, given(&graph), wanted));
        all
    }

    /// What the layer is, written out one number after the other: the
    /// products and the gradients by name.
    fn by_hand(case: &Case, values: &Named) -> BTreeMap<String, Vec<f64>> {
        let floats = |name: &str| match &values[name] {
            TValue::F32(numbers) => numbers,
            _ => panic!("{name} are floats"),
        };
        let lists = |name: &str| match &values[name] {
            TValue::I32(columns) => columns,
            _ => panic!("{name} are columns"),
        };
        let (units, half) = (case.units, case.units / 2);
        let (own, shared) = (floats("l0w"), floats("l0f"));
        let as_stored = |weight: f32, steps: f32| (weight * steps).round() as i32;
        let squares: Vec<i32> = (0..own.len())
            .map(|at| as_stored(own[at] + shared[at % shared.len()], 255.0))
            .collect();
        let threats: Vec<i32> = floats("l0t").iter().map(|&w| as_stored(w, 510.0)).collect();
        let bias: Vec<i32> = floats("l0b").iter().map(|&w| as_stored(w, 255.0)).collect();
        let named = ["l0w", "l0f", "l0t", "l0b"].map(String::from);
        let mut all: BTreeMap<_, _> = named
            .into_iter()
            .map(|name| (name.clone(), vec![0.0; floats(&name).len()]))
            .collect();
        let mut products = Vec::new();
        let mut loss = 0.0;
        for row in 0..2 * case.batch {
            let (position, side) = (row / 2, row % 2);
            let columns = |name: &str| {
                let list = lists(name);
                let room = list.len() / case.batch;
                let list = &list[position * room..][..room];
                let used = list.iter().take_while(|column| **column >= 0);
                used.map(|&column| column as usize).collect::<Vec<_>>()
            };
            let near = columns(["stm", "nstm"][side]);
            let far = columns(THREAT_LISTS[side]);
            let sum = |unit: usize| {
                let squares: i32 = near.iter().map(|at| squares[at * units + unit]).sum();
                let threats: i32 = far.iter().map(|at| threats[at * units + unit]).sum();
                (2 * (squares + bias[unit]) + threats).clamp(0, 510)
            };
            for k in 0..half {
                let two = [sum(k), sum(k + half)];
                let product = f64::from((two[0] * two[1] + 512) >> 10) * 256.0 / 65025.0;
                let factor = f64::from(floats("factors")[row * half + k]);
                products.push(product);
                loss += product * factor;
                for (unit, value, other) in [(k, two[0], two[1]), (k + half, two[1], two[0])] {
                    if value == 0 || value == 510 {
                        continue;
                    }
                    let gradient = factor * f64::from(other) / 510.0;
                    let mut add = |name: &str, column: usize| {
                        all.get_mut(name).expect("a gradient")[column * units + unit] += gradient;
                    };
                    for &column in &near {
                        add("l0w", column);
                        add("l0f", column % SHARED);
                    }
                    far.iter().for_each(|&column| add("l0t", column));
                    add("l0b", 0);
                }
            }
        }
        all.insert("products".into(), products);
        all.insert("loss".into(), vec![loss]);
        all
    }

    fn compare(case: &Case, seed: u64) {
        let (own, plain) = (case.definition(true), case.definition(false));
        let values = case.values(&own, seed);
        let exact = by_hand(case, &values);
        let (ours, theirs) = (outcome(case, &own, &values), outcome(case, &plain, &values));
        assert_eq!([ours.len(), theirs.len()], [exact.len(); 2]);
        for (name, exact) in &exact {
            let largest = exact.iter().fold(0.0f64, |most, n| most.max(n.abs()));
            let nonzero = exact.iter().filter(|number| **number != 0.0).count();
            let apart = |numbers: &[f32]| {
                assert_eq!(numbers.len(), exact.len(), "{name}");
                let apart = numbers.iter().zip(exact).map(|(a, b)| f64::from(*a) - b);
                apart.map(f64::abs).fold(0.0, f64::max) / largest
            };
            let (ours, theirs) = (apart(&ours[name]), apart(&theirs[name]));
            println!(
                "{name}: {} numbers, {nonzero} not zero, up to {largest:.4}; apart by {ours:.1e} of that, bullet's by {theirs:.1e}",
                exact.len()
            );
            assert!(largest > 0.0, "{name} is all zero");
            assert!(ours < 1e-3, "{name}");
            // bullet adds up fractions, so a unit that lies exactly at 0 or 1
            // may come out a little inside, with a gradient, or a product halfway
            // between two steps on the other side.
            assert!(theirs < 0.3, "{name}");
        }
    }

    #[test]
    fn gives_what_bullet_gives() {
        assert_eq!(THREAT_LISTS, [INPUTS[6], INPUTS[7]]);
        for (units, batch, buckets) in [(128, 1000, "kb4"), (64, 1, "kb4"), (320, 2048, "kb32h")] {
            println!("{units} units, {batch} positions, {buckets}");
            let case = Case {
                units,
                batch,
                buckets,
            };
            for seed in 1..=2 {
                compare(&case, seed);
            }
        }
    }

    /// The same at the size of a real training, which needs some 7 GB of the
    /// card's memory: `-- --ignored`.
    #[test]
    #[ignore = "needs much memory"]
    fn gives_what_bullet_gives_at_full_size() {
        let case = Case {
            units: 1024,
            batch: 65536,
            buckets: "kb32h",
        };
        compare(&case, 3);
    }
}
