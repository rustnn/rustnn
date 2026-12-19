//! The MIGraphX backend end to end, on a machine with MIGraphX and a ROCm GPU. Every test
//! returns early where the library or the GPU is missing.

#![cfg(feature = "migraphx-runtime")]

use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors, MLOperand,
    MLOperandDescriptor, MLPowerPreference, MLTensor, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::RustNNOptions;
use rustnn::operator_enums::MLOperandDataType;

const F32: MLOperandDataType = MLOperandDataType::Float32;

fn context() -> Option<MLContext<'static>> {
    context_with(RustNNOptions::default())
}

fn context_with(options: RustNNOptions) -> Option<MLContext<'static>> {
    let context = MLContext::create(
        &MLContextOptions::new(MLPowerPreference::Default, true)
            .with_rustnn_backend_hint(Backend::Migraphx)
            .with_rustnn_options(options),
    );
    match context {
        Ok(context) => {
            assert_eq!(context.rustnn_backend(), Backend::Migraphx);
            Some(context)
        }
        Err(rustnn::error::Error::NoBackendAvailableForBackendHint { .. }) => None,
        Err(error) => panic!("{error}"),
    }
}

fn tensor(context: &mut MLContext<'_>, shape: &[u64], values: &[f32]) -> MLTensor {
    let tensor = context
        .create_tensor(
            &MLTensorDescriptor::new(F32, shape.to_vec())
                .to_readable()
                .to_writable(),
        )
        .unwrap();
    if !values.is_empty() {
        context.write_tensor(&tensor, values).unwrap();
    }
    tensor
}

fn read(context: &mut MLContext<'_>, tensor: &MLTensor, count: usize) -> Vec<f32> {
    let mut values = vec![0f32; count];
    context.read_tensor(tensor, &mut values).unwrap();
    values
}

fn constant(builder: &mut MLGraphBuilder<'_, '_>, shape: &[u64], values: &[f32]) -> MLOperand {
    builder
        .constant_from_slice(&MLOperandDescriptor::new(F32, shape.to_vec()), values)
        .unwrap()
}

#[test]
fn a_scalar_constant_broadcasts() {
    let Some(mut context) = context() else { return };
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let x = builder
        .input("x", &MLOperandDescriptor::new(F32, vec![1, 3]))
        .unwrap();
    let half = constant(&mut builder, &[], &[0.5]);
    let y = builder.add(x, half).unwrap();
    let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();

    let input = tensor(&mut context, &[1, 3], &[1.0, 2.0, 3.0]);
    let output = tensor(&mut context, &[1, 3], &[]);
    for _ in 0..2 {
        context
            .dispatch(
                &mut graph,
                &MLNamedTensors::from([("x", &input)]),
                &MLNamedTensors::from([("y", &output)]),
            )
            .unwrap();
        assert_eq!(read(&mut context, &output, 3), [1.5, 2.5, 3.5]);
    }
}

/// Tensors stay on the device between dispatches: the output of one is the input of the
/// next. `echo` is an output that is just an input, which the program does not write itself.
#[test]
fn outputs_feed_the_next_dispatch_without_leaving_the_device() {
    let Some(mut context) = context() else { return };
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let state = builder
        .input("state", &MLOperandDescriptor::new(F32, vec![2]))
        .unwrap();
    let step = constant(&mut builder, &[2], &[1.0, 10.0]);
    let next = builder.add(state, step).unwrap();
    let echo = builder.identity(state).unwrap();
    let mut graph = builder
        .build(&MLNamedOperands::from([("next", next), ("echo", echo)]))
        .unwrap();

    let banks = [
        tensor(&mut context, &[2], &[0.0, 0.0]),
        tensor(&mut context, &[2], &[]),
    ];
    let echo = tensor(&mut context, &[2], &[]);
    for step in 0..5 {
        context
            .dispatch(
                &mut graph,
                &MLNamedTensors::from([("state", &banks[step % 2])]),
                &MLNamedTensors::from([("next", &banks[(step + 1) % 2]), ("echo", &echo)]),
            )
            .unwrap();
    }
    assert_eq!(read(&mut context, &banks[1], 2), [5.0, 50.0]);
    assert_eq!(read(&mut context, &echo, 2), [4.0, 40.0]);
}

/// A weight matrix stored as uint8 and dequantized in the graph, in float16 and float32.
#[test]
fn dequantized_weights_multiply_in_both_precisions() {
    let Some(mut context) = context() else { return };
    for precision in [F32, MLOperandDataType::Float16] {
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let x = builder
            .input("x", &MLOperandDescriptor::new(F32, vec![1, 3]))
            .unwrap();
        let stored = builder
            .constant_from_slice(
                &MLOperandDescriptor::new(MLOperandDataType::Uint8, vec![3, 2]),
                &[130u8, 126, 128, 132, 120, 129],
            )
            .unwrap();
        let zero_point = constant(&mut builder, &[], &[128.0]);
        let scale = constant(&mut builder, &[], &[0.5]);
        let zero_point = builder.cast(zero_point, precision).unwrap();
        let scale = builder.cast(scale, precision).unwrap();
        let centered = builder.cast(stored, precision).unwrap();
        let centered = builder.sub(centered, zero_point).unwrap();
        let weight = builder.mul(centered, scale).unwrap();
        let x = builder.cast(x, precision).unwrap();
        let y = builder.matmul(x, weight).unwrap();
        let y = builder.cast(y, F32).unwrap();
        let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();

        let input = tensor(&mut context, &[1, 3], &[1.0, 2.0, 3.0]);
        let output = tensor(&mut context, &[1, 2], &[]);
        context
            .dispatch(
                &mut graph,
                &MLNamedTensors::from([("x", &input)]),
                &MLNamedTensors::from([("y", &output)]),
            )
            .unwrap();
        // Weights: [[1, -1], [0, 2], [-4, 0.5]].
        assert_eq!(
            read(&mut context, &output, 2),
            [-11.0, 4.5],
            "{precision:?}"
        );
    }
}

/// With the program cache on, the second build of a graph loads the saved program. Both
/// compute the same values, and so does a graph that differs only in a constant.
#[test]
fn a_cached_program_computes_what_the_compiled_one_did() {
    let mut options = RustNNOptions::default();
    options.migraphx.program_caching = true;
    for step in [3.0, 3.0, 4.0] {
        let Some(mut context) = context_with(options.clone()) else {
            return;
        };
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let x = builder
            .input("x", &MLOperandDescriptor::new(F32, vec![2]))
            .unwrap();
        // A constant that is unlikely to be in the cache from another test run.
        let offset = constant(&mut builder, &[2], &[step, 0.172_839_45]);
        let y = builder.mul(x, offset).unwrap();
        let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();

        let input = tensor(&mut context, &[2], &[2.0, 0.0]);
        let output = tensor(&mut context, &[2], &[]);
        context
            .dispatch(
                &mut graph,
                &MLNamedTensors::from([("x", &input)]),
                &MLNamedTensors::from([("y", &output)]),
            )
            .unwrap();
        assert_eq!(read(&mut context, &output, 2), [2.0 * step, 0.0]);
    }
}

/// MIGraphX 2.19 writes out of bounds for a negative scatterND index, which faults the GPU
/// for the rest of the process. The ONNX converter wraps the indices, so they are safe here.
#[test]
fn scatter_nd_counts_negative_indices_from_the_end() {
    let Some(mut context) = context() else { return };
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let input = constant(&mut builder, &[4], &[0.0; 4]);
    let indices_descriptor = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![2, 1]);
    let indices = builder.input("indices", &indices_descriptor).unwrap();
    let updates = constant(&mut builder, &[2], &[7.0, 9.0]);
    let y = builder.scatter_nd(input, indices, updates).unwrap();
    let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();

    let indices = context
        .create_tensor(&MLTensorDescriptor::new(MLOperandDataType::Int32, vec![2, 1]).to_writable())
        .unwrap();
    let output = tensor(&mut context, &[4], &[]);
    for (values, expected) in [
        ([-1i32, 0], [9.0, 0.0, 0.0, 7.0]),
        ([-4, 3], [7.0, 0.0, 0.0, 9.0]),
    ] {
        context.write_tensor(&indices, &values).unwrap();
        context
            .dispatch(
                &mut graph,
                &MLNamedTensors::from([("indices", &indices)]),
                &MLNamedTensors::from([("y", &output)]),
            )
            .unwrap();
        assert_eq!(read(&mut context, &output, 4), expected);
    }
}

/// MIGraphX compiles for static shapes and binds an unbound symbolic dimension to 1, so a
/// graph with a dynamic dimension would build and then reject every tensor of another size.
#[test]
fn a_dynamic_dimension_is_refused_when_the_graph_is_built() {
    use rustnn::graph::{
        DataType, Dimension, DynamicDimension, GraphInfo, Operand, OperandDescriptor, OperandKind,
    };
    use rustnn::operators::Operation;
    let Some(mut context) = context() else { return };
    let operand = |kind, name: &str| Operand {
        kind,
        name: Some(name.into()),
        descriptor: OperandDescriptor {
            data_type: DataType::Float32,
            shape: vec![Dimension::Dynamic(DynamicDimension {
                name: "length".into(),
                max_size: 6,
            })],
            pending_permutation: vec![],
        },
    };
    let error = context
        .rustnn_build_graph(GraphInfo {
            operands: vec![
                operand(OperandKind::Input, "x"),
                operand(OperandKind::Output, "y"),
            ],
            input_operands: vec![0],
            output_operands: vec![1],
            operations: vec![Operation::Relu {
                input: 0,
                options: None,
                outputs: vec![1],
            }],
            ..Default::default()
        })
        .expect_err("a dynamic dimension builds");
    assert!(error.to_string().contains("dynamic"), "{error}");
}

/// HIP queues the zero fill of a new tensor on its default stream, and MIGraphX runs on a
/// stream of its own. A tensor created right before `dispatch` must not be zeroed after the
/// program has written it. Without the wait in `create_tensor` some results are all zeros
/// here.
#[test]
fn an_output_created_right_before_dispatch_keeps_its_result() {
    if context().is_none() {
        return;
    }
    let zeroed = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let mut context = context().unwrap();
                let mut builder = MLGraphBuilder::new(&mut context).unwrap();
                let x = builder
                    .input("x", &MLOperandDescriptor::new(F32, vec![24]))
                    .unwrap();
                let y = builder.neg(x).unwrap();
                let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();
                let input = tensor(&mut context, &[24], &[1.0; 24]);
                for _ in 0..500 {
                    let output = tensor(&mut context, &[24], &[]);
                    context
                        .dispatch(
                            &mut graph,
                            &MLNamedTensors::from([("x", &input)]),
                            &MLNamedTensors::from([("y", &output)]),
                        )
                        .unwrap();
                    if read(&mut context, &output, 24) != [-1.0; 24] {
                        zeroed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert_eq!(zeroed.into_inner(), 0, "results lost to a late zero fill");
}
