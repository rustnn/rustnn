//! `OrtOptions::graph_optimization`: every level builds and returns the same values for a
//! graph whose weights are a constant subgraph, the shape ONNX Runtime folds.

#![cfg(feature = "onnx-runtime")]

use rustnn::backend_selection::Backend;
use rustnn::mlcontext::{
    MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors,
    MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
};
use rustnn::mlcontextoptions::{OrtGraphOptimization, RustNNOptions};
use rustnn::operator_enums::MLOperandDataType;

/// `x @ ((cast(stored) - 128) * 0.5)` for a `[1, 3]` input and a stored uint8 `[3, 2]` matrix.
fn run(level: OrtGraphOptimization) -> Option<Vec<f32>> {
    let mut options = RustNNOptions::default();
    options.ort.graph_optimization = level;
    let context = MLContext::create(
        &MLContextOptions::new(MLPowerPreference::Default, false)
            .with_rustnn_backend_hint(Backend::Onnx)
            .with_rustnn_options(options),
    );
    if matches!(
        context,
        Err(rustnn::error::Error::NoBackendAvailableForBackendHint { .. })
    ) {
        // No ONNX Runtime library on this machine.
        return None;
    }
    let mut context = context.unwrap();

    let float = MLOperandDataType::Float32;
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let x = builder
        .input("x", &MLOperandDescriptor::new(float, vec![1, 3]))
        .unwrap();
    let stored = builder
        .constant_from_slice(
            &MLOperandDescriptor::new(MLOperandDataType::Uint8, vec![3, 2]),
            &[130u8, 126, 128, 132, 120, 129],
        )
        .unwrap();
    let zero_point = builder
        .constant_from_slice(&MLOperandDescriptor::new(float, vec![]), &[128f32])
        .unwrap();
    let scale = builder
        .constant_from_slice(&MLOperandDescriptor::new(float, vec![]), &[0.5f32])
        .unwrap();
    let centered = builder.cast(stored, float).unwrap();
    let centered = builder.sub(centered, zero_point).unwrap();
    let weight = builder.mul(centered, scale).unwrap();
    let y = builder.matmul(x, weight).unwrap();
    let mut graph = builder.build(&MLNamedOperands::from([("y", y)])).unwrap();

    let input = context
        .create_tensor(&MLTensorDescriptor::new(float, vec![1, 3]).to_writable())
        .unwrap();
    let output = context
        .create_tensor(&MLTensorDescriptor::new(float, vec![1, 2]).to_readable())
        .unwrap();
    context.write_tensor(&input, &[1f32, 2.0, 3.0]).unwrap();
    context
        .dispatch(
            &mut graph,
            &MLNamedTensors::from([("x", &input)]),
            &MLNamedTensors::from([("y", &output)]),
        )
        .unwrap();
    let mut values = vec![0f32; 2];
    context.read_tensor(&output, &mut values).unwrap();
    Some(values)
}

#[test]
fn every_optimization_level_computes_the_same_values() {
    assert_eq!(
        RustNNOptions::default().ort.graph_optimization,
        OrtGraphOptimization::Disabled
    );
    for level in [
        OrtGraphOptimization::Disabled,
        OrtGraphOptimization::Basic,
        OrtGraphOptimization::Extended,
        OrtGraphOptimization::All,
    ] {
        let Some(values) = run(level) else { return };
        // Weights: [[1, -1], [0, 2], [-4, 0.5]].
        assert_eq!(values, [-11.0, 4.5], "{level:?}");
    }
}
