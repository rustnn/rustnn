#![cfg(feature = "burn-cpu-runtime")]

use rustnn::GraphInfo;
use rustnn::mlcontext::{
    Backend, MLContext, MLContextOptions, MLGraphBuilder, MLNamedOperands, MLNamedTensors,
    MLOperandDescriptor, MLPowerPreference, MLTensorDescriptor,
};
use rustnn::operator_enums::MLOperandDataType;

#[test]
fn graph_info_json_round_trip_preserves_constants_and_executes() -> rustnn::error::Result<()> {
    let mut recorder = MLGraphBuilder::new_uncompiled();
    let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2]);
    let x = recorder.input("x", &desc)?;
    let bias = recorder.constant_from_slice(&desc, &[1.0_f32, -2.0])?;
    let y = recorder.add(x, bias)?;
    let recorded = recorder.finish_graph_info(&MLNamedOperands::from([("y", y)]))?;

    let json = serde_json::to_vec(&recorded).unwrap();
    let restored: GraphInfo = serde_json::from_slice(&json).unwrap();
    assert_eq!(restored.constant_operand_ids_to_handles.len(), 1);
    for (id, constant) in &recorded.constant_operand_ids_to_handles {
        assert_eq!(
            restored.constant_operand_ids_to_handles[id].data,
            constant.data
        );
    }

    let mut context = MLContext::create(
        &MLContextOptions::new(MLPowerPreference::Default, false)
            .with_rustnn_backend_hint(Backend::BurnCpu),
    )?;
    let via_context = context.rustnn_build_graph(restored.clone())?;
    let via_builder = MLGraphBuilder::new(&mut context)?.build_graph_info(restored)?;
    let tensor = MLTensorDescriptor::from_operand_descriptor(&desc);
    let input = context.create_tensor(&tensor.to_writable())?;
    context.write_tensor(&input, &[3.0_f32, 5.0])?;
    for mut graph in [via_context, via_builder] {
        let output = context.create_tensor(&tensor.to_readable())?;
        context.dispatch(
            &mut graph,
            &MLNamedTensors::from([("x", &input)]),
            &MLNamedTensors::from([("y", &output)]),
        )?;
        let mut result = [0.0_f32; 2];
        context.read_tensor(&output, &mut result)?;
        assert_eq!(result, [4.0, 3.0]);
    }
    Ok(())
}
