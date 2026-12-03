//! Backend-owned host tensor handles and context-borrowed access.
#![cfg(any(feature = "burn-cpu-runtime", feature = "trtx-runtime"))]

use rustnn::{
    error::Error,
    mlcontext::{Backend, MLContext, MLContextOptions, MLPowerPreference, MLTensorDescriptor},
    operator_enums::MLOperandDataType,
};

fn context(backend: Backend) -> Option<MLContext<'static>> {
    match MLContext::create(
        &MLContextOptions::new(MLPowerPreference::Default, true).with_rustnn_backend_hint(backend),
    ) {
        Ok(context) => Some(context),
        Err(error @ Error::NoBackendAvailableForBackendHint { .. }) if backend == Backend::Trtx => {
            eprintln!("Skipping unavailable TensorRT runtime: {error}");
            None
        }
        Err(error) => panic!("context creation failed: {error}"),
    }
}

fn round_trip(context: &mut MLContext<'_>) {
    let descriptor = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
        .to_readable()
        .to_writable();
    let tensor = context.create_tensor(&descriptor).unwrap();
    let host = context
        .rustnn_create_host_buffer(tensor.rustnn_required_bytes())
        .unwrap();
    assert_eq!(&*host.read(context).unwrap(), &[0; 16]);
    let input = [1.0f32, -2.0, 3.5, 0.0];
    host.write(context)
        .unwrap()
        .copy_from_slice(bytemuck::cast_slice(&input));
    context.write_tensor(&tensor, &host).unwrap();
    let mut output = [0.0f32; 4];
    context.read_tensor(&tensor, &mut output).unwrap();
    assert_eq!(output, input);
    context.write_tensor(&tensor, &input).unwrap();
    let mut vector = vec![0.0f32; 4];
    context.read_tensor(&tensor, &mut vector).unwrap();
    assert_eq!(vector, input);
    context.write_tensor(&tensor, &vector).unwrap();
    context.write_tensor(&tensor, vector.as_slice()).unwrap();
    context.read_tensor(&tensor, output.as_mut_slice()).unwrap();
    host.write(context).unwrap().fill(0);
    context.read_tensor(&tensor, host.clone()).unwrap();
    assert_eq!(
        &*host.read(context).unwrap(),
        bytemuck::cast_slice::<f32, u8>(&input)
    );
    let short = context.rustnn_create_host_buffer(4).unwrap();
    assert!(matches!(
        context.read_tensor(&tensor, &short),
        Err(Error::WrongReadSize { .. })
    ));
    assert!(matches!(
        context.write_tensor(&tensor, &short),
        Err(Error::WrongWriteSize { .. })
    ));
    let empty = context.rustnn_create_host_buffer(0).unwrap();
    assert!(empty.is_empty());
    assert!(empty.read(context).unwrap().is_empty());
    assert!(empty.write(context).unwrap().is_empty());
    // Dropping a handle does not invalidate another ID handle to the backend allocation.
    let clone = host.clone();
    drop(host);
    assert_eq!(clone.len(), 16);
    assert_eq!(
        &*clone.read(context).unwrap(),
        bytemuck::cast_slice::<f32, u8>(&input)
    );
}

#[cfg(feature = "burn-cpu-runtime")]
#[test]
fn burn_backend_host_tensors_and_typed_slices() {
    round_trip(&mut context(Backend::BurnCpu).unwrap());
}

#[cfg(feature = "burn-cpu-runtime")]
#[test]
fn handles_reject_foreign_contexts_even_after_creator_drops() {
    let mut first = context(Backend::BurnCpu).unwrap();
    let mut second = context(Backend::BurnCpu).unwrap();
    let host = first.rustnn_create_host_buffer(4).unwrap();
    let tensor = second
        .create_tensor(
            &MLTensorDescriptor::new(MLOperandDataType::Uint8, vec![4])
                .to_readable()
                .to_writable(),
        )
        .unwrap();
    assert!(matches!(
        host.read(&second),
        Err(Error::HostBufferContextMismatch)
    ));
    assert!(matches!(
        host.write(&mut second),
        Err(Error::HostBufferContextMismatch)
    ));
    assert!(matches!(
        second.read_tensor(&tensor, &host),
        Err(Error::HostBufferContextMismatch)
    ));
    assert!(matches!(
        second.write_tensor(&tensor, &host),
        Err(Error::HostBufferContextMismatch)
    ));
    drop(first);
    assert_eq!(host.len(), 4);
    assert!(matches!(
        host.read(&second),
        Err(Error::HostBufferContextMismatch)
    ));
}

#[cfg(feature = "trtx-runtime")]
#[test]
fn trtx_backend_pinned_host_tensors_and_typed_slices() {
    if let Some(mut context) = context(Backend::Trtx) {
        round_trip(&mut context);
    }
}

#[cfg(feature = "trtx-runtime")]
#[test]
fn trtx_pipeline_with_backend_owned_host_tensors() {
    use rustnn::mlcontext::{MLGraphBuilder, MLNamedOperands, MLNamedTensors, MLOperandDescriptor};
    let Some(mut context) = context(Backend::Trtx) else {
        return;
    };
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let descriptor = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
    let input = builder.input("input", &descriptor).unwrap();
    let output = builder.relu(input).unwrap();
    let mut named = MLNamedOperands::new();
    named.insert("output", output);
    let mut graph = builder.build(&named).unwrap();
    let descriptor = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4]);
    let input = context.create_tensor(&descriptor.to_writable()).unwrap();
    let host = context.rustnn_create_host_buffer(16).unwrap();
    let mut downloads = Vec::new();
    for i in 0..16 {
        let values = [i as f32, -1.0, 0.5, -((i + 1) as f32)];
        host.write(&mut context)
            .unwrap()
            .copy_from_slice(bytemuck::cast_slice(&values));
        context.write_tensor(&input, &host).unwrap();
        let output = context.create_tensor(&descriptor.to_readable()).unwrap();
        context
            .dispatch(
                &mut graph,
                &MLNamedTensors::from([("input", &input)]),
                &MLNamedTensors::from([("output", &output)]),
            )
            .unwrap();
        let download = context.rustnn_create_host_buffer(16).unwrap();
        context.read_tensor(&output, &download).unwrap();
        downloads.push((download, values.map(|v| v.max(0.0))));
    }
    for (host, expected) in downloads {
        let bytes = host.read(&context).unwrap();
        for (actual, expected) in bytes.chunks_exact(4).zip(expected) {
            assert_eq!(f32::from_ne_bytes(actual.try_into().unwrap()), expected);
        }
    }
}
