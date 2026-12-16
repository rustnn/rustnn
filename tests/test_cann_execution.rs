/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Shubham Gupta <shubhamg13.work@gmail.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! CANN device test -- exercises the full rustnn CANN pipeline on a real
//! OHOS device with Kirin NPU.
//!
//! These tests only run on the OpenHarmony target (they are compiled out
//! everywhere else) and require the `cann-runtime` feature plus `CANN_DDK`.
//! Use `make cann-device-test` to cross-compile, push, and run them on device.

#[cfg(all(feature = "cann-runtime", target_env = "ohos"))]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{LazyLock, Mutex};

    use rustnn::backend_selection::Backend;
    use rustnn::mlcontext::{
        MLContext, MLContextOptions, MLOperand, MLOperandDescriptor, MLPowerPreference,
        MLTensorDescriptor,
    };
    use rustnn::mlgraphbuilder::MLGraphBuilder;
    use rustnn::operator_enums::MLOperandDataType;
    use rustnn::operator_options::{
        MLConv2dOptions, MLDimension, MLPool2dOptions, MLReduceOptions, MLResample2dOptions,
        MLSliceOptions, MLSplitOptions, MLTransposeOptions,
    };

    /// Single shared context, created lazily on first use and reused by every
    /// test (context creation is independent of model load, so one context is
    /// enough). Wrapped in a `Mutex` so tests can take `&mut` access from the
    /// static while remaining `Sync` for the libtest harness.
    static CONTEXT: LazyLock<Mutex<MLContext<'static>>> = LazyLock::new(|| {
        let options = MLContextOptions::new(MLPowerPreference::Default, true)
            .with_rustnn_backend_hint(Backend::Cann);
        let context = MLContext::create(&options).expect("failed to create CANN context");
        Mutex::new(context)
    });

    #[test]
    fn test_add() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let a: MLOperand = builder.input("a", &desc_2x2).unwrap();
        let b: MLOperand = builder.input("b", &desc_2x2).unwrap();
        let sum: MLOperand = builder.add(a, b).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("sum", sum)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tensor_a = context.create_tensor(&tdesc).unwrap();
        let tensor_b = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context
            .write_tensor(&tensor_a, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .write_tensor(&tensor_b, &vec![5.0f32, 6.0, 7.0, 8.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
                &BTreeMap::from([("sum", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Add([1,2,3,4], [5,6,7,8]) = {:?}", out_data);
        assert_eq!(out_data, [6.0f32, 8.0, 10.0, 12.0]);
    }

    #[test]
    fn test_add_redispatch() {
        // Re-dispatching the same graph with different inputs must re-read the
        // caller's input buffers on every dispatch. This guards the zero-copy
        // input path (the NPU references the buffer in place rather than taking
        // a snapshot) and the session loaded at build() time.
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let a: MLOperand = builder.input("a", &desc_2x2).unwrap();
        let b: MLOperand = builder.input("b", &desc_2x2).unwrap();
        let sum: MLOperand = builder.add(a, b).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("sum", sum)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tensor_a = context.create_tensor(&tdesc).unwrap();
        let tensor_b = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        for (a_vals, b_vals, expected) in [
            (
                [1.0f32, 2.0, 3.0, 4.0],
                [5.0f32, 6.0, 7.0, 8.0],
                [6.0f32, 8.0, 10.0, 12.0],
            ),
            (
                [10.0f32, 20.0, 30.0, 40.0],
                [1.0f32, 1.0, 1.0, 1.0],
                [11.0f32, 21.0, 31.0, 41.0],
            ),
        ] {
            context.write_tensor(&tensor_a, &a_vals).unwrap();
            context.write_tensor(&tensor_b, &b_vals).unwrap();
            context
                .dispatch(
                    &mut graph,
                    &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
                    &BTreeMap::from([("sum", &tensor_out)]),
                )
                .unwrap();

            let mut out_data = vec![0.0f32; 4];
            context.read_tensor(&tensor_out, &mut out_data).unwrap();
            println!("  Add({a_vals:?}, {b_vals:?}) = {:?}", out_data);
            assert_eq!(out_data, expected);
        }
    }

    #[test]
    fn test_sub() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let a: MLOperand = builder.input("a", &desc_2x2).unwrap();
        let b: MLOperand = builder.input("b", &desc_2x2).unwrap();
        let output: MLOperand = builder.sub(a, b).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tensor_a = context.create_tensor(&tdesc).unwrap();
        let tensor_b = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context
            .write_tensor(&tensor_a, &vec![5.0f32, 6.0, 7.0, 8.0])
            .unwrap();
        context
            .write_tensor(&tensor_b, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Sub([5,6,7,8], [1,2,3,4]) = {:?}", out_data);
        assert_eq!(out_data, [4.0f32, 4.0, 4.0, 4.0]);
    }

    #[test]
    fn test_mul() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let a: MLOperand = builder.input("a", &desc_2x2).unwrap();
        let b: MLOperand = builder.input("b", &desc_2x2).unwrap();
        let output: MLOperand = builder.mul(a, b).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tensor_a = context.create_tensor(&tdesc).unwrap();
        let tensor_b = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context
            .write_tensor(&tensor_a, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .write_tensor(&tensor_b, &vec![2.0f32, 2.0, 2.0, 2.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Mul([1,2,3,4], [2,2,2,2]) = {:?}", out_data);
        assert_eq!(out_data, [2.0f32, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn test_conv2d() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let input_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 3, 3]);
        let filter_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 2, 2]);
        let input: MLOperand = builder.input("x", &input_desc).unwrap();
        let filter: MLOperand = builder
            .constant_from_vec(&filter_desc, vec![1.0f32, 0.0, 0.0, 1.0])
            .unwrap();
        let output: MLOperand = builder.conv2d(input, filter).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_input = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 3, 3])
            .to_writable()
            .to_readable();
        let tdesc_output =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 2, 2]).to_readable();
        let tensor_input = context.create_tensor(&tdesc_input).unwrap();
        let tensor_output = context.create_tensor(&tdesc_output).unwrap();

        context
            .write_tensor(
                &tensor_input,
                &vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            )
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_input)]),
                &BTreeMap::from([("y", &tensor_output)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_output, &mut out_data).unwrap();
        println!("  Conv2d(3x3, 2x2 identity) = {:?}", out_data);
        assert_eq!(out_data, [6.0f32, 8.0, 12.0, 14.0]);
    }

    #[test]
    fn test_max_pool2d() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let input_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 4, 4]);
        let input: MLOperand = builder.input("x", &input_desc).unwrap();
        let pool_options = MLPool2dOptions {
            window_dimensions: Some(vec![2, 2]),
            strides: vec![2, 2],
            ..MLPool2dOptions::default()
        };
        let output: MLOperand = builder
            .max_pool2d_with_options(input, pool_options)
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_input = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 4, 4])
            .to_writable()
            .to_readable();
        let tdesc_output =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 2, 2]).to_readable();
        let tensor_input = context.create_tensor(&tdesc_input).unwrap();
        let tensor_output = context.create_tensor(&tdesc_output).unwrap();

        let input_data = vec![
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0,
        ];
        context.write_tensor(&tensor_input, &input_data).unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_input)]),
                &BTreeMap::from([("y", &tensor_output)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_output, &mut out_data).unwrap();
        println!("  MaxPool2d(4x4, 2x2, stride 2) = {:?}", out_data);
        assert_eq!(out_data, [6.0f32, 8.0, 14.0, 16.0]);
    }

    #[test]
    fn test_pool2d_default_window() {
        // A missing window_dimensions pools over the whole spatial extent, so
        // pool2d without options reduces [1,1,4,4] to [1,1,1,1] in both layouts.
        let mut context = CONTEXT.lock().unwrap();

        for (layout, shape) in [("nchw", vec![1u64, 1, 4, 4]), ("nhwc", vec![1u64, 4, 4, 1])] {
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let input_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, shape.clone());
            let input: MLOperand = builder.input("x", &input_desc).unwrap();
            let output: MLOperand = builder
                .average_pool2d_with_options(
                    input,
                    MLPool2dOptions {
                        layout: layout.to_string(),
                        ..MLPool2dOptions::default()
                    },
                )
                .unwrap();
            let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

            let tdesc_input = MLTensorDescriptor::new(MLOperandDataType::Float32, shape.clone())
                .to_writable()
                .to_readable();
            let tdesc_output =
                MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 1, 1]).to_readable();
            let tensor_input = context.create_tensor(&tdesc_input).unwrap();
            let tensor_output = context.create_tensor(&tdesc_output).unwrap();

            let input_data: Vec<f32> = (0..16).map(|v| v as f32).collect();
            context.write_tensor(&tensor_input, &input_data).unwrap();
            context
                .dispatch(
                    &mut graph,
                    &BTreeMap::from([("x", &tensor_input)]),
                    &BTreeMap::from([("y", &tensor_output)]),
                )
                .unwrap();

            let mut out_data = vec![0.0f32; 1];
            context.read_tensor(&tensor_output, &mut out_data).unwrap();
            println!("  AvgPool2d default window {layout} {shape:?} = {out_data:?}");
            assert_eq!(out_data, [7.5f32], "layout {layout}");
        }
    }

    #[test]
    fn test_concat() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2]);
        let a: MLOperand = builder.input("a", &desc_2).unwrap();
        let b: MLOperand = builder.input("b", &desc_2).unwrap();
        let output: MLOperand = builder.concat(&[a, b], 0).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4]).to_readable();
        let tensor_a = context.create_tensor(&tdesc_in).unwrap();
        let tensor_b = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context.write_tensor(&tensor_a, &vec![1.0f32, 2.0]).unwrap();
        context.write_tensor(&tensor_b, &vec![3.0f32, 4.0]).unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Concat([1,2], [3,4], axis=0) = {:?}", out_data);
        assert_eq!(out_data, [1.0f32, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_reshape() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_4 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let input: MLOperand = builder.input("x", &desc_4).unwrap();
        let output: MLOperand = builder
            .reshape(input, vec![MLDimension::Static(2), MLDimension::Static(2)])
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Reshape([1,2,3,4], [2,2]) = {:?}", out_data);
        assert_eq!(out_data, [1.0f32, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_resample2d_nearest() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let input_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 1, 1]);
        let input: MLOperand = builder.input("x", &input_desc).unwrap();
        let resample_opts = MLResample2dOptions {
            mode: "nearest-neighbor".to_string(),
            sizes: Some(vec![2, 2]),
            ..MLResample2dOptions::default()
        };
        let output: MLOperand = builder
            .resample2d_with_options(input, resample_opts)
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 1, 1])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 2, 2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context.write_tensor(&tensor_in, &vec![5.0f32]).unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Resample2d(1x1 -> 2x2, nearest) = {:?}", out_data);
        assert_eq!(out_data, [5.0f32, 5.0, 5.0, 5.0]);
    }

    #[test]
    fn test_sigmoid() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_1 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1]);
        let input: MLOperand = builder.input("x", &desc_1).unwrap();
        let output: MLOperand = builder.sigmoid(input).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1])
            .to_writable()
            .to_readable();
        let tensor_in = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context.write_tensor(&tensor_in, &vec![0.0f32]).unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 1];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Sigmoid([0]) = {:?}", out_data);
        assert!(
            (out_data[0] - 0.5).abs() < 1e-2,
            "sigmoid(0) should be ~0.5, got {}",
            out_data[0]
        );
    }

    #[test]
    fn test_slice() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_4 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let input: MLOperand = builder.input("x", &desc_4).unwrap();
        let output: MLOperand = builder
            .slice(input, &[1], &[MLDimension::Static(2)])
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Slice([1,2,3,4], start=1, size=2) = {:?}", out_data);
        assert_eq!(out_data, [2.0f32, 3.0]);
    }

    #[test]
    fn test_slice_with_strides() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 8]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        // `sizes` is the extent of the input window: four elements stepped by
        // two keep indices 0 and 2, so the output has ceil(4 / 2) elements.
        let options = MLSliceOptions {
            strides: vec![1, 2],
            ..Default::default()
        };
        let output: MLOperand = builder
            .slice_with_options(
                input,
                &[0, 0],
                &[MLDimension::Static(1), MLDimension::Static(4)],
                options,
            )
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 8])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(
                &tensor_in,
                &(1..=8).map(|value| value as f32).collect::<Vec<_>>(),
            )
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!(
            "  Slice([1..8], sizes=[1,4], strides=[1,2]) = {:?}",
            out_data
        );
        assert_eq!(out_data, [1.0f32, 3.0]);
    }

    #[test]
    fn test_softmax() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2]);
        let input: MLOperand = builder.input("x", &desc_2).unwrap();
        let output: MLOperand = builder.softmax(input, 0).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2])
            .to_writable()
            .to_readable();
        let tensor_in = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 1.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Softmax([1,1], axis=0) = {:?}", out_data);
        assert!(
            (out_data[0] - 0.5).abs() < 1e-2 && (out_data[1] - 0.5).abs() < 1e-2,
            "softmax([1,1]) should be ~[0.5, 0.5], got {:?}",
            out_data
        );
    }

    #[test]
    fn test_split() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_4 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let input: MLOperand = builder.input("x", &desc_4).unwrap();
        let outputs: Vec<MLOperand> = builder.split(input, &[2, 2]).unwrap();
        let mut graph = builder
            .build(&BTreeMap::from([("y0", outputs[0]), ("y1", outputs[1])]))
            .unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out0 = context.create_tensor(&tdesc_out).unwrap();
        let tensor_out1 = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y0", &tensor_out0), ("y1", &tensor_out1)]),
            )
            .unwrap();

        let mut out0 = vec![0.0f32; 2];
        let mut out1 = vec![0.0f32; 2];
        context.read_tensor(&tensor_out0, &mut out0).unwrap();
        context.read_tensor(&tensor_out1, &mut out1).unwrap();
        println!("  Split([1,2,3,4], [2,2]) = {:?}, {:?}", out0, out1);
        assert_eq!(out0, [1.0f32, 2.0]);
        assert_eq!(out1, [3.0f32, 4.0]);
    }

    #[test]
    fn test_transpose() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let input: MLOperand = builder.input("x", &desc_2x2).unwrap();
        let transpose_opts = MLTransposeOptions {
            permutation: vec![1, 0],
            ..MLTransposeOptions::default()
        };
        let output: MLOperand = builder
            .transpose_with_options(input, transpose_opts)
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tensor_in = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Transpose([[1,2],[3,4]]) = {:?}", out_data);
        assert_eq!(out_data, [1.0f32, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn test_div() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let a: MLOperand = builder.input("a", &desc_2x2).unwrap();
        let b: MLOperand = builder.input("b", &desc_2x2).unwrap();
        let output: MLOperand = builder.div(a, b).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tensor_a = context.create_tensor(&tdesc).unwrap();
        let tensor_b = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context
            .write_tensor(&tensor_a, &vec![6.0f32, 8.0, 10.0, 12.0])
            .unwrap();
        context
            .write_tensor(&tensor_b, &vec![2.0f32, 2.0, 2.0, 2.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Div([6,8,10,12], [2,2,2,2]) = {:?}", out_data);
        let expected = [3.0f32, 4.0, 5.0, 6.0];
        assert!(
            out_data
                .iter()
                .zip(expected.iter())
                .all(|(got, want)| (got - want).abs() < 2e-2),
            "Div precision: got {out_data:?}, expected {expected:?}"
        );
    }

    #[test]
    fn test_cast() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let input: MLOperand = builder.input("x", &desc_2x2).unwrap();
        let output: MLOperand = builder.cast(input, MLOperandDataType::Int32).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Int32, vec![2, 2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0i32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Cast([1,2,3,4] float -> int32) = {:?}", out_data);
        assert_eq!(out_data, [1i32, 2, 3, 4]);
    }

    #[test]
    fn test_reduce_sum_axis0() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let input: MLOperand = builder.input("x", &desc_2x2).unwrap();
        let reduce_opts = MLReduceOptions {
            axes: Some(vec![0]),
            ..Default::default()
        };
        let output: MLOperand = builder.reduce_sum_with_options(input, reduce_opts).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  ReduceSum([[1,2],[3,4]], axis=0) = {:?}", out_data);
        assert_eq!(out_data, [4.0f32, 6.0]);
    }

    #[test]
    fn test_prelu() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let input: MLOperand = builder.input("x", &desc_2x2).unwrap();
        let slope: MLOperand = builder
            .constant_from_vec(&desc_2x2, vec![0.5f32, 0.5, 0.5, 0.5])
            .unwrap();
        let output: MLOperand = builder.prelu(input, slope).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tensor_in = context.create_tensor(&tdesc).unwrap();
        let tensor_out = context.create_tensor(&tdesc).unwrap();

        context
            .write_tensor(&tensor_in, &vec![-1.0f32, 2.0, -3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  PRelu([-1,2,-3,4], slope=0.5) = {:?}", out_data);
        let expected = [-0.5f32, 2.0, -1.5, 4.0];
        assert!(
            out_data
                .iter()
                .zip(expected.iter())
                .all(|(got, want)| (got - want).abs() < 1e-2),
            "PRelu precision: got {out_data:?}, expected {expected:?}"
        );
    }

    #[test]
    fn test_split_add_downstream() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_4 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let desc_2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2]);
        let input: MLOperand = builder.input("x", &desc_4).unwrap();
        let splits: Vec<MLOperand> = builder.split(input, &[2, 2]).unwrap();
        let c0: MLOperand = builder
            .constant_from_vec(&desc_2, vec![10.0f32, 10.0])
            .unwrap();
        let c1: MLOperand = builder
            .constant_from_vec(&desc_2, vec![100.0f32, 100.0])
            .unwrap();
        let o0: MLOperand = builder.add(splits[0], c0).unwrap();
        let o1: MLOperand = builder.add(splits[1], c1).unwrap();
        let mut graph = builder
            .build(&BTreeMap::from([("o0", o0), ("o1", o1)]))
            .unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_o0 = context.create_tensor(&tdesc_out).unwrap();
        let tensor_o1 = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("o0", &tensor_o0), ("o1", &tensor_o1)]),
            )
            .unwrap();

        let mut out0 = vec![0.0f32; 2];
        let mut out1 = vec![0.0f32; 2];
        context.read_tensor(&tensor_o0, &mut out0).unwrap();
        context.read_tensor(&tensor_o1, &mut out1).unwrap();
        println!("  Split->Add: o0 = {:?}, o1 = {:?}", out0, out1);
        assert_eq!(out0, [11.0f32, 12.0]);
        assert_eq!(out1, [103.0f32, 104.0]);
    }

    #[test]
    fn test_split_outputs_as_graph_outputs() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let splits: Vec<MLOperand> = builder.split(input, &[2, 2]).unwrap();
        // Both split slots are graph outputs, so the NetOutput binds slot 0
        // and slot 1 directly.
        let mut graph = builder
            .build(&BTreeMap::from([("a", splits[0]), ("b", splits[1])]))
            .unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_a = context.create_tensor(&tdesc_out).unwrap();
        let tensor_b = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
            )
            .unwrap();

        let mut out_a = vec![0.0f32; 2];
        let mut out_b = vec![0.0f32; 2];
        context.read_tensor(&tensor_a, &mut out_a).unwrap();
        context.read_tensor(&tensor_b, &mut out_b).unwrap();
        println!("  Split outputs: a = {:?}, b = {:?}", out_a, out_b);
        assert_eq!(out_a, [1.0f32, 2.0]);
        assert_eq!(out_b, [3.0f32, 4.0]);
    }

    #[test]
    fn test_split_cast_second_output() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_4 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let input: MLOperand = builder.input("x", &desc_4).unwrap();
        let splits: Vec<MLOperand> = builder.split(input, &[2, 2]).unwrap();
        // The cast into int32 changes the values, so a cast bound to the
        // first split slot instead of the second would not go unnoticed.
        let cast: MLOperand = builder.cast(splits[1], MLOperandDataType::Int32).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", cast)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Int32, vec![2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0i32; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Split[1]->Cast(int32): y = {:?}", out_data);
        assert_eq!(out_data, [3i32, 4]);
    }

    #[test]
    fn test_split_cast_then_relu_second_output() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let splits: Vec<MLOperand> = builder.split(input, &[2, 2]).unwrap();
        // The cast has one output, so the relu must read the cast itself, not
        // a split slot copied from the cast's input.
        let cast: MLOperand = builder.cast(splits[1], MLOperandDataType::Float16).unwrap();
        let output: MLOperand = builder.relu(cast).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let tdesc_out = MLTensorDescriptor::new(MLOperandDataType::Float16, vec![2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![-1.0f32, -2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![half::f16::ZERO; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        let values: Vec<f32> = out_data.iter().map(|v| v.to_f32()).collect();
        println!("  Split[1]->Cast(f16)->ReLU: y = {:?}", values);
        assert_eq!(values, [3.0f32, 4.0]);
    }

    #[test]
    fn test_split_layer_norm_second_output() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 4]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let splits: Vec<MLOperand> = builder
            .split_with_options(
                input,
                &[2, 2],
                MLSplitOptions {
                    axis: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        let output: MLOperand = builder.layer_normalization(splits[1]).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 4])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        // Slot 1 is [3, 4]: mean 3.5, standard deviation 0.5.
        let mut out_data = vec![0.0f32; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Split[1]->layerNormalization: y = {:?}", out_data);
        let expected = [-1.0f32, 1.0];
        assert!(
            out_data
                .iter()
                .zip(expected.iter())
                .all(|(got, want)| (got - want).abs() < 2e-2),
            "layerNorm precision: got {out_data:?}, expected {expected:?}"
        );
    }

    #[test]
    fn test_split_instance_norm_second_output() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 2, 2, 2]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let splits: Vec<MLOperand> = builder
            .split_with_options(
                input,
                &[1, 1],
                MLSplitOptions {
                    axis: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        let output: MLOperand = builder.instance_normalization(splits[1]).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 2, 2, 2])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 2, 2]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        // Slot 1 is the second channel [5, 6, 7, 8]: mean 6.5, variance 1.25.
        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Split[1]->instanceNormalization: y = {:?}", out_data);
        let scale = 1.25f32.sqrt();
        let expected = [-1.5 / scale, -0.5 / scale, 0.5 / scale, 1.5 / scale];
        assert!(
            out_data
                .iter()
                .zip(expected.iter())
                .all(|(got, want)| (got - want).abs() < 2e-2),
            "instanceNorm precision: got {out_data:?}, expected {expected:?}"
        );
    }

    #[test]
    fn test_uint8_add_const() {
        let mut context = CONTEXT.lock().unwrap();
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Uint8, vec![4]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let c = builder
            .constant_from_vec(&desc, vec![5u8, 5, 5, 5])
            .unwrap();
        let output: MLOperand = builder.add(input, c).unwrap();
        let mut graph = match builder.build(&BTreeMap::from([("y", output)])) {
            Ok(g) => g,
            Err(e) => {
                println!("  Uint8 Add(input, const): BUILD-ERR {e}");
                return;
            }
        };
        let t_in = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Uint8, vec![4])
                    .to_writable()
                    .to_readable(),
            )
            .unwrap();
        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Uint8, vec![4]).to_readable(),
            )
            .unwrap();
        context
            .write_tensor(&t_in, &vec![10u8, 20, 30, 40])
            .unwrap();
        match context.dispatch(
            &mut graph,
            &BTreeMap::from([("x", &t_in)]),
            &BTreeMap::from([("y", &t_out)]),
        ) {
            Ok(()) => {
                let mut out = vec![0u8; 4];
                context.read_tensor(&t_out, &mut out).unwrap();
                println!("  Uint8 Add(input, const) = {out:?}");
            }
            Err(e) => println!("  Uint8 Add(input, const): RUN-ERR {e}"),
        }
    }

    #[test]
    fn test_int32_sub_const() {
        let mut context = CONTEXT.lock().unwrap();
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![4]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let c = builder
            .constant_from_vec(&desc, vec![5i32, 5, 5, 5])
            .unwrap();
        let output: MLOperand = builder.sub(input, c).unwrap();
        let mut graph = match builder.build(&BTreeMap::from([("y", output)])) {
            Ok(g) => g,
            Err(e) => {
                println!("  Int32 Sub(input, const): BUILD-ERR {e}");
                return;
            }
        };
        let t_in = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![4])
                    .to_writable()
                    .to_readable(),
            )
            .unwrap();
        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![4]).to_readable(),
            )
            .unwrap();
        context
            .write_tensor(&t_in, &vec![10i32, 20, 30, 40])
            .unwrap();
        match context.dispatch(
            &mut graph,
            &BTreeMap::from([("x", &t_in)]),
            &BTreeMap::from([("y", &t_out)]),
        ) {
            Ok(()) => {
                let mut out = vec![0i32; 4];
                context.read_tensor(&t_out, &mut out).unwrap();
                println!("  Int32 Sub(input, const) = {out:?}");
            }
            Err(e) => println!("  Int32 Sub(input, const): RUN-ERR {e}"),
        }
    }

    #[test]
    fn test_int32_concat_probe() {
        let mut context = CONTEXT.lock().unwrap();
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![2]);
        let a: MLOperand = builder.input("a", &desc).unwrap();
        let b: MLOperand = builder.input("b", &desc).unwrap();
        let output: MLOperand = builder.concat(&[a, b], 0).unwrap();
        let mut graph = match builder.build(&BTreeMap::from([("y", output)])) {
            Ok(g) => g,
            Err(e) => {
                println!("  Int32 Concat: BUILD-ERR {e}");
                return;
            }
        };
        let mut t_in = |v: &[i32]| {
            let t = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![2])
                        .to_writable()
                        .to_readable(),
                )
                .unwrap();
            context.write_tensor(&t, v).unwrap();
            t
        };
        let ta = t_in(&[1, 2]);
        let tb = t_in(&[3, 4]);
        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![4]).to_readable(),
            )
            .unwrap();
        match context.dispatch(
            &mut graph,
            &BTreeMap::from([("a", &ta), ("b", &tb)]),
            &BTreeMap::from([("y", &t_out)]),
        ) {
            Ok(()) => {
                let mut out = vec![0i32; 4];
                context.read_tensor(&t_out, &mut out).unwrap();
                println!("  Int32 Concat = {out:?}");
            }
            Err(e) => println!("  Int32 Concat: RUN-ERR {e}"),
        }
    }

    #[test]
    fn test_gather_nd_index_probe() {
        let mut context = CONTEXT.lock().unwrap();
        for index in [0i32, 1] {
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 3]);
            let input: MLOperand = builder.input("x", &desc).unwrap();
            let idesc = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![2, 3, 2]);
            let idx: MLOperand = builder.input("i", &idesc).unwrap();
            let output: MLOperand = builder.gather_nd(input, idx).unwrap();
            let mut graph = match builder.build(&BTreeMap::from([("y", output)])) {
                Ok(g) => g,
                Err(e) => {
                    println!("  GatherND(idx={index}): BUILD-ERR {e}");
                    continue;
                }
            };
            let t_x = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 3])
                        .to_writable()
                        .to_readable(),
                )
                .unwrap();
            let t_i = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![2, 3, 2])
                        .to_writable()
                        .to_readable(),
                )
                .unwrap();
            let t_y = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 3]).to_readable(),
                )
                .unwrap();
            context
                .write_tensor(&t_x, &vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
                .unwrap();
            context
                .write_tensor(&t_i, &vec![0i32, 0, 0, 1, 0, 2, 1, 0, 1, 1, 1, 2])
                .unwrap();
            match context.dispatch(
                &mut graph,
                &BTreeMap::from([("x", &t_x), ("i", &t_i)]),
                &BTreeMap::from([("y", &t_y)]),
            ) {
                Ok(()) => {
                    let mut out = vec![0.0f32; 6];
                    context.read_tensor(&t_y, &mut out).unwrap();
                    println!("  GatherND(coords) = {out:?}");
                }
                Err(e) => println!("  GatherND(idx={index}): RUN-ERR {e}"),
            }
        }
    }

    #[test]
    fn test_gather_elements() {
        let mut context = CONTEXT.lock().unwrap();
        for (indices, expected, as_const) in [
            (vec![1i32, 3, 0], vec![2.0f32, 4.0, 1.0], false),
            (vec![-1i32, -2, 3], vec![4.0f32, 3.0, 4.0], true),
        ] {
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
            let input: MLOperand = builder.input("x", &desc).unwrap();
            let idesc = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![3]);
            let idx: MLOperand = if as_const {
                builder.constant_from_vec(&idesc, indices.clone()).unwrap()
            } else {
                builder.input("i", &idesc).unwrap()
            };
            let options = rustnn::operator_options::MLGatherOptions {
                axis: 0,
                ..Default::default()
            };
            let output: MLOperand = builder
                .gather_elements_with_options(input, idx, options)
                .unwrap();
            let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();
            let t_x = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
                        .to_writable()
                        .to_readable(),
                )
                .unwrap();
            let t_i = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![3])
                        .to_writable()
                        .to_readable(),
                )
                .unwrap();
            let t_y = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![3]).to_readable(),
                )
                .unwrap();
            context
                .write_tensor(&t_x, &vec![1.0f32, 2.0, 3.0, 4.0])
                .unwrap();
            let mut inputs = BTreeMap::from([("x", &t_x)]);
            if !as_const {
                context.write_tensor(&t_i, &indices).unwrap();
                inputs.insert("i", &t_i);
            }
            context
                .dispatch(&mut graph, &inputs, &BTreeMap::from([("y", &t_y)]))
                .unwrap();
            let mut out = vec![0.0f32; 3];
            context.read_tensor(&t_y, &mut out).unwrap();
            println!("  GatherElements(const={as_const}, {indices:?}) = {out:?}");
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn test_int32_reshape_probe() {
        let mut context = CONTEXT.lock().unwrap();
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![2, 2]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let output: MLOperand = builder
            .reshape(
                input,
                vec![
                    MLDimension::Static(2),
                    MLDimension::Static(2),
                    MLDimension::Static(1),
                ],
            )
            .unwrap();
        let mut graph = match builder.build(&BTreeMap::from([("y", output)])) {
            Ok(g) => g,
            Err(e) => {
                println!("  Int32 Reshape: BUILD-ERR {e}");
                return;
            }
        };
        let t_in = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![2, 2])
                    .to_writable()
                    .to_readable(),
            )
            .unwrap();
        context.write_tensor(&t_in, &vec![1i32, 2, 3, 4]).unwrap();
        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![2, 2, 1]).to_readable(),
            )
            .unwrap();
        match context.dispatch(
            &mut graph,
            &BTreeMap::from([("x", &t_in)]),
            &BTreeMap::from([("y", &t_out)]),
        ) {
            Ok(()) => {
                let mut out = vec![0i32; 4];
                context.read_tensor(&t_out, &mut out).unwrap();
                println!("  Int32 Reshape = {out:?}");
            }
            Err(e) => println!("  Int32 Reshape: RUN-ERR {e}"),
        }
    }

    #[test]
    fn test_int32_add_const() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Int32, vec![4]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let c = builder
            .constant_from_vec(&desc, vec![5i32, 5, 5, 5])
            .unwrap();
        let output: MLOperand = builder.add(input, c).unwrap();
        let mut graph = match builder.build(&BTreeMap::from([("y", output)])) {
            Ok(g) => g,
            Err(e) => {
                println!("  Int32 Add(input, const): BUILD-ERR {e}");
                return;
            }
        };
        let t_in = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![4])
                    .to_writable()
                    .to_readable(),
            )
            .unwrap();
        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Int32, vec![4]).to_readable(),
            )
            .unwrap();
        context
            .write_tensor(&t_in, &vec![10i32, 20, 30, 40])
            .unwrap();
        match context.dispatch(
            &mut graph,
            &BTreeMap::from([("x", &t_in)]),
            &BTreeMap::from([("y", &t_out)]),
        ) {
            Ok(()) => {
                let mut out = vec![0i32; 4];
                context.read_tensor(&t_out, &mut out).unwrap();
                println!("  Int32 Add(input, const) = {out:?}");
            }
            Err(e) => println!("  Int32 Add(input, const): RUN-ERR {e}"),
        }
    }

    #[test]
    fn test_pad_constant_value() {
        let mut context = CONTEXT.lock().unwrap();
        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let input: MLOperand = builder.input("x", &desc).unwrap();
        let options = rustnn::operator_options::MLPadOptions {
            value: Some(serde_json::json!(9.0)),
            ..Default::default()
        };
        let output: MLOperand = builder
            .pad_with_options(input, vec![1, 0], vec![0, 1], options)
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();
        let t_in = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
                    .to_writable()
                    .to_readable(),
            )
            .unwrap();
        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![3, 3]).to_readable(),
            )
            .unwrap();
        context
            .write_tensor(&t_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &t_in)]),
                &BTreeMap::from([("y", &t_out)]),
            )
            .unwrap();
        let mut out = vec![0.0f32; 9];
        context.read_tensor(&t_out, &mut out).unwrap();
        println!("  Pad(constant 9) = {out:?}");
        assert_eq!(out, [9.0f32, 9.0, 9.0, 1.0, 2.0, 9.0, 3.0, 4.0, 9.0]);
    }

    #[test]
    fn test_pad_edge_and_reflection() {
        let mut context = CONTEXT.lock().unwrap();
        for (mode, expected) in [
            (
                net_pad_mode_edge(),
                vec![
                    1.0f32, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0,
                    4.0,
                ],
            ),
            (
                net_pad_mode_reflection(),
                vec![
                    4.0f32, 3.0, 4.0, 3.0, 2.0, 1.0, 2.0, 1.0, 4.0, 3.0, 4.0, 3.0, 2.0, 1.0, 2.0,
                    1.0,
                ],
            ),
        ] {
            let mut builder = MLGraphBuilder::new(&mut context).unwrap();
            let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
            let input: MLOperand = builder.input("x", &desc).unwrap();
            let options = rustnn::operator_options::MLPadOptions {
                mode,
                ..Default::default()
            };
            let output: MLOperand = builder
                .pad_with_options(input, vec![1, 1], vec![1, 1], options)
                .unwrap();
            let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();
            let t_in = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
                        .to_writable()
                        .to_readable(),
                )
                .unwrap();
            let t_out = context
                .create_tensor(
                    &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4, 4]).to_readable(),
                )
                .unwrap();
            context
                .write_tensor(&t_in, &vec![1.0f32, 2.0, 3.0, 4.0])
                .unwrap();
            context
                .dispatch(
                    &mut graph,
                    &BTreeMap::from([("x", &t_in)]),
                    &BTreeMap::from([("y", &t_out)]),
                )
                .unwrap();
            let mut out = vec![0.0f32; 16];
            context.read_tensor(&t_out, &mut out).unwrap();
            println!("  Pad(mode) = {out:?}");
            assert_eq!(out, expected);
        }
    }

    fn net_pad_mode_edge() -> rustnn::operator_enums::MLPaddingMode {
        rustnn::operator_enums::MLPaddingMode::Edge
    }

    fn net_pad_mode_reflection() -> rustnn::operator_enums::MLPaddingMode {
        rustnn::operator_enums::MLPaddingMode::Reflection
    }

    #[test]
    fn test_const_only_graph_output() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let a = builder
            .constant_from_vec(&desc, vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        let b = builder
            .constant_from_vec(&desc, vec![10.0f32, 20.0, 30.0, 40.0])
            .unwrap();
        let output: MLOperand = builder.add(a, b).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4]).to_readable(),
            )
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::new(),
                &BTreeMap::from([("y", &t_out)]),
            )
            .unwrap();
        let mut out = vec![0.0f32; 4];
        context.read_tensor(&t_out, &mut out).unwrap();
        println!("  Add(const, const) = {:?}", out);
        assert_eq!(out, [11.0f32, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn test_add_const_with_input() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_in = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
        let input: MLOperand = builder.input("x", &desc_in).unwrap();
        let c = builder
            .constant_from_vec(&desc_in, vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        let output: MLOperand = builder.add(input, c).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
            .to_writable()
            .to_readable();
        let t_in = context.create_tensor(&tdesc).unwrap();
        let t_out = context
            .create_tensor(
                &MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4]).to_readable(),
            )
            .unwrap();
        context
            .write_tensor(&t_in, &vec![10.0f32, 20.0, 30.0, 40.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &t_in)]),
                &BTreeMap::from([("y", &t_out)]),
            )
            .unwrap();
        let mut out = vec![0.0f32; 4];
        context.read_tensor(&t_out, &mut out).unwrap();
        println!("  Add(input, const) = {:?}", out);
        assert_eq!(out, [11.0f32, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn test_mul_broadcast() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_a = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 3]);
        let desc_b = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![3]);
        let a: MLOperand = builder.input("a", &desc_a).unwrap();
        let b: MLOperand = builder.input("b", &desc_b).unwrap();
        let output: MLOperand = builder.mul(a, b).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_a = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 3])
            .to_writable()
            .to_readable();
        let tdesc_b = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![3])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 3]).to_readable();
        let tensor_a = context.create_tensor(&tdesc_a).unwrap();
        let tensor_b = context.create_tensor(&tdesc_b).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_a, &vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        context
            .write_tensor(&tensor_b, &vec![10.0f32, 100.0, 1000.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("a", &tensor_a), ("b", &tensor_b)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 6];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Mul([[1,2,3],[4,5,6]], [10,100,1000]) = {:?}", out_data);
        assert_eq!(out_data, [10.0f32, 200.0, 3000.0, 40.0, 500.0, 6000.0]);
    }

    #[test]
    fn test_reduce_sum_axis1_keepdims() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x2 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 2]);
        let input: MLOperand = builder.input("x", &desc_2x2).unwrap();
        let reduce_opts = MLReduceOptions {
            axes: Some(vec![1]),
            keep_dimensions: true,
            ..Default::default()
        };
        let output: MLOperand = builder.reduce_sum_with_options(input, reduce_opts).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 2])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 1]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 4.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 2];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!(
            "  ReduceSum([[1,2],[3,4]], axis=1, keepDims) = {:?}",
            out_data
        );
        assert_eq!(out_data, [3.0f32, 7.0]);
    }

    #[test]
    fn test_softmax_axis1() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let desc_2x3 = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![2, 3]);
        let input: MLOperand = builder.input("x", &desc_2x3).unwrap();
        let output: MLOperand = builder.softmax(input, 1).unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_in = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 3])
            .to_writable()
            .to_readable();
        let tdesc_out =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![2, 3]).to_readable();
        let tensor_in = context.create_tensor(&tdesc_in).unwrap();
        let tensor_out = context.create_tensor(&tdesc_out).unwrap();

        context
            .write_tensor(&tensor_in, &vec![1.0f32, 2.0, 3.0, 1.0, 2.0, 3.0])
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_in)]),
                &BTreeMap::from([("y", &tensor_out)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 6];
        context.read_tensor(&tensor_out, &mut out_data).unwrap();
        println!("  Softmax([[1,2,3],[1,2,3]], axis=1) = {:?}", out_data);
        let expected = [0.0900f32, 0.2447, 0.6652, 0.0900, 0.2447, 0.6652];
        assert!(
            out_data
                .iter()
                .zip(expected.iter())
                .all(|(got, want)| (got - want).abs() < 1e-2),
            "Softmax axis 1 precision: got {out_data:?}, expected {expected:?}"
        );
    }

    #[test]
    fn test_conv2d_stride2() {
        let mut context = CONTEXT.lock().unwrap();

        let mut builder = MLGraphBuilder::new(&mut context).unwrap();
        let input_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 4, 4]);
        let filter_desc = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 2, 2]);
        let input: MLOperand = builder.input("x", &input_desc).unwrap();
        let filter: MLOperand = builder
            .constant_from_vec(&filter_desc, vec![1.0f32, 0.0, 0.0, 1.0])
            .unwrap();
        let conv_opts = MLConv2dOptions {
            strides: vec![2, 2],
            ..Default::default()
        };
        let output: MLOperand = builder
            .conv2d_with_options(input, filter, conv_opts)
            .unwrap();
        let mut graph = builder.build(&BTreeMap::from([("y", output)])).unwrap();

        let tdesc_input = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 4, 4])
            .to_writable()
            .to_readable();
        let tdesc_output =
            MLTensorDescriptor::new(MLOperandDataType::Float32, vec![1, 1, 2, 2]).to_readable();
        let tensor_input = context.create_tensor(&tdesc_input).unwrap();
        let tensor_output = context.create_tensor(&tdesc_output).unwrap();

        context
            .write_tensor(
                &tensor_input,
                &vec![
                    1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                    15.0, 16.0,
                ],
            )
            .unwrap();
        context
            .dispatch(
                &mut graph,
                &BTreeMap::from([("x", &tensor_input)]),
                &BTreeMap::from([("y", &tensor_output)]),
            )
            .unwrap();

        let mut out_data = vec![0.0f32; 4];
        context.read_tensor(&tensor_output, &mut out_data).unwrap();
        println!("  Conv2d(4x4, identity, stride 2) = {:?}", out_data);
        assert_eq!(out_data, [7.0f32, 11.0, 23.0, 27.0]);
    }
}
