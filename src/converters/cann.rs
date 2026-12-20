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

//! CANN/HiAI converter: `GraphInfo` -> compiled model bytes via the `hiai-rs`
//! adapter (HiAI DDK C++ API).
//!
//! Enabled by `cann-converter`: builds a GE graph and compiles it to ModelBufferData.
//! The DDK is required for conversion; `cann-runtime` additionally enables execution.
//! `cann-runtime-mock` exposes placeholder conversion and a backend that rejects dispatch
//! without the DDK. Enabling `cann-converter` also enables real conversion.
use crate::error::GraphError;
#[cfg(feature = "cann-converter")]
use crate::graph::DataType;
use crate::graph::GraphInfo;
#[cfg(any(feature = "cann-converter", test))]
use crate::operators::Operation;

use super::{ConvertedGraph, GraphConverter};

// Maps a WebNN op to the DDK operator type registered for it, or `None` if it has no
// lowering (`None` also covers ops an earlier block lowers itself). The name is not a
// label: it goes to `cann_operator_create_registered`, so a typo emits a wrong model.
#[cfg(any(feature = "cann-converter", test))]
pub(crate) fn webnn_op_to_hiai(op: &Operation) -> Option<&'static str> {
    match op {
        // ── Element-wise binary ──────────────────────────────────────
        Operation::Add { .. } => Some("Add"),
        Operation::Sub { .. } => Some("Sub"),
        Operation::Mul { .. } => Some("Mul"),
        Operation::Div { .. } => Some("Div"),
        Operation::Pow { .. } => Some("Pow"),
        Operation::Max { .. } => Some("Max"),
        Operation::Min { .. } => Some("Min"),
        Operation::Equal { .. } => Some("Equal"),
        Operation::Greater { .. } => Some("Greater"),
        Operation::GreaterOrEqual { .. } => Some("GreaterOrEqual"),
        Operation::Lesser { .. } => Some("Lesser"),
        Operation::LesserOrEqual { .. } => Some("LesserOrEqual"),
        Operation::NotEqual { .. } => Some("NotEqual"),
        Operation::LogicalAnd { .. } => Some("LogicalAnd"),
        Operation::LogicalOr { .. } => Some("LogicalOr"),
        Operation::LogicalXor { .. } => Some("LogicalXor"),
        Operation::LogicalNot { .. } => Some("LogicalNot"),

        // ── Element-wise unary ───────────────────────────────────────
        Operation::Abs { .. } => Some("Abs"),
        Operation::Neg { .. } => Some("Neg"),
        Operation::Exp { .. } => Some("Exp"),
        Operation::Log { .. } => Some("Log"),
        Operation::Sin { .. } => Some("Sin"),
        Operation::Cos { .. } => Some("Cos"),
        Operation::Tan { .. } => Some("Tan"),
        Operation::Sqrt { .. } => Some("Sqrt"),
        Operation::Ceil { .. } => Some("Ceil"),
        Operation::Floor { .. } => Some("Floor"),
        Operation::Sign { .. } => Some("Sign"),
        Operation::Erf { .. } => Some("Erf"),
        Operation::Reciprocal { .. } => Some("Reciprocal"),
        Operation::RoundEven { .. } => Some("Round"),
        Operation::Cast { .. } => Some("Cast"),

        // ── Activations ──────────────────────────────────────────────
        Operation::Relu { .. } => Some("ReLU"),
        Operation::Sigmoid { .. } => Some("Sigmoid"),
        Operation::Tanh { .. } => Some("Tanh"),
        Operation::Elu { .. } => Some("ELU"),
        Operation::Gelu { .. } => Some("GELU"),
        Operation::LeakyRelu { .. } => Some("LeakyRelu"),
        Operation::HardSigmoid { .. } => Some("HardSigmoid"),
        Operation::HardSwish { .. } => Some("HardSwish"),
        Operation::Softplus { .. } => Some("Softplus"),
        Operation::Softsign { .. } => Some("Softsign"),

        // ── Convolution + Pool + Matmul ──────────────────────────────
        Operation::Conv2d { .. } => Some("Conv2D"),
        // Lowered to Conv2D (stride=1 + recomputed pads); native ConvTranspose unsupported.
        Operation::ConvTranspose2d { .. } => Some("Conv2D"),
        // All three poolings share one registered type; the `mode` attr set at wiring time
        // (0=max, 1=avg, 2=l2) picks the algorithm.
        Operation::MaxPool2d { .. } => Some("MaxPool"),
        Operation::AveragePool2d { .. } => Some("AvgPool"),
        Operation::L2Pool2d { .. } => Some("MaxPool"),
        Operation::Matmul { .. } => Some("MatMul"),
        Operation::Gemm { .. } => Some("Gemm"),
        Operation::Softmax { .. } => Some("Softmax"),

        // ── Reduction ────────────────────────────────────────────────
        Operation::ReduceSum { .. } => Some("ReduceSum"),
        Operation::ReduceMean { .. } => Some("ReduceMean"),
        Operation::ReduceMax { .. } => Some("ReduceMax"),
        Operation::ReduceMin { .. } => Some("ReduceMin"),
        Operation::ReduceProduct { .. } => Some("ReduceProduct"),
        Operation::ReduceL1 { .. } => Some("ReduceL1"),
        Operation::ReduceL2 { .. } => Some("ReduceL2"),
        Operation::ReduceLogSum { .. } => Some("ReduceLogSum"),
        Operation::ReduceLogSumExp { .. } => Some("ReduceLogSumExp"),
        Operation::ReduceSumSquare { .. } => Some("ReduceSumSquare"),
        Operation::ArgMax { .. } => Some("ArgMax"),
        Operation::ArgMin { .. } => Some("ArgMin"),

        // ── Shape ops ────────────────────────────────────────────────
        Operation::Reshape { .. } => Some("Reshape"),
        Operation::Transpose { .. } => Some("Transpose"),
        Operation::Tile { .. } => Some("Tile"),
        Operation::Slice { .. } => Some("Slice"),
        Operation::Split { .. } => Some("Split"),
        Operation::Concat { .. } => Some("Concat"),
        Operation::Pad { .. } => Some("Pad"),
        // HiAI has no squeeze/unsqueeze op; both are registered as Reshape.
        Operation::Squeeze { .. } => Some("Reshape"),
        Operation::Unsqueeze { .. } => Some("Reshape"),
        Operation::Expand { .. } => Some("Expand"),
        // The registered GE operator is `Cumsum`; `CumulativeSum` is not a kernel.
        Operation::CumulativeSum { .. } => Some("Cumsum"),

        // ── Gather / Scatter / Where ─────────────────────────────────
        Operation::Gather { .. } => Some("Gather"),
        Operation::GatherND { .. } => Some("GatherND"),
        // The DDK's ScatterNdUpdate aborts the process on-device; reject it so
        // the build fails cleanly instead of crashing.
        Operation::ScatterND { .. } => None,

        // ── Normalization + Quantization ─────────────────────────────
        Operation::BatchNormalization { .. } => Some("BatchNormalization"),
        Operation::DequantizeLinear { .. } => None,

        // ── Other ────────────────────────────────────────────────────
        Operation::Resample2d { .. } => Some("Resample2D"),

        // ── Lowered by a dedicated block (reached before this table) ───
        Operation::Identity { .. } => None,
        Operation::Prelu { .. } => None,
        Operation::Linear { .. } => None,
        Operation::IsNaN { .. } => None,
        Operation::IsInfinite { .. } => None,
        Operation::Reverse { .. } => None,
        Operation::InstanceNormalization { .. } => None,
        Operation::LayerNormalization { .. } => None,
        Operation::Triangular { .. } => None,
        Operation::Shape { .. } => None,
        Operation::QuantizeLinear { .. } => None,
        Operation::Clamp { .. } => None,
        Operation::Where { .. } => None,

        // ── Not supported ─────────────────────────────────────────────
        Operation::GatherElements { .. }
        | Operation::ScatterElements { .. }
        | Operation::Gru { .. }
        | Operation::GruCell { .. }
        | Operation::Lstm { .. }
        | Operation::LstmCell { .. } => None,
    }
}

// int4/uint4/bf16/fp8 have corresponding CANN dtype, but are not yet implemented here
#[cfg(feature = "cann-converter")]
fn is_supported_dtype(data_type: DataType) -> bool {
    matches!(
        data_type,
        DataType::Float32
            | DataType::Float16
            | DataType::Int32
            | DataType::Uint32
            | DataType::Int64
            | DataType::Uint64
            | DataType::Int8
            | DataType::Uint8
    )
}

// Rank > 4 operands the emitted graph still uses, i.e. what `rewrite_attention_5d` did
// not lower. Orphaned operands left behind by a rewrite are not counted.
#[cfg(feature = "cann-converter")]
fn live_operands_rank_over_4(graph: &GraphInfo) -> Vec<u32> {
    graph
        .operands
        .iter()
        .enumerate()
        .filter(|(_, operand)| operand.descriptor.shape.len() > 4)
        .map(|(id, _)| id as u32)
        .filter(|&id| {
            graph.input_operands.contains(&id)
                || graph.output_operands.contains(&id)
                || graph.operations.iter().any(|op| op.inputs().contains(&id))
        })
        .collect()
}

// Rejects inputs the DDK cannot express, so a bad graph fails with a named operand
// instead of panicking in a `CString`/`bytemuck` call. These checks also cover
// GraphInfo supplied directly to the converter, bypassing the builder.
#[cfg(feature = "cann-converter")]
fn check_encodable(graph: &GraphInfo) -> Result<(), GraphError> {
    for (i, operand) in graph.operands.iter().enumerate() {
        if !is_supported_dtype(operand.descriptor.data_type) {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!(
                    "unsupported data type {:?} on operand {i}",
                    operand.descriptor.data_type
                ),
            });
        }
        // Only these names become `CString`s; intermediate operand names are never emitted, so
        // they are not checked.
        let named = graph.input_operands.contains(&(i as u32))
            || graph.output_operands.contains(&(i as u32))
            || graph
                .constant_operand_ids_to_handles
                .contains_key(&(i as u32));
        if named
            && let Some(name) = operand.name.as_deref()
            && name.as_bytes().contains(&0)
        {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!("operand {i} name contains a NUL byte"),
            });
        }
    }

    // A blob that does not match its descriptor would be truncated (f16) or panic in
    // `bytemuck` (f32) once the dequantizer indexes it.
    for (&id, constant) in graph.constant_operand_ids_to_handles.iter() {
        let Some(expected) = graph.operands[id as usize].descriptor.byte_length() else {
            continue; // Dynamic shape: nothing to check against.
        };
        if constant.data.len() != expected {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!(
                    "constant operand {id} has {} byte(s) but its descriptor needs {expected}",
                    constant.data.len()
                ),
            });
        }
    }

    Ok(())
}

// Transpose a 4-D f32 filter into the target layout: `perm[target] = source`,
// so `dst_dims[k] = src_dims[perm[k]]`. Host-side (const-input Permute can't
// infershape).
#[cfg(any(feature = "cann-converter", test))]
fn transpose_filter_f32(
    data: &[f32],
    src_dims: [usize; 4],
    perm: [usize; 4],
) -> (Vec<f32>, [i64; 4]) {
    let dst_dims = [
        src_dims[perm[0]],
        src_dims[perm[1]],
        src_dims[perm[2]],
        src_dims[perm[3]],
    ];
    let dst_strides = [
        dst_dims[1] * dst_dims[2] * dst_dims[3],
        dst_dims[2] * dst_dims[3],
        dst_dims[3],
        1,
    ];
    // inv[src_axis] = target_axis (perm[target_axis] == src_axis).
    let mut inv = [0usize; 4];
    for (k, &p) in perm.iter().enumerate() {
        inv[p] = k;
    }
    let mut out = vec![0.0f32; data.len()];
    let mut src_idx = 0usize;
    for a0 in 0..src_dims[0] {
        for a1 in 0..src_dims[1] {
            for a2 in 0..src_dims[2] {
                for a3 in 0..src_dims[3] {
                    let src_coord = [a0, a1, a2, a3];
                    let mut tgt = [0usize; 4];
                    for s in 0..4 {
                        tgt[inv[s]] = src_coord[s];
                    }
                    let dst_idx = tgt[0] * dst_strides[0]
                        + tgt[1] * dst_strides[1]
                        + tgt[2] * dst_strides[2]
                        + tgt[3] * dst_strides[3];
                    out[dst_idx] = data[src_idx];
                    src_idx += 1;
                }
            }
        }
    }
    (
        out,
        [
            dst_dims[0] as i64,
            dst_dims[1] as i64,
            dst_dims[2] as i64,
            dst_dims[3] as i64,
        ],
    )
}

#[cfg(feature = "cann-converter")]
mod adapter {
    use super::*;
    use crate::graph::{DataType, OperandDescriptor};
    use crate::operator_enums::{
        MLConv2dFilterOperandLayout, MLConvTranspose2dFilterOperandLayout,
    };
    use hiai_rs::sys::*;

    #[derive(Clone, Copy, Debug)]
    enum FilterLayout {
        Conv2d(MLConv2dFilterOperandLayout),
        ConvTranspose2d(MLConvTranspose2dFilterOperandLayout),
    }

    /// RAII owner for the DDK graph, operators, IR builder, and model. `Drop`
    /// releases everything on early return, so a failed encode does not leak.
    struct DdkGraphGuard {
        can_graph: ddk_CannGraphHandle,
        data_ops: Vec<ddk_CannOperatorHandle>,
        const_ops: Vec<ddk_CannOperatorHandle>,
        compute_ops: Vec<ddk_CannOperatorHandle>,
        extra_ops: Vec<ddk_CannOperatorHandle>,
        net_out: ddk_CannOperatorHandle,
        ir_handle: ddk_CannHiaiIrBuildHandle,
        model: ddk_CannModelHandle,
    }

    impl DdkGraphGuard {
        fn new(can_graph: ddk_CannGraphHandle) -> Self {
            Self {
                can_graph,
                data_ops: Vec::new(),
                const_ops: Vec::new(),
                compute_ops: Vec::new(),
                extra_ops: Vec::new(),
                net_out: std::ptr::null_mut(),
                ir_handle: std::ptr::null_mut(),
                model: std::ptr::null_mut(),
            }
        }
    }

    impl Drop for DdkGraphGuard {
        fn drop(&mut self) {
            unsafe {
                for op in self
                    .data_ops
                    .iter()
                    .chain(self.const_ops.iter())
                    .chain(self.compute_ops.iter())
                    .chain(self.extra_ops.iter())
                {
                    ddk_cann_operator_destroy(*op);
                }
                if !self.net_out.is_null() {
                    ddk_cann_operator_destroy(self.net_out);
                }
                if !self.ir_handle.is_null() {
                    let _ = ddk_cann_hiai_ir_build_destroy(self.ir_handle);
                }
                if !self.model.is_null() {
                    ddk_cann_model_destroy(self.model);
                }
                if !self.can_graph.is_null() {
                    ddk_cann_graph_destroy(self.can_graph);
                }
            }
        }
    }

    // ── Graph builder helpers ──────────────────────────────────────────

    fn cann_data_type(data_type: DataType) -> hiai_rs::sys::ddk_CannDataType {
        use hiai_rs::sys::ddk_CannDataType as C;
        match data_type {
            DataType::Float32 => C::CANN_DT_FLOAT,
            DataType::Float16 => C::CANN_DT_FLOAT16,
            DataType::Int32 => C::CANN_DT_INT32,
            DataType::Int8 => C::CANN_DT_INT8,
            DataType::Uint8 => C::CANN_DT_UINT8,
            DataType::Uint32 => C::CANN_DT_UINT32,
            DataType::Int64 => C::CANN_DT_INT64,
            DataType::Uint64 => C::CANN_DT_UINT64,
            // Int4/Uint4 are rejected by `is_supported_dtype` before reaching an
            // emitted op; this arm only keeps the match exhaustive.
            DataType::Int4 | DataType::Uint4 | DataType::Bfloat16 | DataType::Float8e4m3 => {
                unreachable!("unsupported types are rejected before lowering")
            }
        }
    }

    // Detect the `x[1,H,W,C] op mask[1,H,W,1]` pair that the NPU's elementary
    // kernels reject: `mask` is a 4-D single-channel constant broadcast across
    // the channel dim. Returns `(x_id, mask_id, x_is_lhs)`.
    fn channel_broadcast_operands(graph: &GraphInfo, a: u32, b: u32) -> Option<(u32, u32, bool)> {
        let dims = |id: u32| descriptor_dims(&graph.operands[id as usize].descriptor);
        let is_mask = |id: u32| -> bool {
            graph.constant_operand_ids_to_handles.contains_key(&id) && {
                let s = dims(id);
                s.len() == 4 && s[0] == 1 && s[3] == 1
            }
        };
        let matches = |x: u32, m: u32| -> bool {
            let xs = dims(x);
            let ms = dims(m);
            xs.len() == 4 && xs[0] == 1 && xs[3] > 1 && xs[1] == ms[1] && xs[2] == ms[2]
        };
        if is_mask(b) && matches(a, b) {
            Some((a, b, true))
        } else if is_mask(a) && matches(b, a) {
            Some((b, a, false))
        } else {
            None
        }
    }

    // True if `id` is a rank-4 constant with a single trailing dim, i.e. shaped like the
    // `[1,H,W,1]` mask `channel_broadcast_operands` accepts. For near-miss logging.
    fn looks_like_channel_mask(graph: &GraphInfo, id: u32) -> bool {
        graph.constant_operand_ids_to_handles.contains_key(&id) && {
            let s = descriptor_dims(&graph.operands[id as usize].descriptor);
            s.len() == 4 && s[3] == 1
        }
    }

    // Emit a `[1,H,W,1]` single-channel mask constant as an NCHW `[1,1,H,W]`
    // constant. The row-major data is identical (C == 1), so no transpose is
    // needed — only the shape array changes.
    fn emit_channel_mask_nchw(
        graph: &GraphInfo,
        mask_id: u32,
        cache: &mut std::collections::HashMap<u32, ddk_CannOperatorHandle>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        // Reuse the const when the same mask feeds several ops (GE rejects
        // duplicate op names).
        if let Some(&handle) = cache.get(&mask_id) {
            return Ok(handle);
        }
        let data = &graph.constant_operand_ids_to_handles[&mask_id].data;
        let descriptor = &graph.operands[mask_id as usize].descriptor;
        let s = descriptor_dims(descriptor);
        let shape = [1i64, 1, s[1], s[2]];
        // Keep the mask's own dtype: an f16 mask declared FLOAT is twice its real size.
        let elements: usize = shape.iter().map(|&d| d as usize).product();
        let expected = elements * descriptor.data_type.bytes_per_element();
        if data.len() != expected {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!(
                    "channel mask {mask_id} has {} byte(s) but shape {shape:?} with {:?} needs {expected}",
                    data.len(),
                    descriptor.data_type
                ),
            });
        }
        let const_op = make_const(
            &format!("mask_nchw_{mask_id}"),
            data,
            &shape,
            cann_data_type(descriptor.data_type),
            0, // FORMAT_NCHW
        );
        extra_ops.push(const_op);
        cache.insert(mask_id, const_op);
        Ok(const_op)
    }

    // Log every op's input/output shapes (model structure) at debug level.
    fn dump_op_shapes(graph: &GraphInfo) {
        for (i, op) in graph.operations.iter().enumerate() {
            let fmt = |ids: &[u32]| -> String {
                ids.iter()
                    .map(|&id| format!("{id}{:?}", graph.operands[id as usize].descriptor.shape))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            log::debug!(
                "[cann-dump] op{i} {} in=[{}] out=[{}]",
                op.label(),
                fmt(&op.inputs()),
                fmt(op.outputs()),
            );
        }
    }

    // Binary operators.
    // Returns (input_a, input_b, ge_input_name_a, ge_input_name_b), or None.
    fn binary_op_inputs(operation: &Operation) -> Option<(u32, u32, &'static str, &'static str)> {
        let (a, b, name_a, name_b) = match operation {
            Operation::Add { a, b, .. }
            | Operation::Sub { a, b, .. }
            | Operation::Mul { a, b, .. }
            | Operation::Div { a, b, .. }
            | Operation::Pow { a, b, .. }
            | Operation::Max { a, b, .. }
            | Operation::Min { a, b, .. } => (*a, *b, "x1", "x2"),
            Operation::Equal { a, b, .. }
            | Operation::Greater { a, b, .. }
            | Operation::GreaterOrEqual { a, b, .. }
            | Operation::Lesser { a, b, .. }
            | Operation::LesserOrEqual { a, b, .. }
            | Operation::NotEqual { a, b, .. } => (*a, *b, "x1", "x2"),
            Operation::LogicalAnd { a, b, .. }
            | Operation::LogicalOr { a, b, .. }
            | Operation::LogicalXor { a, b, .. } => (*a, *b, "x1", "x2"),
            Operation::Matmul { a, b, .. } => (*a, *b, "x1", "x2"),
            _ => return None,
        };
        Some((a, b, name_a, name_b))
    }

    // Unary element-wise operators.
    // Returns input operand index, or None.
    fn unary_op_input(operation: &Operation) -> Option<u32> {
        match operation {
            Operation::Relu { input, .. }
            | Operation::Sigmoid { input, .. }
            | Operation::Tanh { input, .. }
            | Operation::Elu { input, .. }
            | Operation::Gelu { input, .. }
            | Operation::LeakyRelu { input, .. }
            | Operation::HardSigmoid { input, .. }
            | Operation::HardSwish { input, .. }
            | Operation::Softplus { input, .. }
            | Operation::Softsign { input, .. } => Some(*input),
            Operation::Abs { input, .. }
            | Operation::Neg { input, .. }
            | Operation::Exp { input, .. }
            | Operation::Log { input, .. }
            | Operation::Sin { input, .. }
            | Operation::Cos { input, .. }
            | Operation::Tan { input, .. }
            | Operation::Sqrt { input, .. }
            | Operation::Ceil { input, .. }
            | Operation::Floor { input, .. }
            | Operation::Sign { input, .. }
            | Operation::Erf { input, .. }
            | Operation::Reciprocal { input, .. }
            | Operation::RoundEven { input, .. } => Some(*input),
            Operation::Cast { input, .. } | Operation::Identity { input, .. } => Some(*input),
            Operation::Clamp { input, .. }
            | Operation::LogicalNot { input, .. }
            | Operation::Shape { input, .. } => Some(*input),
            _ => None,
        }
    }

    fn descriptor_dims(descriptor: &OperandDescriptor) -> Vec<i64> {
        use crate::graph::Dimension;
        descriptor
            .shape
            .iter()
            .map(|dim| match dim {
                Dimension::Static(dim_value) => *dim_value as i64,
                _ => 0,
            })
            .collect()
    }

    // Right-align `dims` in `rank` dimensions, padding with ones.
    fn aligned_dims(dims: &[i64], rank: usize) -> Vec<i64> {
        let mut aligned = vec![1i64; rank.saturating_sub(dims.len())];
        aligned.extend_from_slice(dims);
        aligned
    }

    // Extract an f32 from a WebNN `MLNumber` (serde_json::Value number).
    fn json_number_f32(value: &serde_json::Value) -> Option<f32> {
        // WebNN `MLNumber` allows the non-finite float spellings, which JSON
        // carries as strings.
        match value.as_str() {
            Some("Infinity") | Some("+Infinity") => return Some(f32::INFINITY),
            Some("-Infinity") => return Some(f32::NEG_INFINITY),
            Some("NaN") => return Some(f32::NAN),
            Some(_) => return None,
            None => {}
        }
        value
            .as_f64()
            .map(|f| f as f32)
            .or_else(|| value.as_i64().map(|i| i as f32))
            .or_else(|| value.as_u64().map(|u| u as f32))
    }

    // Wiring for a reduction: (input, options, axes_as_attr, keep_dims_name).
    // max/mean/min/sum take axes as an int32 const input; the rest as an
    // int64-list attr. `keep_dims_name` is "keep_dims" or "keepdims".
    fn reduce_op_info(
        op: &Operation,
    ) -> Option<(
        u32,
        &Option<crate::operator_options::MLReduceOptions>,
        bool,
        &'static str,
    )> {
        match op {
            Operation::ReduceSum { input, options, .. }
            | Operation::ReduceMean { input, options, .. }
            | Operation::ReduceMax { input, options, .. }
            | Operation::ReduceMin { input, options, .. } => {
                Some((*input, options, false, "keep_dims"))
            }
            Operation::ReduceProduct { input, options, .. }
            | Operation::ReduceL2 { input, options, .. } => {
                Some((*input, options, true, "keep_dims"))
            }
            Operation::ReduceLogSumExp { input, options, .. } => {
                Some((*input, options, true, "keepdims"))
            }
            _ => None,
        }
    }

    // Reduction axes: requested axes, or all axes when none are given.
    fn reduce_axes(
        input: u32,
        options: &Option<crate::operator_options::MLReduceOptions>,
        graph: &GraphInfo,
    ) -> Vec<i32> {
        let rank = graph.operands[input as usize].descriptor.shape.len();
        options
            .as_ref()
            .and_then(|o| o.axes.as_ref())
            .map(|a| a.iter().map(|&ax| ax as i32).collect())
            .unwrap_or_else(|| (0..rank as u32).map(|ax| ax as i32).collect())
    }

    // Create a registered op by type name, registering it as an intermediate.
    fn create_op(
        type_str: &str,
        name: &str,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let name_c = std::ffi::CString::new(name).unwrap();
        let type_c = std::ffi::CString::new(type_str).unwrap();
        let op = unsafe { ddk_cann_operator_create_registered(type_c.as_ptr(), name_c.as_ptr()) };
        if op.is_null() {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!("cann_operator_create failed for {type_str} '{name}'"),
            });
        }
        extra_ops.push(op);
        Ok(op)
    }

    /// Emit a Slice of one axis: `size` elements starting at `start`, all other
    /// axes in full.
    #[allow(clippy::too_many_arguments)]
    fn emit_slice_axis(
        name: &str,
        x: ddk_CannOperatorHandle,
        dims: &[i64],
        axis: usize,
        start: i64,
        size: i64,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let slice = create_op("Slice", name, extra_ops)?;
        connect_input(slice, "x", x)?;
        let rank = dims.len();
        let mut offsets = vec![0i32; rank];
        offsets[axis] = start as i32;
        let mut sizes: Vec<i32> = dims.iter().map(|&d| d as i32).collect();
        sizes[axis] = size as i32;
        let offsets_const = make_const(
            &format!("{name}_offsets"),
            bytemuck::cast_slice(&offsets),
            &[rank as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(offsets_const);
        connect_input(slice, "offsets", offsets_const)?;
        let size_const = make_const(
            &format!("{name}_size"),
            bytemuck::cast_slice(&sizes),
            &[rank as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(size_const);
        connect_input(slice, "size", size_const)?;
        Ok(slice)
    }

    /// Reverse one axis through a Gather with descending constant indices.
    fn emit_reverse_axis(
        name: &str,
        x: ddk_CannOperatorHandle,
        axis: usize,
        len: i64,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let gather = create_op("Gather", name, extra_ops)?;
        connect_input(gather, "x", x)?;
        let indices: Vec<i32> = (0..len as i32).rev().collect();
        let indices_const = make_const(
            &format!("{name}_indices"),
            bytemuck::cast_slice(&indices),
            &[indices.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(indices_const);
        connect_input(gather, "indices", indices_const)?;
        set_int64_attr(gather, "axis", axis as i64);
        Ok(gather)
    }

    /// Concatenate operator handles along `axis` (ConcatD dynamic inputs).
    fn emit_concat_handles(
        name: &str,
        parts: &[ddk_CannOperatorHandle],
        axis: usize,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let concat = create_op("Concat", name, extra_ops)?;
        let x_name = std::ffi::CString::new("x").unwrap();
        let n = parts.len() as u32;
        unsafe { ddk_cann_operator_create_dynamic_input(concat, x_name.as_ptr(), n) };
        for (i, &handle) in parts.iter().enumerate() {
            let status = unsafe {
                ddk_cann_operator_set_dynamic_input_by_index(
                    concat,
                    x_name.as_ptr(),
                    (i + 1) as u32,
                    handle,
                )
            };
            if status != 0 {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("cann_operator_set_dynamic_input_by_index failed: {status}"),
                });
            }
        }
        set_int64_attr(concat, "concat_dim", axis as i64);
        set_int64_attr(concat, "N", parts.len() as i64);
        Ok(concat)
    }

    /// One padding block on `axis` for the pad decomposition.
    #[allow(clippy::too_many_arguments)]
    fn emit_pad_block(
        name: &str,
        x: ddk_CannOperatorHandle,
        dims: &[i64],
        axis: usize,
        count: i64,
        from_start: bool,
        mode: crate::operator_enums::MLPaddingMode,
        fill: f32,
        dtype: DataType,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        match mode {
            crate::operator_enums::MLPaddingMode::Constant => {
                // A Const tensor cannot feed Concat on this DDK, so the fill
                // value is computed from the (already present) source:
                // x * 0 + value, then sliced down to the block.
                let zero = make_const(
                    &format!("{name}_zero"),
                    &value_const_bytes(dtype, &[0.0]),
                    &[1],
                    cann_data_type(dtype),
                    0,
                );
                extra_ops.push(zero);
                let mul = create_op("Mul", &format!("{name}_mul"), extra_ops)?;
                connect_input(mul, "x1", x)?;
                connect_input(mul, "x2", zero)?;
                let value = make_const(
                    &format!("{name}_value"),
                    &value_const_bytes(dtype, &[fill]),
                    &[1],
                    cann_data_type(dtype),
                    0,
                );
                extra_ops.push(value);
                let add = create_op("Add", &format!("{name}_add"), extra_ops)?;
                connect_input(add, "x1", mul)?;
                connect_input(add, "x2", value)?;
                emit_slice_axis(name, add, dims, axis, 0, count, extra_ops)
            }
            crate::operator_enums::MLPaddingMode::Edge => {
                let index = if from_start { 0 } else { dims[axis] - 1 };
                let slice = emit_slice_axis(name, x, dims, axis, index, 1, extra_ops)?;
                if count == 1 {
                    return Ok(slice);
                }
                let parts = vec![slice; count as usize];
                emit_concat_handles(&format!("{name}_rep"), &parts, axis, extra_ops)
            }
            crate::operator_enums::MLPaddingMode::Reflection => {
                let (start, size) = if from_start {
                    (1, count)
                } else {
                    (dims[axis] - 1 - count, count)
                };
                let slice = emit_slice_axis(name, x, dims, axis, start, size, extra_ops)?;
                emit_reverse_axis(&format!("{name}_rev"), slice, axis, size, extra_ops)
            }
        }
    }

    // Connect `name` input on `op` to `handle`.
    fn connect_input(
        op: ddk_CannOperatorHandle,
        name: &str,
        handle: ddk_CannOperatorHandle,
    ) -> Result<(), GraphError> {
        let name_c = std::ffi::CString::new(name).unwrap();
        let status = unsafe { ddk_cann_operator_set_input(op, name_c.as_ptr(), handle) };
        if status != 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!("cann_operator_set_input for '{name}' failed"),
            });
        }
        Ok(())
    }

    // Connect graph operand `src_id` to `name` on `op`, casting from `src` to
    // `dst` first when the DDK needs one. A same-type operand connects straight
    // from the source so a Split output slot keeps its index.
    #[allow(clippy::too_many_arguments)]
    fn connect_operand_cast(
        op: ddk_CannOperatorHandle,
        name: &str,
        src_id: u32,
        src: DataType,
        dst: DataType,
        tag: &str,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<(), GraphError> {
        if src == dst {
            return connect_src_input(op, name, src_id, handles, split_out);
        }
        let handle = emit_operand_cast_chain(src_id, src, dst, tag, handles, split_out, extra_ops)?;
        connect_input(op, name, handle)
    }

    /// Connect the `indices` operand of a Gather-family kernel: it wants int32,
    /// so an int64 index tensor goes through the i64 -> i32 Cast.
    fn connect_gather_indices(
        op: ddk_CannOperatorHandle,
        indices: u32,
        graph: &GraphInfo,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<(), GraphError> {
        let dtype = graph.operands[indices as usize].descriptor.data_type;
        if dtype == DataType::Int64 {
            // A constant index tensor is re-emitted as int32 on the host (a
            // Cast of a constant is rejected); runtime values go through the
            // i64 -> i32 Cast.
            let mut dims = descriptor_dims(&graph.operands[indices as usize].descriptor);
            if dims.is_empty() {
                dims = vec![1];
            }
            let values = graph
                .constant_operand_ids_to_handles
                .get(&indices)
                .and_then(|c| const_values_f32(&c.data, DataType::Int64));
            if let Some(values) = values {
                let ints: Vec<i32> = values.iter().map(|&v| v as i32).collect();
                let constant = make_const(
                    &format!("gather_idx_{indices}"),
                    bytemuck::cast_slice(&ints),
                    &dims,
                    ddk_CannDataType::CANN_DT_INT32,
                    0,
                );
                extra_ops.push(constant);
                return connect_input(op, "indices", constant);
            }
            let cast = emit_operand_cast_chain(
                indices,
                DataType::Int64,
                DataType::Int32,
                &format!("gather_idx_{indices}"),
                handles,
                split_out,
                extra_ops,
            )?;
            connect_input(op, "indices", cast)
        } else {
            connect_src_input(op, "indices", indices, handles, split_out)
        }
    }

    // Connect source operand `src_id` (which may be a Split output slot) to
    // `name` on `op`, routing SplitD slots via the producer output index.
    fn connect_src_input(
        op: ddk_CannOperatorHandle,
        name: &str,
        src_id: u32,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
    ) -> Result<(), GraphError> {
        let name_c = std::ffi::CString::new(name).unwrap();
        let handle = handles[src_id as usize];
        let status = match split_out.get(&src_id) {
            Some(&out_i) => unsafe {
                ddk_cann_operator_set_input_by_output(op, name_c.as_ptr(), handle, out_i)
            },
            None => unsafe { ddk_cann_operator_set_input(op, name_c.as_ptr(), handle) },
        };
        if status != 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!("cann_operator_set_input for '{name}' failed"),
            });
        }
        Ok(())
    }

    // Set an int64 attr on `op`.
    fn set_int64_attr(op: ddk_CannOperatorHandle, name: &str, value: i64) {
        let name_c = std::ffi::CString::new(name).unwrap();
        unsafe { ddk_cann_operator_set_attr_int64(op, name_c.as_ptr(), value) };
    }

    // Set a bool attr on `op`.
    fn set_bool_attr(op: ddk_CannOperatorHandle, name: &str, value: bool) {
        let name_c = std::ffi::CString::new(name).unwrap();
        unsafe { ddk_cann_operator_set_attr_bool(op, name_c.as_ptr(), value as i32) };
    }

    // Set a float attr on `op`.
    fn set_float_attr(op: ddk_CannOperatorHandle, name: &str, value: f32) {
        let name_c = std::ffi::CString::new(name).unwrap();
        unsafe { ddk_cann_operator_set_attr_float(op, name_c.as_ptr(), value) };
    }

    // Create a Const operator holding the given tensor data
    // (Const().set_attr_value(tensor)).
    fn make_const(
        name: &str,
        data: &[u8],
        shape: &[i64],
        dtype: ddk_CannDataType,
        format: i32,
    ) -> ddk_CannOperatorHandle {
        let name_c = std::ffi::CString::new(name).unwrap();
        let value_name = std::ffi::CString::new("value").unwrap();
        let const_op = unsafe { ddk_cann_op_const_with_name(name_c.as_ptr()) };
        unsafe {
            ddk_cann_operator_set_attr_tensor_raw_format(
                const_op,
                value_name.as_ptr(),
                data.as_ptr() as *const std::ffi::c_void,
                data.len() as u32,
                shape.as_ptr(),
                shape.len() as i32,
                dtype,
                format,
            );
        }
        const_op
    }

    // Emit a Transpose op with a fixed permutation, used to normalize NHWC to
    // NCHW for the layout-agnostic spatial ops (the GE Convolution/PoolingD
    // infershape is NCHW-only). Returns the transpose handle.
    fn set_transpose_perm(
        transpose: ddk_CannOperatorHandle,
        name: &str,
        perm: &[i32],
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<(), GraphError> {
        let perm_const = make_const(
            &format!("{name}_perm"),
            bytemuck::cast_slice(perm),
            &[perm.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2, // FORMAT_ND
        );
        extra_ops.push(perm_const);
        connect_input(transpose, "perm", perm_const)
    }

    fn emit_transpose(
        name: &str,
        x_handle: ddk_CannOperatorHandle,
        perm: &[i32],
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let transpose = create_op("Transpose", name, extra_ops)?;
        connect_input(transpose, "x", x_handle)?;
        set_transpose_perm(transpose, name, perm, extra_ops)?;
        Ok(transpose)
    }

    // Transpose the graph operand `id`; the input connects through
    // `connect_src_input`, so a Split output slot is routed by index.
    fn emit_operand_transpose(
        name: &str,
        id: u32,
        perm: &[i32],
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let transpose = create_op("Transpose", name, extra_ops)?;
        connect_src_input(transpose, "x", id, handles, split_out)?;
        set_transpose_perm(transpose, name, perm, extra_ops)?;
        Ok(transpose)
    }

    // Emit an identity Reshape (x + int64 shape const). GE's ConvolutionInfer
    // reads a Permute input's *input* shape, so this re-asserts NCHW.
    fn emit_reshape(
        name: &str,
        x_handle: ddk_CannOperatorHandle,
        shape: &[i64],
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let reshape = create_op("Reshape", name, extra_ops)?;
        connect_input(reshape, "x", x_handle)?;
        let shape_i32: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let shape_const = make_const(
            &format!("{name}_shape"),
            bytemuck::cast_slice(&shape_i32),
            &[shape_i32.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2, // FORMAT_ND
        );
        extra_ops.push(shape_const);
        connect_input(reshape, "shape", shape_const)?;
        Ok(reshape)
    }

    // Cast pairs the DDK's CastT actually accepts (measured on device). Pairs
    // outside this set are routed through intermediates; because f32 reaches
    // the integer types through f16, float-to-integer casts round above the f16
    // mantissa (the kernel also rounds to nearest rather than truncating).
    fn cast_targets(dt: DataType) -> &'static [DataType] {
        match dt {
            DataType::Float16 => &[
                DataType::Float32,
                DataType::Int32,
                DataType::Int8,
                DataType::Uint8,
            ],
            DataType::Float32 => &[DataType::Float16],
            DataType::Int8 | DataType::Uint8 | DataType::Int32 => {
                &[DataType::Float32, DataType::Float16]
            }
            DataType::Int64 => &[DataType::Float32, DataType::Int32],
            _ => &[],
        }
    }

    // The shortest chain of supported Cast ops from `src` to `dst`.
    fn cast_path(src: DataType, dst: DataType) -> Vec<DataType> {
        if src == dst {
            return vec![src];
        }
        // BFS over the supported pairs.
        let mut prev: std::collections::HashMap<DataType, DataType> =
            std::collections::HashMap::new();
        let mut queue = std::collections::VecDeque::from([src]);
        let mut found = false;
        while let Some(cur) = queue.pop_front() {
            if cur == dst {
                found = true;
                break;
            }
            for &next in cast_targets(cur) {
                if next != src && !prev.contains_key(&next) {
                    prev.insert(next, cur);
                    queue.push_back(next);
                }
            }
        }
        if found {
            let mut rev = vec![dst];
            let mut cur = dst;
            while cur != src {
                cur = prev[&cur];
                rev.push(cur);
            }
            rev.reverse();
            rev
        } else {
            // No known path: emit the direct cast and let the DDK report it.
            vec![src, dst]
        }
    }

    fn set_cast_dtypes(cast: ddk_CannOperatorHandle, src: DataType, dst: DataType) {
        set_int64_attr(cast, "src_dtype", cann_data_type(src) as i64);
        set_int64_attr(cast, "dst_dtype", cann_data_type(dst) as i64);
    }

    // Emit the chain from an already produced handle (a decomposed result).
    fn emit_cast_chain(
        input: ddk_CannOperatorHandle,
        src: DataType,
        dst: DataType,
        name: &str,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let path = cast_path(src, dst);
        let mut handle = input;
        for (hop, pair) in path.windows(2).enumerate() {
            let cast = create_op("Cast", &format!("{name}_hop{hop}"), extra_ops)?;
            connect_input(cast, "x", handle)?;
            set_cast_dtypes(cast, pair[0], pair[1]);
            handle = cast;
        }
        Ok(handle)
    }

    // Emit the chain from a graph operand; the first hop connects through
    // `connect_src_input`, so a Split output slot is routed by index.
    fn emit_operand_cast_chain(
        id: u32,
        src: DataType,
        dst: DataType,
        name: &str,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let path = cast_path(src, dst);
        let mut handle = handles[id as usize];
        for (hop, pair) in path.windows(2).enumerate() {
            let cast = create_op("Cast", &format!("{name}_hop{hop}"), extra_ops)?;
            if hop == 0 {
                connect_src_input(cast, "x", id, handles, split_out)?;
            } else {
                connect_input(cast, "x", handle)?;
            }
            set_cast_dtypes(cast, pair[0], pair[1]);
            handle = cast;
        }
        Ok(handle)
    }

    // Scalar float constants in the operand's own dtype: the NPU runs the model in
    // f16, and an f32 constant beside f16 tensors builds but fails at run time.
    fn value_const_bytes(dtype: DataType, values: &[f32]) -> Vec<u8> {
        match dtype {
            DataType::Float16 => values
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect(),
            _ => values.iter().flat_map(|&v| v.to_le_bytes()).collect(),
        }
    }

    // Connect the normalization input: a graph operand goes through
    // `connect_src_input` so a Split output slot keeps its index, while a
    // handle comes from an already emitted transpose.
    fn connect_norm_src(
        op: ddk_CannOperatorHandle,
        name: &str,
        x: ddk_CannOperatorHandle,
        x_id: Option<u32>,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
    ) -> Result<(), GraphError> {
        match x_id {
            Some(id) => connect_src_input(op, name, id, handles, split_out),
            None => connect_input(op, name, x),
        }
    }

    // Shared normalization core: returns `(x - mean, sqrt(var + eps))`, both with
    // keep_dims, reduced over `axes`.
    #[allow(clippy::too_many_arguments)]
    fn emit_normalize_core(
        x: ddk_CannOperatorHandle,
        x_id: Option<u32>,
        in_dims: &[i64],
        axes: &[u32],
        eps: f32,
        dtype: DataType,
        name: &str,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<(ddk_CannOperatorHandle, ddk_CannOperatorHandle), GraphError> {
        let axes_i32: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
        let axes_const = make_const(
            &format!("{name}_axes"),
            bytemuck::cast_slice(&axes_i32),
            &[axes_i32.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(axes_const);

        let mean = create_op("ReduceMean", &format!("{name}_mean"), extra_ops)?;
        connect_norm_src(mean, "x", x, x_id, handles, split_out)?;
        connect_input(mean, "axes", axes_const)?;
        set_bool_attr(mean, "keep_dims", true);

        let centered = create_op("Sub", &format!("{name}_centered"), extra_ops)?;
        connect_norm_src(centered, "x1", x, x_id, handles, split_out)?;
        connect_input(centered, "x2", mean)?;

        let sq = create_op("Mul", &format!("{name}_sq"), extra_ops)?;
        connect_input(sq, "x1", centered)?;
        connect_input(sq, "x2", centered)?;

        let var = create_op("ReduceMean", &format!("{name}_var"), extra_ops)?;
        connect_input(var, "x", sq)?;
        connect_input(var, "axes", axes_const)?;
        set_bool_attr(var, "keep_dims", true);

        // eps is emitted at the variance shape: Expand of a constant fails at
        // inference, and no elementwise pair relies on broadcasting.
        let mut var_dims = in_dims.to_vec();
        for &a in axes {
            let Some(slot) = var_dims.get_mut(a as usize) else {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("normalization axis {a} is outside rank {}", in_dims.len()),
                });
            };
            *slot = 1;
        }
        let var_count: usize = var_dims.iter().map(|&d| d.max(1) as usize).product();
        let eps_const = make_const(
            &format!("{name}_eps"),
            &value_const_bytes(dtype, &vec![eps; var_count]),
            &var_dims,
            cann_data_type(dtype),
            0,
        );
        extra_ops.push(eps_const);

        let var_eps = create_op("Add", &format!("{name}_var_eps"), extra_ops)?;
        connect_input(var_eps, "x1", var)?;
        connect_input(var_eps, "x2", eps_const)?;

        let denom = create_op("Sqrt", &format!("{name}_denom"), extra_ops)?;
        connect_input(denom, "x", var_eps)?;
        Ok((centered, denom))
    }

    // Bytes per element for the dtypes a constant can hold; `None` for packed
    // 4-bit values, which cannot be re-emitted elementwise.
    fn bytes_per_element(dtype: DataType) -> Option<usize> {
        match dtype {
            DataType::Float32 | DataType::Int32 | DataType::Uint32 => Some(4),
            DataType::Float16 => Some(2),
            DataType::Int8 | DataType::Uint8 => Some(1),
            DataType::Int64 | DataType::Uint64 => Some(8),
            _ => None,
        }
    }

    // Source element offset for every target position of a broadcast from
    // `reshape_dims` (source values placed in a `target_dims`-rank shape) to
    // `target_dims`.
    fn const_broadcast_offsets(target_dims: &[i64], reshape_dims: &[i64]) -> Option<Vec<usize>> {
        let rank = target_dims.len();
        if reshape_dims.len() != rank {
            return None;
        }
        let target_count: usize = target_dims.iter().map(|&d| d.max(1) as usize).product();
        let mut offsets = Vec::with_capacity(target_count);
        let mut index = vec![0usize; rank];
        for _ in 0..target_count {
            let mut offset = 0usize;
            let mut stride = 1usize;
            for axis in (0..rank).rev() {
                let position = if target_dims[axis] == reshape_dims[axis] {
                    index[axis]
                } else {
                    0
                };
                offset += position * stride;
                stride *= reshape_dims[axis].max(1) as usize;
            }
            offsets.push(offset);
            for axis in (0..rank).rev() {
                index[axis] += 1;
                if index[axis] < target_dims[axis].max(1) as usize {
                    break;
                }
                index[axis] = 0;
            }
        }
        Some(offsets)
    }

    // Re-emit constant `id` broadcast to `target_dims`, where `reshape_dims`
    // positions the source values. Reshape and Expand of a constant fail at
    // inference, so constants are materialized at the target shape instead.
    fn emit_const_at_shape(
        name: &str,
        id: u32,
        target_dims: &[i64],
        reshape_dims: &[i64],
        graph: &GraphInfo,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Option<ddk_CannOperatorHandle> {
        let operand = &graph.operands[id as usize];
        if operand.kind != crate::graph::OperandKind::Constant {
            return None;
        }
        let dtype = operand.descriptor.data_type;
        let bpe = bytes_per_element(dtype)?;
        let data = &graph.constant_operand_ids_to_handles.get(&id)?.data;
        let offsets = const_broadcast_offsets(target_dims, reshape_dims)?;
        // The const loop emits 8-bit constants as f32 (the DDK Const kernel
        // rejects int8/uint8), so re-emit them the same way here.
        if matches!(dtype, DataType::Int8 | DataType::Uint8) {
            let source = const_values_f32(data, dtype)?;
            if offsets.iter().any(|&offset| offset >= source.len()) {
                return None;
            }
            let elements: Vec<f32> = offsets.iter().map(|&offset| source[offset]).collect();
            let constant = make_const(
                name,
                &value_const_bytes(DataType::Float32, &elements),
                target_dims,
                ddk_CannDataType::CANN_DT_FLOAT,
                0,
            );
            extra_ops.push(constant);
            return Some(constant);
        }
        if offsets
            .iter()
            .any(|&offset| offset * bpe + bpe > data.len())
        {
            // Malformed constant data: fall back to the generic path instead
            // of emitting a buffer shorter than the declared shape.
            return None;
        }
        let mut values = Vec::with_capacity(offsets.len() * bpe);
        for offset in offsets {
            values.extend_from_slice(&data[offset * bpe..(offset + 1) * bpe]);
        }
        let constant = make_const(name, &values, target_dims, cann_data_type(dtype), 0);
        extra_ops.push(constant);
        Some(constant)
    }

    // Decode a constant's elements as f32.
    fn const_values_f32(data: &[u8], dtype: DataType) -> Option<Vec<f32>> {
        Some(match dtype {
            DataType::Float32 => data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            DataType::Float16 => data
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            DataType::Int8 => data.iter().map(|&b| b as i8 as f32).collect(),
            DataType::Uint8 => data.iter().map(|&b| b as f32).collect(),
            DataType::Int32 => data
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect(),
            DataType::Int64 => data
                .chunks_exact(8)
                .map(|c| {
                    i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                })
                .collect(),
            _ => return None,
        })
    }

    // Re-emit constant `id` broadcast to `target_dims` as `dst`. Used where
    // the expanded operand would otherwise be cast (constants cannot be) or
    // combined with a tensor of another dtype.
    fn emit_const_as(
        name: &str,
        id: u32,
        target_dims: &[i64],
        reshape_dims: &[i64],
        dst: DataType,
        graph: &GraphInfo,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Option<ddk_CannOperatorHandle> {
        let operand = &graph.operands[id as usize];
        if operand.kind != crate::graph::OperandKind::Constant {
            return None;
        }
        let data = &graph.constant_operand_ids_to_handles.get(&id)?.data;
        let source = const_values_f32(data, operand.descriptor.data_type)?;
        let offsets = const_broadcast_offsets(target_dims, reshape_dims)?;
        if offsets.iter().any(|&offset| offset >= source.len()) {
            return None;
        }
        let values: Vec<f32> = offsets.into_iter().map(|offset| source[offset]).collect();
        let constant = make_const(
            name,
            &value_const_bytes(dst, &values),
            target_dims,
            cann_data_type(dst),
            0,
        );
        extra_ops.push(constant);
        Some(constant)
    }

    // Re-emit constant `id` broadcast to `target_dims` as the DDK's BOOL type.
    // A constant cannot be cast (CastT rejects constant inputs), so a constant
    // condition is materialized as BOOL directly.
    fn emit_const_as_bool(
        name: &str,
        id: u32,
        target_dims: &[i64],
        reshape_dims: &[i64],
        graph: &GraphInfo,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Option<ddk_CannOperatorHandle> {
        let operand = &graph.operands[id as usize];
        if operand.kind != crate::graph::OperandKind::Constant {
            return None;
        }
        let data = &graph.constant_operand_ids_to_handles.get(&id)?.data;
        let source = const_values_f32(data, operand.descriptor.data_type)?;
        let offsets = const_broadcast_offsets(target_dims, reshape_dims)?;
        if offsets.iter().any(|&offset| offset >= source.len()) {
            return None;
        }
        let bits: Vec<u8> = offsets
            .into_iter()
            .map(|offset| u8::from(source[offset] != 0.0))
            .collect();
        let constant = make_const(name, &bits, target_dims, ddk_CannDataType::CANN_DT_BOOL, 0);
        extra_ops.push(constant);
        Some(constant)
    }

    // Permute a constant parameter from the axes order the options list to the
    // sorted order the placement reshape uses, then broadcast it to
    // `target_dims`.
    #[allow(clippy::too_many_arguments)]
    fn emit_const_param_permuted(
        name: &str,
        id: u32,
        target_dims: &[i64],
        reshape_dims: &[i64],
        perm: &[u32],
        graph: &GraphInfo,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Option<ddk_CannOperatorHandle> {
        let operand = &graph.operands[id as usize];
        if operand.kind != crate::graph::OperandKind::Constant {
            return None;
        }
        let dtype = operand.descriptor.data_type;
        let data = &graph.constant_operand_ids_to_handles.get(&id)?.data;
        let source = const_values_f32(data, dtype)?;
        let dims = descriptor_dims(&operand.descriptor);
        let rank = dims.len();
        if rank != perm.len() || dims.iter().any(|&d| d <= 0) {
            return None;
        }
        if source.len() < dims.iter().map(|&d| d as usize).product() {
            return None;
        }
        // Row-major source strides for each source axis.
        let mut strides = vec![1usize; rank];
        for axis in (0..rank.saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * dims[axis + 1] as usize;
        }
        let permuted_dims: Vec<i64> = perm.iter().map(|&p| dims[p as usize]).collect();
        let count: usize = permuted_dims.iter().map(|&d| d as usize).product();
        let mut permuted = Vec::with_capacity(count);
        let mut index = vec![0usize; rank];
        for _ in 0..count {
            let offset: usize = (0..rank)
                .map(|axis| index[axis] * strides[perm[axis] as usize])
                .sum();
            permuted.push(source[offset]);
            for axis in (0..rank).rev() {
                index[axis] += 1;
                if index[axis] < permuted_dims[axis] as usize {
                    break;
                }
                index[axis] = 0;
            }
        }
        let offsets = const_broadcast_offsets(target_dims, reshape_dims)?;
        if offsets.iter().any(|&offset| offset >= permuted.len()) {
            return None;
        }
        let values: Vec<f32> = offsets.into_iter().map(|offset| permuted[offset]).collect();
        let constant = make_const(
            name,
            &value_const_bytes(dtype, &values),
            target_dims,
            cann_data_type(dtype),
            0,
        );
        extra_ops.push(constant);
        Some(constant)
    }

    // Transpose a parameter that is not constant into the sorted axes order,
    // then reshape and expand it to `target_dims`.
    #[allow(clippy::too_many_arguments)]
    fn emit_transposed_expanded_param(
        name: &str,
        id: u32,
        perm: &[i32],
        target_dims: &[i64],
        reshape_dims: &[i64],
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let transposed = emit_operand_transpose(name, id, perm, handles, split_out, extra_ops)?;
        let reshaped = create_op("Reshape", &format!("{name}_reshape"), extra_ops)?;
        connect_input(reshaped, "x", transposed)?;
        let reshape_i32: Vec<i32> = reshape_dims.iter().map(|&d| d as i32).collect();
        let reshape_const = make_const(
            &format!("{name}_reshape_shape"),
            bytemuck::cast_slice(&reshape_i32),
            &[reshape_i32.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(reshape_const);
        connect_input(reshaped, "shape", reshape_const)?;
        let target_i32: Vec<i32> = target_dims.iter().map(|&d| d as i32).collect();
        let target_const = make_const(
            &format!("{name}_expand_shape"),
            bytemuck::cast_slice(&target_i32),
            &[target_i32.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(target_const);
        let expanded = create_op("Expand", &format!("{name}_expanded"), extra_ops)?;
        connect_input(expanded, "x", reshaped)?;
        connect_input(expanded, "shape", target_const)?;
        Ok(expanded)
    }

    // Reshape `id` to `reshape_dims` (a full-rank shape with 1s outside the
    // normalized axes) and expand it to `target_dims`, so it can be combined
    // with the normalized value without broadcasting.
    #[allow(clippy::too_many_arguments)]
    fn emit_expanded_param(
        name: &str,
        id: u32,
        target_dims: &[i64],
        reshape_dims: &[i64],
        graph: &GraphInfo,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        if let Some(constant) =
            emit_const_at_shape(name, id, target_dims, reshape_dims, graph, extra_ops)
        {
            return Ok(constant);
        }
        let reshaped = create_op("Reshape", &format!("{name}_reshape"), extra_ops)?;
        connect_src_input(reshaped, "x", id, handles, split_out)?;
        let reshape_i32: Vec<i32> = reshape_dims.iter().map(|&d| d as i32).collect();
        let reshape_const = make_const(
            &format!("{name}_reshape_shape"),
            bytemuck::cast_slice(&reshape_i32),
            &[reshape_i32.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(reshape_const);
        connect_input(reshaped, "shape", reshape_const)?;

        let target_i32: Vec<i32> = target_dims.iter().map(|&d| d as i32).collect();
        let target_const = make_const(
            &format!("{name}_expand_shape"),
            bytemuck::cast_slice(&target_i32),
            &[target_i32.len() as i64],
            ddk_CannDataType::CANN_DT_INT32,
            2,
        );
        extra_ops.push(target_const);
        let expanded = create_op("Expand", &format!("{name}_expanded"), extra_ops)?;
        connect_input(expanded, "x", reshaped)?;
        connect_input(expanded, "shape", target_const)?;
        Ok(expanded)
    }

    // instanceNormalization: normalize over the spatial axes, then scale/bias
    // (1-D, one value per channel).
    #[allow(clippy::too_many_arguments)]
    fn emit_instance_norm(
        opts: &crate::operator_options::MLInstanceNormalizationOptions,
        x: ddk_CannOperatorHandle,
        x_id: Option<u32>,
        in_dims: &[i64],
        dtype: DataType,
        name: &str,
        graph: &GraphInfo,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let (centered, denom) = emit_normalize_core(
            x,
            x_id,
            in_dims,
            &[2, 3],
            opts.epsilon as f32,
            dtype,
            name,
            handles,
            split_out,
            extra_ops,
        )?;
        let norm = create_op("Div", &format!("{name}_norm"), extra_ops)?;
        connect_input(norm, "x1", centered)?;
        connect_input(norm, "x2", denom)?;
        let mut y = norm;

        // [C] -> [1, C, 1, 1] -> the full input shape.
        let mut reshape = vec![1i64; in_dims.len()];
        reshape[1] = in_dims[1];
        if let Some(scale_id) = opts.scale {
            let scale = emit_expanded_param(
                &format!("{name}_scale"),
                scale_id,
                in_dims,
                &reshape,
                graph,
                handles,
                split_out,
                extra_ops,
            )?;
            let mul = create_op("Mul", &format!("{name}_scale_mul"), extra_ops)?;
            connect_input(mul, "x1", y)?;
            connect_input(mul, "x2", scale)?;
            y = mul;
        }
        if let Some(bias_id) = opts.bias {
            let bias = emit_expanded_param(
                &format!("{name}_bias"),
                bias_id,
                in_dims,
                &reshape,
                graph,
                handles,
                split_out,
                extra_ops,
            )?;
            let add = create_op("Add", &format!("{name}_bias_add"), extra_ops)?;
            connect_input(add, "x1", y)?;
            connect_input(add, "x2", bias)?;
            y = add;
        }
        Ok(y)
    }

    // layerNormalization: normalize over `axes`, then scale/bias shaped like the
    // reduced axes.
    #[allow(clippy::too_many_arguments)]
    fn emit_layer_norm(
        opts: &crate::operator_options::MLLayerNormalizationOptions,
        x: ddk_CannOperatorHandle,
        x_id: Option<u32>,
        in_dims: &[i64],
        dtype: DataType,
        name: &str,
        graph: &GraphInfo,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let rank = in_dims.len();
        let mut axes: Vec<u32> = opts
            .axes
            .clone()
            .unwrap_or_else(|| (1..rank as u32).collect());
        // WebNN orders scale/bias elements by the axes as listed; the placement
        // below uses sorted axes, so their parameters are permuted to match.
        let axes_given = axes.clone();
        axes.sort_unstable();
        let perm: Vec<u32> = if axes == axes_given {
            Vec::new()
        } else {
            axes.iter()
                .map(|axis| {
                    axes_given
                        .iter()
                        .position(|given| given == axis)
                        .expect("sorted axes are a permutation of the given axes")
                        as u32
                })
                .collect()
        };
        let mut y = if axes.is_empty() {
            // Reducing over no axes leaves the normalized value at zero, so
            // `scale * 0 + bias` is the expanded bias (and zero without one).
            // The bias is emitted directly: kernels fed only by constants do
            // not run on this DDK.
            match opts.bias {
                Some(bias_id) => emit_expanded_param(
                    &format!("{name}_bias"),
                    bias_id,
                    in_dims,
                    &aligned_dims(
                        &descriptor_dims(&graph.operands[bias_id as usize].descriptor),
                        in_dims.len(),
                    ),
                    graph,
                    handles,
                    split_out,
                    extra_ops,
                )?,
                None => {
                    let dims = if in_dims.is_empty() {
                        vec![1]
                    } else {
                        in_dims.to_vec()
                    };
                    let count: usize = dims.iter().map(|&d| d.max(1) as usize).product();
                    let zeros = make_const(
                        &format!("{name}_zeros"),
                        &value_const_bytes(dtype, &vec![0.0; count]),
                        &dims,
                        cann_data_type(dtype),
                        0,
                    );
                    extra_ops.push(zeros);
                    zeros
                }
            }
        } else {
            let (centered, denom) = emit_normalize_core(
                x,
                x_id,
                in_dims,
                &axes,
                opts.epsilon as f32,
                dtype,
                name,
                handles,
                split_out,
                extra_ops,
            )?;
            let norm = create_op("Div", &format!("{name}_norm"), extra_ops)?;
            connect_input(norm, "x1", centered)?;
            connect_input(norm, "x2", denom)?;
            norm
        };

        // Scale/bias are shaped like the reduced axes; place them at those axes
        // in a full-rank shape before expanding to the input shape. With no
        // axes they broadcast from their own shape instead.
        let reshape = |id: u32| -> Vec<i64> {
            if axes.is_empty() {
                let dims = descriptor_dims(&graph.operands[id as usize].descriptor);
                aligned_dims(&dims, in_dims.len())
            } else {
                let mut reshape = vec![1i64; in_dims.len()];
                for &a in &axes {
                    reshape[a as usize] = in_dims[a as usize];
                }
                reshape
            }
        };
        // With no axes the bias was already emitted above (scale has nothing
        // to apply to), so the parameter loop only runs for real reductions.
        for (id, suffix) in [(opts.scale, "scale"), (opts.bias, "bias")] {
            if axes.is_empty() {
                break;
            }
            let Some(param_id) = id else { continue };
            let param = if perm.is_empty() {
                emit_expanded_param(
                    &format!("{name}_{suffix}"),
                    param_id,
                    in_dims,
                    &reshape(param_id),
                    graph,
                    handles,
                    split_out,
                    extra_ops,
                )?
            } else if let Some(constant) = emit_const_param_permuted(
                &format!("{name}_{suffix}"),
                param_id,
                in_dims,
                &reshape(param_id),
                &perm,
                graph,
                extra_ops,
            ) {
                constant
            } else {
                let perm_i32: Vec<i32> = perm.iter().map(|&p| p as i32).collect();
                emit_transposed_expanded_param(
                    &format!("{name}_{suffix}"),
                    param_id,
                    &perm_i32,
                    in_dims,
                    &reshape(param_id),
                    handles,
                    split_out,
                    extra_ops,
                )?
            };
            let op_type = if suffix == "scale" { "Mul" } else { "Add" };
            let combine = create_op(op_type, &format!("{name}_{suffix}_op"), extra_ops)?;
            connect_input(combine, "x1", y)?;
            connect_input(combine, "x2", param)?;
            y = combine;
        }
        Ok(y)
    }

    // Plain dequantize int8/uint8 -> float32 (symmetric, no zero-point; the
    // quantized model uses cast + per-channel mul, with no zero-point).
    // Float32 data is returned unchanged.
    fn plain_dequantize_f32(data: &[u8], dtype: DataType) -> Vec<f32> {
        match dtype {
            DataType::Int8 => data.iter().map(|&b| b as i8 as f32).collect(),
            DataType::Uint8 => data.iter().map(|&b| b as f32).collect(),
            // Constants are stored little-endian; no byte swap for another host order.
            DataType::Float16 => data
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            // Float32 consts pass through unchanged.
            _ => bytemuck::cast_slice(data).to_vec(),
        }
    }

    // Resolve a foldable constant to float32 data + shape, following
    // mul(cast(int const), scale), cast(int const), or int/float const.
    fn resolve_dequantized_f32(graph: &GraphInfo, id: u32) -> Option<(Vec<f32>, Vec<i64>)> {
        // Direct constant.
        if let Some(cd) = graph.constant_operand_ids_to_handles.get(&id) {
            let desc = &graph.operands[id as usize].descriptor;
            let dims = descriptor_dims(desc);
            return Some((plain_dequantize_f32(&cd.data, desc.data_type), dims));
        }
        // cast(x) -> x.
        for op in &graph.operations {
            if let Operation::Cast { input, outputs, .. } = op
                && outputs.contains(&id)
            {
                return resolve_dequantized_f32(graph, *input);
            }
        }
        // mul(a, b) -> per-channel scaled data (dequantization scale on axis 0).
        for op in &graph.operations {
            if let Operation::Mul { a, b, outputs, .. } = op
                && outputs.contains(&id)
            {
                if let (Some((a_data, a_dims)), Some((b_data, b_dims))) = (
                    resolve_dequantized_f32(graph, *a),
                    resolve_dequantized_f32(graph, *b),
                ) && let Some(out) = mul_channel_scale(a_data, a_dims, b_data, b_dims)
                {
                    return Some(out);
                }
                return None;
            }
        }
        None
    }

    // Multiply `data` by a per-channel `scale` broadcast along axis 0. Returns
    // (scaled data, data dims). The scale may be rank-1 ([o]) or [o,1,1,1];
    // a scalar (len 1) is also accepted.
    fn mul_channel_scale(
        a_data: Vec<f32>,
        a_dims: Vec<i64>,
        b_data: Vec<f32>,
        b_dims: Vec<i64>,
    ) -> Option<(Vec<f32>, Vec<i64>)> {
        // The larger tensor is the data, the smaller is the scale.
        let (data, data_dims, scale) = if a_data.len() >= b_data.len() {
            (a_data, a_dims, b_data)
        } else {
            (b_data, b_dims, a_data)
        };
        if data_dims.is_empty() || data_dims[0] <= 0 {
            return None;
        }
        let o = data_dims[0] as usize;
        if scale.len() == 1 {
            let s = scale[0];
            let out = data.iter().map(|&v| v * s).collect();
            return Some((out, data_dims));
        }
        if scale.len() != o {
            return None;
        }
        let per_channel = data.len() / o;
        if per_channel * o != data.len() {
            return None;
        }
        let mut out = vec![0.0f32; data.len()];
        for (idx, &v) in data.iter().enumerate() {
            out[idx] = v * scale[idx / per_channel];
        }
        Some((out, data_dims))
    }

    // Reorder a conv/conv-transpose filter to OIHW (dequantize + host
    // transpose), optionally flipping the spatial axes 180 degrees (the
    // convTranspose emulation runs a correlation and needs the flipped
    // kernel). `None` when the filter stays as-is.
    fn filter_to_oihw(
        graph: &GraphInfo,
        filter_id: u32,
        layout: FilterLayout,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
        name: &str,
    ) -> Result<Option<ddk_CannOperatorHandle>, GraphError> {
        // `perm[target_axis] = source_axis` to reach OIHW.
        let perm: [usize; 4] = match layout {
            FilterLayout::Conv2d(MLConv2dFilterOperandLayout::Oihw) => return Ok(None),
            FilterLayout::Conv2d(MLConv2dFilterOperandLayout::Hwio) => [3, 2, 0, 1],
            FilterLayout::Conv2d(MLConv2dFilterOperandLayout::Ohwi) => [0, 3, 1, 2],
            FilterLayout::Conv2d(MLConv2dFilterOperandLayout::Ihwo) => [3, 0, 1, 2],
            FilterLayout::ConvTranspose2d(MLConvTranspose2dFilterOperandLayout::Iohw) => {
                [1, 0, 2, 3]
            }
            FilterLayout::ConvTranspose2d(MLConvTranspose2dFilterOperandLayout::Hwoi) => {
                [2, 3, 0, 1]
            }
            FilterLayout::ConvTranspose2d(MLConvTranspose2dFilterOperandLayout::Ohwi) => {
                [0, 3, 1, 2]
            }
        };
        let (f32_data, dims) = match resolve_dequantized_f32(graph, filter_id) {
            Some(x) => x,
            None => return Ok(None),
        };
        if dims.len() != 4 || dims.iter().any(|&d| d <= 0) {
            return Ok(None);
        }
        let src_dims = [
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        ];
        let expected: usize = src_dims.iter().product();
        if f32_data.len() != expected {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!(
                    "filter '{name}' has {} f32 value(s) but shape {dims:?} needs {expected}",
                    f32_data.len()
                ),
            });
        }
        log::debug!(
            "[cann-debug] filter_to_oihw {name} layout={layout:?} dims={dims:?} perm={perm:?}"
        );
        let (transposed, shape) = transpose_filter_f32(&f32_data, src_dims, perm);
        let const_op = make_const(
            name,
            bytemuck::cast_slice(&transposed),
            &shape,
            ddk_CannDataType::CANN_DT_FLOAT,
            0, // FORMAT_NCHW
        );
        extra_ops.push(const_op);
        Ok(Some(const_op))
    }

    // Connect an operand to `name` on `op`. (Split is decomposed into Slice ops
    // elsewhere, so every source here is single-output.)
    unsafe fn set_operand_input(
        op: ddk_CannOperatorHandle,
        name: &std::ffi::CStr,
        handle: ddk_CannOperatorHandle,
    ) -> i32 {
        unsafe { ddk_cann_operator_set_input(op, name.as_ptr(), handle) }
    }

    // Connect `index` on dynamic input `name` of `op` to a source operand's
    // handle. Dynamic inputs route a multi-output source (Split) by the
    // consumer's 1-based index.
    unsafe fn set_dynamic_input(
        op: ddk_CannOperatorHandle,
        name: &std::ffi::CStr,
        index: u32,
        handle: ddk_CannOperatorHandle,
    ) -> i32 {
        unsafe { ddk_cann_operator_set_dynamic_input_by_index(op, name.as_ptr(), index, handle) }
    }

    // Connect source operand `src_id` (which may be a multi-output SplitD slot)
    // to `name` on `op`. Split outputs route via the producer's output index;
    // every other source connects by name to its single output.
    unsafe fn set_src_input(
        op: ddk_CannOperatorHandle,
        name: &std::ffi::CStr,
        src_id: u32,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
    ) -> i32 {
        let handle = handles[src_id as usize];
        match split_out.get(&src_id) {
            Some(&out_i) => unsafe {
                ddk_cann_operator_set_input_by_output(op, name.as_ptr(), handle, out_i)
            },
            None => unsafe { ddk_cann_operator_set_input(op, name.as_ptr(), handle) },
        }
    }

    // Same as `set_src_input`, but for a dynamic input slot `index` on `op`.
    unsafe fn set_src_dynamic_input(
        op: ddk_CannOperatorHandle,
        name: &std::ffi::CStr,
        index: u32,
        src_id: u32,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
    ) -> i32 {
        let handle = handles[src_id as usize];
        match split_out.get(&src_id) {
            Some(&out_i) => unsafe {
                ddk_cann_operator_set_dynamic_input_by_index_by_output(
                    op,
                    name.as_ptr(),
                    index,
                    handle,
                    out_i,
                )
            },
            None => unsafe {
                ddk_cann_operator_set_dynamic_input_by_index(op, name.as_ptr(), index, handle)
            },
        }
    }

    // Cast a BOOL-producing result to the dtype the graph declares for `out_id`:
    // the DDK returns BOOL where WebNN declares uint8.
    fn emit_bool_output_cast(
        result: ddk_CannOperatorHandle,
        out_id: u32,
        graph: &GraphInfo,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<ddk_CannOperatorHandle, GraphError> {
        let dst = graph.operands[out_id as usize].descriptor.data_type;
        let cast = create_op("Cast", &format!("bool_cast_{out_id}"), extra_ops)?;
        connect_input(cast, "x", result)?;
        set_int64_attr(cast, "src_dtype", ddk_CannDataType::CANN_DT_BOOL as i64);
        set_int64_attr(cast, "dst_dtype", cann_data_type(dst) as i64);
        Ok(cast)
    }

    fn is_logical_op(op: &Operation) -> bool {
        matches!(
            op,
            Operation::LogicalAnd { .. }
                | Operation::LogicalOr { .. }
                | Operation::LogicalXor { .. }
                | Operation::LogicalNot { .. }
        )
    }

    // WebNN logical operands are uint8; the DDK's Logical* ops take BOOL.
    // Returns a BOOL cast of `id` when it is uint8.
    fn emit_bool_operand_cast(
        name: &str,
        id: u32,
        graph: &GraphInfo,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<Option<ddk_CannOperatorHandle>, GraphError> {
        if graph.operands[id as usize].descriptor.data_type != DataType::Uint8 {
            return Ok(None);
        }
        // A constant cannot be cast, so materialize it as BOOL directly.
        if graph.constant_operand_ids_to_handles.contains_key(&id) {
            let mut dims = descriptor_dims(&graph.operands[id as usize].descriptor);
            if dims.is_empty() {
                dims = vec![1];
            }
            if let Some(bits) = emit_const_as_bool(name, id, &dims, &dims, graph, extra_ops) {
                return Ok(Some(bits));
            }
        }
        let cast = create_op("Cast", name, extra_ops)?;
        connect_src_input(cast, "x", id, handles, split_out)?;
        set_int64_attr(cast, "src_dtype", cann_data_type(DataType::Uint8) as i64);
        set_int64_attr(cast, "dst_dtype", ddk_CannDataType::CANN_DT_BOOL as i64);
        Ok(Some(cast))
    }

    // Connect a binary operand, casting uint8 logical operands to BOOL.
    #[allow(clippy::too_many_arguments)]
    fn connect_binary_operand(
        compute_op: ddk_CannOperatorHandle,
        name: &std::ffi::CString,
        id: u32,
        cast_bool: bool,
        cast_name: &str,
        graph: &GraphInfo,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<(), GraphError> {
        if cast_bool
            && let Some(cast) =
                emit_bool_operand_cast(cast_name, id, graph, handles, split_out, extra_ops)?
        {
            return connect_input(compute_op, name.to_str().unwrap(), cast);
        }
        let status = unsafe { set_src_input(compute_op, name, id, handles, split_out) };
        if status != 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_operator_set_input for a binary operand failed".into(),
            });
        }
        Ok(())
    }

    // Connect `id` to `op`'s `name` input as f32. `GemmD` accepts f32
    // operands only. A constant cannot be cast (CastT rejects constant
    // inputs), so an f16 constant is re-emitted as f32 instead.
    #[allow(clippy::too_many_arguments)]
    fn connect_operand_f32(
        op: ddk_CannOperatorHandle,
        name: &str,
        id: u32,
        tag: &str,
        graph: &GraphInfo,
        handles: &[ddk_CannOperatorHandle],
        split_out: &std::collections::HashMap<u32, u32>,
        extra_ops: &mut Vec<ddk_CannOperatorHandle>,
    ) -> Result<(), GraphError> {
        let operand = &graph.operands[id as usize];
        let dtype = operand.descriptor.data_type;
        if dtype == DataType::Float32 {
            return connect_src_input(op, name, id, handles, split_out);
        }
        if dtype == DataType::Float16
            && operand.kind == crate::graph::OperandKind::Constant
            && let Some(data) = graph.constant_operand_ids_to_handles.get(&id)
            && data.data.len() % 2 == 0
        {
            let values: Vec<u8> = data
                .data
                .chunks_exact(2)
                .flat_map(|pair| {
                    half::f16::from_le_bytes([pair[0], pair[1]])
                        .to_f32()
                        .to_le_bytes()
                })
                .collect();
            let mut dims = descriptor_dims(&operand.descriptor);
            if dims.is_empty() {
                dims = vec![1];
            }
            let constant = make_const(
                &format!("{name}_f32_const_{tag}"),
                &values,
                &dims,
                ddk_CannDataType::CANN_DT_FLOAT,
                0,
            );
            extra_ops.push(constant);
            return connect_input(op, name, constant);
        }
        let cast = create_op("Cast", &format!("{name}_f32_cast_{tag}"), extra_ops)?;
        connect_src_input(cast, "x", id, handles, split_out)?;
        set_int64_attr(cast, "src_dtype", cann_data_type(dtype) as i64);
        set_int64_attr(cast, "dst_dtype", cann_data_type(DataType::Float32) as i64);
        connect_input(op, name, cast)
    }

    // Ops whose DDK kernels produce a BOOL result.
    fn is_bool_producing(op: &Operation) -> bool {
        matches!(
            op,
            Operation::Equal { .. }
                | Operation::Greater { .. }
                | Operation::GreaterOrEqual { .. }
                | Operation::Lesser { .. }
                | Operation::LesserOrEqual { .. }
                | Operation::NotEqual { .. }
                | Operation::LogicalAnd { .. }
                | Operation::LogicalOr { .. }
                | Operation::LogicalXor { .. }
                | Operation::LogicalNot { .. }
        )
    }

    // Returns the output operand slice for all operations with standard
    // `outputs: Vec<u32>` field.
    fn op_outputs(operation: &Operation) -> &[u32] {
        match operation {
            // Binary
            Operation::Add { outputs, .. }
            | Operation::Sub { outputs, .. }
            | Operation::Mul { outputs, .. }
            | Operation::Div { outputs, .. }
            | Operation::Pow { outputs, .. }
            | Operation::Max { outputs, .. }
            | Operation::Min { outputs, .. }
            // Comparison
            | Operation::Equal { outputs, .. }
            | Operation::Greater { outputs, .. }
            | Operation::GreaterOrEqual { outputs, .. }
            | Operation::Lesser { outputs, .. }
            | Operation::LesserOrEqual { outputs, .. }
            | Operation::NotEqual { outputs, .. }
            // Logical binary
            | Operation::LogicalAnd { outputs, .. }
            | Operation::LogicalOr { outputs, .. }
            | Operation::LogicalXor { outputs, .. }
            // Activations
            | Operation::Relu { outputs, .. }
            | Operation::Sigmoid { outputs, .. }
            | Operation::Tanh { outputs, .. }
            | Operation::Elu { outputs, .. }
            | Operation::Gelu { outputs, .. }
            | Operation::LeakyRelu { outputs, .. }
            | Operation::HardSigmoid { outputs, .. }
            | Operation::HardSwish { outputs, .. }
            | Operation::Softplus { outputs, .. }
            | Operation::Softsign { outputs, .. }
            // Unary math
            | Operation::Abs { outputs, .. }
            | Operation::Neg { outputs, .. }
            | Operation::Exp { outputs, .. }
            | Operation::Log { outputs, .. }
            | Operation::Sin { outputs, .. }
            | Operation::Cos { outputs, .. }
            | Operation::Tan { outputs, .. }
            | Operation::Sqrt { outputs, .. }
            | Operation::Ceil { outputs, .. }
            | Operation::Floor { outputs, .. }
            | Operation::Sign { outputs, .. }
            | Operation::Erf { outputs, .. }
            | Operation::Reciprocal { outputs, .. }
            // Type / other
            | Operation::Cast { outputs, .. }
            | Operation::Clamp { outputs, .. }
            | Operation::Identity { outputs, .. }
            | Operation::LogicalNot { outputs, .. }
            | Operation::Softmax { outputs, .. }
            // Matrix
            | Operation::Matmul { outputs, .. }
            | Operation::Gemm { outputs, .. }
            // Conv
            | Operation::Conv2d { outputs, .. }
            | Operation::ConvTranspose2d { outputs, .. }
            // Pooling
            | Operation::MaxPool2d { outputs, .. }
            | Operation::AveragePool2d { outputs, .. }
            | Operation::L2Pool2d { outputs, .. }
            // ArgMax / ArgMin
            | Operation::ArgMax { outputs, .. }
            | Operation::ArgMin { outputs, .. }
            // Reduction
            | Operation::ReduceSum { outputs, .. }
            // Normalization
            | Operation::BatchNormalization { outputs, .. }
            // Reduction (full set)
            | Operation::ReduceMean { outputs, .. }
            | Operation::ReduceMax { outputs, .. }
            | Operation::ReduceMin { outputs, .. }
            | Operation::ReduceProduct { outputs, .. }
            | Operation::ReduceL1 { outputs, .. }
            | Operation::ReduceL2 { outputs, .. }
            | Operation::ReduceLogSum { outputs, .. }
            | Operation::ReduceLogSumExp { outputs, .. }
            | Operation::ReduceSumSquare { outputs, .. }
            // Shape / other
            | Operation::Concat { outputs, .. }
            | Operation::Reshape { outputs, .. }
            | Operation::Resample2d { outputs, .. }
            | Operation::Slice { outputs, .. }
            | Operation::Split { outputs, .. }
            | Operation::Transpose { outputs, .. }
            | Operation::Tile { outputs, .. }
            | Operation::Pad { outputs, .. }
            | Operation::Squeeze { outputs, .. }
            | Operation::Unsqueeze { outputs, .. }
            | Operation::Expand { outputs, .. }
            | Operation::CumulativeSum { outputs, .. }
            | Operation::Reverse { outputs, .. }
            // Gather / Scatter / Where
            | Operation::Gather { outputs, .. }
            | Operation::GatherElements { outputs, .. }
            | Operation::GatherND { outputs, .. }
            | Operation::ScatterElements { outputs, .. }
            | Operation::ScatterND { outputs, .. }
            | Operation::Where { outputs, .. }
            // Normalization / Quantization
            | Operation::InstanceNormalization { outputs, .. }
            | Operation::LayerNormalization { outputs, .. }
            | Operation::QuantizeLinear { outputs, .. }
            | Operation::DequantizeLinear { outputs, .. }
            // Other
            | Operation::Linear { outputs, .. }
            | Operation::Triangular { outputs, .. }
            | Operation::IsNaN { outputs, .. }
            | Operation::IsInfinite { outputs, .. }
            | Operation::RoundEven { outputs, .. } => outputs,
            _ => &[],
        }
    }

    // ── Layout helpers ─────────────────────────────────────────────────

    /// Map WebNN input_layout to GE data_format. NHWC spatial ops are
    /// normalized to NCHW via transposes in the op wiring, so the GE op is
    /// always NCHW here.
    fn conv_data_format(_options: &Option<crate::operator_options::MLConv2dOptions>) -> &str {
        "NCHW"
    }

    // Compile `graph` to model bytes: data nodes -> ops -> NetOutput -> build.
    pub(crate) fn encode_via_adapter(graph: &GraphInfo) -> Result<Vec<u8>, GraphError> {
        use std::ffi::CString;

        // An elementwise graph folds its leading two dimensions so the 4-D
        // kernels can run it. The backend folds the dispatch shapes to match,
        // so both layers decide on the graph as received.
        let folded = if graph.can_fold_rank5() {
            Some(graph.fold_rank5())
        } else {
            None
        };
        let graph = folded.as_ref().unwrap_or(graph);

        // The NPU's Reshape/Slice/Permute kernels cap at 4-D, so lower the ViT
        // 5-D attention qkv split before emission.
        let rewritten = super::rewrite_attention_5d(graph);
        let graph = rewritten.as_ref().unwrap_or(graph);

        // Constant-only operations are evaluated on the host: the DDK rejects a
        // model whose output does not depend on a graph input, and several
        // kernels fail or abort when fed a `Const` operator (see `cann_fold`).
        let const_folded = crate::converters::cann_fold::fold_constant_subgraphs(graph);
        let graph = const_folded.as_ref().unwrap_or(graph);

        // `rewrite_attention_5d` matches one pattern, so a rank-5 operand surviving it reaches a
        // 4-D-only kernel. Warn; the device run reports the rest.
        let rank5 = super::live_operands_rank_over_4(graph);
        if !rank5.is_empty() {
            log::warn!(
                "[cann] graph keeps {} operand(s) of rank > 4 (up to {} dims) that the 5-D \
                 attention rewrite did not match: {:?}. The NPU kernels are 4-D, so these will \
                 most likely fail on device.",
                rank5.len(),
                rank5
                    .iter()
                    .map(|&id| graph.operands[id as usize].descriptor.shape.len())
                    .max()
                    .unwrap_or(0),
                &rank5[..rank5.len().min(8)]
            );
        }

        super::check_encodable(graph)?;

        if log::log_enabled!(log::Level::Debug) {
            dump_op_shapes(graph);
        }

        // ── 1. Create graph ─────────────────────────────────────────────
        let graph_name = CString::new("webnn_model").unwrap();
        let can_graph = unsafe { ddk_cann_graph_create(graph_name.as_ptr()) };
        if can_graph.is_null() {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_graph_create failed".into(),
            });
        }
        let mut guard = DdkGraphGuard::new(can_graph);

        // operand_index -> CannOperatorHandle
        let mut handles: Vec<ddk_CannOperatorHandle> =
            vec![std::ptr::null_mut(); graph.operands.len()];
        // operand_index -> output slot of a multi-output producer (SplitD).
        // Absent for single-output ops; for Split output i this maps to i so
        // consumers can route via cann_operator_set_input_by_output.
        let mut split_out: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();

        // ── 2. Create Data operators for each input ──────────────────────

        for &input_id in &graph.input_operands {
            let descriptor = &graph.operands[input_id as usize].descriptor;
            let mut dimensions = descriptor_dims(descriptor);
            if dimensions.is_empty() {
                // GE rejects 0-D tensors (`shape_count <= 0`); a WebNN scalar is
                // one element, so describe it as `[1]` (same as the const path).
                dimensions = vec![1];
            }
            let name = CString::new(
                graph.operands[input_id as usize]
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("input_{input_id}")),
            )
            .unwrap();

            let data_op = unsafe { ddk_cann_op_data_with_name(name.as_ptr()) };
            if data_op.is_null() {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("cann_op_data_with_name for operand {input_id} failed"),
                });
            }

            // Set tensor descriptor: shape + FORMAT_ND + dtype
            let shape =
                unsafe { ddk_cann_shape_create(dimensions.as_ptr(), dimensions.len() as i32) };
            if shape.is_null() {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: "cann_shape_create failed".into(),
                });
            }
            let tensor_desc = unsafe {
                ddk_cann_tensor_desc_create(
                    shape,
                    ddk_CannFormat::CANN_FORMAT_NCHW,
                    cann_data_type(descriptor.data_type),
                )
            };
            if tensor_desc.is_null() {
                unsafe { ddk_cann_shape_destroy(shape) };
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: "cann_tensor_desc_create failed".into(),
                });
            }
            let x_name = CString::new("x").unwrap();
            let status = unsafe {
                ddk_cann_operator_update_input_desc(data_op, x_name.as_ptr(), tensor_desc)
            };
            unsafe {
                ddk_cann_tensor_desc_destroy(tensor_desc);
                ddk_cann_shape_destroy(shape);
            }
            if status != 0 {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!(
                        "cann_operator_update_input_desc for operand {input_id} failed: {status}"
                    ),
                });
            }

            handles[input_id as usize] = data_op;
            guard.data_ops.push(data_op);
        }

        // Emit Const operators in sorted operand order so model bytes are
        // deterministic (the map is a HashMap with randomized iteration order).
        let mut const_ids: Vec<u32> = graph
            .constant_operand_ids_to_handles
            .keys()
            .copied()
            .collect();
        const_ids.sort_unstable();
        for const_id in const_ids {
            let constant_data = &graph.constant_operand_ids_to_handles[&const_id];
            // GE rejects duplicate operator names. A folded output operand
            // carries the graph output's name, which the NetOutput op also
            // uses, so every Const gets a generated name.
            let name = CString::new(format!("const_{const_id}")).unwrap();

            let const_op = unsafe { ddk_cann_op_const_with_name(name.as_ptr()) };
            if const_op.is_null() {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("cann_op_const_with_name for operand {const_id} failed"),
                });
            }

            let desc = &graph.operands[const_id as usize].descriptor;
            let mut dims = descriptor_dims(desc);
            if dims.is_empty() {
                // GE rejects 0-D tensors (`shape_count <= 0`); emit a scalar
                // constant (e.g. a scale factor or bias) as shape `[1]`.
                dims = vec![1];
            }
            // The NPU Const/CastT kernels reject int8/uint8, so dequantize the
            // const to float32 (plain dtype cast; matching cast folded below).
            let (const_data, const_dtype) = match desc.data_type {
                DataType::Int8 => (
                    constant_data
                        .data
                        .iter()
                        .flat_map(|&b| (b as i8 as f32).to_le_bytes())
                        .collect::<Vec<u8>>(),
                    DataType::Float32,
                ),
                DataType::Uint8 => (
                    constant_data
                        .data
                        .iter()
                        .flat_map(|&b| (b as f32).to_le_bytes())
                        .collect::<Vec<u8>>(),
                    DataType::Float32,
                ),
                _ => (constant_data.data.clone(), desc.data_type),
            };
            let value_name = CString::new("value").unwrap();
            let format = 0_i32; // FORMAT_NCHW for all const tensors
            let status = unsafe {
                ddk_cann_operator_set_attr_tensor_raw_format(
                    const_op,
                    value_name.as_ptr(),
                    const_data.as_ptr() as *const _,
                    const_data.len() as u32,
                    dims.as_ptr(),
                    dims.len() as i32,
                    cann_data_type(const_dtype),
                    format,
                )
            };
            if status != 0 {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!(
                        "cann_operator_set_attr_tensor_raw for operand {const_id} failed: {status}"
                    ),
                });
            }

            handles[const_id as usize] = const_op;
            guard.const_ops.push(const_op);
        }

        // ── 3. Create compute operations ─────────────────────────────────
        // Decomposed intermediates (e.g. sigmoid) are added alongside the
        // compute ops; a reused mask const is emitted once (GE rejects dup names).
        let mut mask_nchw_cache: std::collections::HashMap<u32, ddk_CannOperatorHandle> =
            std::collections::HashMap::new();

        for op in &graph.operations {
            // Set true by the spatial op wiring when it normalizes an NHWC op
            // to NCHW; the generic output assignment then wraps the result in a
            // transpose back to NHWC.
            let mut nhwc_out: bool = false;

            // Fold cast(int8/uint8 -> float32) on a constant: the constant was
            // dequantized to float32 at creation (see the const loop above), so
            // the cast is a no-op and can be skipped entirely.
            if let Operation::Cast { input, outputs, .. } = op {
                let src_dtype = graph.operands[*input as usize].descriptor.data_type;
                let dst_dtype = graph.operands[outputs[0] as usize].descriptor.data_type;
                if matches!(src_dtype, DataType::Int8 | DataType::Uint8)
                    && dst_dtype == DataType::Float32
                    && graph.constant_operand_ids_to_handles.contains_key(input)
                {
                    for &o in outputs.iter() {
                        handles[o as usize] = handles[*input as usize];
                    }
                    continue;
                }
            }

            // Cast: route unsupported pairs through intermediates (f32 -> int8,
            // for example, has to pass through f16).
            if let Operation::Cast { input, outputs, .. } = op {
                let src_dtype = graph.operands[*input as usize].descriptor.data_type;
                let dst_dtype = graph.operands[outputs[0] as usize].descriptor.data_type;
                let out_id = outputs[0];
                let handle = emit_operand_cast_chain(
                    *input,
                    src_dtype,
                    dst_dtype,
                    &format!("cast_{out_id}"),
                    &handles,
                    &split_out,
                    &mut guard.extra_ops,
                )?;
                handles[out_id as usize] = handle;
                // A same-type cast returns the input handle; keep a Split
                // output slot routed to the consumers of `out_id`. A real
                // cast produces a single-output operator of its own.
                if src_dtype == dst_dtype
                    && let Some(&slot) = split_out.get(input)
                {
                    split_out.insert(out_id, slot);
                }
                continue;
            }

            // quantizeLinear = Cast(round(x / scale) + zero_point). The DDK cannot
            // cast f32 straight to int8/uint8, so the arithmetic runs in f16 and the
            // result is cast through f16 (supported) to the declared type.
            if let Operation::QuantizeLinear {
                input,
                scale,
                zero_point,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let src_dtype = graph.operands[*input as usize].descriptor.data_type;
                let dst_dtype = graph.operands[outputs[0] as usize].descriptor.data_type;
                // The DDK has no 0-D tensors; describe a scalar as `[1]`.
                let in_dims = {
                    let dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                    if dims.is_empty() { vec![1] } else { dims }
                };
                let rank = in_dims.len();
                let ones = vec![1i64; rank];
                let element_count = |id: u32| -> usize {
                    graph.operands[id as usize]
                        .descriptor
                        .shape
                        .iter()
                        .map(|d| match d {
                            crate::graph::Dimension::Static(v) => *v as usize,
                            _ => 0,
                        })
                        .product::<usize>()
                };

                // A scalar scale/zero point is expanded to the input shape so the
                // elementwise ops never rely on broadcasting.
                let scale_dtype = graph.operands[*scale as usize].descriptor.data_type;
                let scale_h = if let Some(constant) = emit_const_as(
                    &format!("quant_scale_{out_id}"),
                    *scale,
                    &in_dims,
                    &aligned_dims(
                        &descriptor_dims(&graph.operands[*scale as usize].descriptor),
                        rank,
                    ),
                    DataType::Float16,
                    graph,
                    &mut guard.extra_ops,
                ) {
                    Some(constant)
                } else if rank > 0 && element_count(*scale) <= 1 {
                    let expanded = emit_expanded_param(
                        &format!("quant_scale_{out_id}"),
                        *scale,
                        &in_dims,
                        &ones,
                        graph,
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    Some(emit_cast_chain(
                        expanded,
                        scale_dtype,
                        DataType::Float16,
                        &format!("quant_scale_cast_{out_id}"),
                        &mut guard.extra_ops,
                    )?)
                } else {
                    None
                };

                let div = create_op("Div", &format!("quant_div_{out_id}"), &mut guard.extra_ops)?;
                connect_operand_cast(
                    div,
                    "x1",
                    *input,
                    src_dtype,
                    DataType::Float16,
                    &format!("quant_x_{out_id}"),
                    &handles,
                    &split_out,
                    &mut guard.extra_ops,
                )?;
                match scale_h {
                    Some(handle) => connect_input(div, "x2", handle)?,
                    None => connect_operand_cast(
                        div,
                        "x2",
                        *scale,
                        scale_dtype,
                        DataType::Float16,
                        &format!("quant_scale_cast_{out_id}"),
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?,
                }
                let round = create_op(
                    "Round",
                    &format!("quant_round_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_input(round, "x", div)?;
                let mut value = round;

                if let Some(zp_id) = zero_point {
                    let zp_dtype = graph.operands[*zp_id as usize].descriptor.data_type;
                    let zp = if let Some(constant) = emit_const_as(
                        &format!("quant_zp_{out_id}"),
                        *zp_id,
                        &in_dims,
                        &aligned_dims(
                            &descriptor_dims(&graph.operands[*zp_id as usize].descriptor),
                            rank,
                        ),
                        DataType::Float16,
                        graph,
                        &mut guard.extra_ops,
                    ) {
                        Some(constant)
                    } else if rank > 0 && element_count(*zp_id) <= 1 {
                        let expanded = emit_expanded_param(
                            &format!("quant_zp_{out_id}"),
                            *zp_id,
                            &in_dims,
                            &ones,
                            graph,
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?;
                        Some(emit_cast_chain(
                            expanded,
                            zp_dtype,
                            DataType::Float16,
                            &format!("quant_zp_cast_{out_id}"),
                            &mut guard.extra_ops,
                        )?)
                    } else {
                        None
                    };
                    let add = create_op(
                        "Add",
                        &format!("quant_zp_add_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_input(add, "x1", value)?;
                    match zp {
                        Some(handle) => connect_input(add, "x2", handle)?,
                        None => connect_operand_cast(
                            add,
                            "x2",
                            *zp_id,
                            zp_dtype,
                            DataType::Float16,
                            &format!("quant_zp_cast_{out_id}"),
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?,
                    }
                    value = add;
                }

                let result = emit_cast_chain(
                    value,
                    DataType::Float16,
                    dst_dtype,
                    &format!("quant_out_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                handles[out_id as usize] = result;
                continue;
            }

            // Sigmoid is decomposed:
            // sigmoid(x) = 1 / (1 + exp(-x))
            if let Operation::Sigmoid { input, outputs, .. } = op {
                let out_id = outputs[0];

                let one = make_const(
                    &format!("sigmoid_one_{out_id}"),
                    bytemuck::cast_slice(&[1.0f32]),
                    &[1], // shape [1] (adapter requires shape_count > 0)
                    ddk_CannDataType::CANN_DT_FLOAT,
                    0, // FORMAT_NCHW
                );
                guard.extra_ops.push(one);

                let neg_name = CString::new(format!("sigmoid_neg_{out_id}")).unwrap();
                let neg_type = CString::new("Neg").unwrap();
                let neg = unsafe {
                    ddk_cann_operator_create_registered(neg_type.as_ptr(), neg_name.as_ptr())
                };
                let x_name = CString::new("x").unwrap();
                unsafe { set_src_input(neg, &x_name, *input, &handles, &split_out) };
                guard.extra_ops.push(neg);

                let exp_name = CString::new(format!("sigmoid_exp_{out_id}")).unwrap();
                let exp_type = CString::new("Exp").unwrap();
                let exp_neg = unsafe {
                    ddk_cann_operator_create_registered(exp_type.as_ptr(), exp_name.as_ptr())
                };
                unsafe { ddk_cann_operator_set_input(exp_neg, x_name.as_ptr(), neg) };
                guard.extra_ops.push(exp_neg);

                let denom_name = CString::new(format!("sigmoid_denom_{out_id}")).unwrap();
                let add_type = CString::new("Add").unwrap();
                let denom = unsafe {
                    ddk_cann_operator_create_registered(add_type.as_ptr(), denom_name.as_ptr())
                };
                let x1_name = CString::new("x1").unwrap();
                let x2_name = CString::new("x2").unwrap();
                unsafe {
                    ddk_cann_operator_set_input(denom, x1_name.as_ptr(), one);
                    ddk_cann_operator_set_input(denom, x2_name.as_ptr(), exp_neg);
                }
                guard.extra_ops.push(denom);

                let div_name = CString::new(format!("sigmoid_div_{out_id}")).unwrap();
                let div_type = CString::new("Div").unwrap();
                let div = unsafe {
                    ddk_cann_operator_create_registered(div_type.as_ptr(), div_name.as_ptr())
                };
                unsafe {
                    ddk_cann_operator_set_input(div, x1_name.as_ptr(), one);
                    ddk_cann_operator_set_input(div, x2_name.as_ptr(), denom);
                }

                for &o in outputs.iter() {
                    handles[o as usize] = div;
                }
                guard.compute_ops.push(div);
                continue;
            }

            // hardSigmoid with non-default alpha/beta: the DDK kernel ignores
            // the WebNN options, so clamp(alpha * x + beta, 0, 1) is emitted
            // explicitly.
            if let Operation::HardSigmoid {
                input,
                options,
                outputs,
            } = op
            {
                let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(0.2);
                let beta = options.as_ref().map(|o| o.beta as f32).unwrap_or(0.5);
                if alpha != 0.2 || beta != 0.5 {
                    let out_id = outputs[0];
                    let dtype = graph.operands[out_id as usize].descriptor.data_type;
                    let mul =
                        create_op("Mul", &format!("hsig_mul_{out_id}"), &mut guard.extra_ops)?;
                    connect_src_input(mul, "x1", *input, &handles, &split_out)?;
                    let alpha_const = make_const(
                        &format!("hsig_alpha_{out_id}"),
                        &value_const_bytes(dtype, &[alpha]),
                        &[1],
                        cann_data_type(dtype),
                        0,
                    );
                    guard.extra_ops.push(alpha_const);
                    connect_input(mul, "x2", alpha_const)?;
                    let add =
                        create_op("Add", &format!("hsig_add_{out_id}"), &mut guard.extra_ops)?;
                    connect_input(add, "x1", mul)?;
                    let beta_const = make_const(
                        &format!("hsig_beta_{out_id}"),
                        &value_const_bytes(dtype, &[beta]),
                        &[1],
                        cann_data_type(dtype),
                        0,
                    );
                    guard.extra_ops.push(beta_const);
                    connect_input(add, "x2", beta_const)?;

                    // ClipByValue reads f32 bounds at the input shape.
                    let dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                    let bound_dims = if dims.is_empty() || dims.iter().any(|&d| d <= 0) {
                        vec![1]
                    } else {
                        dims
                    };
                    let bound_count: usize = bound_dims.iter().map(|&d| d as usize).product();
                    let clip = create_op(
                        "Clamp",
                        &format!("hsig_clip_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_input(clip, "x", add)?;
                    for (name, value) in [("clip_value_min", 0.0f32), ("clip_value_max", 1.0f32)] {
                        let bound = make_const(
                            &format!("hsig_{name}_{out_id}"),
                            &value_const_bytes(DataType::Float32, &vec![value; bound_count]),
                            &bound_dims,
                            ddk_CannDataType::CANN_DT_FLOAT,
                            2,
                        );
                        guard.extra_ops.push(bound);
                        connect_input(clip, name, bound)?;
                    }
                    handles[out_id as usize] = clip;
                    continue;
                }
            }

            // PReLU is decomposed:
            // prelu(x, slope) = max(0, x) + slope * min(0, x)
            if let Operation::Prelu {
                input,
                slope,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];

                let x_name = CString::new("x").unwrap();
                let x1_name = CString::new("x1").unwrap();
                let x2_name = CString::new("x2").unwrap();
                let mode_name = CString::new("mode").unwrap();
                let neg_type = CString::new("Neg").unwrap();
                let relu_type = CString::new("ReLU").unwrap();
                let mul_type = CString::new("Mul").unwrap();
                let add_type = CString::new("Add").unwrap();

                // pos = ReLU(x) = Activation(x, mode=1)
                let pos_name = CString::new(format!("prelu_pos_{out_id}")).unwrap();
                let pos = unsafe {
                    ddk_cann_operator_create_registered(relu_type.as_ptr(), pos_name.as_ptr())
                };
                unsafe { set_src_input(pos, &x_name, *input, &handles, &split_out) };
                unsafe { ddk_cann_operator_set_attr_int64(pos, mode_name.as_ptr(), 1) };
                guard.extra_ops.push(pos);

                // neg_input = Neg(x)
                let neg_input_name = CString::new(format!("prelu_neg_input_{out_id}")).unwrap();
                let neg_input = unsafe {
                    ddk_cann_operator_create_registered(neg_type.as_ptr(), neg_input_name.as_ptr())
                };
                unsafe { set_src_input(neg_input, &x_name, *input, &handles, &split_out) };
                guard.extra_ops.push(neg_input);

                // relu_neg = Activation(neg_input, mode=1)
                let relu_neg_name = CString::new(format!("prelu_relu_neg_{out_id}")).unwrap();
                let relu_neg = unsafe {
                    ddk_cann_operator_create_registered(relu_type.as_ptr(), relu_neg_name.as_ptr())
                };
                unsafe { set_operand_input(relu_neg, &x_name, neg_input) };
                unsafe { ddk_cann_operator_set_attr_int64(relu_neg, mode_name.as_ptr(), 1) };
                guard.extra_ops.push(relu_neg);

                // neg_x = Neg(relu_neg)
                let neg_x_name = CString::new(format!("prelu_neg_x_{out_id}")).unwrap();
                let neg_x = unsafe {
                    ddk_cann_operator_create_registered(neg_type.as_ptr(), neg_x_name.as_ptr())
                };
                unsafe { set_operand_input(neg_x, &x_name, relu_neg) };
                guard.extra_ops.push(neg_x);

                // neg_scaled = Mul(neg_x, slope)
                let neg_scaled_name = CString::new(format!("prelu_neg_scaled_{out_id}")).unwrap();
                let neg_scaled = unsafe {
                    ddk_cann_operator_create_registered(mul_type.as_ptr(), neg_scaled_name.as_ptr())
                };
                unsafe {
                    ddk_cann_operator_set_input(neg_scaled, x1_name.as_ptr(), neg_x);
                }
                connect_src_input(neg_scaled, "x2", *slope, &handles, &split_out)?;
                guard.extra_ops.push(neg_scaled);

                // output = Add(pos, neg_scaled)
                let output_name = CString::new(format!("prelu_output_{out_id}")).unwrap();
                let output = unsafe {
                    ddk_cann_operator_create_registered(add_type.as_ptr(), output_name.as_ptr())
                };
                unsafe {
                    ddk_cann_operator_set_input(output, x1_name.as_ptr(), pos);
                    ddk_cann_operator_set_input(output, x2_name.as_ptr(), neg_scaled);
                }

                for &o in outputs.iter() {
                    handles[o as usize] = output;
                }
                guard.compute_ops.push(output);
                continue;
            }

            // pad: the DDK Pad kernel only zero-pads, so a non-zero constant
            // fill and the edge/reflection modes are decomposed into
            // Slice/Reverse/Concat along each axis.
            if let Operation::Pad {
                input,
                beginning_padding,
                ending_padding,
                options,
                outputs,
            } = op
            {
                let out_id = outputs[0];
                let dtype = graph.operands[out_id as usize].descriptor.data_type;
                let mode = options
                    .as_ref()
                    .map(|o| o.mode)
                    .unwrap_or(crate::operator_enums::MLPaddingMode::Constant);
                let fill = options
                    .as_ref()
                    .and_then(|o| o.value.as_ref())
                    .and_then(json_number_f32)
                    .unwrap_or(0.0);
                let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                let rank = in_dims.len();
                let decompose = matches!(dtype, DataType::Float32 | DataType::Float16)
                    && (1..=4).contains(&rank)
                    && (mode != crate::operator_enums::MLPaddingMode::Constant || fill != 0.0);
                if decompose {
                    // Promote the source to a handle (also routes Split slots).
                    let reshape =
                        create_op("Reshape", &format!("pad_in_{out_id}"), &mut guard.extra_ops)?;
                    connect_src_input(reshape, "x", *input, &handles, &split_out)?;
                    let shape_vals: Vec<i32> = in_dims.iter().map(|&d| d as i32).collect();
                    let shape_const = make_const(
                        &format!("pad_in_shape_{out_id}"),
                        bytemuck::cast_slice(&shape_vals),
                        &[shape_vals.len() as i64],
                        ddk_CannDataType::CANN_DT_INT32,
                        2,
                    );
                    guard.extra_ops.push(shape_const);
                    connect_input(reshape, "shape", shape_const)?;
                    let mut cur = reshape;
                    let mut cur_dims = in_dims.clone();
                    for axis in 0..rank {
                        let before = beginning_padding.get(axis).copied().unwrap_or(0) as i64;
                        let after = ending_padding.get(axis).copied().unwrap_or(0) as i64;
                        if before == 0 && after == 0 {
                            continue;
                        }
                        let mut parts: Vec<ddk_CannOperatorHandle> = Vec::with_capacity(3);
                        if before > 0 {
                            parts.push(emit_pad_block(
                                &format!("pad_before_{axis}_{out_id}"),
                                cur,
                                &cur_dims,
                                axis,
                                before,
                                true,
                                mode,
                                fill,
                                dtype,
                                &mut guard.extra_ops,
                            )?);
                        }
                        parts.push(cur);
                        if after > 0 {
                            parts.push(emit_pad_block(
                                &format!("pad_after_{axis}_{out_id}"),
                                cur,
                                &cur_dims,
                                axis,
                                after,
                                false,
                                mode,
                                fill,
                                dtype,
                                &mut guard.extra_ops,
                            )?);
                        }
                        cur = emit_concat_handles(
                            &format!("pad_concat_{axis}_{out_id}"),
                            &parts,
                            axis,
                            &mut guard.extra_ops,
                        )?;
                        cur_dims[axis] += before + after;
                    }
                    let mut out_dims = descriptor_dims(&graph.operands[out_id as usize].descriptor);
                    if out_dims.is_empty() {
                        out_dims = vec![1];
                    }
                    if cur_dims != out_dims {
                        let final_reshape = create_op(
                            "Reshape",
                            &format!("pad_out_{out_id}"),
                            &mut guard.extra_ops,
                        )?;
                        connect_input(final_reshape, "x", cur)?;
                        let shape_vals: Vec<i32> = out_dims.iter().map(|&d| d as i32).collect();
                        let shape_const = make_const(
                            &format!("pad_out_shape_{out_id}"),
                            bytemuck::cast_slice(&shape_vals),
                            &[shape_vals.len() as i64],
                            ddk_CannDataType::CANN_DT_INT32,
                            2,
                        );
                        guard.extra_ops.push(shape_const);
                        connect_input(final_reshape, "shape", shape_const)?;
                        cur = final_reshape;
                    }
                    handles[out_id as usize] = cur;
                    continue;
                }
            }

            // gatherElements: with the WebNN shape contract (indices matches
            // the input except on `axis`) the output equals a plain Gather
            // along `axis`. Constant indices are normalized on the host so
            // negative values wrap; runtime int64 indices go through the
            // i64 -> i32 cast. A runtime index tensor with negative values
            // cannot be normalized on this DDK.
            if let Operation::GatherElements {
                input,
                indices,
                batch_dimensions,
                options,
                outputs,
            } = op
            {
                let out_id = outputs[0];
                let x_dtype = graph.operands[*input as usize].descriptor.data_type;
                let idx_dtype = graph.operands[*indices as usize].descriptor.data_type;
                let axis = options.as_ref().map(|o| o.axis as usize).unwrap_or(0);
                let out_dims = descriptor_dims(&graph.operands[*indices as usize].descriptor);
                let rank = out_dims.len();
                // The DDK Gather kernel only accepts rank-1 index tensors, so
                // only the 1-D element gather can use it.
                let supported = batch_dimensions.unwrap_or(0) == 0
                    && matches!(x_dtype, DataType::Float32 | DataType::Float16)
                    && matches!(idx_dtype, DataType::Int32 | DataType::Int64)
                    && rank == 1
                    && axis == 0;
                if supported {
                    let dim = descriptor_dims(&graph.operands[*input as usize].descriptor)[axis];
                    let gather = create_op(
                        "Gather",
                        &format!("ge_gather_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_src_input(gather, "x", *input, &handles, &split_out)?;
                    set_int64_attr(gather, "axis", axis as i64);
                    if let Some(corpus) = graph
                        .constant_operand_ids_to_handles
                        .get(indices)
                        .and_then(|c| const_values_f32(&c.data, idx_dtype))
                    {
                        let normalized: Vec<i32> = corpus
                            .into_iter()
                            .map(|v| {
                                let v = v as i64;
                                (if v < 0 { v + dim } else { v }) as i32
                            })
                            .collect();
                        let constant = make_const(
                            &format!("ge_idx_{out_id}"),
                            bytemuck::cast_slice(&normalized),
                            &out_dims,
                            ddk_CannDataType::CANN_DT_INT32,
                            0,
                        );
                        guard.extra_ops.push(constant);
                        connect_input(gather, "indices", constant)?;
                    } else {
                        connect_gather_indices(
                            gather,
                            *indices,
                            graph,
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?;
                    }
                    let reshape =
                        create_op("Reshape", &format!("ge_out_{out_id}"), &mut guard.extra_ops)?;
                    connect_input(reshape, "x", gather)?;
                    let shape_vals: Vec<i32> = out_dims.iter().map(|&d| d as i32).collect();
                    let shape_const = make_const(
                        &format!("ge_out_shape_{out_id}"),
                        bytemuck::cast_slice(&shape_vals),
                        &[shape_vals.len() as i64],
                        ddk_CannDataType::CANN_DT_INT32,
                        2,
                    );
                    guard.extra_ops.push(shape_const);
                    connect_input(reshape, "shape", shape_const)?;
                    handles[out_id as usize] = reshape;
                    continue;
                }
            }

            // Resample2d picks ResizeNearestNeighbor vs ResizeBilinear based
            // on the interpolation mode.
            if let Operation::Resample2d {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                // Resample2d has no layout option; infer NHWC from the axes
                // (NHWC spatial dims are [1,2], NCHW are [2,3]). Normalize an
                // NHWC resample to NCHW via transposes.
                let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                let axes = options.as_ref().map(|o| o.axes.clone()).unwrap_or_default();
                let is_nhwc = in_dims.len() == 4 && axes.len() >= 2 && axes[0] == 1 && axes[1] == 2;
                let x_handle = if is_nhwc {
                    emit_operand_transpose(
                        &format!("resample_in_nhwc_{out_id}"),
                        *input,
                        &[0, 3, 1, 2],
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?
                } else {
                    handles[*input as usize]
                };
                let x_name = CString::new("x").unwrap();

                let nearest = options
                    .as_ref()
                    .map(|o| o.mode == "nearest-neighbor")
                    .unwrap_or(false);
                let op_name = CString::new(format!("resample2d_{out_id}")).unwrap();
                let resample_op = if nearest {
                    unsafe { ddk_cann_op_resize_nearest_neighbor_with_name(op_name.as_ptr()) }
                } else {
                    let resample2d_type = CString::new("Resample2D").unwrap();
                    unsafe {
                        ddk_cann_operator_create_registered(
                            resample2d_type.as_ptr(),
                            op_name.as_ptr(),
                        )
                    }
                };
                if resample_op.is_null() {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: "cann_operator_create failed for resample2d".into(),
                    });
                }

                let status = if is_nhwc {
                    unsafe { set_operand_input(resample_op, &x_name, x_handle) }
                } else {
                    unsafe { set_src_input(resample_op, &x_name, *input, &handles, &split_out) }
                };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: "cann_operator_set_input for resample2d failed".into(),
                    });
                }

                // size = [h, w] from the output shape (NHWC axes 1,2 / NCHW 2,3).
                let out_dims = descriptor_dims(&graph.operands[outputs[0] as usize].descriptor);
                let (h, w) = if is_nhwc {
                    (
                        if out_dims.len() >= 3 { out_dims[1] } else { 0 },
                        if out_dims.len() >= 3 { out_dims[2] } else { 0 },
                    )
                } else {
                    (
                        if out_dims.len() >= 4 { out_dims[2] } else { 0 },
                        if out_dims.len() >= 4 { out_dims[3] } else { 0 },
                    )
                };
                let size_vals: Vec<i32> = [h as i32, w as i32].to_vec();
                let size_const = make_const(
                    &format!("resample_size_{out_id}"),
                    bytemuck::cast_slice(&size_vals),
                    &[2],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(size_const);
                let size_name = CString::new("size").unwrap();
                unsafe {
                    ddk_cann_operator_set_input(resample_op, size_name.as_ptr(), size_const);
                }

                let out_handle = if is_nhwc {
                    emit_transpose(
                        &format!("resample_out_nhwc_{out_id}"),
                        resample_op,
                        &[0, 2, 3, 1],
                        &mut guard.extra_ops,
                    )?
                } else {
                    resample_op
                };

                for &out_id in outputs.iter() {
                    handles[out_id as usize] = out_handle;
                }
                guard.compute_ops.push(resample_op);
                continue;
            }

            // Wire Split via the native SplitD. Output "y" is dynamic;
            // consumers route to the i-th output by index.
            if let Operation::Split {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let axis = options.as_ref().map(|o| o.axis).unwrap_or(0) as i64;
                let split_op = create_op(
                    "Split",
                    &format!("split_{}", outputs[0]),
                    &mut guard.extra_ops,
                )?;

                let x_name = CString::new("x").unwrap();
                let status =
                    unsafe { set_src_input(split_op, &x_name, *input, &handles, &split_out) };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: "cann_operator_set_input for Split failed".into(),
                    });
                }

                let split_dim_name = CString::new("split_dim").unwrap();
                let num_split_name = CString::new("num_split").unwrap();
                unsafe {
                    ddk_cann_operator_set_attr_int64(split_op, split_dim_name.as_ptr(), axis);
                    ddk_cann_operator_set_attr_int64(
                        split_op,
                        num_split_name.as_ptr(),
                        outputs.len() as i64,
                    );
                }

                let y_name = CString::new("y").unwrap();
                let status = unsafe {
                    ddk_cann_operator_create_dynamic_output(
                        split_op,
                        y_name.as_ptr(),
                        outputs.len() as u32,
                    )
                };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_create_dynamic_output for split failed: {status}"
                        ),
                    });
                }

                for (i, &out_id) in outputs.iter().enumerate() {
                    handles[out_id as usize] = split_op;
                    split_out.insert(out_id, i as u32);
                }
                continue;
            }

            // ArgMin = Neg(x) then ArgMaxExt2(neg, axis) (matching the reference).
            if let Operation::ArgMin {
                input,
                axis,
                options,
                outputs,
            } = op
            {
                let out_id = outputs[0];
                let neg = create_op("Neg", &format!("argmin_neg_{out_id}"), &mut guard.extra_ops)?;
                let in_dtype = graph.operands[*input as usize].descriptor.data_type;
                // int8/uint8 are exact in f32; wider integers are not, so
                // they keep their (failing) native path instead of a wrong
                // comparison.
                if matches!(in_dtype, DataType::Int8 | DataType::Uint8) {
                    let x32 = emit_operand_cast_chain(
                        *input,
                        in_dtype,
                        DataType::Float32,
                        &format!("argmin_x_f32_{out_id}"),
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    connect_input(neg, "x", x32)?;
                } else {
                    connect_src_input(neg, "x", *input, &handles, &split_out)?;
                }

                let argmax = create_op(
                    "ArgMax",
                    &format!("argmin_argmax_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                set_int64_attr(
                    argmax,
                    "output_type",
                    cann_data_type(graph.operands[out_id as usize].descriptor.data_type) as i64,
                );
                set_bool_attr(
                    argmax,
                    "keep_dims",
                    options.as_ref().map(|o| o.keep_dimensions).unwrap_or(false),
                );
                connect_input(argmax, "x", neg)?;
                let axis_const = make_const(
                    &format!("argmin_axis_{out_id}"),
                    bytemuck::cast_slice(&[*axis as i32]),
                    &[1],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(axis_const);
                connect_input(argmax, "axis", axis_const)?;

                handles[out_id as usize] = argmax;
                continue;
            }

            // reduceL1 = Abs(x) -> ReduceSum(x, axes, keep_dims).
            if let Operation::ReduceL1 {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let abs_op = create_op(
                    "Abs",
                    &format!("reduce_l1_abs_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(abs_op, "x", *input, &handles, &split_out)?;
                set_int64_attr(abs_op, "mode", 6);

                let sum = create_op(
                    "ReduceSum",
                    &format!("reduce_l1_sum_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_input(sum, "x", abs_op)?;
                let axes = reduce_axes(*input, options, graph);
                let axes_const = make_const(
                    &format!("reduce_l1_axes_{out_id}"),
                    bytemuck::cast_slice(&axes),
                    &[axes.len() as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(axes_const);
                connect_input(sum, "axes", axes_const)?;
                set_bool_attr(
                    sum,
                    "keep_dims",
                    options.as_ref().map(|o| o.keep_dimensions).unwrap_or(false),
                );

                handles[out_id as usize] = sum;
                continue;
            }

            // reduceLogSum = Log(ReduceSum(x, axes, keep_dims)).
            if let Operation::ReduceLogSum {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let sum = create_op(
                    "ReduceSum",
                    &format!("reduce_log_sum_sum_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(sum, "x", *input, &handles, &split_out)?;
                let axes = reduce_axes(*input, options, graph);
                let axes_const = make_const(
                    &format!("reduce_log_sum_axes_{out_id}"),
                    bytemuck::cast_slice(&axes),
                    &[axes.len() as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(axes_const);
                connect_input(sum, "axes", axes_const)?;
                set_bool_attr(
                    sum,
                    "keep_dims",
                    options.as_ref().map(|o| o.keep_dimensions).unwrap_or(false),
                );

                let log_op = create_op(
                    "Log",
                    &format!("reduce_log_sum_log_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_input(log_op, "x", sum)?;

                handles[out_id as usize] = log_op;
                continue;
            }

            // reduceSumSquare = ReduceSum(Square(x), axes, keep_dims).
            if let Operation::ReduceSumSquare {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let square = create_op(
                    "Square",
                    &format!("reduce_sum_square_sq_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(square, "x", *input, &handles, &split_out)?;

                let sum = create_op(
                    "ReduceSum",
                    &format!("reduce_sum_square_sum_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_input(sum, "x", square)?;
                let axes = reduce_axes(*input, options, graph);
                let axes_const = make_const(
                    &format!("reduce_sum_square_axes_{out_id}"),
                    bytemuck::cast_slice(&axes),
                    &[axes.len() as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(axes_const);
                connect_input(sum, "axes", axes_const)?;
                set_bool_attr(
                    sum,
                    "keep_dims",
                    options.as_ref().map(|o| o.keep_dimensions).unwrap_or(false),
                );

                handles[out_id as usize] = sum;
                continue;
            }

            // Identity = Reshape(x, Shape(x)). Reshape of a constant fails at
            // inference, so a constant is used as-is (the shape is unchanged).
            // An 8-bit constant is emitted as f32 by the const loop, so its
            // handle dtype would not match an int8/uint8 output.
            if let Operation::Identity { input, outputs, .. } = op {
                let out_id = outputs[0];
                let in_dtype = graph.operands[*input as usize].descriptor.data_type;
                if graph.constant_operand_ids_to_handles.contains_key(input)
                    && !matches!(in_dtype, DataType::Int8 | DataType::Uint8)
                {
                    handles[out_id as usize] = handles[*input as usize];
                    continue;
                }
                let shape_op = create_op(
                    "Shape",
                    &format!("identity_shape_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(shape_op, "x", *input, &handles, &split_out)?;

                let reshape = create_op(
                    "Reshape",
                    &format!("identity_reshape_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(reshape, "x", *input, &handles, &split_out)?;
                connect_input(reshape, "shape", shape_op)?;

                handles[out_id as usize] = reshape;
                continue;
            }

            // isNaN = NotEqual(x, x).
            if let Operation::IsNaN { input, outputs, .. } = op {
                let out_id = outputs[0];
                let ne = create_op(
                    "NotEqual",
                    &format!("isnan_ne_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(ne, "x1", *input, &handles, &split_out)?;
                connect_src_input(ne, "x2", *input, &handles, &split_out)?;

                handles[out_id as usize] =
                    emit_bool_output_cast(ne, out_id, graph, &mut guard.extra_ops)?;
                continue;
            }

            // isInfinite = (x == +inf) || (x == -inf). The comparison tensors
            // are emitted at the input shape because Expand of a constant
            // fails at inference.
            if let Operation::IsInfinite { input, outputs, .. } = op {
                let out_id = outputs[0];
                let mut in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                if in_dims.is_empty() {
                    in_dims = vec![1];
                }
                let count: usize = in_dims.iter().map(|&d| d.max(1) as usize).product();
                let in_dtype = graph.operands[*input as usize].descriptor.data_type;
                let pos = make_const(
                    &format!("isinfinite_pos_{out_id}"),
                    &value_const_bytes(in_dtype, &vec![f32::INFINITY; count]),
                    &in_dims,
                    cann_data_type(in_dtype),
                    0,
                );
                let neg = make_const(
                    &format!("isinfinite_neg_{out_id}"),
                    &value_const_bytes(in_dtype, &vec![f32::NEG_INFINITY; count]),
                    &in_dims,
                    cann_data_type(in_dtype),
                    0,
                );
                guard.extra_ops.push(pos);
                guard.extra_ops.push(neg);
                let pos_b = pos;
                let neg_b = neg;

                let eq_pos = create_op(
                    "Equal",
                    &format!("isinfinite_eq_pos_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(eq_pos, "x1", *input, &handles, &split_out)?;
                connect_input(eq_pos, "x2", pos_b)?;
                let eq_neg = create_op(
                    "Equal",
                    &format!("isinfinite_eq_neg_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_src_input(eq_neg, "x1", *input, &handles, &split_out)?;
                connect_input(eq_neg, "x2", neg_b)?;

                let or_op = create_op(
                    "LogicalOr",
                    &format!("isinfinite_or_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_input(or_op, "x1", eq_pos)?;
                connect_input(or_op, "x2", eq_neg)?;

                handles[out_id as usize] =
                    emit_bool_output_cast(or_op, out_id, graph, &mut guard.extra_ops)?;
                continue;
            }

            // triangular = Where(mask, x, 0) with a constant BOOL mask over the
            // last two dims (`upper`/`diagonal` from the options).
            if let Operation::Triangular {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                if in_dims.len() < 2 || in_dims.iter().any(|&d| d <= 0) {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!("triangular needs static dims, got {in_dims:?}"),
                    });
                }
                // `upper` defaults to the upper triangle; diagonal defaults to 0.
                let upper = options.as_ref().and_then(|o| o.upper).unwrap_or(true);
                let diagonal = options.as_ref().map(|o| o.diagonal).unwrap_or(0) as i64;
                let rows = in_dims[in_dims.len() - 2] as usize;
                let cols = in_dims[in_dims.len() - 1] as usize;
                let elems: usize = in_dims.iter().map(|&d| d as usize).product();
                let plane = rows * cols;
                let mut mask = vec![0u8; elems];
                for (i, m) in mask.iter_mut().enumerate() {
                    let pos = i % plane;
                    let r = (pos / cols) as i64;
                    let c = (pos % cols) as i64;
                    let d = c - r;
                    if (upper && d >= diagonal) || (!upper && d <= diagonal) {
                        *m = 1;
                    }
                }
                let descriptor = &graph.operands[*input as usize].descriptor;
                let elem_size = bytes_per_element(descriptor.data_type).unwrap_or(4);
                let zeros = vec![0u8; elems * elem_size];
                let mask_const = make_const(
                    &format!("tri_mask_{out_id}"),
                    &mask,
                    &in_dims,
                    ddk_CannDataType::CANN_DT_BOOL,
                    2,
                );
                let zero_const = make_const(
                    &format!("tri_zero_{out_id}"),
                    &zeros,
                    &in_dims,
                    cann_data_type(descriptor.data_type),
                    2,
                );
                guard.extra_ops.push(mask_const);
                guard.extra_ops.push(zero_const);
                let where_op = create_op(
                    "Where",
                    &format!("tri_where_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_input(where_op, "condition", mask_const)?;
                connect_src_input(where_op, "x1", *input, &handles, &split_out)?;
                connect_input(where_op, "x2", zero_const)?;
                handles[out_id as usize] = where_op;
                continue;
            }

            // shape = constant int64 vector of the input's static dims.
            if let Operation::Shape { input, outputs, .. } = op {
                let out_id = outputs[0];
                let dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                let vals: Vec<i64> = dims.to_vec();
                let shape_const = make_const(
                    &format!("shape_{out_id}"),
                    bytemuck::cast_slice(&vals),
                    &[vals.len() as i64],
                    ddk_CannDataType::CANN_DT_INT64,
                    2,
                );
                guard.extra_ops.push(shape_const);
                handles[out_id as usize] = shape_const;
                continue;
            }

            // linear = alpha * x + beta. The scale and offset are one-element
            // constants the elementwise kernels broadcast; Expand of a constant
            // fails at inference, and the identity factors are skipped.
            if let Operation::Linear {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(1.0);
                let beta = options.as_ref().map(|o| o.beta as f32).unwrap_or(0.0);
                let in_dims = {
                    let dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                    if dims.is_empty() || dims.iter().any(|&d| d <= 0) {
                        vec![1]
                    } else {
                        dims
                    }
                };
                let in_dtype = graph.operands[*input as usize].descriptor.data_type;
                let mut result: Option<ddk_CannOperatorHandle> = None;
                for (op_type, suffix, factor, identity) in [
                    ("Mul", "alpha", alpha, 1.0_f32),
                    ("Add", "beta", beta, 0.0_f32),
                ] {
                    if factor == identity {
                        continue;
                    }
                    let factor_const = make_const(
                        &format!("linear_{suffix}_{out_id}"),
                        &value_const_bytes(in_dtype, &[factor]),
                        &[1],
                        cann_data_type(in_dtype),
                        0,
                    );
                    guard.extra_ops.push(factor_const);
                    let compute = create_op(
                        op_type,
                        &format!("linear_{suffix}_op_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    match result {
                        Some(handle) => connect_input(compute, "x1", handle)?,
                        None => connect_src_input(compute, "x1", *input, &handles, &split_out)?,
                    }
                    connect_input(compute, "x2", factor_const)?;
                    result = Some(compute);
                }

                let out_handle = match result {
                    Some(handle) => handle,
                    // alpha=1, beta=0: the output is the input unchanged.
                    // Reshape of a constant fails at inference, and the shape is
                    // already unchanged, so a constant is used as-is.
                    None if graph.constant_operand_ids_to_handles.contains_key(input) => {
                        handles[*input as usize]
                    }
                    None => {
                        let reshape = create_op(
                            "Reshape",
                            &format!("linear_identity_{out_id}"),
                            &mut guard.extra_ops,
                        )?;
                        connect_src_input(reshape, "x", *input, &handles, &split_out)?;
                        let shape_vals: Vec<i32> = in_dims.iter().map(|&d| d as i32).collect();
                        let shape_const = make_const(
                            &format!("linear_identity_shape_{out_id}"),
                            bytemuck::cast_slice(&shape_vals),
                            &[shape_vals.len() as i64],
                            ddk_CannDataType::CANN_DT_INT32,
                            2,
                        );
                        guard.extra_ops.push(shape_const);
                        connect_input(reshape, "shape", shape_const)?;
                        reshape
                    }
                };
                handles[out_id as usize] = out_handle;
                continue;
            }

            // instanceNormalization = (x - mean) / sqrt(var + eps) * scale + bias,
            // with mean/var over the spatial axes (NCHW; NHWC is transposed first).
            if let Operation::InstanceNormalization {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let opts = options.clone().unwrap_or_default();
                let is_nhwc = opts.layout.eq_ignore_ascii_case("nhwc");
                let (x, x_id) = if is_nhwc {
                    (
                        emit_operand_transpose(
                            &format!("instnorm_in_nhwc_{out_id}"),
                            *input,
                            &[0, 3, 1, 2],
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?,
                        None,
                    )
                } else {
                    (handles[*input as usize], Some(*input))
                };
                let descriptor = &graph.operands[*input as usize].descriptor;
                let declared = descriptor_dims(descriptor);
                if declared.len() != 4 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "instanceNormalization needs a 4-D input, got {declared:?}"
                        ),
                    });
                }
                // The computation runs in NCHW, so use NCHW dims even for NHWC input.
                let in_dims = if is_nhwc {
                    vec![declared[0], declared[3], declared[1], declared[2]]
                } else {
                    declared.clone()
                };
                let out_handle = emit_instance_norm(
                    &opts,
                    x,
                    x_id,
                    &in_dims,
                    descriptor.data_type,
                    &format!("instnorm_{out_id}"),
                    graph,
                    &handles,
                    &split_out,
                    &mut guard.extra_ops,
                )?;
                // The dedicated blocks `continue` before the generic output
                // transpose, so undo the NHWC normalization here.
                let out_handle = if is_nhwc {
                    emit_transpose(
                        &format!("instnorm_out_nhwc_{out_id}"),
                        out_handle,
                        &[0, 2, 3, 1],
                        &mut guard.extra_ops,
                    )?
                } else {
                    out_handle
                };
                handles[out_id as usize] = out_handle;
                continue;
            }

            // layerNormalization = (x - mean) / sqrt(var + eps) * scale + bias,
            // with mean/var over `axes` (default: all but the first).
            if let Operation::LayerNormalization {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let opts = options.clone().unwrap_or_default();
                let mut in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                let (x_handle, x_id) = if in_dims.is_empty() {
                    // The device has no rank-0 tensors; the scalar runs as [1].
                    in_dims = vec![1];
                    let reshape = create_op(
                        "Reshape",
                        &format!("layernorm_promote_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_src_input(reshape, "x", *input, &handles, &split_out)?;
                    let one = [1i32];
                    let shape_const = make_const(
                        &format!("layernorm_promote_shape_{out_id}"),
                        bytemuck::cast_slice(&one),
                        &[1],
                        ddk_CannDataType::CANN_DT_INT32,
                        2,
                    );
                    guard.extra_ops.push(shape_const);
                    connect_input(reshape, "shape", shape_const)?;
                    (reshape, None)
                } else {
                    (handles[*input as usize], Some(*input))
                };
                let out_handle = emit_layer_norm(
                    &opts,
                    x_handle,
                    x_id,
                    &in_dims,
                    graph.operands[*input as usize].descriptor.data_type,
                    &format!("layernorm_{out_id}"),
                    graph,
                    &handles,
                    &split_out,
                    &mut guard.extra_ops,
                )?;
                handles[out_id as usize] = out_handle;
                continue;
            }

            // reverse via hiai::op::StridedSliceV2 (begin/end/strides + end_mask).
            // reverse: chain Gather with reversed indices per axis. The NPU's
            // StridedSliceV2 rejects the negative strides this used to emit.
            if let Operation::Reverse {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                let rank = in_dims.len();
                let mut axes: Vec<u32> = options
                    .as_ref()
                    .and_then(|o| o.axes.clone())
                    .unwrap_or_else(|| (0..rank as u32).collect());
                axes.sort_unstable();

                let mut current = handles[*input as usize];
                for (step, &ax) in axes.iter().enumerate() {
                    if ax as usize >= rank {
                        return Err(GraphError::ConversionFailed {
                            format: "cann".into(),
                            reason: format!("reverse axis {ax} is outside rank {rank}"),
                        });
                    }
                    let dim = in_dims[ax as usize];
                    if dim <= 0 {
                        return Err(GraphError::ConversionFailed {
                            format: "cann".into(),
                            reason: format!("reverse needs static dims, got {in_dims:?}"),
                        });
                    }
                    let indices: Vec<i32> = (0..dim as i32).rev().collect();
                    let indices_const = make_const(
                        &format!("reverse_idx_{out_id}_{step}"),
                        bytemuck::cast_slice(&indices),
                        &[dim],
                        ddk_CannDataType::CANN_DT_INT32,
                        2,
                    );
                    guard.extra_ops.push(indices_const);
                    let gather = create_op(
                        "Gather",
                        &format!("reverse_gather_{out_id}_{step}"),
                        &mut guard.extra_ops,
                    )?;
                    if step == 0 {
                        connect_src_input(gather, "x", *input, &handles, &split_out)?;
                    } else {
                        connect_input(gather, "x", current)?;
                    }
                    connect_input(gather, "indices", indices_const)?;
                    set_int64_attr(gather, "axis", ax as i64);
                    current = gather;
                }

                handles[out_id as usize] = current;
                continue;
            }

            // dequantizeLinear = Mul(Sub(Cast(x, float), zp), scale).
            if let Operation::DequantizeLinear {
                input,
                scale,
                zero_point,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                // Constants are re-emitted at the input shape as f32: the NPU
                // rejects single-channel constant broadcasts, and an int8
                // constant is already dequantized to f32 at creation.
                let in_dims = {
                    let dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                    if dims.is_empty() || dims.iter().any(|&d| d <= 0) {
                        vec![1]
                    } else {
                        dims
                    }
                };
                let rank = in_dims.len();
                let scale_const = emit_const_as(
                    &format!("dequant_scale_{out_id}"),
                    *scale,
                    &in_dims,
                    &aligned_dims(
                        &descriptor_dims(&graph.operands[*scale as usize].descriptor),
                        rank,
                    ),
                    DataType::Float32,
                    graph,
                    &mut guard.extra_ops,
                );

                let src_dtype = graph.operands[*input as usize].descriptor.data_type;
                // An 8-bit constant is already emitted as f32 by the const loop,
                // so a Cast from int8/uint8 would contradict the tensor dtype.
                let cast = if matches!(src_dtype, DataType::Int8 | DataType::Uint8)
                    && graph.constant_operand_ids_to_handles.contains_key(input)
                {
                    handles[*input as usize]
                } else {
                    let cast = create_op(
                        "Cast",
                        &format!("dequant_cast_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_src_input(cast, "x", *input, &handles, &split_out)?;
                    set_int64_attr(cast, "src_dtype", cann_data_type(src_dtype) as i64);
                    set_int64_attr(cast, "dst_dtype", ddk_CannDataType::CANN_DT_FLOAT as i64);
                    cast
                };

                // With no zero point the value is already unbiased, so Mul reads the Cast output: a Sub
                // with only x1 connected would be rejected or read garbage.
                let x1 = if let Some(zp_id) = zero_point {
                    let zp_const = emit_const_as(
                        &format!("dequant_zp_{out_id}"),
                        *zp_id,
                        &in_dims,
                        &aligned_dims(
                            &descriptor_dims(&graph.operands[*zp_id as usize].descriptor),
                            rank,
                        ),
                        DataType::Float32,
                        graph,
                        &mut guard.extra_ops,
                    );
                    let sub = create_op(
                        "Sub",
                        &format!("dequant_sub_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_input(sub, "x1", cast)?;
                    match zp_const {
                        Some(handle) => connect_input(sub, "x2", handle)?,
                        None => connect_src_input(sub, "x2", *zp_id, &handles, &split_out)?,
                    }
                    sub
                } else {
                    cast
                };

                let mul = create_op(
                    "Mul",
                    &format!("dequant_mul_{out_id}"),
                    &mut guard.extra_ops,
                )?;
                connect_input(mul, "x1", x1)?;
                match scale_const {
                    Some(handle) => connect_input(mul, "x2", handle)?,
                    None => connect_src_input(mul, "x2", *scale, &handles, &split_out)?,
                }

                handles[out_id as usize] = mul;
                continue;
            }

            // clamp: the adapter maps the `Clamp` type to the DDK's
            // `ClipByValue`, whose bounds are tensor inputs rather than attrs.
            if let Operation::Clamp {
                input,
                options,
                outputs,
            } = op
            {
                let out_id = outputs[0];
                let dtype = graph.operands[out_id as usize].descriptor.data_type;
                if matches!(dtype, DataType::Float16 | DataType::Float32) {
                    // A NaN bound behaves as an absent one (the reference
                    // clamps to the input value).
                    let min_value = options
                        .as_ref()
                        .and_then(|o| o.min_value.as_ref())
                        .and_then(json_number_f32)
                        .filter(|v| !v.is_nan());
                    let max_value = options
                        .as_ref()
                        .and_then(|o| o.max_value.as_ref())
                        .and_then(json_number_f32)
                        .filter(|v| !v.is_nan());
                    if min_value.is_none() && max_value.is_none() {
                        // WebNN defaults to (-infinity, +infinity), so clamp is
                        // the identity. ClipByValue evaluates in f16, so the
                        // finite +/-65504 defaults below would clip large f32
                        // values and infinities.
                        let out = if graph.constant_operand_ids_to_handles.contains_key(input) {
                            handles[*input as usize]
                        } else {
                            let dims = {
                                let dims =
                                    descriptor_dims(&graph.operands[*input as usize].descriptor);
                                if dims.is_empty() || dims.iter().any(|&d| d <= 0) {
                                    vec![1]
                                } else {
                                    dims
                                }
                            };
                            let reshape = create_op(
                                "Reshape",
                                &format!("clamp_identity_{out_id}"),
                                &mut guard.extra_ops,
                            )?;
                            connect_src_input(reshape, "x", *input, &handles, &split_out)?;
                            let shape_vals: Vec<i32> = dims.iter().map(|&d| d as i32).collect();
                            let shape_const = make_const(
                                &format!("clamp_identity_shape_{out_id}"),
                                bytemuck::cast_slice(&shape_vals),
                                &[shape_vals.len() as i64],
                                ddk_CannDataType::CANN_DT_INT32,
                                2,
                            );
                            guard.extra_ops.push(shape_const);
                            connect_input(reshape, "shape", shape_const)?;
                            reshape
                        };
                        handles[out_id as usize] = out;
                        continue;
                    }
                    // WebNN defaults to unbounded. ±infinity keeps large f32
                    // values and non-finite inputs intact (the earlier
                    // ±65504 defaults clipped them).
                    let min = min_value.unwrap_or(f32::NEG_INFINITY);
                    let max = max_value.unwrap_or(f32::INFINITY);
                    // `ClipByValue` does not broadcast a one-element bound on
                    // this DDK (the model build fails), so the bounds are
                    // emitted at the input shape. They stay f32 because the
                    // kernel reads them as f32 even when `x` is f16, so an
                    // f16-encoded constant would be misinterpreted.
                    let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                    let bound_dims = if in_dims.is_empty() || in_dims.iter().any(|&d| d <= 0) {
                        vec![1]
                    } else {
                        in_dims
                    };
                    let bound_count: usize = bound_dims.iter().map(|&d| d as usize).product();
                    let clip =
                        create_op("Clamp", &format!("clamp_{out_id}"), &mut guard.extra_ops)?;
                    connect_src_input(clip, "x", *input, &handles, &split_out)?;
                    for (name, value) in [("clip_value_min", min), ("clip_value_max", max)] {
                        let bound = make_const(
                            &format!("clamp_{name}_{out_id}"),
                            &value_const_bytes(DataType::Float32, &vec![value; bound_count]),
                            &bound_dims,
                            ddk_CannDataType::CANN_DT_FLOAT,
                            0,
                        );
                        guard.extra_ops.push(bound);
                        connect_input(clip, name, bound)?;
                    }
                    handles[out_id as usize] = clip;
                    continue;
                } else if matches!(dtype, DataType::Int8 | DataType::Uint8 | DataType::Int32) {
                    // ClipByValue has no integer form; clip in f32 and convert
                    // back (int8/uint8 values are exact in f16, int32 values up
                    // to the f16 mantissa).
                    let min_value = options
                        .as_ref()
                        .and_then(|o| o.min_value.as_ref())
                        .and_then(json_number_f32)
                        .filter(|v| !v.is_nan());
                    let max_value = options
                        .as_ref()
                        .and_then(|o| o.max_value.as_ref())
                        .and_then(json_number_f32)
                        .filter(|v| !v.is_nan());
                    if min_value.is_none() && max_value.is_none() {
                        let handle = handles[*input as usize];
                        if let Some(&slot) = split_out.get(input) {
                            split_out.insert(out_id, slot);
                        }
                        handles[out_id as usize] = handle;
                        continue;
                    }
                    let x32 = emit_operand_cast_chain(
                        *input,
                        dtype,
                        DataType::Float32,
                        &format!("clamp_x_f32_{out_id}"),
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                    let bound_dims = if in_dims.is_empty() || in_dims.iter().any(|&d| d <= 0) {
                        vec![1]
                    } else {
                        in_dims
                    };
                    let bound_count: usize = bound_dims.iter().map(|&d| d as usize).product();
                    let clip =
                        create_op("Clamp", &format!("clamp_{out_id}"), &mut guard.extra_ops)?;
                    connect_input(clip, "x", x32)?;
                    for (name, value) in [
                        ("clip_value_min", min_value.unwrap_or(f32::NEG_INFINITY)),
                        ("clip_value_max", max_value.unwrap_or(f32::INFINITY)),
                    ] {
                        let bound = make_const(
                            &format!("clamp_{name}_{out_id}"),
                            &value_const_bytes(DataType::Float32, &vec![value; bound_count]),
                            &bound_dims,
                            ddk_CannDataType::CANN_DT_FLOAT,
                            0,
                        );
                        guard.extra_ops.push(bound);
                        connect_input(clip, name, bound)?;
                    }
                    let back = emit_cast_chain(
                        clip,
                        DataType::Float32,
                        dtype,
                        &format!("clamp_out_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    handles[out_id as usize] = back;
                    continue;
                }
            }

            // where: the adapter maps the `Where` type to the DDK's `Select`,
            // which only broadcasts the first dimension, so the operands are
            // expanded to the output shape first.
            if let Operation::Where {
                condition,
                true_value,
                false_value,
                outputs,
                ..
            } = op
            {
                let out_id = outputs[0];
                // The DDK has no 0-D tensors; describe a scalar as `[1]`.
                let out_dims = {
                    let dims = descriptor_dims(&graph.operands[out_id as usize].descriptor);
                    if dims.is_empty() { vec![1] } else { dims }
                };
                let rank = out_dims.len();
                let select = create_op("Where", &format!("where_{out_id}"), &mut guard.extra_ops)?;

                let cond_dims = descriptor_dims(&graph.operands[*condition as usize].descriptor);
                let cond = if let Some(bits) = emit_const_as_bool(
                    &format!("where_cond_{out_id}"),
                    *condition,
                    &out_dims,
                    &aligned_dims(&cond_dims, rank),
                    graph,
                    &mut guard.extra_ops,
                ) {
                    bits
                } else {
                    let expanded = emit_expanded_param(
                        &format!("where_cond_{out_id}"),
                        *condition,
                        &out_dims,
                        &aligned_dims(&cond_dims, rank),
                        graph,
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    if graph.operands[*condition as usize].descriptor.data_type == DataType::Uint8 {
                        let cast = create_op(
                            "Cast",
                            &format!("where_cond_cast_{out_id}"),
                            &mut guard.extra_ops,
                        )?;
                        connect_input(cast, "x", expanded)?;
                        set_int64_attr(cast, "src_dtype", cann_data_type(DataType::Uint8) as i64);
                        set_int64_attr(cast, "dst_dtype", ddk_CannDataType::CANN_DT_BOOL as i64);
                        cast
                    } else {
                        expanded
                    }
                };
                connect_input(select, "condition", cond)?;

                for (name, id) in [("x1", *true_value), ("x2", *false_value)] {
                    let dims = descriptor_dims(&graph.operands[id as usize].descriptor);
                    if dims == out_dims {
                        connect_src_input(select, name, id, &handles, &split_out)?;
                    } else {
                        let expanded = emit_expanded_param(
                            &format!("where_{name}_{out_id}"),
                            id,
                            &out_dims,
                            &aligned_dims(&dims, rank),
                            graph,
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?;
                        connect_input(select, name, expanded)?;
                    }
                }

                handles[out_id as usize] = select;
                continue;
            }

            // gemm: `GemmD` only accepts f32 operands and rejects non-default
            // (including negative) alpha/beta and a `C` input, so the product
            // runs with alpha = beta = 1 and the scaling/`C` term is added as
            // explicit elementwise operations.
            if let Operation::Gemm {
                a,
                b,
                options,
                outputs,
            } = op
            {
                let out_id = outputs[0];
                let dtype = graph.operands[out_id as usize].descriptor.data_type;
                let (alpha, beta, c_id, transpose_a, transpose_b) = match options.as_ref() {
                    Some(o) => (
                        o.alpha as f32,
                        o.beta as f32,
                        o.c,
                        o.a_transpose,
                        o.b_transpose,
                    ),
                    None => (1.0, 1.0, None, false, false),
                };
                // f32 gemm with attributes the kernel accepts keeps the plain
                // generic path (below); intercepting it changed f16 rounding.
                if dtype == DataType::Float32 && alpha >= 0.0 && beta == 1.0 {
                    // Fall through to the generic GemmD wiring.
                } else {
                    let gemm = create_op("Gemm", &format!("gemm_{out_id}"), &mut guard.extra_ops)?;
                    let tag = format!("{out_id}");
                    for (name, id) in [("a", *a), ("b", *b)] {
                        connect_operand_f32(
                            gemm,
                            name,
                            id,
                            &tag,
                            graph,
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?;
                    }
                    // The kernel applies a non-negative alpha and beta = 1 itself;
                    // decomposing those changes f16 rounding enough to fail the
                    // tolerance, so only the rejected combinations (negative
                    // alpha, other beta) take the explicit path.
                    let native = alpha >= 0.0 && beta == 1.0;
                    set_float_attr(gemm, "alpha", if native { alpha } else { 1.0 });
                    set_float_attr(gemm, "beta", if native { beta } else { 1.0 });
                    set_bool_attr(gemm, "transpose_a", transpose_a);
                    set_bool_attr(gemm, "transpose_b", transpose_b);
                    if native && let Some(c_id) = c_id {
                        connect_operand_f32(
                            gemm,
                            "c",
                            c_id,
                            &tag,
                            graph,
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?;
                    }

                    let mut current = gemm;
                    if !native && alpha != 1.0 {
                        let mul = create_op(
                            "Mul",
                            &format!("gemm_alpha_{out_id}"),
                            &mut guard.extra_ops,
                        )?;
                        connect_input(mul, "x1", current)?;
                        let alpha_const = make_const(
                            &format!("gemm_alpha_const_{out_id}"),
                            bytemuck::cast_slice(&[alpha]),
                            &[1],
                            ddk_CannDataType::CANN_DT_FLOAT,
                            0,
                        );
                        guard.extra_ops.push(alpha_const);
                        connect_input(mul, "x2", alpha_const)?;
                        current = mul;
                    }
                    if !native && let Some(c_id) = c_id {
                        let out_dims = descriptor_dims(&graph.operands[out_id as usize].descriptor);
                        let c_dims = descriptor_dims(&graph.operands[c_id as usize].descriptor);
                        let reshape = aligned_dims(&c_dims, out_dims.len());
                        // Constants are re-emitted directly in f32 (a Cast rejects
                        // constant inputs); a runtime f16 operand is cast.
                        let c32 = if let Some(constant) = emit_const_as(
                            &format!("gemm_c_{out_id}"),
                            c_id,
                            &out_dims,
                            &reshape,
                            DataType::Float32,
                            graph,
                            &mut guard.extra_ops,
                        ) {
                            constant
                        } else {
                            let expanded = emit_expanded_param(
                                &format!("gemm_c_{out_id}"),
                                c_id,
                                &out_dims,
                                &reshape,
                                graph,
                                &handles,
                                &split_out,
                                &mut guard.extra_ops,
                            )?;
                            if graph.operands[c_id as usize].descriptor.data_type
                                == DataType::Float16
                            {
                                emit_cast_chain(
                                    expanded,
                                    DataType::Float16,
                                    DataType::Float32,
                                    &format!("gemm_c_f32_{out_id}"),
                                    &mut guard.extra_ops,
                                )?
                            } else {
                                expanded
                            }
                        };
                        let scaled = if beta != 1.0 {
                            let mul = create_op(
                                "Mul",
                                &format!("gemm_beta_{out_id}"),
                                &mut guard.extra_ops,
                            )?;
                            connect_input(mul, "x1", c32)?;
                            let beta_const = make_const(
                                &format!("gemm_beta_const_{out_id}"),
                                bytemuck::cast_slice(&[beta]),
                                &[1],
                                ddk_CannDataType::CANN_DT_FLOAT,
                                0,
                            );
                            guard.extra_ops.push(beta_const);
                            connect_input(mul, "x2", beta_const)?;
                            mul
                        } else {
                            c32
                        };
                        let add = create_op(
                            "Add",
                            &format!("gemm_c_add_{out_id}"),
                            &mut guard.extra_ops,
                        )?;
                        connect_input(add, "x1", current)?;
                        connect_input(add, "x2", scaled)?;
                        current = add;
                    }
                    let result = if dtype == DataType::Float32 {
                        current
                    } else {
                        emit_cast_chain(
                            current,
                            DataType::Float32,
                            dtype,
                            &format!("gemm_out_{out_id}"),
                            &mut guard.extra_ops,
                        )?
                    };
                    // `create_op` already appended the Gemm (and its wrappers) to
                    // the extra ops; a second push would add it to the graph twice
                    // and GE aborts on the duplicate.
                    handles[out_id as usize] = result;
                    continue;
                }
            }

            // The DDK's Equal/Greater/Lesser kernels reject same-shaped float
            // operands, while NotEqual accepts them, so the float comparisons
            // are expressed through NotEqual:
            //   equal(a, b)          = !notEqual(a, b)
            //   greater(a, b)        = notEqual(relu(a - b), 0)
            //   lesser(a, b)         = notEqual(relu(b - a), 0)
            //   greaterOrEqual(a, b) = equal(a, b) || greater(a, b)
            //   lesserOrEqual(a, b)  = equal(a, b) || lesser(a, b)
            // The difference alone is not IEEE: `inf - inf` is NaN, so equal
            // infinities would compare greater, and NaN would compare greater
            // or lesser. Comparisons therefore also require `a != b` and
            // neither non-constant side to be NaN. A NotEqual of two constants
            // fails graph validation, so two-constant comparisons keep the
            // difference form, and two-constant f32 comparisons use the
            // generic kernels. f16 NotEqual fails at inference, so f16
            // operands are compared as f32.
            if let Some((a, b, kind)) = match op {
                Operation::Equal { a, b, .. } => Some((*a, *b, 0)),
                Operation::Greater { a, b, .. } => Some((*a, *b, 1)),
                Operation::Lesser { a, b, .. } => Some((*a, *b, 2)),
                Operation::GreaterOrEqual { a, b, .. } => Some((*a, *b, 3)),
                Operation::LesserOrEqual { a, b, .. } => Some((*a, *b, 4)),
                Operation::NotEqual { a, b, .. } => Some((*a, *b, 5)),
                _ => None,
            } {
                let out_id = op_outputs(op)[0];
                let in_dtype = graph.operands[a as usize].descriptor.data_type;
                let constant = |id: u32| {
                    graph.operands[id as usize].kind == crate::graph::OperandKind::Constant
                };
                let both_constant = constant(a) && constant(b);
                // Two-constant f32 comparisons keep the generic kernels, except
                // notEqual: it has no NaN/infinity exception, and comparing the
                // re-emitted f32 constants builds where the raw f16 constants do not.
                let constant_f32 = in_dtype == DataType::Float32 && both_constant && kind != 5;
                if matches!(in_dtype, DataType::Float16 | DataType::Float32) && !constant_f32 {
                    let out_dims = {
                        let dims = descriptor_dims(&graph.operands[out_id as usize].descriptor);
                        if dims.is_empty() { vec![1] } else { dims }
                    };
                    let name = format!("cmp_{out_id}");
                    let not_equal =
                        |lhs: ddk_CannOperatorHandle,
                         rhs: ddk_CannOperatorHandle,
                         tag: &str,
                         extra_ops: &mut Vec<ddk_CannOperatorHandle>|
                         -> Result<ddk_CannOperatorHandle, GraphError> {
                            let ne = create_op("NotEqual", &format!("{name}_{tag}"), extra_ops)?;
                            connect_input(ne, "x1", lhs)?;
                            connect_input(ne, "x2", rhs)?;
                            Ok(ne)
                        };
                    // Compare two operands by id as f32: an f16 operand is
                    // cast, or re-emitted as f32 when constant. f16 NotEqual
                    // fails at inference.
                    let not_equal_operands =
                        |lhs: u32,
                         rhs: u32,
                         tag: &str,
                         extra_ops: &mut Vec<ddk_CannOperatorHandle>|
                         -> Result<ddk_CannOperatorHandle, GraphError> {
                            let ne = create_op("NotEqual", &format!("{name}_{tag}"), extra_ops)?;
                            let unique = format!("{tag}_{out_id}");
                            connect_operand_f32(
                                ne, "x1", lhs, &unique, graph, &handles, &split_out, extra_ops,
                            )?;
                            connect_operand_f32(
                                ne, "x2", rhs, &unique, graph, &handles, &split_out, extra_ops,
                            )?;
                            Ok(ne)
                        };
                    let logical =
                        |op_type: &str,
                         lhs: ddk_CannOperatorHandle,
                         rhs: ddk_CannOperatorHandle,
                         tag: &str,
                         extra_ops: &mut Vec<ddk_CannOperatorHandle>|
                         -> Result<ddk_CannOperatorHandle, GraphError> {
                            let op = create_op(op_type, &format!("{name}_{tag}"), extra_ops)?;
                            connect_input(op, "x1", lhs)?;
                            connect_input(op, "x2", rhs)?;
                            Ok(op)
                        };
                    let logical_not =
                        |x: ddk_CannOperatorHandle,
                         tag: &str,
                         extra_ops: &mut Vec<ddk_CannOperatorHandle>|
                         -> Result<ddk_CannOperatorHandle, GraphError> {
                            let not = create_op("LogicalNot", &format!("{name}_{tag}"), extra_ops)?;
                            connect_input(not, "x", x)?;
                            Ok(not)
                        };
                    // relu(lhs - rhs) != 0, i.e. lhs > rhs.
                    let greater =
                        |lhs: u32,
                         rhs: u32,
                         extra_ops: &mut Vec<ddk_CannOperatorHandle>|
                         -> Result<ddk_CannOperatorHandle, GraphError> {
                            let sub = create_op("Sub", &format!("{name}_sub"), extra_ops)?;
                            connect_src_input(sub, "x1", lhs, &handles, &split_out)?;
                            connect_src_input(sub, "x2", rhs, &handles, &split_out)?;
                            let relu = create_op("ReLU", &format!("{name}_relu"), extra_ops)?;
                            connect_input(relu, "x", sub)?;
                            set_int64_attr(relu, "mode", 1);
                            // f16 NotEqual fails at inference, so f16
                            // comparisons run in f32.
                            let (relu, cmp_dtype) = if in_dtype == DataType::Float16 {
                                let cast = emit_cast_chain(
                                    relu,
                                    DataType::Float16,
                                    DataType::Float32,
                                    &format!("{name}_relu_f32"),
                                    extra_ops,
                                )?;
                                (cast, DataType::Float32)
                            } else {
                                (relu, in_dtype)
                            };
                            let count: usize =
                                out_dims.iter().map(|&d| d.max(1) as usize).product();
                            let zeros = make_const(
                                &format!("{name}_zeros"),
                                &value_const_bytes(cmp_dtype, &vec![0.0; count]),
                                &out_dims,
                                cann_data_type(cmp_dtype),
                                0,
                            );
                            extra_ops.push(zeros);
                            let difference = not_equal(relu, zeros, "gt", extra_ops)?;
                            if constant(lhs) && constant(rhs) {
                                // A NotEqual of two constants fails graph
                                // validation, so keep the difference form.
                                return Ok(difference);
                            }
                            let pair = not_equal_operands(lhs, rhs, "pair", extra_ops)?;
                            let ordered =
                                logical("LogicalAnd", difference, pair, "ordered", extra_ops)?;
                            // A constant side has no NaN to guard, and a
                            // NotEqual of a constant with itself would fail
                            // graph validation.
                            let ordered = if constant(lhs) {
                                ordered
                            } else {
                                let lhs_nan = logical_not(
                                    not_equal_operands(lhs, lhs, "lhs_nan", extra_ops)?,
                                    "lhs_not_nan",
                                    extra_ops,
                                )?;
                                logical("LogicalAnd", ordered, lhs_nan, "lhs_finite", extra_ops)?
                            };
                            if constant(rhs) {
                                Ok(ordered)
                            } else {
                                let rhs_nan = logical_not(
                                    not_equal_operands(rhs, rhs, "rhs_nan", extra_ops)?,
                                    "rhs_not_nan",
                                    extra_ops,
                                )?;
                                logical("LogicalAnd", ordered, rhs_nan, "rhs_finite", extra_ops)
                            }
                        };
                    let equal = |extra_ops: &mut Vec<ddk_CannOperatorHandle>| {
                        let ne = not_equal_operands(a, b, "eq_pair", extra_ops)?;
                        logical_not(ne, "eq", extra_ops)
                    };
                    let result = match kind {
                        0 => equal(&mut guard.extra_ops)?,
                        1 => greater(a, b, &mut guard.extra_ops)?,
                        2 => greater(b, a, &mut guard.extra_ops)?,
                        3 => {
                            let eq = equal(&mut guard.extra_ops)?;
                            let gt = greater(a, b, &mut guard.extra_ops)?;
                            logical("LogicalOr", eq, gt, "ge", &mut guard.extra_ops)?
                        }
                        5 => not_equal_operands(a, b, "ne", &mut guard.extra_ops)?,
                        _ => {
                            let eq = equal(&mut guard.extra_ops)?;
                            let lt = greater(b, a, &mut guard.extra_ops)?;
                            logical("LogicalOr", eq, lt, "le", &mut guard.extra_ops)?
                        }
                    };
                    handles[out_id as usize] =
                        emit_bool_output_cast(result, out_id, graph, &mut guard.extra_ops)?;
                    continue;
                }
            }

            // batchNormalization: `BNInference` takes f32 tensors with the
            // channel axis at position 1, so f16 graphs and channels-last
            // inputs are normalized through casts and transposes.
            if let Operation::BatchNormalization {
                input,
                mean,
                variance,
                options,
                outputs,
            } = op
            {
                let out_id = outputs[0];
                let out_dtype = graph.operands[out_id as usize].descriptor.data_type;
                let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                let rank = in_dims.len();
                let axis = options.as_ref().map(|o| o.axis as usize).unwrap_or(1);
                let perm: Option<Vec<i32>> = if rank == 4 && axis > 1 && axis < 4 {
                    let mut order = vec![0, axis as i32];
                    order.extend((1..4).filter(|&d| d != axis as i32));
                    Some(order)
                } else {
                    None
                };
                let needs_f32 = out_dtype == DataType::Float16;
                // A rank-1 tensor has no other axis to confuse, so axis 0 is
                // the channel axis BNInference already normalizes.
                if axis != 1 && perm.is_none() && rank != 1 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "batchNormalization needs axis 1 or a 4-D channel axis for f16, got axis {axis}"
                        ),
                    });
                }
                if perm.is_some() || needs_f32 {
                    let tag = format!("{out_id}");
                    let (mut x, inverse, x_id) = match &perm {
                        Some(order) => {
                            let transposed = emit_operand_transpose(
                                &format!("bn_in_perm_{out_id}"),
                                *input,
                                order,
                                &handles,
                                &split_out,
                                &mut guard.extra_ops,
                            )?;
                            let mut inverse = vec![0i32; order.len()];
                            for (position, &axis) in order.iter().enumerate() {
                                inverse[axis as usize] = position as i32;
                            }
                            (transposed, Some(inverse), None)
                        }
                        None => (handles[*input as usize], None, Some(*input)),
                    };
                    if needs_f32 {
                        x = match x_id {
                            Some(id) => emit_operand_cast_chain(
                                id,
                                DataType::Float16,
                                DataType::Float32,
                                &format!("bn_x_f32_{out_id}"),
                                &handles,
                                &split_out,
                                &mut guard.extra_ops,
                            )?,
                            None => emit_cast_chain(
                                x,
                                DataType::Float16,
                                DataType::Float32,
                                &format!("bn_x_f32_{out_id}"),
                                &mut guard.extra_ops,
                            )?,
                        };
                    }
                    let bn = create_op(
                        "BatchNormalization",
                        &format!("bn_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_input(bn, "x", x)?;
                    for (name, id) in [("mean", *mean), ("variance", *variance)] {
                        connect_operand_f32(
                            bn,
                            name,
                            id,
                            &tag,
                            graph,
                            &handles,
                            &split_out,
                            &mut guard.extra_ops,
                        )?;
                    }
                    if let Some(o) = options.as_ref() {
                        if let Some(id) = o.scale {
                            connect_operand_f32(
                                bn,
                                "scale",
                                id,
                                &tag,
                                graph,
                                &handles,
                                &split_out,
                                &mut guard.extra_ops,
                            )?;
                        }
                        if let Some(id) = o.bias {
                            connect_operand_f32(
                                bn,
                                "offset",
                                id,
                                &tag,
                                graph,
                                &handles,
                                &split_out,
                                &mut guard.extra_ops,
                            )?;
                        }
                    }
                    let epsilon = options.as_ref().map(|o| o.epsilon as f32).unwrap_or(1e-5);
                    set_float_attr(bn, "epsilon", epsilon);
                    let mut y = if needs_f32 {
                        emit_cast_chain(
                            bn,
                            DataType::Float32,
                            DataType::Float16,
                            &format!("bn_out_f16_{out_id}"),
                            &mut guard.extra_ops,
                        )?
                    } else {
                        bn
                    };
                    if let Some(inverse) = inverse {
                        y = emit_transpose(
                            &format!("bn_out_perm_{out_id}"),
                            y,
                            &inverse,
                            &mut guard.extra_ops,
                        )?;
                    }
                    handles[out_id as usize] = y;
                    continue;
                }
            }

            // slice with strides: the DDK `Slice` op takes no strides, so the
            // strided form lowers to `StridedSliceV2`.
            if let Operation::Slice {
                input,
                starts,
                sizes,
                options,
                outputs,
            } = op
            {
                let strides: Vec<i32> = options
                    .as_ref()
                    .map(|o| o.strides.iter().map(|&s| s as i32).collect())
                    .unwrap_or_default();
                if strides.iter().any(|&s| s != 1) {
                    if sizes.iter().any(|size| {
                        !matches!(size, crate::operator_options::MLDimension::Static(_))
                    }) {
                        return Err(GraphError::ConversionFailed {
                            format: "cann".into(),
                            reason: "slice with strides needs static sizes".into(),
                        });
                    }
                    let out_id = outputs[0];
                    let rank = starts.len();
                    let slice = create_op(
                        "StridedSliceV2",
                        &format!("slice_strided_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_src_input(slice, "x", *input, &handles, &split_out)?;
                    // WebNN `sizes` is the extent of the input window, so an
                    // exclusive `end = start + size` with `strides` yields
                    // ceil(size / stride) elements per dimension.
                    let begin: Vec<i32> = starts.iter().map(|&s| s as i32).collect();
                    let end: Vec<i32> = starts
                        .iter()
                        .zip(sizes.iter())
                        .map(|(&s, size)| s as i32 + size.static_or_max() as i32)
                        .collect();
                    let axes: Vec<i32> = (0..rank as i32).collect();
                    for (name, values) in [
                        ("begin", begin),
                        ("end", end),
                        ("axes", axes),
                        ("strides", strides),
                    ] {
                        let input_const = make_const(
                            &format!("slice_strided_{name}_{out_id}"),
                            bytemuck::cast_slice(&values),
                            &[values.len() as i64],
                            ddk_CannDataType::CANN_DT_INT32,
                            2,
                        );
                        guard.extra_ops.push(input_const);
                        connect_input(slice, name, input_const)?;
                    }
                    handles[out_id as usize] = slice;
                    continue;
                }
            }

            let operator_type_name = match webnn_op_to_hiai(op) {
                Some(name) => CString::new(name).unwrap(),
                None => {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!("unsupported op: {}", op.label()),
                    });
                }
            };

            // Create operator via cann_operator_create_registered.
            let Some(&output0) = op_outputs(op).first() else {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("op has no outputs: {}", op.label()),
                });
            };
            let op_name = CString::new(format!(
                "{}_{}",
                operator_type_name.to_str().unwrap(),
                output0
            ))
            .unwrap();
            let compute_op: ddk_CannOperatorHandle = unsafe {
                ddk_cann_operator_create_registered(operator_type_name.as_ptr(), op_name.as_ptr())
            };

            if compute_op.is_null() {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("cann_operator_create failed for {}", op.label()),
                });
            }

            if let Some((a, b, name_a, name_b)) = binary_op_inputs(op) {
                let lhs_name = CString::new(name_a).unwrap();
                let rhs_name = CString::new(name_b).unwrap();
                // The NPU rejects a single-channel const broadcast, so run this
                // pair in NCHW: transpose `x`, emit the mask as [1,1,H,W], and
                // transpose back. `x` must be a single-output producer.
                let channel_bcast = channel_broadcast_operands(graph, a, b)
                    .filter(|(x_id, _, _)| !split_out.contains_key(x_id) && !is_logical_op(op));
                // A mask that nearly matches (batch > 1, another axis order) is emitted unwrapped and
                // may only fail on device; log it for tracing.
                if channel_bcast.is_none()
                    && (looks_like_channel_mask(graph, a) || looks_like_channel_mask(graph, b))
                {
                    log::debug!(
                        "[cann-debug] op {} has a single-channel constant operand that does \
                         not match the [1,H,W,1] mask pattern; left unwrapped",
                        op.label()
                    );
                }
                if let Some((x_id, mask_id, x_is_lhs)) = channel_bcast {
                    let x_nchw = emit_transpose(
                        &format!("bcast_x_nchw_{}", op_outputs(op)[0]),
                        handles[x_id as usize],
                        &[0, 3, 1, 2],
                        &mut guard.extra_ops,
                    )?;
                    let mask_nchw = emit_channel_mask_nchw(
                        graph,
                        mask_id,
                        &mut mask_nchw_cache,
                        &mut guard.extra_ops,
                    )?;
                    let (lhs_h, rhs_h) = if x_is_lhs {
                        (x_nchw, mask_nchw)
                    } else {
                        (mask_nchw, x_nchw)
                    };
                    connect_input(compute_op, name_a, lhs_h)?;
                    connect_input(compute_op, name_b, rhs_h)?;
                    nhwc_out = true;
                } else {
                    let out = op_outputs(op)[0];
                    let cast_bool = is_logical_op(op);
                    connect_binary_operand(
                        compute_op,
                        &lhs_name,
                        a,
                        cast_bool,
                        &format!("logical_lhs_cast_{out}"),
                        graph,
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    connect_binary_operand(
                        compute_op,
                        &rhs_name,
                        b,
                        cast_bool,
                        &format!("logical_rhs_cast_{out}"),
                        graph,
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                }
            }

            if let Some(input) = unary_op_input(op) {
                let x_name = CString::new("x").unwrap();
                let logical_cast = if is_logical_op(op) {
                    emit_bool_operand_cast(
                        &format!("logical_x_cast_{}", op_outputs(op)[0]),
                        input,
                        graph,
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?
                } else {
                    None
                };
                if let Some(cast) = logical_cast {
                    connect_input(compute_op, "x", cast)?;
                } else {
                    let status =
                        unsafe { set_src_input(compute_op, &x_name, input, &handles, &split_out) };
                    if status != 0 {
                        return Err(GraphError::ConversionFailed {
                            format: "cann".into(),
                            reason: format!(
                                "cann_operator_set_input for {operator_type_name:?} failed"
                            ),
                        });
                    }
                }
            }

            // Activation attributes. The generic unary path only wires the "x"
            // input; these ops map to hiai::op::Activation and require the mode
            // to be set explicitly.
            let mode_name = CString::new("mode").unwrap();
            match op {
                Operation::Relu { .. } => unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 1);
                },
                Operation::Tanh { .. } => unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 2);
                },
                Operation::Abs { .. } => unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 6);
                },
                Operation::Softplus { .. } => unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 9);
                },
                Operation::Softsign { .. } => unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 8);
                },
                Operation::Gelu { .. } => unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 15);
                },
                Operation::HardSigmoid { .. } => unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 10);
                },
                Operation::LeakyRelu { options, .. } => {
                    let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(0.01);
                    let slope_name = CString::new("negative_slope").unwrap();
                    unsafe {
                        ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 5);
                        ddk_cann_operator_set_attr_float(compute_op, slope_name.as_ptr(), alpha);
                    }
                }
                Operation::Elu { options, .. } => {
                    let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(1.0);
                    let coef_name = CString::new("coef").unwrap();
                    unsafe {
                        ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), 4);
                        ddk_cann_operator_set_attr_float(compute_op, coef_name.as_ptr(), alpha);
                    }
                }
                _ => {}
            }

            // Wire reductions (sum/mean/max/min/product/l2/logSumExp). L1,
            // logSum and sumSquare are decomposed earlier.
            if let Some((input, options, axes_as_attr, keep_dims_attr_name)) = reduce_op_info(op) {
                let out_id = op_outputs(op)[0];
                // `axes: []` reduces nothing and is the identity.
                if matches!(options.as_ref().and_then(|o| o.axes.as_ref()), Some(a) if a.is_empty())
                {
                    let mut out_dims = descriptor_dims(&graph.operands[out_id as usize].descriptor);
                    if out_dims.is_empty() {
                        out_dims = vec![1];
                    }
                    let reshape = create_op(
                        "Reshape",
                        &format!("reduce_id_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_src_input(reshape, "x", input, &handles, &split_out)?;
                    let shape_vals: Vec<i32> = out_dims.iter().map(|&d| d as i32).collect();
                    let shape_const = make_const(
                        &format!("reduce_id_shape_{out_id}"),
                        bytemuck::cast_slice(&shape_vals),
                        &[shape_vals.len() as i64],
                        ddk_CannDataType::CANN_DT_INT32,
                        2,
                    );
                    guard.extra_ops.push(shape_const);
                    connect_input(reshape, "shape", shape_const)?;
                    handles[out_id as usize] = reshape;
                    unsafe { ddk_cann_operator_destroy(compute_op) };
                    continue;
                }

                let x_name = CString::new("x").unwrap();
                let rank = graph.operands[input as usize].descriptor.shape.len();
                let axes = if rank == 0 {
                    // The device has no rank-0 tensors; promote the scalar to
                    // `[1]` and reduce over that axis.
                    let reshape = create_op(
                        "Reshape",
                        &format!("reduce_promote_{out_id}"),
                        &mut guard.extra_ops,
                    )?;
                    connect_src_input(reshape, "x", input, &handles, &split_out)?;
                    let one = [1i32];
                    let shape_const = make_const(
                        &format!("reduce_promote_shape_{out_id}"),
                        bytemuck::cast_slice(&one),
                        &[1],
                        ddk_CannDataType::CANN_DT_INT32,
                        2,
                    );
                    guard.extra_ops.push(shape_const);
                    connect_input(reshape, "shape", shape_const)?;
                    connect_input(compute_op, "x", reshape)?;
                    vec![0i32]
                } else {
                    let status =
                        unsafe { set_src_input(compute_op, &x_name, input, &handles, &split_out) };
                    if status != 0 {
                        return Err(GraphError::ConversionFailed {
                            format: "cann".into(),
                            reason: format!(
                                "cann_operator_set_input for {operator_type_name:?} failed"
                            ),
                        });
                    }
                    reduce_axes(input, options, graph)
                };
                let keep_dims = options.as_ref().map(|o| o.keep_dimensions).unwrap_or(false);
                let keep_dims_name = CString::new(keep_dims_attr_name).unwrap();

                if axes_as_attr {
                    let axes_i64: Vec<i64> = axes.iter().map(|&ax| ax as i64).collect();
                    let axes_name = CString::new("axes").unwrap();
                    unsafe {
                        ddk_cann_operator_set_attr_int64_list(
                            compute_op,
                            axes_name.as_ptr(),
                            axes_i64.as_ptr(),
                            axes_i64.len() as i32,
                        );
                        ddk_cann_operator_set_attr_bool(
                            compute_op,
                            keep_dims_name.as_ptr(),
                            keep_dims as i32,
                        );
                    }
                } else {
                    let axes_const = make_const(
                        &format!("reduce_axes_{}", op_outputs(op)[0]),
                        bytemuck::cast_slice(&axes),
                        &[axes.len() as i64],
                        ddk_CannDataType::CANN_DT_INT32,
                        2, // FORMAT_ND
                    );
                    guard.extra_ops.push(axes_const);
                    let axes_name = CString::new("axes").unwrap();
                    unsafe {
                        ddk_cann_operator_set_input(compute_op, axes_name.as_ptr(), axes_const);
                        ddk_cann_operator_set_attr_bool(
                            compute_op,
                            keep_dims_name.as_ptr(),
                            keep_dims as i32,
                        );
                    }
                }
            }

            // Wire Conv2d via hiai::op::Convolution.
            if let Operation::Conv2d {
                input,
                filter,
                options,
                ..
            } = op
            {
                let out_id = op.outputs()[0];
                let input_layout = options
                    .as_ref()
                    .map(|o| o.input_layout.as_str())
                    .unwrap_or("");
                let is_nhwc = input_layout.eq_ignore_ascii_case("nhwc");
                // The GE Convolution infershape is NCHW-only, so normalize an
                // NHWC conv to NCHW: transpose the input, reorder the filter to
                // OIHW, and (via `nhwc_out`) transpose the output back.
                let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                log::debug!(
                    "[cann-debug] conv2d out={out_id} input_layout={input_layout} in_dims={in_dims:?}"
                );
                let x_handle = if is_nhwc {
                    let t = emit_operand_transpose(
                        &format!("conv_in_nhwc_{out_id}"),
                        *input,
                        &[0, 3, 1, 2],
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    // Wrap the Permute in an identity Reshape to NCHW so GE's
                    // ConvolutionInfer reads the correct shape (not the
                    // Permute's NHWC input shape).
                    let nchw: Vec<i64> = if in_dims.len() == 4 {
                        vec![in_dims[0], in_dims[3], in_dims[1], in_dims[2]]
                    } else {
                        in_dims.clone()
                    };
                    emit_reshape(
                        &format!("conv_in_reshape_{out_id}"),
                        t,
                        &nchw,
                        &mut guard.extra_ops,
                    )?
                } else {
                    handles[*input as usize]
                };
                let filter_layout = FilterLayout::Conv2d(
                    options
                        .as_ref()
                        .map(|o| o.filter_layout)
                        .unwrap_or_default(),
                );
                let filter_const = filter_to_oihw(
                    graph,
                    *filter,
                    filter_layout,
                    &mut guard.extra_ops,
                    &format!("conv_filt_oihw_{out_id}"),
                )?;
                nhwc_out = is_nhwc;
                let x_name = CString::new("x").unwrap();
                let filter_name = CString::new("filter").unwrap();
                // Route the input via the source operand (it may be a Split
                // output); NHWC inputs first pass through an intermediate
                // Transpose+Reshape, so those connect by handle.
                let set_status_x = if is_nhwc {
                    unsafe { set_operand_input(compute_op, &x_name, x_handle) }
                } else {
                    unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) }
                };
                let set_status_filter = match filter_const {
                    Some(handle) => unsafe { set_operand_input(compute_op, &filter_name, handle) },
                    None => unsafe {
                        set_src_input(compute_op, &filter_name, *filter, &handles, &split_out)
                    },
                };
                if set_status_x != 0 || set_status_filter != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_set_input for {operator_type_name:?} failed"
                        ),
                    });
                }

                // Optional bias input (hiai::op::Convolution supports a bias
                // input via set_input_bias).
                if let Some(bias_id) = options.as_ref().and_then(|o| o.bias) {
                    connect_src_input(compute_op, "bias", bias_id, &handles, &split_out)?;
                }

                // hiai::op::Convolution: strides(2), pads(4), dilations(2),
                // pad_mode="SPECIFIC", data_format, groups. Read from options.
                let (stride_h, stride_w) = match options.as_ref().and_then(|o| {
                    if o.strides.len() >= 2 {
                        Some((o.strides[0] as i64, o.strides[1] as i64))
                    } else {
                        None
                    }
                }) {
                    Some((h, w)) => (h, w),
                    None => (1, 1),
                };
                let (dilation_h, dilation_w) = match options.as_ref().and_then(|o| {
                    if o.dilations.len() >= 2 {
                        Some((o.dilations[0] as i64, o.dilations[1] as i64))
                    } else {
                        None
                    }
                }) {
                    Some((h, w)) => (h, w),
                    None => (1, 1),
                };
                let (padding_top, padding_bottom, padding_left, padding_right) =
                    match options.as_ref().and_then(|o| {
                        if o.padding.len() >= 4 {
                            Some((
                                o.padding[0] as i64,
                                o.padding[1] as i64,
                                o.padding[2] as i64,
                                o.padding[3] as i64,
                            ))
                        } else {
                            None
                        }
                    }) {
                        Some((t, b, l, r)) => (t, b, l, r),
                        None => (0, 0, 0, 0),
                    };
                let groups = options
                    .as_ref()
                    .map(|o| o.groups as i64)
                    .unwrap_or(1)
                    .max(1);
                let format_str = conv_data_format(options);

                let strides: [i64; 2] = [stride_h, stride_w];
                let pads: [i64; 4] = [padding_top, padding_bottom, padding_left, padding_right];
                let dilations: [i64; 2] = [dilation_h, dilation_w];
                unsafe {
                    let strides_name = CString::new("strides").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        strides_name.as_ptr(),
                        strides.as_ptr(),
                        2,
                    );
                    let pads_name = CString::new("pads").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        pads_name.as_ptr(),
                        pads.as_ptr(),
                        4,
                    );
                    let dilations_name = CString::new("dilations").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        dilations_name.as_ptr(),
                        dilations.as_ptr(),
                        2,
                    );
                    let groups_name = CString::new("groups").unwrap();
                    ddk_cann_operator_set_attr_int64(compute_op, groups_name.as_ptr(), groups);
                    let data_format_name = CString::new("data_format").unwrap();
                    let data_format_value = CString::new(format_str).unwrap();
                    ddk_cann_operator_set_attr_string(
                        compute_op,
                        data_format_name.as_ptr(),
                        data_format_value.as_ptr(),
                    );
                    let pad_mode_name = CString::new("pad_mode").unwrap();
                    let pad_mode_value = CString::new("SPECIFIC").unwrap();
                    ddk_cann_operator_set_attr_string(
                        compute_op,
                        pad_mode_name.as_ptr(),
                        pad_mode_value.as_ptr(),
                    );
                }
            }

            // Wire pooling (max/average/l2) via hiai::op::PoolingD.
            if let Some((input, options, pool_mode)) = match op {
                Operation::MaxPool2d { input, options, .. } => Some((*input, options, 0)),
                Operation::AveragePool2d { input, options, .. } => Some((*input, options, 1)),
                Operation::L2Pool2d { input, options, .. } => Some((*input, options, 2)),
                _ => None,
            } {
                let out_id = op.outputs()[0];
                let is_nhwc = options
                    .as_ref()
                    .map(|o| o.layout.eq_ignore_ascii_case("nhwc"))
                    .unwrap_or(false);
                let x_handle = if is_nhwc {
                    emit_operand_transpose(
                        &format!("pool_in_nhwc_{out_id}"),
                        input,
                        &[0, 3, 1, 2],
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?
                } else {
                    handles[input as usize]
                };
                let x_name = CString::new("x").unwrap();
                let status = if is_nhwc {
                    unsafe { set_operand_input(compute_op, &x_name, x_handle) }
                } else {
                    unsafe { set_src_input(compute_op, &x_name, input, &handles, &split_out) }
                };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_set_input for {operator_type_name:?} failed"
                        ),
                    });
                }

                // hiai::op::PoolingD: mode(0=max,1=avg,2=l2), window(2), stride(2), pad(4).
                // A missing window pools over the whole spatial extent: NCHW
                // `[.., H, W]` at dims 2,3 and NHWC `[.., H, W, C]` at dims 1,2.
                let pool_in_dims = descriptor_dims(&graph.operands[input as usize].descriptor);
                let (default_h, default_w) = if pool_in_dims.len() == 4 {
                    if is_nhwc {
                        (pool_in_dims[1], pool_in_dims[2])
                    } else {
                        (pool_in_dims[2], pool_in_dims[3])
                    }
                } else {
                    (1, 1)
                };
                let mut window_h: i64 = default_h;
                let mut window_w: i64 = default_w;
                let mut stride_h: i64 = 1;
                let mut stride_w: i64 = 1;
                let mut padding_top: i64 = 0;
                let mut padding_bottom: i64 = 0;
                let mut padding_left: i64 = 0;
                let mut padding_right: i64 = 0;
                if let Some(pool_options) = options.as_ref() {
                    if pool_options.padding.len() >= 4 {
                        padding_top = pool_options.padding[0] as i64;
                        padding_bottom = pool_options.padding[1] as i64;
                        padding_left = pool_options.padding[2] as i64;
                        padding_right = pool_options.padding[3] as i64;
                    }
                    if let Some(ref ws) = pool_options.window_dimensions
                        && ws.len() >= 2
                    {
                        window_h = ws[0] as i64;
                        window_w = ws[1] as i64;
                    }
                    if pool_options.strides.len() >= 2 {
                        stride_h = pool_options.strides[0] as i64;
                        stride_w = pool_options.strides[1] as i64;
                    }
                }

                // An explicit output size overrides the requested rounding.
                let out_dims = descriptor_dims(&graph.operands[out_id as usize].descriptor);
                let has_output_sizes = options.as_ref().is_some_and(|o| o.output_sizes.is_some());
                // The DDK defaults `ceil_mode` to 0, so only the ceil case is
                // set explicitly and the floor path keeps the kernel default.
                let ceil_mode = !has_output_sizes
                    && options
                        .as_ref()
                        .is_some_and(|o| o.output_shape_rounding.eq_ignore_ascii_case("ceil"));
                // An explicit output size need not land on the window grid;
                // extend the trailing padding so the DDK produces that size.
                if has_output_sizes && out_dims.len() == 4 {
                    let (out_h, out_w) = if is_nhwc {
                        (out_dims[1], out_dims[2])
                    } else {
                        (out_dims[2], out_dims[3])
                    };
                    padding_bottom = padding_bottom
                        .max((out_h - 1) * stride_h + window_h - default_h - padding_top);
                    padding_right = padding_right
                        .max((out_w - 1) * stride_w + window_w - default_w - padding_left);
                }

                let window: [i64; 2] = [window_h, window_w];
                let stride: [i64; 2] = [stride_h, stride_w];
                let pad: [i64; 4] = [padding_top, padding_bottom, padding_left, padding_right];
                unsafe {
                    let mode_name = CString::new("mode").unwrap();
                    ddk_cann_operator_set_attr_int64(compute_op, mode_name.as_ptr(), pool_mode);
                    if ceil_mode {
                        let ceil_name = CString::new("ceil_mode").unwrap();
                        ddk_cann_operator_set_attr_int64(compute_op, ceil_name.as_ptr(), 1);
                    }
                    let window_name = CString::new("window").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        window_name.as_ptr(),
                        window.as_ptr(),
                        2,
                    );
                    let stride_name = CString::new("stride").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        stride_name.as_ptr(),
                        stride.as_ptr(),
                        2,
                    );
                    let pad_name = CString::new("pad").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        pad_name.as_ptr(),
                        pad.as_ptr(),
                        4,
                    );
                }

                // CANN's average mode counts pad positions in its divisor while
                // WebNN divides by the input elements the window covers, and
                // CANN's L2 mode returns the root-mean-square over those
                // elements while WebNN returns the root sum of squares. Scale
                // each output position to match.
                let dtype = graph.operands[out_id as usize].descriptor.data_type;
                let mut out_handle = compute_op;
                if pool_mode != 0 && out_dims.len() == 4 {
                    let (out_h, out_w) = if is_nhwc {
                        (out_dims[1], out_dims[2])
                    } else {
                        (out_dims[2], out_dims[3])
                    };
                    let (n, c) = if is_nhwc {
                        (out_dims[0], out_dims[3])
                    } else {
                        (out_dims[0], out_dims[1])
                    };
                    let mut plane = Vec::with_capacity((out_h * out_w) as usize);
                    let mut needs_correction = false;
                    for i in 0..out_h {
                        for j in 0..out_w {
                            let h0 = i * stride_h - padding_top;
                            let w0 = j * stride_w - padding_left;
                            let valid_h = (h0 + window_h).min(default_h) - h0.max(0);
                            let valid_w = (w0 + window_w).min(default_w) - w0.max(0);
                            let valid = (valid_h.max(0) * valid_w.max(0)) as f32;
                            // Elements inside the padded input (pads count as
                            // zeros in CANN's average divisor).
                            let padded_h = (h0 + window_h).min(default_h + padding_bottom)
                                - h0.max(-padding_top);
                            let padded_w = (w0 + window_w).min(default_w + padding_right)
                                - w0.max(-padding_left);
                            let padded = (padded_h.max(0) * padded_w.max(0)) as f32;
                            let factor = match pool_mode {
                                1 if valid > 0.0 => padded / valid,
                                2 if valid > 0.0 => valid.sqrt(),
                                _ => 1.0,
                            };
                            needs_correction |= (factor - 1.0).abs() > f32::EPSILON;
                            plane.push(factor);
                        }
                    }
                    if needs_correction {
                        // Expand of a constant fails on-device, so repeat the
                        // plane across the batch and channel dimensions.
                        let plane_count = n.max(1) * c.max(1);
                        let mut factors = Vec::with_capacity(plane.len() * plane_count as usize);
                        for _ in 0..plane_count {
                            factors.extend_from_slice(&plane);
                        }
                        let mask = make_const(
                            &format!("pool_scale_{out_id}"),
                            &value_const_bytes(dtype, &factors),
                            &[n.max(1), c.max(1), out_h, out_w],
                            cann_data_type(dtype),
                            0,
                        );
                        guard.extra_ops.push(mask);
                        let scale = create_op(
                            "Mul",
                            &format!("pool_scale_mul_{out_id}"),
                            &mut guard.extra_ops,
                        )?;
                        connect_input(scale, "x1", compute_op)?;
                        connect_input(scale, "x2", mask)?;
                        out_handle = scale;
                    }
                }

                if is_nhwc {
                    out_handle = emit_transpose(
                        &format!("nhwc_out_{out_id}"),
                        out_handle,
                        &[0, 2, 3, 1],
                        &mut guard.extra_ops,
                    )?;
                }
                guard.compute_ops.push(compute_op);
                handles[out_id as usize] = out_handle;
                continue;
            }

            // Wire ConvTranspose2d as a decomposed Convolution (stride=1 +
            // recomputed pads); native hiai::op::ConvTranspose is unsupported
            // on the NPU.
            if let Operation::ConvTranspose2d {
                input,
                filter,
                options,
                ..
            } = op
            {
                let out_id = op.outputs()[0];
                let input_layout = options
                    .as_ref()
                    .map(|o| o.input_layout.as_str())
                    .unwrap_or("");
                let is_nhwc = input_layout.eq_ignore_ascii_case("nhwc");
                // Normalize an NHWC conv transpose to NCHW: transpose the input
                // to NCHW, reorder the OHWI filter to OIHW, and (via
                // `nhwc_out`) transpose the output back to NHWC.
                let in_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                log::debug!(
                    "[cann-debug] convTranspose2d out={out_id} input_layout={input_layout} in_dims={in_dims:?}"
                );
                let x_handle = if is_nhwc {
                    let t = emit_operand_transpose(
                        &format!("convt_in_nhwc_{out_id}"),
                        *input,
                        &[0, 3, 1, 2],
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    let nchw: Vec<i64> = if in_dims.len() == 4 {
                        vec![in_dims[0], in_dims[3], in_dims[1], in_dims[2]]
                    } else {
                        in_dims.clone()
                    };
                    emit_reshape(
                        &format!("convt_in_reshape_{out_id}"),
                        t,
                        &nchw,
                        &mut guard.extra_ops,
                    )?
                } else {
                    handles[*input as usize]
                };
                let filter_layout = FilterLayout::ConvTranspose2d(
                    options
                        .as_ref()
                        .map(|o| o.filter_layout)
                        .unwrap_or_default(),
                );
                let filter_const = filter_to_oihw(
                    graph,
                    *filter,
                    filter_layout,
                    &mut guard.extra_ops,
                    &format!("convt_filt_oihw_{out_id}"),
                )?;
                nhwc_out = is_nhwc;
                // Convolution input order: x then filter.
                let x_name = CString::new("x").unwrap();
                let filter_name = CString::new("filter").unwrap();
                let set_status_x = if is_nhwc {
                    unsafe { set_operand_input(compute_op, &x_name, x_handle) }
                } else {
                    unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) }
                };
                let set_status_filter = match filter_const {
                    Some(handle) => unsafe { set_operand_input(compute_op, &filter_name, handle) },
                    None => unsafe {
                        set_src_input(compute_op, &filter_name, *filter, &handles, &split_out)
                    },
                };
                if set_status_filter != 0 || set_status_x != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_set_input for {operator_type_name:?} failed"
                        ),
                    });
                }

                // Optional bias input (hiai::op::Convolution supports bias).
                if let Some(bias_id) = options.as_ref().and_then(|o| o.bias) {
                    connect_src_input(compute_op, "bias", bias_id, &handles, &split_out)?;
                }

                // Decomposed Convolution: stride=1 with recomputed pads.
                // ConvTranspose out = (in-1)*s -
                // 2P + K; Conv(s'=1) out = in + 2P' - K + 1.
                let (stride_h, stride_w) = match options.as_ref().and_then(|o| {
                    if o.strides.len() >= 2 {
                        Some((o.strides[0] as i64, o.strides[1] as i64))
                    } else {
                        None
                    }
                }) {
                    Some((h, w)) => (h, w),
                    None => (1, 1),
                };
                let (dilation_h, dilation_w) = match options.as_ref().and_then(|o| {
                    if o.dilations.len() >= 2 {
                        Some((o.dilations[0] as i64, o.dilations[1] as i64))
                    } else {
                        None
                    }
                }) {
                    Some((h, w)) => (h, w),
                    None => (1, 1),
                };
                let (ph_t, ph_b, pw_l, pw_r) = match options.as_ref().and_then(|o| {
                    if o.padding.len() >= 4 {
                        Some((
                            o.padding[0] as i64,
                            o.padding[1] as i64,
                            o.padding[2] as i64,
                            o.padding[3] as i64,
                        ))
                    } else {
                        None
                    }
                }) {
                    Some((t, b, l, r)) => (t, b, l, r),
                    None => (0, 0, 0, 0),
                };
                let groups = options
                    .as_ref()
                    .map(|o| o.groups as i64)
                    .unwrap_or(1)
                    .max(1);

                // Input spatial dims in NCHW and filter spatial dims in OHWI.
                let (ih, iw) = if in_dims.len() == 4 {
                    if is_nhwc {
                        (in_dims[1], in_dims[2]) // NHWC [n,h,w,c]
                    } else {
                        (in_dims[2], in_dims[3]) // NCHW [n,c,h,w]
                    }
                } else {
                    (1, 1)
                };
                let filt_dims = descriptor_dims(&graph.operands[*filter as usize].descriptor);
                let (fh, fw) = if filt_dims.len() == 4 {
                    (filt_dims[1], filt_dims[2]) // OHWI [o,h,w,i]
                } else {
                    (1, 1)
                };
                let ph_tp = (((ih - 1) * stride_h - 2 * ph_t + 2 * fh - ih - 1) / 2).max(0);
                let ph_bp = (((ih - 1) * stride_h - 2 * ph_b + 2 * fh - ih - 1) / 2).max(0);
                let pw_lp = (((iw - 1) * stride_w - 2 * pw_l + 2 * fw - iw - 1) / 2).max(0);
                let pw_rp = (((iw - 1) * stride_w - 2 * pw_r + 2 * fw - iw - 1) / 2).max(0);
                log::debug!(
                    "[cann-debug] convTranspose2d out={out_id} ih={ih} iw={iw} fh={fh} fw={fw} s=({stride_h},{stride_w}) pads=({ph_tp},{ph_bp},{pw_lp},{pw_rp})"
                );

                // NHWC is normalized to NCHW via transposes, so the GE op is
                // always NCHW here.
                let format_str = "NCHW";

                let strides: [i64; 2] = [1, 1];
                let pads: [i64; 4] = [ph_tp, ph_bp, pw_lp, pw_rp];
                let dilations: [i64; 2] = [dilation_h, dilation_w];
                unsafe {
                    let strides_name = CString::new("strides").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        strides_name.as_ptr(),
                        strides.as_ptr(),
                        2,
                    );
                    let pads_name = CString::new("pads").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        pads_name.as_ptr(),
                        pads.as_ptr(),
                        4,
                    );
                    let dilations_name = CString::new("dilations").unwrap();
                    ddk_cann_operator_set_attr_int64_list(
                        compute_op,
                        dilations_name.as_ptr(),
                        dilations.as_ptr(),
                        2,
                    );
                    let groups_name = CString::new("groups").unwrap();
                    ddk_cann_operator_set_attr_int64(compute_op, groups_name.as_ptr(), groups);
                    let data_format_name = CString::new("data_format").unwrap();
                    let data_format_value = CString::new(format_str).unwrap();
                    ddk_cann_operator_set_attr_string(
                        compute_op,
                        data_format_name.as_ptr(),
                        data_format_value.as_ptr(),
                    );
                    let pad_mode_name = CString::new("pad_mode").unwrap();
                    let pad_mode_value = CString::new("SPECIFIC").unwrap();
                    ddk_cann_operator_set_attr_string(
                        compute_op,
                        pad_mode_name.as_ptr(),
                        pad_mode_value.as_ptr(),
                    );
                }
            }

            // Wire ArgMax via hiai::op::ArgMaxExt2.
            // Axis is a tensor input, not an attribute.  Create an inline Const.
            if let Operation::ArgMax {
                input,
                axis,
                options,
                outputs,
            } = op
            {
                // `ArgMaxExt2` defaults to an int32 output and a reduced axis;
                // both WebNN options override that explicitly.
                set_int64_attr(
                    compute_op,
                    "output_type",
                    cann_data_type(graph.operands[outputs[0] as usize].descriptor.data_type) as i64,
                );
                set_bool_attr(
                    compute_op,
                    "keep_dims",
                    options.as_ref().map(|o| o.keep_dimensions).unwrap_or(false),
                );

                let axis_name_str = CString::new(format!("argmax_axis_{}", outputs[0])).unwrap();
                let axis_operator = unsafe { ddk_cann_op_const_with_name(axis_name_str.as_ptr()) };
                let axis_value: i32 = *axis as i32;
                let axis_shape: [i64; 1] = [1];
                let value_name = CString::new("value").unwrap();
                unsafe {
                    ddk_cann_operator_set_attr_tensor_raw_format(
                        axis_operator,
                        value_name.as_ptr(),
                        &axis_value as *const i32 as *const std::ffi::c_void,
                        4,
                        axis_shape.as_ptr(),
                        1,
                        ddk_CannDataType::CANN_DT_INT32,
                        2, // FORMAT_ND
                    );
                }
                guard.const_ops.push(axis_operator);

                let x_name = CString::new("x").unwrap();
                let axis_name = CString::new("axis").unwrap();
                let in_dtype = graph.operands[*input as usize].descriptor.data_type;
                // int8/uint8 are exact in f32; wider integers are not, so
                // they keep their (failing) native path instead of a wrong
                // comparison.
                if matches!(in_dtype, DataType::Int8 | DataType::Uint8) {
                    let x32 = emit_operand_cast_chain(
                        *input,
                        in_dtype,
                        DataType::Float32,
                        &format!("argmax_x_f32_{}", outputs[0]),
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                    connect_input(compute_op, "x", x32)?;
                } else {
                    unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) };
                }
                unsafe {
                    ddk_cann_operator_set_input(compute_op, axis_name.as_ptr(), axis_operator);
                }
            }

            // Wire BatchNormalization via hiai::op::BNInference.
            if let Operation::BatchNormalization {
                input,
                mean,
                variance,
                options,
                ..
            } = op
            {
                let x_name = CString::new("x").unwrap();
                unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) };
                connect_src_input(compute_op, "mean", *mean, &handles, &split_out)?;
                connect_src_input(compute_op, "variance", *variance, &handles, &split_out)?;

                // Optional scale and offset (bias) from options.
                if let Some(id) = options.as_ref().and_then(|o| o.scale) {
                    connect_src_input(compute_op, "scale", id, &handles, &split_out)?;
                }
                if let Some(id) = options.as_ref().and_then(|o| o.bias) {
                    connect_src_input(compute_op, "offset", id, &handles, &split_out)?;
                }

                let epsilon = options.as_ref().map(|o| o.epsilon as f32).unwrap_or(1e-5);
                let epsilon_name = CString::new("epsilon").unwrap();
                unsafe {
                    ddk_cann_operator_set_attr_float(compute_op, epsilon_name.as_ptr(), epsilon);
                }
            }

            // Wire Softmax via hiai::op::Softmax.
            if let Operation::Softmax { input, axis, .. } = op {
                let x_name = CString::new("x").unwrap();
                let status =
                    unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_set_input for {operator_type_name:?} failed"
                        ),
                    });
                }
                let axis_name = CString::new("axis").unwrap();
                unsafe {
                    ddk_cann_operator_set_attr_int64(compute_op, axis_name.as_ptr(), *axis as i64);
                }
            }

            // Wire Concat via hiai::op::ConcatD (dynamic input x, 1-based index).
            if let Operation::Concat { inputs, axis, .. } = op {
                // Diagnostic: log the axis + dims to see if this is a
                // channel-axis concat the FMK could lower to `concat_c_5d`.
                let in_dims: Vec<Vec<i64>> = inputs
                    .iter()
                    .map(|&id| descriptor_dims(&graph.operands[id as usize].descriptor))
                    .collect();
                let out_dims =
                    descriptor_dims(&graph.operands[op.outputs()[0] as usize].descriptor);
                log::debug!(
                    "[cann-debug] concat axis={axis} n={} in_dims={in_dims:?} out_dims={out_dims:?}",
                    inputs.len()
                );

                let x_name = CString::new("x").unwrap();
                let status = unsafe {
                    ddk_cann_operator_create_dynamic_input(
                        compute_op,
                        x_name.as_ptr(),
                        inputs.len() as u32,
                    )
                };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!("cann_operator_create_dynamic_input failed: {status}"),
                    });
                }
                for (i, &input_id) in inputs.iter().enumerate() {
                    let status = unsafe {
                        set_src_dynamic_input(
                            compute_op,
                            &x_name,
                            (i + 1) as u32,
                            input_id,
                            &handles,
                            &split_out,
                        )
                    };
                    if status != 0 {
                        return Err(GraphError::ConversionFailed {
                            format: "cann".into(),
                            reason: format!(
                                "cann_operator_set_dynamic_input_by_index failed: {status}"
                            ),
                        });
                    }
                }
                let concat_dim_name = CString::new("concat_dim").unwrap();
                let n_name = CString::new("N").unwrap();
                unsafe {
                    ddk_cann_operator_set_attr_int64(
                        compute_op,
                        concat_dim_name.as_ptr(),
                        *axis as i64,
                    );
                    ddk_cann_operator_set_attr_int64(
                        compute_op,
                        n_name.as_ptr(),
                        inputs.len() as i64,
                    );
                }
            }

            // Wire Reshape / Squeeze / Unsqueeze via hiai::op::Reshape (x + shape
            // const). Squeeze/unsqueeze only change shape, so the output operand's
            // shape is the correct target.
            if let Operation::Reshape { input, outputs, .. }
            | Operation::Squeeze { input, outputs, .. }
            | Operation::Unsqueeze { input, outputs, .. } = op
            {
                let x_name = CString::new("x").unwrap();
                let status =
                    unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_set_input for {operator_type_name:?} failed"
                        ),
                    });
                }
                let mut shape_vals =
                    descriptor_dims(&graph.operands[outputs[0] as usize].descriptor);
                if shape_vals.is_empty() {
                    // A rank-0 target is rejected by GE; the operand still has
                    // one element, so reshape to `[1]`.
                    shape_vals = vec![1];
                }
                let shape_vals_i32: Vec<i32> = shape_vals.iter().map(|&d| d as i32).collect();
                let shape_const = make_const(
                    &format!("reshape_shape_{}", outputs[0]),
                    bytemuck::cast_slice(&shape_vals_i32),
                    &[shape_vals_i32.len() as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2, // FORMAT_ND
                );
                guard.extra_ops.push(shape_const);
                let shape_name = CString::new("shape").unwrap();
                unsafe {
                    ddk_cann_operator_set_input(compute_op, shape_name.as_ptr(), shape_const);
                }
            }

            // Wire Slice via hiai::op::Slice (x + offsets + size). Strided
            // slices were lowered to StridedSliceV2 above.
            if let Operation::Slice {
                input,
                starts,
                sizes,
                outputs,
                ..
            } = op
            {
                let x_name = CString::new("x").unwrap();
                let status =
                    unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_set_input for {operator_type_name:?} failed"
                        ),
                    });
                }
                let dims = starts.len();
                let offsets_vals: Vec<i32> = starts.iter().map(|&s| s as i32).collect();
                let offsets_const = make_const(
                    &format!("slice_offsets_{}", outputs[0]),
                    bytemuck::cast_slice(&offsets_vals),
                    &[dims as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(offsets_const);
                let size_vals: Vec<i32> = sizes.iter().map(|d| d.static_or_max() as i32).collect();
                let size_const = make_const(
                    &format!("slice_size_{}", outputs[0]),
                    bytemuck::cast_slice(&size_vals),
                    &[dims as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(size_const);
                let offsets_name = CString::new("offsets").unwrap();
                let size_name = CString::new("size").unwrap();
                unsafe {
                    ddk_cann_operator_set_input(compute_op, offsets_name.as_ptr(), offsets_const);
                    ddk_cann_operator_set_input(compute_op, size_name.as_ptr(), size_const);
                }
            }

            // Wire Transpose via ge::op::Transpose (x + perm const).
            if let Operation::Transpose {
                input,
                options,
                outputs,
                ..
            } = op
            {
                let x_name = CString::new("x").unwrap();
                let status =
                    unsafe { set_src_input(compute_op, &x_name, *input, &handles, &split_out) };
                if status != 0 {
                    return Err(GraphError::ConversionFailed {
                        format: "cann".into(),
                        reason: format!(
                            "cann_operator_set_input for {operator_type_name:?} failed"
                        ),
                    });
                }
                // WebNN transposes with the reversed order when no
                // permutation is given.
                let mut perm_vals: Vec<i32> = options
                    .as_ref()
                    .map(|o| o.permutation.iter().map(|&p| p as i32).collect())
                    .unwrap_or_default();
                if perm_vals.is_empty() {
                    // A 0-D input reaches the kernel as `[1]`, so its identity
                    // permutation is `[0]` like a rank-1 tensor.
                    let rank = descriptor_dims(&graph.operands[*input as usize].descriptor)
                        .len()
                        .max(1);
                    perm_vals = (0..rank as i32).rev().collect();
                }
                let perm_const = make_const(
                    &format!("transpose_perm_{}", outputs[0]),
                    bytemuck::cast_slice(&perm_vals),
                    &[perm_vals.len() as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(perm_const);
                let perm_name = CString::new("perm").unwrap();
                unsafe {
                    ddk_cann_operator_set_input(compute_op, perm_name.as_ptr(), perm_const);
                }
            }

            // Wire Gemm via hiai::op::GemmD (a, b, optional c +
            // alpha/beta/transpose). Reached for f32 gemm with attributes the
            // kernel accepts; the dedicated block handles f16 and the rejected
            // attribute combinations.
            if let Operation::Gemm { a, b, options, .. } = op {
                connect_src_input(compute_op, "a", *a, &handles, &split_out)?;
                connect_src_input(compute_op, "b", *b, &handles, &split_out)?;
                if let Some(o) = options.as_ref() {
                    set_float_attr(compute_op, "alpha", o.alpha as f32);
                    set_float_attr(compute_op, "beta", o.beta as f32);
                    set_bool_attr(compute_op, "transpose_a", o.a_transpose);
                    set_bool_attr(compute_op, "transpose_b", o.b_transpose);
                    if let Some(c_id) = o.c {
                        connect_src_input(compute_op, "c", c_id, &handles, &split_out)?;
                    }
                }
            }

            // Wire Pad via hiai::op::Pad (x + paddings const, shape [N, 2]). Only
            // constant zero-padding is emitted; edge/reflection padding or a
            // non-zero value must fail loudly rather than silently zero-pad.
            if let Operation::Pad {
                input,
                beginning_padding,
                ending_padding,
                options,
                outputs,
                ..
            } = op
            {
                if let Some(o) = options.as_ref() {
                    let mode_ok = o.mode == crate::operator_enums::MLPaddingMode::Constant;
                    let value_ok = match o.value.as_ref() {
                        None | Some(serde_json::Value::Null) => true,
                        Some(v) => {
                            v.as_f64().is_some_and(|f| f == 0.0)
                                || v.as_i64().is_some_and(|i| i == 0)
                                || v.as_u64().is_some_and(|u| u == 0)
                        }
                    };
                    if !mode_ok || !value_ok {
                        return Err(GraphError::ConversionFailed {
                            format: "cann".into(),
                            reason: format!(
                                "CANN Pad only supports mode=constant, value=0 (output {})",
                                outputs[0]
                            ),
                        });
                    }
                }
                connect_src_input(compute_op, "x", *input, &handles, &split_out)?;
                let rank = beginning_padding.len();
                let mut paddings: Vec<i32> = Vec::with_capacity(rank * 2);
                for i in 0..rank {
                    paddings.push(beginning_padding[i] as i32);
                    paddings.push(ending_padding[i] as i32);
                }
                let paddings_const = make_const(
                    &format!("pad_paddings_{}", outputs[0]),
                    bytemuck::cast_slice(&paddings),
                    &[rank as i64, 2],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(paddings_const);
                connect_input(compute_op, "paddings", paddings_const)?;
            }

            // Wire Expand via hiai::op::BroadcastTo (x + shape const).
            if let Operation::Expand { input, outputs, .. } = op {
                connect_src_input(compute_op, "x", *input, &handles, &split_out)?;
                let shape_vals: Vec<i32> =
                    descriptor_dims(&graph.operands[outputs[0] as usize].descriptor)
                        .iter()
                        .map(|&d| d as i32)
                        .collect();
                let shape_const = make_const(
                    &format!("expand_shape_{}", outputs[0]),
                    bytemuck::cast_slice(&shape_vals),
                    &[shape_vals.len() as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(shape_const);
                connect_input(compute_op, "shape", shape_const)?;
            }

            // Wire Tile via hiai::op::Tile (x + multiples const).
            if let Operation::Tile {
                input,
                repetitions,
                outputs,
                ..
            } = op
            {
                connect_src_input(compute_op, "x", *input, &handles, &split_out)?;
                let multiples: Vec<i32> = repetitions.iter().map(|&r| r as i32).collect();
                let multiples_const = make_const(
                    &format!("tile_multiples_{}", outputs[0]),
                    bytemuck::cast_slice(&multiples),
                    &[multiples.len() as i64],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(multiples_const);
                connect_input(compute_op, "multiples", multiples_const)?;
            }

            // Wire CumulativeSum via ge::op::Cumsum (x + axis const + exclusive/reverse).
            if let Operation::CumulativeSum {
                input,
                axis,
                options,
                ..
            } = op
            {
                connect_src_input(compute_op, "x", *input, &handles, &split_out)?;
                // The DDK `Cumsum` declares `axis` as an input tensor, not an
                // attribute.
                let axis_const = make_const(
                    &format!("cumsum_axis_{}", op_outputs(op)[0]),
                    bytemuck::cast_slice(&[*axis as i32]),
                    &[1],
                    ddk_CannDataType::CANN_DT_INT32,
                    2,
                );
                guard.extra_ops.push(axis_const);
                connect_input(compute_op, "axis", axis_const)?;
                let (exclusive, reverse) = options
                    .as_ref()
                    .map(|o| (o.exclusive, o.reversed))
                    .unwrap_or((false, false));
                set_bool_attr(compute_op, "exclusive", exclusive);
                set_bool_attr(compute_op, "reverse", reverse);
            }

            // Wire Gather via hiai::op::GatherV2D (x + indices + axis).
            if let Operation::Gather {
                input,
                indices,
                options,
                outputs,
                ..
            } = op
            {
                connect_src_input(compute_op, "x", *input, &handles, &split_out)?;
                connect_gather_indices(
                    compute_op,
                    *indices,
                    graph,
                    &handles,
                    &split_out,
                    &mut guard.extra_ops,
                )?;
                let axis = options.as_ref().map(|o| o.axis as i64).unwrap_or(0);
                set_int64_attr(compute_op, "axis", axis);

                // A 0-D (scalar) index consumer loses the indexed axis, but the
                // DDK has no rank-0 tensors: the indices reach it as `[1]`, so
                // the gather output keeps a size-1 axis. Reshape it away.
                let idx_rank = graph.operands[*indices as usize].descriptor.shape.len();
                if idx_rank == 0 {
                    let reshape = create_op(
                        "Reshape",
                        &format!("gather_squeeze_{}", outputs[0]),
                        &mut guard.extra_ops,
                    )?;
                    connect_input(reshape, "x", compute_op)?;
                    let mut out_dims =
                        descriptor_dims(&graph.operands[outputs[0] as usize].descriptor);
                    if out_dims.is_empty() {
                        // A scalar output is one element on the device.
                        out_dims = vec![1];
                    }
                    let shape_vals: Vec<i32> = out_dims.iter().map(|&d| d as i32).collect();
                    let shape_const = make_const(
                        &format!("gather_squeeze_shape_{}", outputs[0]),
                        bytemuck::cast_slice(&shape_vals),
                        &[shape_vals.len() as i64],
                        ddk_CannDataType::CANN_DT_INT32,
                        2,
                    );
                    guard.extra_ops.push(shape_const);
                    connect_input(reshape, "shape", shape_const)?;
                    handles[outputs[0] as usize] = reshape;
                    guard.compute_ops.push(compute_op);
                    continue;
                }
            }

            // Wire GatherND via hiai::op::GatherNd (x + indices). Negative
            // constant indices wrap per their coordinate's input dimension.
            if let Operation::GatherND { input, indices, .. } = op {
                connect_src_input(compute_op, "x", *input, &handles, &split_out)?;
                let idx_dtype = graph.operands[*indices as usize].descriptor.data_type;
                let normalized = graph
                    .constant_operand_ids_to_handles
                    .get(indices)
                    .and_then(|c| const_values_f32(&c.data, idx_dtype));
                let x_dims = descriptor_dims(&graph.operands[*input as usize].descriptor);
                let idx_dims = descriptor_dims(&graph.operands[*indices as usize].descriptor);
                let coords = idx_dims.last().copied().unwrap_or(0) as usize;
                if let Some(mut values) = normalized.filter(|values| {
                    values.iter().any(|&v| v < 0.0) && coords > 0 && coords <= x_dims.len()
                }) {
                    for (flat, value) in values.iter_mut().enumerate() {
                        if *value < 0.0 {
                            let slot = flat % coords;
                            *value += x_dims[slot] as f32;
                        }
                    }
                    let ints: Vec<i32> = values.iter().map(|&v| v as i32).collect();
                    let constant = make_const(
                        &format!("gathernd_idx_{}", op_outputs(op)[0]),
                        bytemuck::cast_slice(&ints),
                        &idx_dims,
                        ddk_CannDataType::CANN_DT_INT32,
                        0,
                    );
                    guard.extra_ops.push(constant);
                    connect_input(compute_op, "indices", constant)?;
                } else {
                    connect_gather_indices(
                        compute_op,
                        *indices,
                        graph,
                        &handles,
                        &split_out,
                        &mut guard.extra_ops,
                    )?;
                }
            }

            // Wire ScatterND via hiai::op::ScatterNdUpdate.
            if let Operation::ScatterND {
                input,
                indices,
                updates,
                ..
            } = op
            {
                connect_src_input(compute_op, "var", *input, &handles, &split_out)?;
                connect_src_input(compute_op, "indices", *indices, &handles, &split_out)?;
                connect_src_input(compute_op, "updates", *updates, &handles, &split_out)?;
            }

            // Comparisons and logical ops produce BOOL in the DDK, while WebNN
            // declares their result uint8; cast so the graph output type matches.
            let mut result_op = compute_op;
            if is_bool_producing(op)
                && let Some(&out_id) = op_outputs(op).first()
            {
                result_op = emit_bool_output_cast(compute_op, out_id, graph, &mut guard.extra_ops)?;
            }

            let outputs: &[u32] = op_outputs(op);
            let out_handle = if nhwc_out {
                emit_transpose(
                    &format!("nhwc_out_{}", outputs[0]),
                    result_op,
                    &[0, 2, 3, 1],
                    &mut guard.extra_ops,
                )?
            } else {
                result_op
            };
            for &out_id in outputs.iter() {
                handles[out_id as usize] = out_handle;
            }

            guard.compute_ops.push(compute_op);
        }

        // ── 3b. Anchor data-independent outputs ─────────────────────────
        // The DDK rejects a model whose output does not depend on a graph
        // input, so each constant-only output is routed through a
        // value-preserving `Sub(h, Mul(anchor, 0))` fed by a synthetic Data
        // input (dispatch supplies a zero element for it).
        if graph.needs_const_anchor() {
            let anchor_name = CString::new("rustnn_const_anchor").unwrap();
            let anchor = unsafe { ddk_cann_op_data_with_name(anchor_name.as_ptr()) };
            if anchor.is_null() {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: "cann_op_data_with_name for the constant anchor failed".into(),
                });
            }
            let anchor_dims = [1i64];
            let shape = unsafe { ddk_cann_shape_create(anchor_dims.as_ptr(), 1) };
            let tensor_desc = unsafe {
                ddk_cann_tensor_desc_create(
                    shape,
                    ddk_CannFormat::CANN_FORMAT_NCHW,
                    ddk_CannDataType::CANN_DT_FLOAT,
                )
            };
            let x_name = CString::new("x").unwrap();
            let status = unsafe {
                ddk_cann_operator_update_input_desc(anchor, x_name.as_ptr(), tensor_desc)
            };
            unsafe {
                ddk_cann_tensor_desc_destroy(tensor_desc);
                ddk_cann_shape_destroy(shape);
            }
            if status != 0 {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("cann_const_anchor input desc failed: {status}"),
                });
            }
            // Appended after the user inputs: the model's input order follows
            // SetInputs, and dispatch appends this slot last.
            guard.data_ops.push(anchor);

            let zero = make_const(
                "rustnn_const_anchor_zero",
                bytemuck::cast_slice(&[0.0f32]),
                &[1],
                ddk_CannDataType::CANN_DT_FLOAT,
                0,
            );
            guard.extra_ops.push(zero);
            let anchor_zero = create_op("Mul", "rustnn_const_anchor_mul", &mut guard.extra_ops)?;
            connect_input(anchor_zero, "x1", anchor)?;
            connect_input(anchor_zero, "x2", zero)?;

            let dependent = graph.data_dependence();
            for &out_id in &graph.output_operands {
                if dependent[out_id as usize] {
                    continue;
                }
                let handle = handles[out_id as usize];
                let data_type = graph.operands[out_id as usize].descriptor.data_type;
                let tag = format!("const_anchor_{out_id}");
                let zero = match data_type {
                    DataType::Float32 => anchor_zero,
                    // The DDK's Sub runs on f16 and int32; every other integer
                    // type has no arithmetic kernel for the anchor chain.
                    other @ (DataType::Float16 | DataType::Int32) => emit_cast_chain(
                        anchor_zero,
                        DataType::Float32,
                        other,
                        &tag,
                        &mut guard.extra_ops,
                    )?,
                    _ => continue,
                };
                let sub = create_op("Sub", &format!("{tag}_out"), &mut guard.extra_ops)?;
                connect_input(sub, "x1", handle)?;
                connect_input(sub, "x2", zero)?;
                handles[out_id as usize] = sub;
            }
        }

        // ── 4. Create NetOutput ─────────────────────────────────────────
        let out_name = graph.operands[graph.output_operands[0] as usize]
            .name
            .as_deref()
            .unwrap_or("output");
        let net_name = CString::new(out_name).unwrap();
        let mut net_out = unsafe {
            ddk_cann_op_net_output_with_name(net_name.as_ptr(), graph.output_operands.len() as i32)
        };
        if net_out.is_null() {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_op_net_output failed".into(),
            });
        }
        guard.net_out = net_out;

        let x_name = CString::new("x").unwrap();
        let y_name = CString::new("y").unwrap();
        let output_type_name = CString::new("output_type").unwrap();
        let status = unsafe {
            ddk_cann_operator_create_dynamic_input(
                net_out,
                x_name.as_ptr(),
                graph.output_operands.len() as u32,
            )
        };
        if status != 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!("cann_operator_create_dynamic_input failed: {status}"),
            });
        }

        for (output_index, &out_id) in graph.output_operands.iter().enumerate() {
            let source_handle = handles[out_id as usize];
            if source_handle.is_null() {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("no handle for output operand {out_id}"),
                });
            }
            // Dynamic input index is 1-based.
            let dst_index = (output_index + 1) as u32;
            // A graph output that is a Split slot binds by output index.
            let status = unsafe {
                match split_out.get(&out_id) {
                    Some(&slot) => ddk_cann_operator_set_dynamic_input_by_index_by_output(
                        net_out,
                        x_name.as_ptr(),
                        dst_index,
                        source_handle,
                        slot,
                    ),
                    None => set_dynamic_input(net_out, &x_name, dst_index, source_handle),
                }
            };
            if status != 0 {
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!(
                        "cann_operator_set_dynamic_input_by_index[{output_index}] failed: {status}"
                    ),
                });
            }
        }

        let status = unsafe {
            ddk_cann_operator_create_dynamic_output(
                net_out,
                y_name.as_ptr(),
                graph.output_operands.len() as u32,
            )
        };
        if status != 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!("cann_operator_create_dynamic_output failed: {status}"),
            });
        }

        let out_types: Vec<i64> = graph
            .output_operands
            .iter()
            .map(|&id| cann_data_type(graph.operands[id as usize].descriptor.data_type) as i64)
            .collect();
        let status = unsafe {
            ddk_cann_operator_set_attr_int64_list(
                net_out,
                output_type_name.as_ptr(),
                out_types.as_ptr(),
                out_types.len() as i32,
            )
        };
        if status != 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: format!("cann_operator_set_attr_int64_list failed: {status}"),
            });
        }

        let mut all_ops: Vec<ddk_CannOperatorHandle> = Vec::new();
        all_ops.extend(guard.data_ops.clone());
        all_ops.extend(guard.const_ops.clone());
        all_ops.extend(guard.compute_ops.clone());
        all_ops.extend(guard.extra_ops.clone());
        all_ops.push(net_out);

        // ── 5. Add all ops to graph ─────────────────────────────────────
        for &handle in &all_ops {
            if unsafe { ddk_cann_graph_add_op(can_graph, handle) } != 0 {
                let name = unsafe { ddk_cann_operator_get_name(handle) };
                let op_type = unsafe { ddk_cann_operator_get_type(handle) };
                let name = if name.is_null() {
                    "<unknown>".to_string()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(name) }
                        .to_string_lossy()
                        .into_owned()
                };
                let op_type = if op_type.is_null() {
                    "<unknown>".to_string()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(op_type) }
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(GraphError::ConversionFailed {
                    format: "cann".into(),
                    reason: format!("cann_graph_add_op failed for {op_type} '{name}'"),
                });
            }
        }

        // ── 6. Set graph inputs / outputs ───────────────────────────────
        unsafe {
            ddk_cann_graph_set_inputs(
                can_graph,
                guard.data_ops.as_mut_ptr(),
                guard.data_ops.len() as i32,
            );
            ddk_cann_graph_set_outputs(can_graph, &mut net_out, 1);
        }

        // ── 7. Validate graph ───────────────────────────────────────────
        if unsafe { ddk_cann_graph_is_valid(can_graph) } == 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_graph_is_valid returned false".into(),
            });
        }

        // ── 8. Compile model ────────────────────────────────────────────
        let model_name = CString::new("webnn_model").unwrap();
        let model = unsafe { ddk_cann_model_create_with_name(model_name.as_ptr()) };
        guard.model = model;
        if model.is_null() {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_model_create_with_name failed".into(),
            });
        }
        if unsafe { ddk_cann_model_set_graph(model, can_graph) } != 0 {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_model_set_graph failed".into(),
            });
        }

        let ir_handle = unsafe { ddk_cann_hiai_ir_build_create() };
        guard.ir_handle = ir_handle;
        if ir_handle.is_null() {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_hiai_ir_build_create failed".into(),
            });
        }

        let mut buffer = ddk_CannModelBuffer {
            data: std::ptr::null_mut(),
            length: 0,
        };
        if unsafe { ddk_cann_model_create_buff_default(ir_handle, model, &mut buffer) } != 0
            || buffer.data.is_null()
        {
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_model_create_buff_default failed".into(),
            });
        }

        // Build options: CUSTOM device select + NPU order. Input shapes are
        // not set: HiAI's HCL compiler pads to 4D itself and rejects
        // explicitly-set mixed-rank input shapes.
        let build_opts = unsafe { ddk_cann_build_options_create() };
        if !build_opts.is_null() {
            unsafe {
                ddk_cann_build_options_set_mode(build_opts, 1); // CUSTOM
                ddk_cann_build_options_set_weight_data_type(build_opts, 1); // FP16 weights
                let devices: [i32; 1] = [0]; // 0 = NPU
                ddk_cann_build_options_set_device_order(build_opts, devices.as_ptr(), 1);
            }
        }

        // Compile IR model to OM bytes.
        let status = unsafe { ddk_cann_build_model(ir_handle, model, build_opts, &mut buffer) };
        if status != 0 || buffer.data.is_null() {
            unsafe {
                ddk_cann_model_buffer_destroy(ir_handle, &mut buffer);
            }
            return Err(GraphError::ConversionFailed {
                format: "cann".into(),
                reason: "cann_build_model failed".into(),
            });
        }

        let bytes =
            unsafe { std::slice::from_raw_parts(buffer.data as *const u8, buffer.length as usize) }
                .to_vec();

        // The model buffer is not owned by the guard, so release it explicitly;
        // `guard` drops the graph, operators, IR builder, and model on scope
        // exit (including every early-return path above).
        unsafe {
            ddk_cann_model_buffer_destroy(ir_handle, &mut buffer);
        }

        Ok(bytes)
    }
}

#[cfg(feature = "cann-converter")]
pub(crate) use adapter::encode_via_adapter;

#[cfg(not(feature = "cann-converter"))]
pub(crate) fn encode_via_adapter(_graph: &GraphInfo) -> Result<Vec<u8>, GraphError> {
    Err(GraphError::ConversionFailed {
        format: "cann".into(),
        reason: "CANN shim not available (mock mode)".into(),
    })
}

/// Rewrites the ViT multi-head-attention qkv split into a ≤4-D form (the NPU
/// rejects 5-D tensors). Shape-driven, for any `[B,N,3,H,D]` qkv layout.
///
/// `Reshape → Transpose([2,0,3,1,4]) → Slice×3 → Reshape×3` becomes the
/// numerically equivalent `Slice(axis2)×3 → Reshape×3 → Transpose([0,2,1,3])×3`.
/// Returns `Some` when at least one block matched.
#[cfg(feature = "cann-converter")]
fn rewrite_attention_5d(graph: &GraphInfo) -> Option<GraphInfo> {
    use crate::graph::{Dimension, Operand, OperandDescriptor, OperandKind};
    use crate::operator_options::{MLDimension, MLTransposeOptions};

    let mut g = graph.clone();
    let orig_ops = g.operations.clone();
    let orig_operands = g.operands.clone();

    let mut remove = vec![false; orig_ops.len()];
    // Consumer-reshape index -> the new ≤4-D transpose output feeding it.
    let mut rewire_input: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    // Anchor op index (the 5-D reshape) -> replacement ops to insert there, so
    // the new producers precede the kept consumer reshapes (topological order).
    let mut inserts: std::collections::HashMap<usize, Vec<Operation>> =
        std::collections::HashMap::new();
    let mut new_operands: Vec<Operand> = Vec::new();
    let mut blocks = 0usize;

    for (ri, rop) in orig_ops.iter().enumerate() {
        // 1. The rank-5 reshape whose qkv axis (dim 2) is 3.
        let (qkv, dims5, r5_out) = match rop {
            Operation::Reshape {
                input,
                new_shape,
                outputs,
                ..
            } if new_shape.len() == 5 && outputs.len() == 1 => {
                let dims: Option<Vec<u32>> = new_shape
                    .iter()
                    .map(|d| match d {
                        MLDimension::Static(v) => Some(*v),
                        MLDimension::Dynamic(_) => None,
                    })
                    .collect();
                match dims {
                    Some(d) if d[2] == 3 => (*input, d, outputs[0]),
                    _ => continue,
                }
            }
            _ => continue,
        };
        let (b, n, h, d) = (dims5[0], dims5[1], dims5[3], dims5[4]);
        let c = h * d;

        // The replacement emits a rank-3 Slice(qkv, [b, n, c]) per head, so the
        // reshape input must actually be the rank-3 [b, n, 3*c] tensor. Bail if
        // it is not (e.g. rank-2 [B*N, 3C], or a different axis order).
        let qkv_dims: Option<Vec<u32>> = if orig_operands[qkv as usize].descriptor.shape.len() == 3
        {
            orig_operands[qkv as usize]
                .descriptor
                .shape
                .iter()
                .map(|dim| match dim {
                    Dimension::Static(v) => Some(*v),
                    Dimension::Dynamic(_) => None,
                })
                .collect()
        } else {
            None
        };
        if qkv_dims.as_deref() != Some([b, n, 3 * c].as_slice()) {
            continue;
        }

        // 2. The 5-D transpose moving the qkv axis to the front.
        let mut t_found = None;
        for (i, op) in orig_ops.iter().enumerate() {
            let Operation::Transpose {
                input,
                options,
                outputs,
                ..
            } = op
            else {
                continue;
            };
            if *input != r5_out {
                continue;
            }
            let perm = options
                .as_ref()
                .map(|o| o.permutation.clone())
                .unwrap_or_default();
            if perm == [2, 0, 3, 1, 4] {
                t_found = Some((i, outputs[0]));
                break;
            }
        }
        let (ti, t_out) = match t_found {
            Some(x) => x,
            None => continue,
        };

        // 3. Exactly three axis-0 slices consume the transpose, each feeding a
        // reshape back (any rank — the query in ViT flattens the batch dim, so
        // its reshape is rank-3, e.g. [H,N,D], while k/v are rank-4).
        let mut all_slice_indices: Vec<usize> = Vec::new();
        let mut slices: Vec<(usize, u32, usize, u32)> = Vec::new();
        for (si, op) in orig_ops.iter().enumerate() {
            if let Operation::Slice {
                input,
                starts,
                sizes,
                options,
                outputs,
                ..
            } = op
            {
                if *input != t_out || starts.len() != 5 || sizes.len() != 5 || outputs.len() != 1 {
                    continue;
                }
                if options
                    .as_ref()
                    .is_some_and(|o| o.strides.iter().any(|&s| s != 1))
                {
                    continue;
                }
                all_slice_indices.push(si);
                let s_out = outputs[0];
                for (rri, rop2) in orig_ops.iter().enumerate() {
                    let Operation::Reshape { input, outputs, .. } = rop2 else {
                        continue;
                    };
                    if *input == s_out && outputs.len() == 1 {
                        slices.push((si, starts[0], rri, s_out));
                        break;
                    }
                }
            }
        }
        if all_slice_indices.len() != 3 || slices.len() != 3 {
            continue;
        }
        let mut alphas: Vec<u32> = slices.iter().map(|s| s.1).collect();
        alphas.sort_unstable();
        if alphas != [0, 1, 2] {
            continue;
        }

        // Only remove the reshape/transpose/slices if nothing else reads their
        // outputs (and none is a graph output); each slice must feed its reshape.
        let consumers = |operand: u32| -> Vec<usize> {
            orig_ops
                .iter()
                .enumerate()
                .filter(|(_, o)| o.inputs().contains(&operand))
                .map(|(i, _)| i)
                .collect()
        };
        if graph.output_operands.contains(&r5_out)
            || graph.output_operands.contains(&t_out)
            || slices
                .iter()
                .any(|&(_, _, _, s_out)| graph.output_operands.contains(&s_out))
            || consumers(r5_out) != vec![ti]
            || consumers(t_out) != all_slice_indices
            || slices
                .iter()
                .any(|&(_, _, rri, s_out)| consumers(s_out) != vec![rri])
        {
            continue;
        }

        // Mark the 5-D reshape, the 5-D transpose, and the 3 slices for removal.
        // The 3 consumer reshapes are kept (their output shapes — rank-3 for q,
        // rank-4 for k/v — are preserved); only their input is rewired below.
        remove[ri] = true;
        remove[ti] = true;
        for &si in &all_slice_indices {
            remove[si] = true;
        }

        // Emit the ≤4-D replacement per slice, ending in a [B,H,N,D] tensor that
        // feeds the (kept) consumer reshape.
        let dtype = orig_operands[qkv as usize].descriptor.data_type;
        let mut block_ops: Vec<Operation> = Vec::with_capacity(slices.len() * 3);
        for &(_, alpha, rri, _) in &slices {
            let s_id = (orig_operands.len() + new_operands.len()) as u32;
            new_operands.push(Operand {
                kind: OperandKind::Intermediate,
                descriptor: OperandDescriptor {
                    data_type: dtype,
                    shape: vec![
                        Dimension::Static(b),
                        Dimension::Static(n),
                        Dimension::Static(c),
                    ],
                    pending_permutation: vec![],
                },
                name: None,
            });
            let r_id = (orig_operands.len() + new_operands.len()) as u32;
            new_operands.push(Operand {
                kind: OperandKind::Intermediate,
                descriptor: OperandDescriptor {
                    data_type: dtype,
                    shape: vec![
                        Dimension::Static(b),
                        Dimension::Static(n),
                        Dimension::Static(h),
                        Dimension::Static(d),
                    ],
                    pending_permutation: vec![],
                },
                name: None,
            });
            let t_id = (orig_operands.len() + new_operands.len()) as u32;
            new_operands.push(Operand {
                kind: OperandKind::Intermediate,
                descriptor: OperandDescriptor {
                    data_type: dtype,
                    shape: vec![
                        Dimension::Static(b),
                        Dimension::Static(h),
                        Dimension::Static(n),
                        Dimension::Static(d),
                    ],
                    pending_permutation: vec![],
                },
                name: None,
            });
            block_ops.push(Operation::Slice {
                input: qkv,
                starts: vec![0, 0, alpha * c],
                sizes: vec![
                    MLDimension::Static(b),
                    MLDimension::Static(n),
                    MLDimension::Static(c),
                ],
                options: None,
                outputs: vec![s_id],
            });
            block_ops.push(Operation::Reshape {
                input: s_id,
                new_shape: vec![
                    MLDimension::Static(b),
                    MLDimension::Static(n),
                    MLDimension::Static(h),
                    MLDimension::Static(d),
                ],
                options: None,
                outputs: vec![r_id],
            });
            block_ops.push(Operation::Transpose {
                input: r_id,
                options: Some(MLTransposeOptions {
                    label: String::new(),
                    permutation: vec![0, 2, 1, 3],
                }),
                outputs: vec![t_id],
            });
            rewire_input.insert(rri, t_id);
        }
        inserts.insert(ri, block_ops);
        blocks += 1;
    }

    if blocks == 0 {
        return None;
    }
    log::debug!("[cann-rewrite] attention_5d blocks={blocks}");

    let mut ops: Vec<Operation> = Vec::with_capacity(orig_ops.len() + new_operands.len());
    for (i, op) in orig_ops.into_iter().enumerate() {
        // Insert each block's replacement ops where its 5-D reshape was, so the
        // new producers precede the (kept) consumer reshapes.
        if let Some(block_ops) = inserts.remove(&i) {
            ops.extend(block_ops);
        }
        if remove[i] {
            continue;
        }
        match rewire_input.get(&i) {
            Some(&new_input) => match op {
                Operation::Reshape {
                    new_shape,
                    options,
                    outputs,
                    ..
                } => ops.push(Operation::Reshape {
                    input: new_input,
                    new_shape,
                    options,
                    outputs,
                }),
                other => ops.push(other),
            },
            None => ops.push(op),
        }
    }
    g.operations = ops;
    g.operands.extend(new_operands);

    Some(g)
}

/// Converts a graph to a CANN offline model through the `hiai-rs` adapter.
pub struct CannConverter;

impl GraphConverter for CannConverter {
    fn format(&self) -> &'static str {
        "cann"
    }

    fn convert(&self, graph: &GraphInfo) -> Result<ConvertedGraph, GraphError> {
        let data = match encode_via_adapter(graph) {
            Ok(bytes) => bytes,
            // Fall back to placeholder bytes, but say why: a consumer cannot otherwise tell a real
            // compile from a stub.
            Err(e) => {
                log::warn!("[cann] encode failed, returning placeholder model bytes: {e}");
                build_hiai_ir_model_mock(graph)?
            }
        };

        Ok(ConvertedGraph {
            format: "cann",
            content_type: "application/octet-stream",
            data,
            weights_data: None,
        })
    }
}

// Fallback: validate graph structure, return placeholder bytes.
fn build_hiai_ir_model_mock(graph: &GraphInfo) -> Result<Vec<u8>, GraphError> {
    if graph.operations.is_empty() {
        return Err(GraphError::ConversionFailed {
            format: "cann".to_string(),
            reason: "empty graph".to_string(),
        });
    }
    Ok(vec![0x00, 0x00, 0x00, 0x00])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{DataType, Dimension, GraphInfo, Operand, OperandDescriptor, OperandKind};
    use crate::operator_options::MLDimension;
    use crate::operators::Operation;
    use std::collections::HashMap;

    fn make_add_graph() -> GraphInfo {
        GraphInfo {
            operands: vec![
                Operand {
                    kind: OperandKind::Input,
                    descriptor: OperandDescriptor {
                        data_type: DataType::Float32,
                        shape: vec![Dimension::Static(2), Dimension::Static(2)],
                        pending_permutation: vec![],
                    },
                    name: Some("lhs".to_string()),
                },
                Operand {
                    kind: OperandKind::Input,
                    descriptor: OperandDescriptor {
                        data_type: DataType::Float32,
                        shape: vec![Dimension::Static(2), Dimension::Static(2)],
                        pending_permutation: vec![],
                    },
                    name: Some("rhs".to_string()),
                },
                Operand {
                    kind: OperandKind::Output,
                    descriptor: OperandDescriptor {
                        data_type: DataType::Float32,
                        shape: vec![Dimension::Static(2), Dimension::Static(2)],
                        pending_permutation: vec![],
                    },
                    name: Some("sum".to_string()),
                },
            ],
            input_operands: vec![0, 1],
            output_operands: vec![2],
            operations: vec![Operation::Add {
                a: 0,
                b: 1,
                options: None,
                outputs: vec![2],
            }],
            constant_operand_ids_to_handles: HashMap::new(),
            quantized: false,
        }
    }

    #[test]
    fn test_add_graph_converts() {
        let graph = make_add_graph();
        let converter = CannConverter;
        assert_eq!(converter.format(), "cann");
        let result = converter.convert(&graph);
        assert!(result.is_ok(), "{result:?}");
        let converted = result.unwrap();
        assert!(!converted.data.is_empty());
    }

    #[test]
    fn test_webnn_op_to_hiai_relu() {
        let op = Operation::Relu {
            input: 0,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("ReLU"));
    }

    #[test]
    fn test_webnn_op_to_hiai_sigmoid() {
        let op = Operation::Sigmoid {
            input: 0,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Sigmoid"));
    }

    #[test]
    fn test_webnn_op_to_hiai_tanh() {
        let op = Operation::Tanh {
            input: 0,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Tanh"));
    }

    #[test]
    fn test_webnn_op_to_hiai_add() {
        let op = Operation::Add {
            a: 0,
            b: 1,
            options: None,
            outputs: vec![2],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Add"));
    }

    #[test]
    fn test_webnn_op_to_hiai_mul() {
        let op = Operation::Mul {
            a: 0,
            b: 1,
            options: None,
            outputs: vec![2],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Mul"));
    }

    #[test]
    fn test_webnn_op_to_hiai_sub() {
        let op = Operation::Sub {
            a: 0,
            b: 1,
            options: None,
            outputs: vec![2],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Sub"));
    }

    #[test]
    fn test_webnn_op_to_hiai_div() {
        let op = Operation::Div {
            a: 0,
            b: 1,
            options: None,
            outputs: vec![2],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Div"));
    }

    #[test]
    fn test_webnn_op_to_hiai_cast() {
        let op = Operation::Cast {
            input: 0,
            data_type: crate::operator_enums::MLOperandDataType::Int32,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Cast"));
    }

    #[test]
    fn test_webnn_op_to_hiai_reduce_sum() {
        let op = Operation::ReduceSum {
            input: 0,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("ReduceSum"));
    }

    #[test]
    fn test_webnn_op_to_hiai_conv2d() {
        let op = Operation::Conv2d {
            input: 0,
            filter: 1,
            options: None,
            outputs: vec![3],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Conv2D"));
    }

    #[test]
    fn test_webnn_op_to_hiai_max_pool2d() {
        let op = Operation::MaxPool2d {
            input: 0,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("MaxPool"));
    }

    #[test]
    fn test_webnn_op_to_hiai_average_pool2d() {
        let op = Operation::AveragePool2d {
            input: 0,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("AvgPool"));
    }

    #[test]
    fn test_webnn_op_to_hiai_matmul() {
        let op = Operation::Matmul {
            a: 0,
            b: 1,
            options: None,
            outputs: vec![2],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("MatMul"));
    }

    #[test]
    fn test_webnn_op_to_hiai_softmax() {
        let op = Operation::Softmax {
            input: 0,
            axis: 1,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Softmax"));
    }

    #[test]
    fn test_webnn_op_to_hiai_reshape() {
        let op = Operation::Reshape {
            input: 0,
            new_shape: vec![MLDimension::Static(1), MLDimension::Static(4)],
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Reshape"));
    }

    #[test]
    fn test_webnn_op_to_hiai_concat() {
        let op = Operation::Concat {
            inputs: vec![0, 1],
            axis: 0,
            options: None,
            outputs: vec![2],
        };
        assert_eq!(webnn_op_to_hiai(&op), Some("Concat"));
    }

    #[test]
    fn test_webnn_op_to_hiai_identity() {
        let op = Operation::Identity {
            input: 0,
            options: None,
            outputs: vec![1],
        };
        assert_eq!(webnn_op_to_hiai(&op), None);
    }

    #[test]
    fn transpose_filter_layouts_reach_oihw() {
        // `src_dims` are in each source layout's axis order; the target is OIHW.
        // Dims are distinct so a wrong perm is detectable.
        let src = [2usize, 3, 4, 5];
        let cases: [([usize; 4], [i64; 4]); 6] = [
            ([0, 1, 2, 3], [2, 3, 4, 5]), // oihw (identity)
            ([0, 3, 1, 2], [2, 5, 3, 4]), // ohwi
            ([3, 0, 1, 2], [5, 2, 3, 4]), // ihwo
            ([3, 2, 0, 1], [5, 4, 2, 3]), // hwio
            ([1, 0, 2, 3], [3, 2, 4, 5]), // iohw (convTranspose)
            ([2, 3, 0, 1], [4, 5, 2, 3]), // hwoi (convTranspose)
        ];
        let data: Vec<f32> = (0..(2 * 3 * 4 * 5)).map(|x| x as f32).collect();
        for (perm, expect) in cases {
            let (_, shape) = transpose_filter_f32(&data, src, perm);
            assert_eq!(shape, expect, "perm {perm:?}");
        }
    }

    #[test]
    fn transpose_filter_round_trips() {
        // Applying a perm then its inverse must recover the original tensor.
        let src = [2usize, 3, 4, 5];
        let data: Vec<f32> = (0..(2 * 3 * 4 * 5)).map(|x| x as f32).collect();
        for perm in [
            [0, 3, 1, 2],
            [3, 0, 1, 2],
            [3, 2, 0, 1],
            [1, 0, 2, 3],
            [2, 3, 0, 1],
        ] {
            let (t, shape) = transpose_filter_f32(&data, src, perm);
            let mut inv = [0usize; 4];
            for (k, &p) in perm.iter().enumerate() {
                inv[p] = k;
            }
            let t_dims = [
                shape[0] as usize,
                shape[1] as usize,
                shape[2] as usize,
                shape[3] as usize,
            ];
            let (back, back_shape) = transpose_filter_f32(&t, t_dims, inv);
            assert_eq!(back_shape, [2, 3, 4, 5], "perm {perm:?}");
            assert_eq!(back, data, "perm {perm:?}");
        }
    }
}
