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

//! Folds constant-only subgraphs before CANN lowering.
//!
//! The DDK rejects a model whose output does not depend on a graph input, and
//! several kernels (the `Activation` family in particular) either fail or abort
//! when their input is a `Const` operator. WebNN graphs may consist entirely of
//! constant operands (the WPT constant-tensor cases do), so every operation
//! whose inputs are all constants is evaluated here, on the host, and replaced
//! by a constant. What remains for the device is at most a `Const` feeding the
//! output anchor.
//!
//! Operations are recorded in topological order, so one ordered pass suffices:
//! once an operation's outputs become constants, later operations consuming
//! them fold too. Values are held as raw little-endian bytes with their WebNN
//! data type; float16 rounds after every folded operation, matching the NPU's
//! native precision. Unsafe casts (NaN or out-of-range float to integer) are
//! left in the graph, as are operations this module does not evaluate.

use std::collections::HashMap;

use crate::graph::{ConstantData, DataType, GraphInfo, OperandKind};
use crate::operator_enums::MLPaddingMode;
use crate::operator_options::{
    MLGatherOptions, MLGemmOptions, MLPadOptions, MLReduceOptions, MLSliceOptions, MLSplitOptions,
};
use crate::operators::Operation;

/// A constant tensor: raw little-endian bytes in `dtype`.
#[derive(Clone, Debug)]
struct Tensor {
    dtype: DataType,
    shape: Vec<i64>,
    data: Vec<u8>,
}

fn elem_size(dtype: DataType) -> Option<usize> {
    match dtype {
        DataType::Float32 | DataType::Int32 | DataType::Uint32 => Some(4),
        DataType::Float16 => Some(2),
        DataType::Int64 | DataType::Uint64 => Some(8),
        DataType::Int8 | DataType::Uint8 => Some(1),
        _ => None,
    }
}

fn numel(shape: &[i64]) -> Option<usize> {
    if shape.iter().any(|&d| d < 0) {
        return None;
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
}

impl Tensor {
    fn new(dtype: DataType, shape: Vec<i64>, data: Vec<u8>) -> Option<Self> {
        let expected = numel(&shape)?.checked_mul(elem_size(dtype)?)?;
        (data.len() == expected).then_some(Self { dtype, shape, data })
    }

    fn floats(&self) -> Option<Vec<f32>> {
        match self.dtype {
            DataType::Float32 => Some(
                self.data
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            ),
            DataType::Float16 => Some(
                self.data
                    .chunks_exact(2)
                    .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                    .collect(),
            ),
            _ => None,
        }
    }

    fn ints(&self) -> Option<Vec<i64>> {
        match self.dtype {
            DataType::Int32 => Some(
                self.data
                    .chunks_exact(4)
                    .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64)
                    .collect(),
            ),
            DataType::Int64 => Some(
                self.data
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
                    .collect(),
            ),
            DataType::Int8 => Some(self.data.iter().map(|&b| b as i8 as i64).collect()),
            DataType::Uint8 => Some(self.data.iter().map(|&b| b as i64).collect()),
            _ => None,
        }
    }

    fn from_floats(dtype: DataType, shape: Vec<i64>, values: &[f32]) -> Option<Self> {
        let data = match dtype {
            DataType::Float32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            DataType::Float16 => values
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
            _ => return None,
        };
        Self::new(dtype, shape, data)
    }

    fn from_ints(dtype: DataType, shape: Vec<i64>, values: &[i64]) -> Option<Self> {
        let data = match dtype {
            DataType::Int32 => values
                .iter()
                .flat_map(|&v| (v as i32).to_le_bytes())
                .collect(),
            DataType::Int64 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            DataType::Int8 => values.iter().map(|&v| v as i8 as u8).collect(),
            DataType::Uint8 => values.iter().map(|&v| v as u8).collect(),
            _ => return None,
        };
        Self::new(dtype, shape, data)
    }

    fn is_float(&self) -> bool {
        matches!(self.dtype, DataType::Float32 | DataType::Float16)
    }
}

fn static_shape(graph: &GraphInfo, id: u32) -> Option<Vec<i64>> {
    graph.operands[id as usize]
        .descriptor
        .static_shape()
        .map(|shape| shape.into_iter().map(|d| d as i64).collect())
}

fn strides(shape: &[i64]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1] as usize;
    }
    strides
}

/// Maps a linear index in the broadcast output to the linear index of the
/// (right-aligned, size-1-broadcast) input element it reads.
fn broadcast_index(
    out_index: usize,
    out_shape: &[i64],
    in_shape: &[i64],
    in_strides: &[usize],
) -> usize {
    let out_strides = strides(out_shape);
    let offset_rank = out_shape.len() - in_shape.len();
    let mut offset = 0usize;
    let mut rem = out_index;
    for axis in 0..out_shape.len() {
        let coord = rem / out_strides[axis];
        rem %= out_strides[axis];
        if axis >= offset_rank {
            let in_axis = axis - offset_rank;
            if in_shape[in_axis] != 1 {
                offset += coord * in_strides[in_axis];
            }
        }
    }
    offset
}

fn shape_of(out_id: u32, graph: &GraphInfo) -> Option<Vec<i64>> {
    static_shape(graph, out_id)
}

/// Evaluates `op` when every input is a known constant.
fn evaluate(
    op: &Operation,
    values: &HashMap<u32, Tensor>,
    graph: &GraphInfo,
) -> Option<(Vec<u32>, Vec<Tensor>)> {
    if let Operation::Split {
        input,
        splits,
        split_equal_parts,
        options,
        ..
    } = op
    {
        return split(
            *input,
            splits,
            *split_equal_parts,
            options.as_ref(),
            values,
            op.outputs(),
            graph,
        );
    }
    let out_id = *op.outputs().first()?;
    let out_shape = shape_of(out_id, graph)?;
    let first = |id: u32| values.get(&id);
    let unary = |input: u32| first(input).filter(|t| t.is_float());
    let binary = |a: u32, b: u32| {
        let a = first(a)?;
        let b = first(b)?;
        (a.is_float() && b.is_float()).then_some((a.clone(), b.clone()))
    };

    let tensor = match op {
        Operation::Abs { input, .. } => unary_f(*input, values, out_shape, f32::abs)?,
        Operation::Ceil { input, .. } => unary_f(*input, values, out_shape, f32::ceil)?,
        Operation::Cos { input, .. } => unary_f(*input, values, out_shape, f32::cos)?,
        Operation::Elu { input, options, .. } => {
            let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(1.0);
            unary_f(*input, values, out_shape, move |x| {
                if x >= 0.0 { x } else { alpha * (x.exp() - 1.0) }
            })?
        }
        Operation::Erf { input, .. } => unary_f(*input, values, out_shape, erf_f32)?,
        Operation::Exp { input, .. } => unary_f(*input, values, out_shape, f32::exp)?,
        Operation::Floor { input, .. } => unary_f(*input, values, out_shape, f32::floor)?,
        Operation::Gelu { input, .. } => unary_f(*input, values, out_shape, |x| {
            0.5 * x * (1.0 + erf_f32(x / std::f32::consts::SQRT_2))
        })?,
        Operation::HardSigmoid { input, options, .. } => {
            let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(0.2);
            let beta = options.as_ref().map(|o| o.beta as f32).unwrap_or(0.5);
            unary_f(*input, values, out_shape, move |x| {
                (alpha * x + beta).clamp(0.0, 1.0)
            })?
        }
        Operation::HardSwish { input, .. } => unary_f(*input, values, out_shape, |x| {
            x * (x + 3.0).clamp(0.0, 6.0) / 6.0
        })?,
        Operation::LeakyRelu { input, options, .. } => {
            let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(0.01);
            unary_f(*input, values, out_shape, move |x| {
                if x >= 0.0 { x } else { alpha * x }
            })?
        }
        Operation::Log { input, .. } => unary_f(*input, values, out_shape, f32::ln)?,
        Operation::Neg { input, .. } => unary_f(*input, values, out_shape, |x| -x)?,
        Operation::Reciprocal { input, .. } => unary_f(*input, values, out_shape, f32::recip)?,
        Operation::Relu { input, .. } => unary_f(*input, values, out_shape, |x| x.max(0.0))?,
        Operation::RoundEven { input, .. } => unary_f(*input, values, out_shape, round_even)?,
        Operation::Sigmoid { input, .. } => {
            unary_f(*input, values, out_shape, |x| 1.0 / (1.0 + (-x).exp()))?
        }
        Operation::Sign { input, .. } => unary_f(*input, values, out_shape, |x| {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                x
            }
        })?,
        Operation::Sin { input, .. } => unary_f(*input, values, out_shape, f32::sin)?,
        Operation::Softplus { input, .. } => {
            unary_f(*input, values, out_shape, |x| x.exp().ln_1p())?
        }
        Operation::Softsign { input, .. } => {
            unary_f(*input, values, out_shape, |x| x / (1.0 + x.abs()))?
        }
        Operation::Sqrt { input, .. } => unary_f(*input, values, out_shape, f32::sqrt)?,
        Operation::Tan { input, .. } => unary_f(*input, values, out_shape, f32::tan)?,
        Operation::Tanh { input, .. } => unary_f(*input, values, out_shape, f32::tanh)?,
        Operation::Identity { input, .. } => first(*input)?.clone(),
        Operation::Linear { input, options, .. } => {
            let alpha = options.as_ref().map(|o| o.alpha as f32).unwrap_or(1.0);
            let beta = options.as_ref().map(|o| o.beta as f32).unwrap_or(0.0);
            unary_f(*input, values, out_shape, move |x| alpha * x + beta)?
        }
        Operation::Prelu { input, slope, .. } => {
            let (x, s) = binary(*input, *slope)?;
            let xv = x.floats()?;
            let sv = s.floats()?;
            let out_n = numel(&out_shape)?;
            let mut out = Vec::with_capacity(out_n);
            let x_strides = strides(&x.shape);
            let s_strides = strides(&s.shape);
            for i in 0..out_n {
                let xv_i = xv[broadcast_index(i, &out_shape, &x.shape, &x_strides)];
                let sv_i = sv[broadcast_index(i, &out_shape, &s.shape, &s_strides)];
                out.push(if xv_i >= 0.0 { xv_i } else { sv_i * xv_i });
            }
            Tensor::from_floats(x.dtype, out_shape, &out)?
        }
        Operation::Clamp { input, options, .. } => {
            let t = unary(*input)?;
            let min = options
                .as_ref()
                .and_then(|o| o.min_value.as_ref())
                .and_then(json_f32);
            let max = options
                .as_ref()
                .and_then(|o| o.max_value.as_ref())
                .and_then(json_f32);
            let values = t.floats()?;
            let out: Vec<f32> = values
                .into_iter()
                .map(|x| {
                    let mut y = x;
                    if let Some(min) = min {
                        y = if y < min { min } else { y };
                    }
                    if let Some(max) = max {
                        y = if y > max { max } else { y };
                    }
                    y
                })
                .collect();
            Tensor::from_floats(t.dtype, out_shape, &out)?
        }
        Operation::Add { a, b, .. } => binary_f(*a, *b, &binary, out_shape, |x, y| x + y)?,
        Operation::Sub { a, b, .. } => binary_f(*a, *b, &binary, out_shape, |x, y| x - y)?,
        Operation::Mul { a, b, .. } => binary_f(*a, *b, &binary, out_shape, |x, y| x * y)?,
        Operation::Div { a, b, .. } => binary_f(*a, *b, &binary, out_shape, |x, y| x / y)?,
        Operation::Max { a, b, .. } => {
            binary_f(*a, *b, &binary, out_shape, |x, y| if x > y { x } else { y })?
        }
        Operation::Min { a, b, .. } => {
            binary_f(*a, *b, &binary, out_shape, |x, y| if x < y { x } else { y })?
        }
        Operation::Pow { a, b, .. } => binary_f(*a, *b, &binary, out_shape, |x, y| x.powf(y))?,
        Operation::Equal { a, b, .. } => compare_f(*a, *b, &binary, out_shape, |x, y| x == y)?,
        Operation::Greater { a, b, .. } => compare_f(*a, *b, &binary, out_shape, |x, y| x > y)?,
        Operation::GreaterOrEqual { a, b, .. } => {
            compare_f(*a, *b, &binary, out_shape, |x, y| x >= y)?
        }
        Operation::Lesser { a, b, .. } => compare_f(*a, *b, &binary, out_shape, |x, y| x < y)?,
        Operation::LesserOrEqual { a, b, .. } => {
            compare_f(*a, *b, &binary, out_shape, |x, y| x <= y)?
        }
        Operation::NotEqual { a, b, .. } => compare_f(*a, *b, &binary, out_shape, |x, y| x != y)?,
        Operation::LogicalAnd { a, b, .. } => logical(*a, *b, values, out_shape, |x, y| x & y)?,
        Operation::LogicalOr { a, b, .. } => logical(*a, *b, values, out_shape, |x, y| x | y)?,
        Operation::LogicalXor { a, b, .. } => logical(*a, *b, values, out_shape, |x, y| x ^ y)?,
        Operation::LogicalNot { input, .. } => {
            let t = first(*input)?;
            let values = t.ints()?;
            let out: Vec<i64> = values.into_iter().map(|v| (v == 0) as i64).collect();
            Tensor::from_ints(DataType::Uint8, out_shape, &out)?
        }
        Operation::Where {
            condition,
            true_value,
            false_value,
            ..
        } => {
            let cond = first(*condition)?;
            let (t, f) = binary(*true_value, *false_value)?;
            let cv = cond.ints()?;
            let tv = t.floats()?;
            let fv = f.floats()?;
            let out_n = numel(&out_shape)?;
            let c_strides = strides(&cond.shape);
            let t_strides = strides(&t.shape);
            let f_strides = strides(&f.shape);
            let mut out = Vec::with_capacity(out_n);
            for i in 0..out_n {
                let c = cv[broadcast_index(i, &out_shape, &cond.shape, &c_strides)];
                let ti = tv[broadcast_index(i, &out_shape, &t.shape, &t_strides)];
                let fi = fv[broadcast_index(i, &out_shape, &f.shape, &f_strides)];
                out.push(if c != 0 { ti } else { fi });
            }
            Tensor::from_floats(t.dtype, out_shape, &out)?
        }
        Operation::Cast {
            input, data_type, ..
        } => cast(first(*input)?, *data_type, &out_shape)?,
        Operation::Transpose { input, options, .. } => {
            let t = first(*input)?;
            let rank = t.shape.len();
            let perm: Vec<usize> = match options.as_ref() {
                Some(o) if !o.permutation.is_empty() => {
                    o.permutation.iter().map(|&p| p as usize).collect()
                }
                _ => (0..rank).rev().collect(),
            };
            let size = elem_size(t.dtype)?;
            let in_strides = strides(&t.shape);
            let out_n = numel(&out_shape)?;
            let out_strides = strides(&out_shape);
            let mut data = vec![0u8; out_n * size];
            for i in 0..out_n {
                let mut rem = i;
                let mut src = 0usize;
                for axis in 0..rank {
                    let coord = rem / out_strides[axis];
                    rem %= out_strides[axis];
                    src += coord * in_strides[perm[axis]];
                }
                data[i * size..(i + 1) * size]
                    .copy_from_slice(&t.data[src * size..(src + 1) * size]);
            }
            Tensor::new(t.dtype, out_shape, data)?
        }
        Operation::Reshape { input, .. }
        | Operation::Squeeze { input, .. }
        | Operation::Unsqueeze { input, .. } => {
            let t = first(*input)?;
            Tensor::new(t.dtype, out_shape, t.data.clone())?
        }
        Operation::Concat { inputs, axis, .. } => {
            let axis = *axis as usize;
            let first_t = first(inputs[0])?;
            let dtype = first_t.dtype;
            let size = elem_size(dtype)?;
            let out_n = numel(&out_shape)?;
            let outer: usize = out_shape[..axis].iter().map(|&d| d as usize).product();
            let inner: usize = out_shape[axis + 1..].iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(out_n * size);
            for _outer in 0..outer {
                for &id in inputs {
                    let t = first(id)?;
                    let per_outer = numel(&t.shape)? / outer.max(1) * size;
                    let start = _outer * per_outer;
                    data.extend_from_slice(&t.data[start..start + per_outer]);
                }
            }
            let _ = inner;
            Tensor::new(dtype, out_shape, data)?
        }
        Operation::Softmax { input, axis, .. } => {
            let t = first(*input)?;
            let values = t.floats()?;
            let axis = *axis as usize;
            let shape = &t.shape;
            let outer: usize = shape[..axis].iter().map(|&d| d as usize).product();
            let dim = shape[axis] as usize;
            let inner: usize = shape[axis + 1..].iter().map(|&d| d as usize).product();
            let mut out = vec![0.0f32; values.len()];
            for o in 0..outer {
                for i in 0..inner {
                    let base = o * dim * inner + i;
                    let max = (0..dim)
                        .map(|d| values[base + d * inner])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f64;
                    for d in 0..dim {
                        let e = (values[base + d * inner] - max).exp();
                        out[base + d * inner] = e;
                        sum += e as f64;
                    }
                    for d in 0..dim {
                        out[base + d * inner] = (out[base + d * inner] as f64 / sum) as f32;
                    }
                }
            }
            Tensor::from_floats(t.dtype, out_shape, &out)?
        }
        Operation::ReduceSum { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::Sum,
        )?,
        Operation::ReduceMean { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::Mean,
        )?,
        Operation::ReduceMax { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::Max,
        )?,
        Operation::ReduceMin { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::Min,
        )?,
        Operation::ReduceProduct { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::Product,
        )?,
        Operation::ReduceL1 { input, options, .. } => {
            reduce(*input, values, &out_shape, options.as_ref(), ReduceKind::L1)?
        }
        Operation::ReduceL2 { input, options, .. } => {
            reduce(*input, values, &out_shape, options.as_ref(), ReduceKind::L2)?
        }
        Operation::ReduceLogSum { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::LogSum,
        )?,
        Operation::ReduceLogSumExp { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::LogSumExp,
        )?,
        Operation::ReduceSumSquare { input, options, .. } => reduce(
            *input,
            values,
            &out_shape,
            options.as_ref(),
            ReduceKind::SumSquare,
        )?,
        Operation::ArgMin {
            input,
            axis,
            options,
            ..
        } => arg_min_max(*input, *axis, options.as_ref(), values, &out_shape, false)?,
        Operation::ArgMax {
            input,
            axis,
            options,
            ..
        } => arg_min_max(*input, *axis, options.as_ref(), values, &out_shape, true)?,
        Operation::QuantizeLinear {
            input,
            scale,
            zero_point,
            ..
        } => {
            let dtype = graph.operands[out_id as usize].descriptor.data_type;
            quantize_fold(*input, *scale, *zero_point, dtype, values, &out_shape)?
        }
        Operation::DequantizeLinear {
            input,
            scale,
            zero_point,
            ..
        } => dequantize_fold(*input, *scale, *zero_point, values, &out_shape)?,
        Operation::BatchNormalization {
            input,
            mean,
            variance,
            options,
            ..
        } => batch_norm_fold(
            *input,
            *mean,
            *variance,
            options.as_ref(),
            values,
            &out_shape,
        )?,
        Operation::Slice {
            input,
            starts,
            sizes,
            options,
            ..
        } => slice(*input, starts, sizes, options.as_ref(), values, &out_shape)?,
        Operation::Tile {
            input, repetitions, ..
        } => tile(*input, repetitions, values, &out_shape)?,
        Operation::Expand { input, .. } => expand(*input, values, &out_shape)?,
        Operation::Gather {
            input,
            indices,
            batch_dimensions,
            options,
            ..
        } => gather(
            *input,
            *indices,
            *batch_dimensions,
            options.as_ref(),
            values,
            &out_shape,
        )?,
        Operation::Pad {
            input,
            beginning_padding,
            ending_padding,
            options,
            ..
        } => pad(
            *input,
            beginning_padding,
            ending_padding,
            options.as_ref(),
            values,
            &out_shape,
        )?,
        Operation::Gemm { a, b, options, .. } => {
            gemm(*a, *b, options.as_ref(), values, &out_shape)?
        }
        _ => return None,
    };

    Some((op.outputs().to_vec(), vec![tensor]))
}

fn quantize_fold(
    input: u32,
    scale: u32,
    zero_point: Option<u32>,
    dtype: DataType,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    let (lo, hi) = match dtype {
        DataType::Int8 => (-128i64, 127i64),
        DataType::Uint8 => (0, 255),
        _ => return None,
    };
    let x = values.get(&input)?.floats()?;
    let s = values.get(&scale)?;
    let sv = s.floats()?;
    let z = match zero_point {
        Some(id) => values.get(&id)?.ints()?,
        None => vec![0],
    };
    let zero_shape = match zero_point {
        Some(id) => values.get(&id)?.shape.clone(),
        None => vec![1],
    };
    let out_n = numel(out_shape)?;
    let s_strides = strides(&s.shape);
    let z_strides = strides(&zero_shape);
    let mut out = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let scale_i = sv[broadcast_index(i, out_shape, &s.shape, &s_strides)];
        let zp = z[broadcast_index(i, out_shape, &zero_shape, &z_strides)];
        let value = round_even(x[i] / scale_i) as i64 + zp;
        out.push(value.clamp(lo, hi));
    }
    Tensor::from_ints(dtype, out_shape.to_vec(), &out)
}

fn dequantize_fold(
    input: u32,
    scale: u32,
    zero_point: Option<u32>,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    let t = values.get(&input)?;
    let x = t.ints()?;
    let s = values.get(&scale)?;
    if !s.is_float() {
        return None;
    }
    let sv = s.floats()?;
    let (z, zero_shape) = match zero_point {
        Some(id) => {
            let zt = values.get(&id)?;
            (zt.ints()?, zt.shape.clone())
        }
        None => (vec![0], vec![1]),
    };
    let out_n = numel(out_shape)?;
    let s_strides = strides(&s.shape);
    let z_strides = strides(&zero_shape);
    let mut out = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let scale_i = sv[broadcast_index(i, out_shape, &s.shape, &s_strides)];
        let zp = z[broadcast_index(i, out_shape, &zero_shape, &z_strides)];
        out.push(((x[i] - zp) as f32) * scale_i);
    }
    Tensor::from_floats(s.dtype, out_shape.to_vec(), &out)
}

#[allow(clippy::too_many_arguments)]
fn batch_norm_fold(
    input: u32,
    mean: u32,
    variance: u32,
    options: Option<&crate::operator_options::MLBatchNormalizationOptions>,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    let t = values.get(&input)?;
    if !t.is_float() {
        return None;
    }
    let x = t.floats()?;
    let mean_t = values.get(&mean)?;
    let var_t = values.get(&variance)?;
    let mean_v = mean_t.floats()?;
    let var_v = var_t.floats()?;
    let axis = options.map(|o| o.axis).unwrap_or(1) as usize;
    let epsilon = options.map(|o| o.epsilon as f32).unwrap_or(1e-5);
    let scale = match options.and_then(|o| o.scale) {
        Some(id) => Some(values.get(&id)?.floats()?),
        None => None,
    };
    let bias = match options.and_then(|o| o.bias) {
        Some(id) => Some(values.get(&id)?.floats()?),
        None => None,
    };
    let out_n = numel(out_shape)?;
    let out_strides = strides(out_shape);
    let mut out = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let mut rem = i;
        let mut channel = 0usize;
        for (a, &stride) in out_strides.iter().enumerate() {
            let coord = rem / stride;
            rem %= stride;
            if a == axis {
                channel = coord;
            }
        }
        let inv = 1.0f32 / (var_v[channel] + epsilon).sqrt();
        let mut value = (x[i] - mean_v[channel]) * inv;
        if let Some(scale) = &scale {
            value *= scale[channel];
        }
        if let Some(bias) = &bias {
            value += bias[channel];
        }
        out.push(value);
    }
    Tensor::from_floats(t.dtype, out_shape.to_vec(), &out)
}

fn arg_min_max(
    id: u32,
    axis: u32,
    options: Option<&crate::operator_options::MLArgMinMaxOptions>,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
    is_max: bool,
) -> Option<Tensor> {
    let t = values.get(&id)?;
    if !t.is_float() {
        return None;
    }
    let x = t.floats()?;
    let axis = axis as usize;
    let dim = *t.shape.get(axis)? as usize;
    let outer: usize = t.shape[..axis].iter().map(|&d| d as usize).product();
    let inner: usize = t.shape[axis + 1..].iter().map(|&d| d as usize).product();
    let dtype = match options.map(|o| o.output_data_type) {
        Some(crate::operator_enums::MLOperandDataType::Int64) => DataType::Int64,
        _ => DataType::Int32,
    };
    let mut out = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let base = o * dim * inner + i;
            let mut best = x[base];
            let mut best_index = 0i64;
            for d in 1..dim {
                let value = x[base + d * inner];
                let better = if is_max { value > best } else { value < best };
                if better {
                    best = value;
                    best_index = d as i64;
                }
            }
            out.push(best_index);
        }
    }
    Tensor::from_ints(dtype, out_shape.to_vec(), &out)
}

#[derive(Clone, Copy)]
enum ReduceKind {
    Sum,
    Mean,
    Max,
    Min,
    Product,
    L1,
    L2,
    LogSum,
    LogSumExp,
    SumSquare,
}

fn reduce(
    id: u32,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
    options: Option<&MLReduceOptions>,
    kind: ReduceKind,
) -> Option<Tensor> {
    let t = values.get(&id)?;
    if !t.is_float() {
        return None;
    }
    let x = t.floats()?;
    let rank = t.shape.len();
    if rank == 0 {
        // A scalar has no axes to reduce; "all axes" applies the reduction's
        // per-element transform, while an explicit empty list is the identity.
        let v = *x.first()?;
        let identity = matches!(options.and_then(|o| o.axes.as_ref()), Some(a) if a.is_empty());
        let out = if identity {
            v
        } else {
            match kind {
                ReduceKind::Sum
                | ReduceKind::Mean
                | ReduceKind::Max
                | ReduceKind::Min
                | ReduceKind::Product
                | ReduceKind::LogSumExp => v,
                ReduceKind::L1 | ReduceKind::L2 | ReduceKind::SumSquare => v.abs(),
                ReduceKind::LogSum => v.ln(),
            }
        };
        return Tensor::from_floats(t.dtype, out_shape.to_vec(), &[out]);
    }
    let axes: Vec<usize> = match options.and_then(|o| o.axes.clone()) {
        None => (0..rank).collect(),
        Some(axes) if axes.is_empty() => {
            return Tensor::new(t.dtype, out_shape.to_vec(), t.data.clone());
        }
        Some(axes) => axes.into_iter().map(|a| a as usize).collect(),
    };
    let keep = options.map(|o| o.keep_dimensions).unwrap_or(false);
    let mut expected = Vec::new();
    for axis in 0..rank {
        if axes.contains(&axis) {
            if keep {
                expected.push(1);
            }
        } else {
            expected.push(t.shape[axis]);
        }
    }
    if expected != out_shape {
        return None;
    }
    let out_n = numel(out_shape)?;
    let in_strides = strides(&t.shape);
    let out_strides = strides(out_shape);
    let mut mapped = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let mut rem = i;
        let mut out_axis = 0usize;
        let mut index = 0usize;
        for axis in 0..rank {
            let coord = rem / in_strides[axis];
            rem %= in_strides[axis];
            if axes.contains(&axis) {
                if keep {
                    out_axis += 1;
                }
            } else {
                index += coord * out_strides[out_axis];
                out_axis += 1;
            }
        }
        mapped.push(index);
    }
    let mut out = vec![0.0f64; out_n];
    match kind {
        ReduceKind::Sum
        | ReduceKind::Mean
        | ReduceKind::LogSum
        | ReduceKind::L1
        | ReduceKind::L2
        | ReduceKind::SumSquare => {
            for (i, &o) in mapped.iter().enumerate() {
                let v = x[i] as f64;
                out[o] += match kind {
                    ReduceKind::L1 => v.abs(),
                    ReduceKind::L2 | ReduceKind::SumSquare => v * v,
                    _ => v,
                };
            }
            if let ReduceKind::Mean = kind {
                let mut count = vec![0.0f64; out_n];
                for &o in &mapped {
                    count[o] += 1.0;
                }
                for i in 0..out_n {
                    out[i] /= count[i];
                }
            }
            if let ReduceKind::L2 = kind {
                for v in &mut out {
                    *v = v.sqrt();
                }
            }
            if let ReduceKind::LogSum = kind {
                for v in &mut out {
                    *v = v.ln();
                }
            }
        }
        ReduceKind::Product => {
            out.fill(1.0);
            for (i, &o) in mapped.iter().enumerate() {
                out[o] *= x[i] as f64;
            }
        }
        ReduceKind::Max => {
            out.fill(f64::NEG_INFINITY);
            for (i, &o) in mapped.iter().enumerate() {
                out[o] = out[o].max(x[i] as f64);
            }
        }
        ReduceKind::Min => {
            out.fill(f64::INFINITY);
            for (i, &o) in mapped.iter().enumerate() {
                out[o] = out[o].min(x[i] as f64);
            }
        }
        ReduceKind::LogSumExp => {
            let mut emax = vec![f64::NEG_INFINITY; out_n];
            for (i, &o) in mapped.iter().enumerate() {
                emax[o] = emax[o].max(x[i] as f64);
            }
            let mut esum = vec![0.0f64; out_n];
            for (i, &o) in mapped.iter().enumerate() {
                esum[o] += (x[i] as f64 - emax[o]).exp();
            }
            for i in 0..out_n {
                out[i] = emax[i] + esum[i].ln();
            }
        }
    }
    let values: Vec<f32> = out.into_iter().map(|v| v as f32).collect();
    Tensor::from_floats(t.dtype, out_shape.to_vec(), &values)
}

#[allow(clippy::too_many_arguments)]
fn slice(
    id: u32,
    starts: &[u32],
    sizes: &[crate::operator_options::MLDimension],
    options: Option<&MLSliceOptions>,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    let t = values.get(&id)?;
    let size = elem_size(t.dtype)?;
    let rank = t.shape.len();
    let begins: Vec<usize> = starts.iter().map(|&s| s as usize).collect();
    let extents: Vec<usize> = sizes
        .iter()
        .map(|s| match s {
            crate::operator_options::MLDimension::Static(v) => Some(*v as usize),
            _ => None,
        })
        .collect::<Option<_>>()?;
    let steps: Vec<usize> = match options {
        Some(o) if !o.strides.is_empty() => o.strides.iter().map(|&s| s as usize).collect(),
        _ => vec![1; rank],
    };
    let in_strides = strides(&t.shape);
    let out_n = numel(out_shape)?;
    let out_strides = strides(out_shape);
    let mut data = vec![0u8; out_n * size];
    for i in 0..out_n {
        let mut rem = i;
        let mut src = 0usize;
        for axis in 0..rank {
            let coord = rem / out_strides[axis];
            rem %= out_strides[axis];
            src += (begins[axis] + coord * steps[axis]) * in_strides[axis];
        }
        data[i * size..(i + 1) * size].copy_from_slice(&t.data[src * size..(src + 1) * size]);
    }
    if extents
        .iter()
        .map(|&e| e as i64)
        .ne(out_shape.iter().copied())
    {
        return None;
    }
    Tensor::new(t.dtype, out_shape.to_vec(), data)
}

fn tile(
    id: u32,
    _repetitions: &[u32],
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    let t = values.get(&id)?;
    let size = elem_size(t.dtype)?;
    let rank = t.shape.len();
    let in_strides = strides(&t.shape);
    let out_n = numel(out_shape)?;
    let out_strides = strides(out_shape);
    let mut data = vec![0u8; out_n * size];
    for i in 0..out_n {
        let mut rem = i;
        let mut src = 0usize;
        for axis in 0..rank {
            let coord = rem / out_strides[axis];
            rem %= out_strides[axis];
            let dim = t.shape[axis] as usize;
            src += (coord % dim) * in_strides[axis];
        }
        data[i * size..(i + 1) * size].copy_from_slice(&t.data[src * size..(src + 1) * size]);
    }
    Tensor::new(t.dtype, out_shape.to_vec(), data)
}

fn expand(id: u32, values: &HashMap<u32, Tensor>, out_shape: &[i64]) -> Option<Tensor> {
    let t = values.get(&id)?;
    let size = elem_size(t.dtype)?;
    let in_strides = strides(&t.shape);
    let out_n = numel(out_shape)?;
    let mut data = vec![0u8; out_n * size];
    for i in 0..out_n {
        let src = broadcast_index(i, out_shape, &t.shape, &in_strides);
        data[i * size..(i + 1) * size].copy_from_slice(&t.data[src * size..(src + 1) * size]);
    }
    Tensor::new(t.dtype, out_shape.to_vec(), data)
}

fn gather(
    id: u32,
    indices_id: u32,
    batch_dimensions: Option<u32>,
    options: Option<&MLGatherOptions>,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    if batch_dimensions.unwrap_or(0) != 0 {
        return None;
    }
    let t = values.get(&id)?;
    let indices = values.get(&indices_id)?;
    let idx = indices.ints()?;
    let size = elem_size(t.dtype)?;
    let axis = options.map(|o| o.axis).unwrap_or(0) as usize;
    let dim = t.shape[axis] as usize;
    let inner: usize = t.shape[axis + 1..].iter().map(|&d| d as usize).product();
    let outer: usize = t.shape[..axis].iter().map(|&d| d as usize).product();
    let mut data = Vec::with_capacity(numel(out_shape)? * size);
    for _o in 0..outer {
        for &raw in &idx {
            let i = if raw < 0 { raw + dim as i64 } else { raw } as usize;
            let start = (_o * dim + i) * inner * size;
            data.extend_from_slice(&t.data[start..start + inner * size]);
        }
    }
    Tensor::new(t.dtype, out_shape.to_vec(), data)
}

fn pad(
    id: u32,
    beginning: &[u32],
    _ending: &[u32],
    options: Option<&MLPadOptions>,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    let t = values.get(&id)?;
    if !t.is_float() {
        return None;
    }
    let mode = options.map(|o| o.mode).unwrap_or(MLPaddingMode::Constant);
    if mode != MLPaddingMode::Constant {
        return None;
    }
    let fill = options
        .and_then(|o| o.value.as_ref())
        .and_then(json_f32)
        .unwrap_or(0.0);
    let size = elem_size(t.dtype)?;
    let rank = t.shape.len();
    let in_strides = strides(&t.shape);
    let out_strides = strides(out_shape);
    let out_n = numel(out_shape)?;
    let mut data = vec![0u8; out_n * size];
    let fill_tensor = Tensor::from_floats(t.dtype, vec![1], &[fill])?;
    for i in 0..out_n {
        let mut rem = i;
        let mut inside = true;
        let mut src = 0usize;
        for axis in 0..rank {
            let coord = rem / out_strides[axis];
            rem %= out_strides[axis];
            let begin = beginning.get(axis).copied().unwrap_or(0) as i64;
            let dim = t.shape[axis];
            let c = coord as i64 - begin;
            if c < 0 || c >= dim {
                inside = false;
                break;
            }
            src += c as usize * in_strides[axis];
        }
        if inside {
            data[i * size..(i + 1) * size].copy_from_slice(&t.data[src * size..(src + 1) * size]);
        } else {
            data[i * size..(i + 1) * size].copy_from_slice(&fill_tensor.data[..size]);
        }
    }
    Tensor::new(t.dtype, out_shape.to_vec(), data)
}

fn gemm(
    a: u32,
    b: u32,
    options: Option<&MLGemmOptions>,
    values: &HashMap<u32, Tensor>,
    out_shape: &[i64],
) -> Option<Tensor> {
    let ta = values.get(&a)?;
    let tb = values.get(&b)?;
    if !ta.is_float() || !tb.is_float() {
        return None;
    }
    let av = ta.floats()?;
    let bv = tb.floats()?;
    let (transpose_a, transpose_b) = options
        .map(|o| (o.a_transpose, o.b_transpose))
        .unwrap_or((false, false));
    let (m, k) = if transpose_a {
        (ta.shape[1] as usize, ta.shape[0] as usize)
    } else {
        (ta.shape[0] as usize, ta.shape[1] as usize)
    };
    let (k2, n) = if transpose_b {
        (tb.shape[1] as usize, tb.shape[0] as usize)
    } else {
        (tb.shape[0] as usize, tb.shape[1] as usize)
    };
    if k != k2 {
        return None;
    }
    let alpha = options.map(|o| o.alpha as f32).unwrap_or(1.0);
    let beta = options.map(|o| o.beta as f32).unwrap_or(1.0);
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                let a_idx = if transpose_a {
                    kk * m + row
                } else {
                    row * k + kk
                };
                let b_idx = if transpose_b {
                    col * k + kk
                } else {
                    kk * n + col
                };
                acc += av[a_idx] * bv[b_idx];
            }
            out[row * n + col] = alpha * acc;
        }
    }
    if let Some(c_id) = options.and_then(|o| o.c) {
        let c = values.get(&c_id)?.floats()?;
        let c_shape = &values.get(&c_id)?.shape;
        let c_strides = strides(c_shape);
        for i in 0..m * n {
            let cv = c[broadcast_index(i, out_shape, c_shape, &c_strides)];
            out[i] += beta * cv;
        }
    }
    Tensor::from_floats(ta.dtype, out_shape.to_vec(), &out)
}

#[allow(clippy::too_many_arguments)]
fn split(
    id: u32,
    splits: &[u32],
    equal_parts: Option<u32>,
    options: Option<&MLSplitOptions>,
    values: &HashMap<u32, Tensor>,
    out_ids: &[u32],
    graph: &GraphInfo,
) -> Option<(Vec<u32>, Vec<Tensor>)> {
    let t = values.get(&id)?;
    let size = elem_size(t.dtype)?;
    let axis = options.map(|o| o.axis).unwrap_or(0) as usize;
    let dim = t.shape[axis] as usize;
    let sizes: Vec<usize> = if splits.is_empty() {
        let parts = equal_parts? as usize;
        if dim % parts != 0 {
            return None;
        }
        vec![dim / parts; parts]
    } else {
        splits.iter().map(|&s| s as usize).collect()
    };
    let inner: usize = t.shape[axis + 1..].iter().map(|&d| d as usize).product();
    let outer: usize = t.shape[..axis].iter().map(|&d| d as usize).product();
    let mut tensors = Vec::with_capacity(out_ids.len());
    let mut offset = 0usize;
    for (out_id, &extent) in out_ids.iter().zip(&sizes) {
        let out_shape = shape_of(*out_id, graph)?;
        let mut data = Vec::with_capacity(outer * extent * inner * size);
        for o in 0..outer {
            let start = (o * dim + offset) * inner * size;
            data.extend_from_slice(&t.data[start..start + extent * inner * size]);
        }
        offset += extent;
        tensors.push(Tensor::new(t.dtype, out_shape, data)?);
    }
    Some((out_ids.to_vec(), tensors))
}

fn unary_f(
    id: u32,
    values: &HashMap<u32, Tensor>,
    out_shape: Vec<i64>,
    f: impl Fn(f32) -> f32,
) -> Option<Tensor> {
    let t = values.get(&id)?;
    let inputs = t.floats()?;
    let out: Vec<f32> = inputs.into_iter().map(f).collect();
    Tensor::from_floats(t.dtype, out_shape, &out)
}

fn binary_f(
    a: u32,
    b: u32,
    lookup: &impl Fn(u32, u32) -> Option<(Tensor, Tensor)>,
    out_shape: Vec<i64>,
    f: impl Fn(f32, f32) -> f32,
) -> Option<Tensor> {
    let (ta, tb) = lookup(a, b)?;
    let av = ta.floats()?;
    let bv = tb.floats()?;
    let out_n = numel(&out_shape)?;
    let a_strides = strides(&ta.shape);
    let b_strides = strides(&tb.shape);
    let mut out = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let x = av[broadcast_index(i, &out_shape, &ta.shape, &a_strides)];
        let y = bv[broadcast_index(i, &out_shape, &tb.shape, &b_strides)];
        out.push(f(x, y));
    }
    Tensor::from_floats(ta.dtype, out_shape, &out)
}

fn compare_f(
    a: u32,
    b: u32,
    lookup: &impl Fn(u32, u32) -> Option<(Tensor, Tensor)>,
    out_shape: Vec<i64>,
    f: impl Fn(f32, f32) -> bool,
) -> Option<Tensor> {
    let (ta, tb) = lookup(a, b)?;
    let av = ta.floats()?;
    let bv = tb.floats()?;
    let out_n = numel(&out_shape)?;
    let a_strides = strides(&ta.shape);
    let b_strides = strides(&tb.shape);
    let mut out = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let x = av[broadcast_index(i, &out_shape, &ta.shape, &a_strides)];
        let y = bv[broadcast_index(i, &out_shape, &tb.shape, &b_strides)];
        out.push(f(x, y) as u8);
    }
    Tensor::new(DataType::Uint8, out_shape, out)
}

fn logical(
    a: u32,
    b: u32,
    values: &HashMap<u32, Tensor>,
    out_shape: Vec<i64>,
    f: impl Fn(i64, i64) -> i64,
) -> Option<Tensor> {
    let ta = values.get(&a)?;
    let tb = values.get(&b)?;
    let av = ta.ints()?;
    let bv = tb.ints()?;
    let out_n = numel(&out_shape)?;
    let a_strides = strides(&ta.shape);
    let b_strides = strides(&tb.shape);
    let mut out = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let x = (av[broadcast_index(i, &out_shape, &ta.shape, &a_strides)] != 0) as i64;
        let y = (bv[broadcast_index(i, &out_shape, &tb.shape, &b_strides)] != 0) as i64;
        out.push(f(x, y));
    }
    Tensor::from_ints(DataType::Uint8, out_shape, &out)
}

fn cast(t: &Tensor, to: DataType, out_shape: &[i64]) -> Option<Tensor> {
    match (t.dtype, to) {
        (from, dst) if from == dst => Tensor::new(from, out_shape.to_vec(), t.data.clone()),
        (DataType::Float32 | DataType::Float16, DataType::Float32 | DataType::Float16) => {
            let values = t.floats()?;
            Tensor::from_floats(to, out_shape.to_vec(), &values)
        }
        (
            DataType::Float32 | DataType::Float16,
            DataType::Int32 | DataType::Int8 | DataType::Uint8,
        ) => {
            let values = t.floats()?;
            let mut ints = Vec::with_capacity(values.len());
            for v in values {
                if !v.is_finite() {
                    return None;
                }
                let trunc = v.trunc();
                if trunc < i32::MIN as f32 || trunc > i32::MAX as f32 {
                    return None;
                }
                ints.push(trunc as i64);
            }
            Tensor::from_ints(to, out_shape.to_vec(), &ints)
        }
        (
            DataType::Int32 | DataType::Int64 | DataType::Int8 | DataType::Uint8,
            DataType::Float32 | DataType::Float16,
        ) => {
            let ints = t.ints()?;
            let values: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
            Tensor::from_floats(to, out_shape.to_vec(), &values)
        }
        _ => {
            let ints = t.ints()?;
            Tensor::from_ints(to, out_shape.to_vec(), &ints)
        }
    }
}

fn round_even(x: f32) -> f32 {
    let floor = x.floor();
    let diff = x - floor;
    if diff > 0.5 {
        floor + 1.0
    } else if diff < 0.5 {
        floor
    } else if (floor as i64) % 2 == 0 {
        floor
    } else {
        floor + 1.0
    }
}

fn erf_f32(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 — well inside WPT tolerance.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

fn json_f32(value: &serde_json::Value) -> Option<f32> {
    value
        .as_f64()
        .map(|f| f as f32)
        .or_else(|| value.as_i64().map(|i| i as f32))
        .or_else(|| value.as_u64().map(|u| u as f32))
}

/// Folds every operation whose inputs are all constants. Returns `None` when
/// nothing folded (the caller then lowers the original graph unmodified).
pub(crate) fn fold_constant_subgraphs(graph: &GraphInfo) -> Option<GraphInfo> {
    let mut values: HashMap<u32, Tensor> = HashMap::new();
    for (&id, constant) in &graph.constant_operand_ids_to_handles {
        let descriptor = &graph.operands[id as usize].descriptor;
        let Some(shape) = descriptor.static_shape() else {
            continue;
        };
        let shape: Vec<i64> = shape.into_iter().map(i64::from).collect();
        if let Some(tensor) = Tensor::new(descriptor.data_type, shape, constant.data.clone()) {
            values.insert(id, tensor);
        }
    }
    if values.is_empty() {
        return None;
    }

    let mut folded = graph.clone();
    let operations = std::mem::take(&mut folded.operations);
    let mut kept = Vec::with_capacity(operations.len());
    let mut changed = false;
    for operation in operations {
        let foldable = operation
            .inputs()
            .iter()
            .chain(operation.option_operands().iter())
            .all(|id| values.contains_key(id));
        let evaluated = foldable
            .then(|| evaluate(&operation, &values, graph))
            .flatten();
        let Some((outputs, tensors)) = evaluated else {
            kept.push(operation);
            continue;
        };
        changed = true;
        for (out_id, tensor) in outputs.into_iter().zip(tensors) {
            folded.constant_operand_ids_to_handles.insert(
                out_id,
                ConstantData {
                    data: tensor.data.clone(),
                    label: None,
                },
            );
            if folded.operands[out_id as usize].kind != OperandKind::Output {
                folded.operands[out_id as usize].kind = OperandKind::Constant;
            }
            values.insert(out_id, tensor);
        }
    }
    if !changed {
        return None;
    }
    folded.operations = kept;

    // Drop the payload of constants nothing consumes any more.
    let mut used: HashMap<u32, usize> = HashMap::new();
    for operation in &folded.operations {
        for id in operation
            .inputs()
            .into_iter()
            .chain(operation.option_operands())
        {
            *used.entry(id).or_default() += 1;
        }
    }
    for &id in &folded.output_operands {
        *used.entry(id).or_default() += 1;
    }
    folded
        .constant_operand_ids_to_handles
        .retain(|id, _| used.get(id).copied().unwrap_or(0) > 0);
    Some(folded)
}
