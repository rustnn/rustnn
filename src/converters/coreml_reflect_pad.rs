/*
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

//! Moves reflection padding of the last axis off a size-1 second-to-last axis.
//!
//! On Intel Macs (macOS 15.7.9, i7-8559U) Core ML's CPU padding kernel
//! (`Espresso::general_padding_kernel_cpu`) dies with SIGFPE, an integer divide by zero,
//! when a `reflect` pad pads the last axis and the axis before it has size 1: `[8]`,
//! `[1, 8]`, `[1, 1, 1, 8]`, float16 and float32 alike. `replicate` padding, or a size
//! above 1 on that axis, runs. The same programs run on Apple Silicon.
//!
//! A reflection pad never pads a size-1 axis, so the second-to-last axis of such a pad is
//! unpadded. This prepass rewrites the pad in place as
//! `reshape([.., 1, W] -> [.., W, 1])`, a pad of the second-to-last axis, and
//! `reshape` back to the original output, which keeps its operand index and name. A rank-1
//! input `[W]` becomes `[W, 1]`. Reshapes are free views, so the rewrite runs on every
//! platform. Pads with dynamic shapes are left alone.

use crate::graph::{Dimension, GraphInfo, Operand, OperandDescriptor, OperandKind};
use crate::operator_enums::MLPaddingMode;
use crate::operator_options::MLDimension;
use crate::operators::Operation;

/// The input shape, padding and output of a pad this prepass rewrites, or `None`.
fn candidate(graph: &GraphInfo, operation: &Operation) -> Option<Vec<u32>> {
    let Operation::Pad {
        input,
        beginning_padding,
        ending_padding,
        options,
        ..
    } = operation
    else {
        return None;
    };
    if options.as_ref().map(|o| o.mode) != Some(MLPaddingMode::Reflection) {
        return None;
    }
    let shape = graph.operand(*input)?.descriptor.static_shape()?;
    let rank = shape.len();
    let last_padded = beginning_padding.last().copied().unwrap_or(0) > 0
        || ending_padding.last().copied().unwrap_or(0) > 0;
    let unit_before_last = rank == 1 || (rank >= 2 && shape[rank - 2] == 1);
    (last_padded && unit_before_last && operation.output_operand().is_some()).then_some(shape)
}

/// Whether `graph` has a reflection pad [`rewrite_reflect_pads`] changes, so a borrowed
/// graph is cloned only when it does.
pub(crate) fn needs_rewrite(graph: &GraphInfo) -> bool {
    graph
        .operations
        .iter()
        .any(|operation| candidate(graph, operation).is_some())
}

/// Rewrites every affected reflection pad of `graph` in place; constants are not copied.
pub(crate) fn rewrite_reflect_pads(graph: &mut GraphInfo) {
    let original = std::mem::take(&mut graph.operations);
    let mut operations = Vec::with_capacity(original.len() + 2);
    for operation in original {
        let Some(shape) = candidate(graph, &operation) else {
            operations.push(operation);
            continue;
        };
        let Operation::Pad {
            input,
            beginning_padding,
            ending_padding,
            options,
            outputs,
        } = operation
        else {
            unreachable!("candidate only accepts pad");
        };
        let input = &input;
        let output = outputs[0];
        let data_type = graph.operands[*input as usize].descriptor.data_type;
        let width = *shape.last().unwrap();
        let (begin, end) = (
            *beginning_padding.last().unwrap(),
            *ending_padding.last().unwrap(),
        );

        // [.., 1, W] -> [.., W, 1]; [W] -> [W, 1].
        let mut moved_shape = shape.clone();
        if shape.len() == 1 {
            moved_shape.push(1);
        } else {
            let rank = shape.len();
            moved_shape[rank - 2] = width;
            moved_shape[rank - 1] = 1;
        }
        let mut moved_begin = beginning_padding.clone();
        let mut moved_end = ending_padding.clone();
        if shape.len() == 1 {
            moved_begin = vec![begin, 0];
            moved_end = vec![end, 0];
        } else {
            let rank = shape.len();
            moved_begin[rank - 2] = begin;
            moved_begin[rank - 1] = 0;
            moved_end[rank - 2] = end;
            moved_end[rank - 1] = 0;
        }
        let padded_shape: Vec<u32> = moved_shape
            .iter()
            .zip(moved_begin.iter().zip(&moved_end))
            .map(|(size, (b, e))| size + b + e)
            .collect();

        let base = graph.operands[output as usize]
            .name
            .clone()
            .unwrap_or_else(|| format!("operand_{output}"));
        let output_shape = graph.operands[output as usize]
            .descriptor
            .static_shape()
            .expect("a static pad input has a static output");
        let mut add = |shape: &[u32], suffix: &str| -> u32 {
            graph.operands.push(Operand {
                kind: OperandKind::Intermediate,
                descriptor: OperandDescriptor {
                    data_type,
                    shape: shape.iter().map(|&d| Dimension::Static(d)).collect(),
                    pending_permutation: vec![],
                },
                name: Some(format!("{base}_{suffix}")),
            });
            (graph.operands.len() - 1) as u32
        };
        let moved = add(&moved_shape, "reflect_in");
        let padded = add(&padded_shape, "reflect_out");

        operations.push(Operation::Reshape {
            input: *input,
            new_shape: moved_shape
                .iter()
                .map(|&d| MLDimension::Static(d))
                .collect(),
            options: None,
            outputs: vec![moved],
        });
        operations.push(Operation::Pad {
            input: moved,
            beginning_padding: moved_begin,
            ending_padding: moved_end,
            options,
            outputs: vec![padded],
        });
        operations.push(Operation::Reshape {
            input: padded,
            new_shape: output_shape
                .iter()
                .map(|&d| MLDimension::Static(d))
                .collect(),
            options: None,
            outputs: vec![output],
        });
    }
    graph.operations = operations;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::DataType;
    use crate::operator_options::MLPadOptions;

    fn pad_graph(shape: &[u32], begin: &[u32], end: &[u32], mode: MLPaddingMode) -> GraphInfo {
        let out: Vec<u32> = shape
            .iter()
            .zip(begin.iter().zip(end))
            .map(|(s, (b, e))| s + b + e)
            .collect();
        let operand = |kind, shape: &[u32], name: &str| Operand {
            kind,
            descriptor: OperandDescriptor {
                data_type: DataType::Float16,
                shape: shape.iter().map(|&d| Dimension::Static(d)).collect(),
                pending_permutation: vec![],
            },
            name: Some(name.to_string()),
        };
        GraphInfo {
            operands: vec![
                operand(OperandKind::Input, shape, "x"),
                operand(OperandKind::Output, &out, "y"),
            ],
            input_operands: vec![0],
            output_operands: vec![1],
            operations: vec![Operation::Pad {
                input: 0,
                beginning_padding: begin.to_vec(),
                ending_padding: end.to_vec(),
                options: Some(MLPadOptions {
                    mode,
                    ..Default::default()
                }),
                outputs: vec![1],
            }],
            ..Default::default()
        }
    }

    fn shape_of(graph: &GraphInfo, id: u32) -> Vec<u32> {
        graph.operands[id as usize]
            .descriptor
            .static_shape()
            .unwrap()
    }

    #[test]
    fn rank_one_reflection_pad_moves_to_a_column() {
        let graph = pad_graph(&[8], &[1], &[2], MLPaddingMode::Reflection);
        assert!(needs_rewrite(&graph));
        let mut rewritten = graph.clone();
        rewrite_reflect_pads(&mut rewritten);
        let [
            Operation::Reshape { outputs: moved, .. },
            Operation::Pad {
                input,
                beginning_padding,
                ending_padding,
                outputs: padded,
                ..
            },
            Operation::Reshape { outputs, .. },
        ] = rewritten.operations.as_slice()
        else {
            panic!("expected reshape, pad, reshape: {:?}", rewritten.operations);
        };
        assert_eq!(shape_of(&rewritten, moved[0]), [8, 1]);
        assert_eq!(*input, moved[0]);
        assert_eq!(beginning_padding, &[1, 0]);
        assert_eq!(ending_padding, &[2, 0]);
        assert_eq!(shape_of(&rewritten, padded[0]), [11, 1]);
        assert_eq!(outputs, &[1]);
    }

    #[test]
    fn unit_second_to_last_axis_swaps_with_the_last() {
        let graph = pad_graph(
            &[2, 1, 6],
            &[1, 0, 2],
            &[0, 0, 3],
            MLPaddingMode::Reflection,
        );
        assert!(needs_rewrite(&graph));
        let mut rewritten = graph.clone();
        rewrite_reflect_pads(&mut rewritten);
        let Operation::Pad {
            beginning_padding,
            ending_padding,
            outputs,
            ..
        } = &rewritten.operations[1]
        else {
            panic!("expected pad");
        };
        assert_eq!(beginning_padding, &[1, 2, 0]);
        assert_eq!(ending_padding, &[0, 3, 0]);
        assert_eq!(shape_of(&rewritten, outputs[0]), [3, 11, 1]);
        let Operation::Reshape { new_shape, .. } = &rewritten.operations[2] else {
            panic!("expected reshape");
        };
        assert_eq!(new_shape.len(), 3);
    }

    #[test]
    fn other_pads_are_left_alone() {
        for graph in [
            pad_graph(&[8], &[1], &[1], MLPaddingMode::Edge),
            pad_graph(&[1, 8], &[0, 1], &[0, 1], MLPaddingMode::Constant),
            pad_graph(&[2, 8], &[0, 1], &[0, 1], MLPaddingMode::Reflection),
            pad_graph(&[8, 1], &[1, 0], &[1, 0], MLPaddingMode::Reflection),
        ] {
            assert!(!needs_rewrite(&graph));
        }
    }
}
