//! Axis validation shared by graph recording and shape inference.

use crate::error::GraphError;
use crate::graph::GraphInfo;
use crate::operators::Operation;

pub(crate) fn check_axis(axis: u32, rank: usize) -> Result<(), GraphError> {
    if axis as usize >= rank {
        return Err(GraphError::AxisOutOfBounds { axis, rank });
    }
    Ok(())
}

pub(crate) fn check_axes(axes: &[u32], rank: usize) -> Result<(), GraphError> {
    for (index, &axis) in axes.iter().enumerate() {
        check_axis(axis, rank)?;
        if axes[..index].contains(&axis) {
            return Err(GraphError::DuplicateAxis { axis });
        }
    }
    Ok(())
}

/// Validates axis rules that the operation's shape inference does not fully enforce.
///
/// Input operand IDs must have been validated before calling this function.
pub(crate) fn validate_operation_axes(
    operation: &Operation,
    graph: &GraphInfo,
) -> Result<(), GraphError> {
    let rank = |input: u32| graph.operands[input as usize].descriptor.shape.len();
    match operation {
        Operation::Softmax { input, axis, .. } | Operation::CumulativeSum { input, axis, .. } => {
            check_axis(*axis, rank(*input))
        }
        Operation::BatchNormalization { input, options, .. } => {
            check_axis(options.as_ref().map_or(1, |o| o.axis), rank(*input))
        }
        Operation::GatherElements { input, options, .. } => {
            check_axis(options.as_ref().map_or(0, |o| o.axis), rank(*input))
        }
        Operation::ScatterElements { input, options, .. } => {
            check_axis(options.as_ref().map_or(0, |o| o.axis), rank(*input))
        }
        Operation::Concat { inputs, axis, .. } => {
            let Some(&first) = inputs.first() else {
                return Err(GraphError::ShapeInferenceFailed {
                    reason: "Concat requires at least one input".into(),
                });
            };
            // Preserve rustnn's scalar concatenation extension (axis 0).
            let scalar_concat = inputs.iter().all(|&input| rank(input) == 0);
            check_axis(*axis, if scalar_concat { 1 } else { rank(first) })
        }
        Operation::LayerNormalization { input, options, .. } => check_axes(
            options
                .as_ref()
                .and_then(|o| o.axes.as_deref())
                .unwrap_or(&[]),
            rank(*input),
        ),
        Operation::Reverse { input, options, .. } => check_axes(
            options
                .as_ref()
                .and_then(|o| o.axes.as_deref())
                .unwrap_or(&[]),
            rank(*input),
        ),
        Operation::Squeeze { input, options, .. } => check_axes(
            options.as_ref().map_or(&[], |o| o.axes.as_slice()),
            rank(*input),
        ),
        Operation::Resample2d { input, options, .. } => {
            let axes = options.as_ref().map_or(&[][..], |o| o.axes.as_slice());
            // Empty is the existing API's sentinel for the default spatial axes.
            if axes.is_empty() {
                return Ok(());
            }
            if axes.len() != 2 {
                return Err(GraphError::ShapeInferenceFailed {
                    reason: "Resample2d axes must have length 2".into(),
                });
            }
            check_axes(axes, rank(*input))
        }
        _ => Ok(()),
    }
}
