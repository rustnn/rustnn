//! The `MLTensor` table of a context, shared by backends.
//!
//! Each tensor is a buffer indexed by `MLTensor::id`. The buffer type is the backend's:
//! `Vec<u8>` for backends that copy tensor data into and out of their runtime on every
//! dispatch ([`HostTensors`]), or device memory for backends that bind it in place. A buffer
//! can be longer than the tensor's current shape needs (`rustnn_set_tensor_capacity`), so
//! readers take the logical prefix given by the descriptor.

use crate::error::{Error, Result};
use crate::mlcontext::{MLTensor, MLTensorDescriptor};

type BufferError = Box<dyn std::error::Error + Send + Sync>;

/// Storage of one tensor.
pub(crate) trait TensorBuffer: Sized {
    /// A buffer of `bytes` zero bytes.
    fn zeroed(bytes: usize) -> std::result::Result<Self, BufferError>;
    /// Size in bytes.
    fn len(&self) -> usize;
    /// Extends the buffer to `bytes` bytes, keeping its contents and zeroing the rest.
    fn grow(&mut self, bytes: usize) -> std::result::Result<(), BufferError>;
    /// Fills `out` from the front of the buffer. `out` is no longer than the buffer.
    fn read(&self, out: &mut [u8]) -> std::result::Result<(), BufferError>;
    /// Copies `data` to the front of the buffer. `data` is no longer than the buffer.
    fn write(&mut self, data: &[u8]) -> std::result::Result<(), BufferError>;
}

impl TensorBuffer for Vec<u8> {
    fn zeroed(bytes: usize) -> std::result::Result<Self, BufferError> {
        Ok(vec![0u8; bytes])
    }

    fn len(&self) -> usize {
        self.len()
    }

    fn grow(&mut self, bytes: usize) -> std::result::Result<(), BufferError> {
        self.resize(bytes, 0u8);
        Ok(())
    }

    fn read(&self, out: &mut [u8]) -> std::result::Result<(), BufferError> {
        out.copy_from_slice(&self[..out.len()]);
        Ok(())
    }

    fn write(&mut self, data: &[u8]) -> std::result::Result<(), BufferError> {
        self[..data.len()].copy_from_slice(data);
        Ok(())
    }
}

/// Tensors in host memory.
pub(crate) type HostTensors = Tensors<Vec<u8>>;

/// Bytes the shape and data type of `descriptor` occupy, rounding 4-bit types up.
pub(crate) fn tensor_byte_len(descriptor: &MLTensorDescriptor) -> Result<usize> {
    shape_byte_len(descriptor, descriptor.shape())
}

fn shape_byte_len(descriptor: &MLTensorDescriptor, shape: &[u64]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
        .and_then(|n| n.checked_mul(descriptor.data_type().rustnn_element_size_bits()))
        .and_then(|bits| bits.checked_add(7))
        .map(|bits| bits / 8)
        .ok_or_else(|| Error::GraphDispatchError {
            source: "tensor byte length overflow".into(),
        })
}

/// The tensors of one context.
#[derive(Debug)]
pub(crate) struct Tensors<B> {
    buffers: Vec<B>,
}

impl<B> Default for Tensors<B> {
    fn default() -> Self {
        Self {
            buffers: Vec::new(),
        }
    }
}

impl<B: TensorBuffer> Tensors<B> {
    pub(crate) fn len(&self) -> usize {
        self.buffers.len()
    }

    /// The whole buffer of `tensor`, which may be longer than its logical size.
    pub(crate) fn buffer(&self, tensor: &MLTensor) -> &B {
        &self.buffers[tensor.id]
    }

    pub(crate) fn buffer_mut(&mut self, tensor: &MLTensor) -> &mut B {
        &mut self.buffers[tensor.id]
    }

    /// A zeroed tensor. Zero-element tensors still get one byte, so every tensor has an
    /// address.
    pub(crate) fn create(&mut self, descriptor: &MLTensorDescriptor) -> Result<MLTensor> {
        let bytes = tensor_byte_len(descriptor)?;
        let buffer = B::zeroed(bytes.max(1)).map_err(|source| Error::TensorCreationError {
            source,
            descriptor: descriptor.clone(),
        })?;
        self.buffers.push(buffer);
        Ok(MLTensor {
            id: self.buffers.len() - 1,
            constant: false,
            descriptor: descriptor.clone(),
        })
    }

    pub(crate) fn create_constant(
        &mut self,
        descriptor: &MLTensorDescriptor,
        data: &[u8],
    ) -> Result<MLTensor> {
        let mut tensor = self.create(descriptor)?;
        tensor.constant = true;
        self.write(&tensor, data)
            .map_err(|e| Error::TensorCreationError {
                source: e.into(),
                descriptor: descriptor.clone(),
            })?;
        Ok(tensor)
    }

    /// Copies the logical bytes of `tensor` into the front of `array`.
    pub(crate) fn read(&self, tensor: &MLTensor, array: &mut [u8]) -> Result<()> {
        let logical = tensor_byte_len(tensor.descriptor())?;
        let error = |source: BufferError| Error::TensorReadError {
            source,
            tensor: tensor.clone(),
        };
        if array.len() < logical {
            return Err(error(
                format!(
                    "buffer too small: need {logical} logical bytes, got {}",
                    array.len()
                )
                .into(),
            ));
        }
        let buffer = self.buffer(tensor);
        if buffer.len() < logical {
            return Err(error(
                format!("tensor storage shorter than logical size ({logical} bytes)").into(),
            ));
        }
        buffer.read(&mut array[..logical]).map_err(error)
    }

    /// Copies `array` to the front of the buffer of `tensor`.
    pub(crate) fn write(&mut self, tensor: &MLTensor, array: &[u8]) -> Result<()> {
        let error = |source: BufferError| Error::TensorWriteError {
            source,
            tensor: tensor.clone(),
        };
        let buffer = self.buffer_mut(tensor);
        if array.len() > buffer.len() {
            return Err(error(
                format!(
                    "write exceeds tensor storage: {} bytes > {}",
                    array.len(),
                    buffer.len()
                )
                .into(),
            ));
        }
        buffer.write(array).map_err(error)
    }

    /// Gives `tensor` a new shape, growing its buffer when the shape needs more bytes.
    pub(crate) fn resize(&mut self, tensor: &mut MLTensor, new_shape: &[u64]) -> Result<()> {
        let mut descriptor = tensor.descriptor().clone();
        descriptor.set_shape(new_shape.to_vec());
        let bytes = tensor_byte_len(&descriptor)?;
        let buffer = self.buffer_mut(tensor);
        if bytes > buffer.len() {
            buffer
                .grow(bytes)
                .map_err(|source| Error::GraphDispatchError { source })?;
        }
        tensor.descriptor = descriptor;
        Ok(())
    }

    /// Replaces the buffer of `tensor` with a zeroed one that fits `max_shape`. The
    /// descriptor keeps its shape.
    pub(crate) fn set_capacity(&mut self, tensor: &MLTensor, max_shape: &[u64]) -> Result<()> {
        let bytes = shape_byte_len(tensor.descriptor(), max_shape)?;
        *self.buffer_mut(tensor) =
            B::zeroed(bytes.max(1)).map_err(|source| Error::GraphDispatchError { source })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator_enums::MLOperandDataType;

    fn descriptor(data_type: MLOperandDataType, shape: &[u64]) -> MLTensorDescriptor {
        MLTensorDescriptor::new(data_type, shape.to_vec())
    }

    #[test]
    fn byte_lengths_round_four_bit_types_up_and_reject_overflow() {
        let len = |t, shape: &[u64]| tensor_byte_len(&descriptor(t, shape));
        assert_eq!(len(MLOperandDataType::Float32, &[2, 3]).unwrap(), 24);
        assert_eq!(len(MLOperandDataType::Float16, &[]).unwrap(), 2);
        assert_eq!(len(MLOperandDataType::Int4, &[3]).unwrap(), 2);
        assert_eq!(len(MLOperandDataType::Float32, &[0, 4]).unwrap(), 0);
        assert!(len(MLOperandDataType::Float32, &[u64::MAX, 2]).is_err());
    }

    #[test]
    fn a_tensor_reads_back_its_logical_bytes() {
        let mut tensors = HostTensors::default();
        let tensor = tensors
            .create(&descriptor(MLOperandDataType::Uint8, &[4]))
            .unwrap();
        tensors.write(&tensor, &[1, 2, 3, 4]).unwrap();
        let mut read = [0u8; 6];
        tensors.read(&tensor, &mut read).unwrap();
        assert_eq!(read, [1, 2, 3, 4, 0, 0]);
        assert!(tensors.read(&tensor, &mut [0u8; 3]).is_err());
        assert!(tensors.write(&tensor, &[0u8; 5]).is_err());

        let constant = tensors
            .create_constant(&descriptor(MLOperandDataType::Uint8, &[2]), &[7, 8])
            .unwrap();
        assert!(constant.constant);
        assert_eq!(tensors.buffer(&constant).as_slice(), [7, 8]);
        assert_eq!(tensors.len(), 2);
    }

    #[test]
    fn capacity_and_resize_keep_the_logical_size_separate_from_the_storage() {
        let mut tensors = HostTensors::default();
        let mut tensor = tensors
            .create(&descriptor(MLOperandDataType::Float32, &[1, 0]))
            .unwrap();
        assert_eq!(tensors.buffer(&tensor).len(), 1);

        tensors.set_capacity(&tensor, &[1, 8]).unwrap();
        assert_eq!(tensors.buffer(&tensor).len(), 32);
        assert_eq!(tensor.shape(), [1, 0]);

        tensors.resize(&mut tensor, &[1, 2]).unwrap();
        assert_eq!(tensor.shape(), [1, 2]);
        assert_eq!(tensors.buffer(&tensor).len(), 32);
        tensors.resize(&mut tensor, &[1, 16]).unwrap();
        assert_eq!(tensors.buffer(&tensor).len(), 64);
    }
}
