//! Objective-C runtime access for the CoreML executor.
//!
//! On Apple targets this re-exports [`objc2`] and [`block2`]. `objc2` sends every message
//! through `objc_msgSend` on macOS, iOS, tvOS, watchOS (`arm64_32` included) and visionOS,
//! and with its `catch-all` feature turns an Objective-C exception raised inside
//! `msg_send!` into a Rust panic that names the exception instead of unwinding across the
//! FFI boundary. `objc2` does not build for other targets, so there the same names are
//! stand-ins that type-check the executor: the CoreML backend is never selected outside
//! Apple targets, and the native shims there fail before any message would be sent.

#[cfg(target_vendor = "apple")]
pub(crate) use block2::RcBlock;
#[cfg(target_vendor = "apple")]
pub(crate) use objc2::rc::autoreleasepool;
#[cfg(target_vendor = "apple")]
pub(crate) use objc2::runtime::{AnyClass, AnyObject, Bool};
#[cfg(target_vendor = "apple")]
pub(crate) use objc2::{class, msg_send, sel};

#[cfg(not(target_vendor = "apple"))]
pub(crate) use stand_in::*;

#[cfg(not(target_vendor = "apple"))]
#[allow(dead_code)]
mod stand_in {
    use std::ffi::CStr;
    use std::marker::PhantomData;

    /// An Objective-C object; never instantiated outside Apple targets.
    pub(crate) struct AnyObject {
        _opaque: [u8; 0],
    }

    /// An Objective-C class; no class exists outside Apple targets.
    pub(crate) struct AnyClass {
        _opaque: [u8; 0],
    }

    impl AnyClass {
        pub(crate) fn get(_name: &CStr) -> Option<&'static AnyClass> {
            None
        }
    }

    /// Objective-C `BOOL`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Bool(bool);

    impl Bool {
        pub(crate) const NO: Bool = Bool(false);
        pub(crate) const YES: Bool = Bool(true);

        pub(crate) fn as_bool(self) -> bool {
            self.0
        }
    }

    /// Marker passed to an autorelease pool's closure.
    pub(crate) struct AutoreleasePool<'pool>(PhantomData<&'pool ()>);

    pub(crate) fn autoreleasepool<T>(f: impl for<'pool> FnOnce(AutoreleasePool<'pool>) -> T) -> T {
        f(AutoreleasePool(PhantomData))
    }

    /// A block; holds its closure so captures are dropped as they would be natively.
    pub(crate) struct RcBlock<F>(F);

    impl<F> RcBlock<F> {
        pub(crate) fn new(closure: F) -> Self {
            RcBlock(closure)
        }
    }

    impl<F> std::ops::Deref for RcBlock<F> {
        type Target = F;

        fn deref(&self) -> &F {
            &self.0
        }
    }

    macro_rules! msg_send {
        ($($tokens:tt)*) => {
            unreachable!("Objective-C messages are sent only on Apple targets")
        };
    }
    macro_rules! class {
        ($name:ident) => {
            unreachable!("Objective-C classes exist only on Apple targets")
        };
    }
    macro_rules! sel {
        ($($tokens:tt)*) => {
            unreachable!("Objective-C selectors exist only on Apple targets")
        };
    }
    pub(crate) use {class, msg_send, sel};
}
