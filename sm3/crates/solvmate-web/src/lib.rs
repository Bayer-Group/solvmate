//! Zero-dependency WebAssembly C-ABI bridge for Solvmate 3.0.
//!
//! Instead of pulling in `wasm-bindgen` / `web-sys` / `serde` (dozens of crates
//! and compile-time proc-macros), this crate exports a minimal, auditable C-ABI
//! over raw WASM linear memory consumed by `sm3/web/app.js`.

use std::alloc::{alloc, dealloc, Layout};

/// Returns a pointer to the static UTF-8 version string in WASM linear memory.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_version_ptr() -> *const u8 {
    solvmate_chem::version().as_ptr()
}

/// Returns the byte length of the static UTF-8 version string.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_version_len() -> usize {
    solvmate_chem::version().len()
}

/// Allocates `len` bytes in WASM linear memory for JS -> Rust data transfer.
///
/// Returns null if `len == 0` or allocation fails.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn solvmate_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(len, 1) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `layout` has non-zero size and valid alignment (1).
    unsafe { alloc(layout) }
}

/// Frees a buffer previously allocated by [`solvmate_alloc`].
///
/// # Safety
///
/// `ptr` must either be null or be the exact pointer returned by [`solvmate_alloc`]
/// with the same `len`, and must not have been freed already.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn solvmate_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 1) {
        // SAFETY: Caller guarantees `(ptr, len)` came from `solvmate_alloc` and is still live.
        unsafe { dealloc(ptr, layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_abi_matches_chem_crate() {
        assert_eq!(solvmate_version_len(), solvmate_chem::version().len());
        assert!(!solvmate_version_ptr().is_null());
    }
}
