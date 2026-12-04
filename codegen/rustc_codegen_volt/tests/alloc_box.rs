#![no_std]
#![no_main]
#![feature(alloc_error_handler)]
extern crate alloc;
use core::alloc::{GlobalAlloc, Layout};
use core::panic::PanicInfo;
#[panic_handler] fn panic(_: &PanicInfo) -> ! { loop {} }
#[alloc_error_handler] fn oom(_: Layout) -> ! { loop {} }
struct LibcAlloc;
unsafe impl GlobalAlloc for LibcAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 { unsafe { malloc(layout.size()) } }
    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) { unsafe { free(ptr) } }
}
#[global_allocator] static ALLOC: LibcAlloc = LibcAlloc;
#[link(name = "c")] unsafe extern "C" { fn malloc(size: usize) -> *mut u8; fn free(ptr: *mut u8); fn exit(code: i32) -> !; }
#[unsafe(no_mangle)] pub extern "C" fn rust_eh_personality() {}
#[unsafe(no_mangle)] pub extern "C" fn main() -> i32 {
    let b = alloc::boxed::Box::new(7u32);
    unsafe { exit(*b as i32) }
}
