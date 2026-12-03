#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {}
}

#[link(name = "c")]
unsafe extern "C" {
    fn exit(code: i32) -> !;
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> i32 {
    unsafe { exit(42) }
}
