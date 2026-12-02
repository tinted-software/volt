fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // Bind internal references to this ICD's own `vk*` definitions so the
        // Khronos Vulkan loader (`libvulkan.so.1`) cannot interpose them and
        // cause infinite recursion in `vk_icdGetInstanceProcAddr`.
        println!("cargo::rustc-cdylib-link-arg=-Wl,-Bsymbolic");
    }
}
