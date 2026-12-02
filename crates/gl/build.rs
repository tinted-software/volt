fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        // Bind internal references to this vendor library's own EGL/GL symbols
        // so LD_PRELOAD layers (such as MangoHud) cannot interpose them and
        // cause infinite recursion through glvnd's vendor_get_proc_address.
        println!("cargo::rustc-cdylib-link-arg=-Wl,-Bsymbolic");
    }
}
