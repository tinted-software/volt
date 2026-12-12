KVER ?= $(shell uname -r)
KDIR ?= /lib/modules/$(KVER)/build
PWD := $(shell pwd)
WORKSPACE_ROOT := $(abspath $(PWD)/../../../../..)
RUSTC ?= rustc
RUST_SYSROOT := $(shell $(RUSTC) --print sysroot)
RUST_CORE_SRC := $(RUST_SYSROOT)/lib/rustlib/src/rust/library/core/src/lib.rs
RUST_TARGET := x86_64-unknown-none
RUST_OUT := $(PWD)/.rust-build

# Matches Linux x86_64 kernel ABI + security mitigations (IBT/ENDBR, Retpoline, Rethunk).
RUSTFLAGS_KERNEL := \
	--edition 2024 \
	--target $(RUST_TARGET) \
	-C opt-level=2 \
	-C panic=abort \
	-C relocation-model=static \
	-C code-model=kernel \
	-C force-frame-pointers=yes \
	-C embed-bitcode=no \
	-Z plt=yes \
	-Z retpoline \
	-Z retpoline-external-thunk \
	-Z cf-protection=branch \
	-Z function-return=thunk-extern

RUSTFLAGS_COMMON := \
	$(RUSTFLAGS_KERNEL) \
	-L dependency=$(RUST_OUT) \
	--extern compiler_builtins=$(RUST_OUT)/libcompiler_builtins.rlib

.PHONY: all rust modules clean

all: modules

$(RUST_OUT):
	mkdir -p $(RUST_OUT)

$(RUST_OUT)/libcore.rlib: $(RUST_CORE_SRC) | $(RUST_OUT)
	$(RUSTC) $(RUSTFLAGS_KERNEL) --crate-name core --crate-type rlib \
		--cap-lints allow \
		-o $@ $<

$(RUST_OUT)/libcompiler_builtins.rlib: $(PWD)/compiler_builtins.rs | $(RUST_OUT)
	$(RUSTC) $(RUSTFLAGS_KERNEL) --crate-name compiler_builtins --crate-type rlib \
		-o $@ $<

$(RUST_OUT)/libvolt_core.rlib: $(WORKSPACE_ROOT)/crates/core/volt-core/src/lib.rs $(wildcard $(WORKSPACE_ROOT)/crates/core/volt-core/src/*.rs) $(RUST_OUT)/libcore.rlib $(RUST_OUT)/libcompiler_builtins.rlib
	$(RUSTC) $(RUSTFLAGS_COMMON) --crate-name volt_core --crate-type rlib \
		--extern core=$(RUST_OUT)/libcore.rlib -o $@ $<

$(RUST_OUT)/libvolt_hal.rlib: $(WORKSPACE_ROOT)/crates/core/volt-hal/src/lib.rs $(wildcard $(WORKSPACE_ROOT)/crates/core/volt-hal/src/*.rs) $(RUST_OUT)/libvolt_core.rlib
	$(RUSTC) $(RUSTFLAGS_COMMON) --crate-name volt_hal --crate-type rlib \
		--extern core=$(RUST_OUT)/libcore.rlib \
		--extern volt_core=$(RUST_OUT)/libvolt_core.rlib -o $@ $<

$(RUST_OUT)/libvolt_gpu.rlib: $(WORKSPACE_ROOT)/crates/gpu/volt-gpu/src/lib.rs $(wildcard $(WORKSPACE_ROOT)/crates/gpu/volt-gpu/src/*.rs) $(RUST_OUT)/libvolt_hal.rlib
	$(RUSTC) $(RUSTFLAGS_COMMON) --crate-name volt_gpu --crate-type rlib \
		--extern core=$(RUST_OUT)/libcore.rlib \
		--extern volt_core=$(RUST_OUT)/libvolt_core.rlib \
		--extern volt_hal=$(RUST_OUT)/libvolt_hal.rlib -o $@ $<

$(RUST_OUT)/libvolt_nv_hw.rlib: $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-hw/src/lib.rs $(wildcard $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-hw/src/*.rs) $(RUST_OUT)/libvolt_core.rlib
	$(RUSTC) $(RUSTFLAGS_COMMON) --crate-name volt_nv_hw --crate-type rlib \
		--extern core=$(RUST_OUT)/libcore.rlib \
		--extern volt_core=$(RUST_OUT)/libvolt_core.rlib -o $@ $<

$(RUST_OUT)/libvolt_nv_gsp.rlib: $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-gsp/src/lib.rs $(wildcard $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-gsp/src/*.rs) $(RUST_OUT)/libvolt_hal.rlib $(RUST_OUT)/libvolt_nv_hw.rlib
	$(RUSTC) $(RUSTFLAGS_COMMON) --crate-name volt_nv_gsp --crate-type rlib \
		--extern core=$(RUST_OUT)/libcore.rlib \
		--extern volt_core=$(RUST_OUT)/libvolt_core.rlib \
		--extern volt_hal=$(RUST_OUT)/libvolt_hal.rlib \
		--extern volt_nv_hw=$(RUST_OUT)/libvolt_nv_hw.rlib -o $@ $<

$(RUST_OUT)/libvolt_nv_kmd.rlib: $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-kmd/src/lib.rs $(wildcard $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-kmd/src/*.rs) $(RUST_OUT)/libvolt_gpu.rlib $(RUST_OUT)/libvolt_nv_gsp.rlib
	$(RUSTC) $(RUSTFLAGS_COMMON) --crate-name volt_nv_kmd --crate-type rlib \
		--extern core=$(RUST_OUT)/libcore.rlib \
		--extern volt_core=$(RUST_OUT)/libvolt_core.rlib \
		--extern volt_hal=$(RUST_OUT)/libvolt_hal.rlib \
		--extern volt_gpu=$(RUST_OUT)/libvolt_gpu.rlib \
		--extern volt_nv_hw=$(RUST_OUT)/libvolt_nv_hw.rlib \
		--extern volt_nv_gsp=$(RUST_OUT)/libvolt_nv_gsp.rlib -o $@ $<

$(PWD)/volt_nv_rust.o_shipped: $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-linux/src/lib.rs $(wildcard $(WORKSPACE_ROOT)/crates/gpu/nvidia/volt-nv-linux/src/*.rs) $(RUST_OUT)/libvolt_nv_kmd.rlib
	$(RUSTC) $(RUSTFLAGS_COMMON) --crate-name volt_nv_linux --crate-type staticlib \
		--cfg 'feature="kbuild"' \
		--extern core=$(RUST_OUT)/libcore.rlib \
		--extern volt_core=$(RUST_OUT)/libvolt_core.rlib \
		--extern volt_hal=$(RUST_OUT)/libvolt_hal.rlib \
		--extern volt_gpu=$(RUST_OUT)/libvolt_gpu.rlib \
		--extern volt_nv_hw=$(RUST_OUT)/libvolt_nv_hw.rlib \
		--extern volt_nv_gsp=$(RUST_OUT)/libvolt_nv_gsp.rlib \
		--extern volt_nv_kmd=$(RUST_OUT)/libvolt_nv_kmd.rlib \
		-o $(RUST_OUT)/libvolt_nv_linux.a $<
	ld -r --gc-sections -u volt_nv_linux_probe -u volt_nv_linux_parse_fw_layout -u volt_nv_linux_build_radix3_sg -u volt_nv_linux_boot_fmc -u volt_nv_linux_fsp_cot_boot -u volt_nv_linux_prep_gsp_init -u volt_nv_linux_poll_gsp_init -u volt_nv_linux_gsp_suspend -u volt_nv_linux_probe_rm_controls -u volt_nv_linux_query_telemetry -u volt_nv_linux_init_mmu_bar1 -u volt_nv_linux_fini_mmu_bar1 -u volt_nv_linux_vram_rd32 -u volt_nv_linux_vram_wr32 -u volt_nv_linux_ce_dma_selftest -u volt_nv_linux_vram_pool_alloc -u volt_nv_linux_vram_pool_free -u volt_nv_linux_ce_copy -u volt_nv_linux_vm_create -u volt_nv_linux_vm_destroy -u volt_nv_linux_vm_bind -u volt_nv_linux_channel_create -u volt_nv_linux_channel_destroy -u volt_nv_linux_channel_submit -u volt_nv_linux_channel_wait $(RUST_OUT)/libvolt_nv_linux.a -o $@

rust: $(PWD)/volt_nv_rust.o_shipped

modules: rust
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean
	rm -rf $(RUST_OUT) $(PWD)/volt_nv_rust.o_shipped $(PWD)/volt_nv_rust.o
