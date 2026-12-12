// SPDX-License-Identifier: GPL-2.0 OR MIT
/*
 * Volt NVIDIA GSP Linux kbuild shim.
 *
 * Provides minimal PCI / BAR0 / DMA / Firmware / Clock glue so the pure `#![no_std]`
 * Rust driver core (`volt-nv-kmd` + `volt-nv-gsp` + `volt-nv-linux`) builds
 * cleanly against stock distro `linux-headers` via kbuild.
 */

#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/firmware.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mutex.h>
#include <linux/uaccess.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/types.h>
#include <linux/vmalloc.h>

#define VOLT_PCI_VENDOR_NVIDIA 0x10DE
/* 1 page-table page + 64 cmdq pages + 128 statq pages = 193 * 4096 bytes */
#define VOLT_CMDQ_TOTAL_BYTES (193 * 4096)
/* 4 control pages + 82 log pages (328 KiB) + CrashCat + OOMRPT + flush + LOGKRNL (16 pages) + RM state monitor + notify surface = 107 * 4096 bytes */
#define VOLT_META_TOTAL_BYTES (107 * 4096)
/* MSGQ v2.0 max multi-element staging buffer (queueElementSizeMax = 64 KiB) */
#define VOLT_ELEM_BUF_BYTES (64 * 1024)
/* 8 KiB scratch for RM control RPC header + param payloads (zero stack arrays) */
#define VOLT_RPC_SCRATCH_BYTES (8 * 1024)
#define VOLT_FB_REGION_MAX 16
#define VOLT_MAX_FIFO_ENGINES 32
#define VOLT_VRAM_POOL_BITMAP_WORDS 512

static bool boot_gsp;
module_param(boot_gsp, bool, 0444);
MODULE_PARM_DESC(boot_gsp, "Program Hopper/Blackwell FMC BootROM regs and start GSP RISC-V core (default: false)");

static bool probe_controls = true;
module_param(probe_controls, bool, 0444);
MODULE_PARM_DESC(probe_controls, "Run post-GSP_INIT R620 RM subdevice controls (engines, GR0 buffers, display, telemetry) (default: true)");

static bool test_ce_dma = true;
module_param(test_ce_dma, bool, 0444);
MODULE_PARM_DESC(test_ce_dma, "Run live Blackwell Copy Engine (0xCA6F/0xCAB5) H2D+D2H DMA self-test (default: true)");

static char *gsp_fw_path = "nvidia/gb207/gsp/gsp-570.144.bin";
module_param(gsp_fw_path, charp, 0444);
MODULE_PARM_DESC(gsp_fw_path, "Firmware path for GSP-RM ELF (e.g. nvidia/620.70.10/gsp_ga10x.bin)");

static char *bl_fw_path = "nvidia/gb207/gsp/bootloader-570.144.bin";
module_param(bl_fw_path, charp, 0444);
MODULE_PARM_DESC(bl_fw_path, "Firmware path for GSP bootloader binary");

static char *fmc_fw_path = "nvidia/gb207/gsp/fmc-570.144.bin";
module_param(fmc_fw_path, charp, 0444);
MODULE_PARM_DESC(fmc_fw_path, "Firmware path for GSP FMC ELF32 binary");

static char *ucodes_fw_path = "";
module_param(ucodes_fw_path, charp, 0444);
MODULE_PARM_DESC(ucodes_fw_path, "Optional firmware path for R620 external bindata (e.g. nvidia/620.70.10/ucodes_ga10x.bin)");

static uint diag_mode;
module_param(diag_mode, uint, 0444);
MODULE_PARM_DESC(diag_mode, "Diagnostic fault-injection mode (0=normal, 1=bad fmc magic, 2=bad wpr magic, 3=zero sig)");

struct volt_linux_hal_ops {
	void *ctx;
	size_t bar0_len;
	u32 (*bar0_read32)(void *ctx, size_t offset);
	void (*bar0_write32)(void *ctx, size_t offset, u32 val);
	u64 (*now_ns)(void *ctx);
	void (*delay_us)(void *ctx, u32 us);
	void (*sleep_us)(void *ctx, u32 us);
	u8 *(*dma_alloc_coherent)(void *ctx, size_t size, u64 *out_dma);
	void (*dma_free_coherent)(void *ctx, size_t size, u8 *cpu_ptr, u64 dma_addr);
};

struct volt_probe_summary {
	u32 boot0;
	u32 boot42;
	u8 arch_kind;
	u8 arch_id;
	u8 impl_id;
	u8 major_rev;
	u8 minor_rev;
	u8 uses_hopper_gsp_boot;
	u8 is_blackwell_gb20x;
	u8 _pad;
	u64 vram_bytes;
	u32 gsp_riscv_cpuctl;
	u32 wpr_layout_ok;
	u64 wpr2_start;
	u64 wpr2_end;
};

struct volt_bootloader_info {
	u32 desc_version;
	u32 manifest_offset;
	u32 manifest_size;
	u32 monitor_code_offset;
	u32 monitor_code_size;
	u32 monitor_data_offset;
	u32 monitor_data_size;
	u32 data_offset;
	u32 data_size;
	u32 gsp_fwimage_offset;
	u32 gsp_fwimage_size;
	u32 gsp_sig_offset;
	u32 gsp_sig_size;
	u32 fmc_image_offset;
	u32 fmc_image_size;
};

struct volt_fsp_cot_result {
	u32 fsp_boot_scratch;
	u32 task_id;
	u32 cmd_nvdm_type;
	u32 error_code;
	u32 post_gsp_cpuctl;
	u32 post_mbox0;
	u32 post_mbox1;
	u32 fmc_sw_scratch_err;
	u32 post_hwcfg2;
	u32 post_wpr2_lo;
	u32 post_wpr2_hi;
	u32 fsp_scratch2[4];
	u32 gsp_mbx0;
	u32 hubmmu_wpr2_lo;
	u32 hubmmu_wpr2_hi;
	u32 post_br_retcode;
};

struct volt_pci_info {
	u64 bar0_phys;
	u64 bar1_phys;
	u64 bar2_phys;
	u32 domain;
	u8 bus;
	u8 dev;
	u8 func;
	u8 revision;
	u16 vendor_id;
	u16 device_id;
	u16 sub_vendor_id;
	u16 sub_device_id;
	u32 link_cap;
	u32 devctl2;
	u8 flr_supported;
	u8 bar0_64b_supported;
	u8 gpu_behind_bridge;
	u8 is_primary;
};

struct volt_fb_region_info {
	u64 base;
	u64 limit;
	u64 reserved;
	u32 performance;
	u32 tag;
	u32 flags;
	u32 _pad;
};

struct volt_gsp_static_config {
	u8 gpu_name[64];
	u8 gpu_short_name[64];
	u64 fb_length;
	u64 bar1_pde_base;
	u64 bar2_pde_base;
	u64 non_wpr_heap_offset;
	u64 frts_offset;
	u64 vmmu_segment_size;
	u64 pdi;
	u64 branding;
	u64 misc_features;
	u64 power_features;
	u64 ecid[2];
	u32 internal_client;
	u32 internal_device;
	u32 internal_subdevice;
	u32 sku_board_id;
	u32 vbios_sub_vendor;
	u32 vbios_sub_device;
	u32 vbios_revision;
	u32 vbios_oem_revision;
	u32 num_fb_regions;
	u32 _pad;
	struct volt_fb_region_info fb_regions[VOLT_FB_REGION_MAX];
};

struct volt_gsp_init_summary {
	u8 init_done;
	u8 seq_cmds_executed;
	u8 static_config_ok;
	u8 _pad;
	u32 msgs_received;
	u32 last_rpc_fn;
	u32 gsp_init_status;
	u32 gsp_init_resp_bytes;
	u32 cmdq_read_ptr;
	u32 cmdq_write_ptr;
	u32 msgq_read_ptr;
	u32 msgq_write_ptr;
	u32 rpc_seq;
	u32 _pad2;
	struct volt_gsp_static_config static_cfg;
};

struct volt_display_static_info {
	u32 fe_hw_sys_cap;
	u32 window_present_mask;
	u32 num_heads;
	u32 i2c_port;
	u32 internal_disp_active_mask;
	u32 edp_mask;
	u32 num_disp_channels;
	u8 external_mux_supported;
	u8 internal_mux_supported;
	u8 _pad[2];
};

struct volt_gr0_buffer_sizes {
	u32 main_size;
	u32 main_align;
	u32 pm_size;
	u32 patch_size;
	u32 bundle_cb_size;
	u32 pagepool_size;
	u32 attrib_cb_size;
	u32 rtv_cb_size;
	u32 fecs_event_size;
	u32 _pad;
};

struct volt_fifo_engine_entry {
	u32 rm_engine_type;
	u32 runlist;
	u32 runlist_pri_base;
	u32 chram_pri_base;
	u32 is_host_driven;
	u32 num_pbdmas;
	u32 pbdma_ids[2];
	u8 engine_name[16];
};

struct volt_rm_probe_summary {
	u32 pstate_status;
	u32 pstate;
	u32 ce_db_status;
	u32 stubbed_ce_mask;
	u32 disp_status;
	u32 gr_buf_status;
	u32 fifo_status;
	u32 num_engines;
	u32 therm_status;
	u32 therm_sensors;
	s32 temp_millic;
	u32 clk_status;
	u32 gpc_mhz;
	u32 mem_mhz;
	u8 pstate_valid;
	u8 temp_valid;
	u8 clk_valid;
	u8 _pad;
	struct volt_display_static_info disp;
	struct volt_gr0_buffer_sizes gr0;
	struct volt_fifo_engine_entry engines[VOLT_MAX_FIFO_ENGINES];
};

struct volt_vram_pool {
	u64 base;
	u32 total_pages;
	u32 used_pages;
	u32 peak_pages;
	u32 _pad;
	u64 bitmap[VOLT_VRAM_POOL_BITMAP_WORDS];
};

struct volt_bar1_identity_state {
	u64 root_pa;
	u64 old_root_entry;
	u64 new_root_entry;
	u64 pd1_pa;
	u64 pd0_pa;
	u64 doorbell_pt_pa;
	u64 vram_mapped;
	u64 doorbell_bar1_off;
	u32 n_pd0;
	u8 active;
	u8 _pad[3];
};

struct volt_ce_dma_result {
	u32 step;
	u32 rm_status;
	u32 ce_index;
	u32 runlist;
	u32 work_submit_token;
	u32 mthd_buf_size;
	u32 sema_value;
	u32 dwords_checked;
	u32 dwords_mismatched;
	u32 vram_word0;
	u32 vram_word_last;
	u32 free_status;
	u32 elapsed_us;
	u8 passed;
	u8 _pad[3];
};

/* ---- /dev/volt_nv UAPI (mirrors volt-nv-hw/src/uapi.rs, keep in sync) ---- */
#define VOLT_NV_UAPI_MAJOR 1
#define VOLT_NV_UAPI_MINOR 1
#define VOLT_USER_VA_MIN 0x0000001000000000ULL
#define VOLT_USER_VA_MAX 0x000000FFFFFFF000ULL
#define VOLT_VM_BIND_OP_MAP 1U
#define VOLT_VM_BIND_OP_UNMAP 2U
#define VOLT_VM_BIND_FLAG_READONLY (1U << 0)
#define VOLT_ENGINE_CE 0U
#define VOLT_SUBMIT_FLAG_SYNC (1U << 0)
#define VOLT_SUBMIT_MAX_ENTRIES 32U
#define VOLT_VAS_MAX_PT_PAGES 256U
#define VOLT_MAX_VMS 8
#define VOLT_MAX_CHANNELS 8
#define VOLT_MEM_FLAG_VRAM 1U
#define VOLT_MEM_FLAG_SYSMEM 2U
#define VOLT_MEM_FLAG_CACHED 4U
#define VOLT_MEM_FLAG_ZEROED 8U
#define VOLT_TELEM_VALID_PSTATE (1U << 0)
#define VOLT_TELEM_VALID_TEMP (1U << 1)
#define VOLT_TELEM_VALID_GPC_CLK (1U << 2)
#define VOLT_TELEM_VALID_MEM_CLK (1U << 3)

struct volt_uapi_query_device {
	u16 uapi_major;
	u16 uapi_minor;
	u16 pci_vendor_id;
	u16 pci_device_id;
	u16 pci_sub_vendor_id;
	u16 pci_sub_device_id;
	u8 pci_revision;
	u8 arch_id;
	u8 impl_id;
	u8 gsp_ready;
	u64 vram_bytes;
	u64 bar0_bytes;
	u64 bar1_bytes;
	u32 gsp_rm_version;
	u8 gpu_name[64];
	u64 fb_heap_base;
	u64 fb_heap_limit;
	u64 _reserved[4];
};

struct volt_uapi_telemetry {
	u32 valid_mask;
	u32 pstate;
	s32 temp_millic;
	u32 gpc_mhz;
	u32 mem_mhz;
	u32 gpu_util_pct;
	u32 mem_util_pct;
	u32 power_mw;
	u32 voltage_mv;
	u32 _reserved[7];
};

struct volt_uapi_mem_alloc {
	u32 flags;
	u32 _pad0;
	u64 size;
	u64 align;
	u32 handle;
	u32 _pad1;
	u64 gpu_va;
	u64 dma_addr;
	u64 mmap_offset;
	u64 _reserved[2];
};

struct volt_uapi_mem_free {
	u32 handle;
	u32 _pad;
};

struct volt_uapi_ce_copy {
	u32 src_handle;
	u32 dst_handle;
	u32 src_offset;
	u32 dst_offset;
	u32 size;
	u32 timeout_ms;
	u32 status;
	u32 elapsed_us;
	u32 fence_value;
	u32 _pad;
};

struct volt_uapi_vm_bind {
	u32 op;
	u32 flags;
	u32 handle;
	u32 vm_id;
	u64 gpu_va;
	u64 obj_offset;
	u64 size;
	u64 _reserved;
};

struct volt_uapi_channel_create {
	u32 engine_type;
	u32 vm_id;
	u32 flags;
	u32 channel_id;
	u32 engine_class;
	u32 subchannel;
	u32 work_submit_token;
	u32 gpfifo_entries;
	u64 _reserved[2];
};

struct volt_uapi_channel_destroy {
	u32 channel_id;
	u32 _pad;
};

struct volt_uapi_pushbuf_entry {
	u64 gpu_va;
	u32 dwords;
	u32 flags;
};

struct volt_uapi_submit {
	u32 channel_id;
	u32 flags;
	u32 num_entries;
	u32 timeout_ms;
	u64 entries_ptr;
	u64 fence;
	u64 completed_fence;
	u32 elapsed_us;
	u32 _pad;
	u64 _reserved[1];
};

struct volt_uapi_wait {
	u32 channel_id;
	u32 timeout_ms;
	u64 fence;
	u64 completed_fence;
	u32 elapsed_us;
	u32 _pad;
};

struct volt_ce_copy_result {
	u32 step;
	u32 rm_status;
	u32 work_submit_token;
	u32 sema_value;
	u32 free_status;
	u32 elapsed_us;
};

struct volt_vas_pt_tracker {
	u32 count;
	u32 _pad;
	u64 pages[VOLT_VAS_MAX_PT_PAGES];
};

struct volt_vm_state {
	u8 active;
	u8 slot;
	u8 _pad[2];
	u32 h_client;
	u32 h_device;
	u32 h_subdev;
	u32 h_vaspace;
	u64 vas_root;
	struct volt_vas_pt_tracker pt_tracker;
};

struct volt_channel_state {
	u8 active;
	u8 slot;
	u8 engine_type;
	u8 _pad;
	u32 vm_h_client;
	u32 vm_h_device;
	u32 vm_h_vaspace;
	u32 h_group;
	u32 h_notifier;
	u32 h_userd;
	u32 h_channel;
	u32 h_engine;
	u32 engine_class;
	u32 subchannel;
	u32 ce_index;
	u32 runlist;
	u32 chid;
	u32 tsg;
	u32 work_submit_token;
	u32 gpfifo_entries;
	u32 gp_put;
	u32 _pad2;
	u64 inst_vram;
	u64 userd_vram;
	u64 gpfifo_va;
	u64 sema_va;
	u64 fence_pb_va;
	u64 notifier_va;
	u64 next_fence;
	u8 fence_gp_entries[64];
};

_Static_assert(sizeof(struct volt_uapi_query_device) == 160, "query size");
_Static_assert(sizeof(struct volt_uapi_telemetry) == 64, "telemetry size");
_Static_assert(sizeof(struct volt_uapi_mem_alloc) == 72, "mem_alloc size");
_Static_assert(sizeof(struct volt_uapi_mem_free) == 8, "mem_free size");
_Static_assert(sizeof(struct volt_uapi_ce_copy) == 40, "ce_copy size");
_Static_assert(sizeof(struct volt_uapi_vm_bind) == 48, "vm_bind size");
_Static_assert(sizeof(struct volt_uapi_channel_create) == 48, "channel_create size");
_Static_assert(sizeof(struct volt_uapi_channel_destroy) == 8, "channel_destroy size");
_Static_assert(sizeof(struct volt_uapi_pushbuf_entry) == 16, "pushbuf_entry size");
_Static_assert(sizeof(struct volt_uapi_submit) == 56, "submit size");
_Static_assert(sizeof(struct volt_uapi_wait) == 32, "wait size");
_Static_assert(sizeof(struct volt_ce_copy_result) == 24, "ce_copy_result size");
_Static_assert(sizeof(struct volt_vm_state) == 2088, "vm_state size");
_Static_assert(sizeof(struct volt_channel_state) == 200, "channel_state size");

#define VOLT_NV_IOCTL_QUERY_DEVICE _IOWR('V', 0, struct volt_uapi_query_device)
#define VOLT_NV_IOCTL_TELEMETRY _IOWR('V', 1, struct volt_uapi_telemetry)
#define VOLT_NV_IOCTL_MEM_ALLOC _IOWR('V', 2, struct volt_uapi_mem_alloc)
#define VOLT_NV_IOCTL_MEM_FREE _IOW('V', 3, struct volt_uapi_mem_free)
#define VOLT_NV_IOCTL_CE_COPY _IOWR('V', 4, struct volt_uapi_ce_copy)
#define VOLT_NV_IOCTL_VM_BIND _IOWR('V', 5, struct volt_uapi_vm_bind)
#define VOLT_NV_IOCTL_CHANNEL_CREATE _IOWR('V', 6, struct volt_uapi_channel_create)
#define VOLT_NV_IOCTL_CHANNEL_DESTROY _IOW('V', 7, struct volt_uapi_channel_destroy)
#define VOLT_NV_IOCTL_SUBMIT _IOWR('V', 8, struct volt_uapi_submit)
#define VOLT_NV_IOCTL_WAIT _IOWR('V', 9, struct volt_uapi_wait)

#define VOLT_MAX_ALLOCS 64

struct volt_uapi_alloc {
	bool used;
	bool is_vram;
	struct file *owner;
	u64 size;	 /* page-rounded */
	u64 dma_addr; /* sysmem DMA addr, or VRAM fb_pa */
	void *cpu;	  /* sysmem only */
};

struct volt_uapi_vm {
	bool used;
	struct file *owner;
	struct volt_vm_state state;
};

struct volt_uapi_channel {
	bool used;
	struct file *owner;
	u32 vm_slot;
	u8 *buf_cpu;
	dma_addr_t buf_dma;
	struct volt_channel_state state;
};

extern int volt_nv_linux_query_telemetry(const struct volt_linux_hal_ops *ops,
					 u8 *shared_q_cpu,
					 size_t shared_q_bytes,
					 u8 *elem_buf,
					 size_t elem_buf_bytes,
					 u8 *rpc_scratch,
					 size_t rpc_scratch_bytes,
					 struct volt_gsp_init_summary *state,
					 struct volt_rm_probe_summary *out);
extern int volt_nv_linux_vram_pool_alloc(const struct volt_linux_hal_ops *ops,
					 struct volt_vram_pool *pool,
					 u64 size, u64 align, u64 *out_pa);
extern int volt_nv_linux_vram_pool_free(struct volt_vram_pool *pool, u64 pa, u64 size);
extern int volt_nv_linux_ce_copy(const struct volt_linux_hal_ops *ops,
				 void (*doorbell_ring)(void *ctx, u32 token),
				 void *doorbell_ctx, u8 *shared_q_cpu,
				 size_t shared_q_bytes, u8 *elem_buf,
				 size_t elem_buf_bytes, u8 *rpc_scratch,
				 size_t rpc_scratch_bytes, u8 *ce_buf_cpu,
				 u64 ce_buf_dma, size_t ce_buf_bytes, u32 ce_index,
				 u32 runlist, struct volt_vram_pool *pool,
				 struct volt_gsp_init_summary *state,
				 u8 src_is_vidmem, u64 src_dma,
				 u8 dst_is_vidmem, u64 dst_dma, u32 size,
				 u32 timeout_ms,
				 struct volt_ce_copy_result *out);
extern int volt_nv_linux_vm_create(const struct volt_linux_hal_ops *ops,
				   u8 *shared_q_cpu, size_t shared_q_bytes,
				   u8 *elem_buf, size_t elem_buf_bytes,
				   u8 *rpc_scratch, size_t rpc_scratch_bytes,
				   struct volt_vram_pool *pool,
				   struct volt_gsp_init_summary *gsp_state,
				   u32 vm_slot, struct volt_vm_state *out_vm,
				   u32 *out_rm_status);
extern int volt_nv_linux_vm_destroy(const struct volt_linux_hal_ops *ops,
				    u8 *shared_q_cpu, size_t shared_q_bytes,
				    u8 *elem_buf, size_t elem_buf_bytes,
				    struct volt_vram_pool *pool,
				    struct volt_gsp_init_summary *gsp_state,
				    struct volt_vm_state *vm);
extern int volt_nv_linux_vm_bind(const struct volt_linux_hal_ops *ops,
				 struct volt_vram_pool *pool,
				 struct volt_vm_state *vm,
				 u8 is_unmap, u8 is_sysmem, u8 read_only,
				 u64 gpu_va, u64 phys_base, u64 size);
extern int volt_nv_linux_channel_create(const struct volt_linux_hal_ops *ops,
					u8 *shared_q_cpu, size_t shared_q_bytes,
					u8 *elem_buf, size_t elem_buf_bytes,
					u8 *rpc_scratch, size_t rpc_scratch_bytes,
					u8 *ch_buf_cpu, u64 ch_buf_dma,
					size_t ch_buf_bytes, u32 ce_index,
					u32 runlist, struct volt_vram_pool *pool,
					struct volt_gsp_init_summary *gsp_state,
					struct volt_vm_state *vm, u32 ch_slot,
					u32 engine_type,
					struct volt_channel_state *out_ch,
					u32 *out_rm_status);
extern int volt_nv_linux_channel_destroy(const struct volt_linux_hal_ops *ops,
					 u8 *shared_q_cpu, size_t shared_q_bytes,
					 u8 *elem_buf, size_t elem_buf_bytes,
					 u8 *ch_buf_cpu, size_t ch_buf_bytes,
					 struct volt_vram_pool *pool,
					 struct volt_gsp_init_summary *gsp_state,
					 struct volt_vm_state *vm,
					 struct volt_channel_state *ch);
extern int volt_nv_linux_channel_submit(const struct volt_linux_hal_ops *ops,
					void (*doorbell_ring)(void *ctx, u32 token),
					void *doorbell_ctx, u8 *ch_buf_cpu,
					size_t ch_buf_bytes,
					struct volt_channel_state *ch,
					const struct volt_uapi_pushbuf_entry *entries,
					u32 num_entries, u8 sync, u32 timeout_ms,
					u64 *out_fence, u64 *out_completed,
					u32 *out_elapsed_us);
extern int volt_nv_linux_channel_wait(const struct volt_linux_hal_ops *ops,
				      u8 *ch_buf_cpu, size_t ch_buf_bytes,
				      const struct volt_channel_state *ch,
				      u64 target_fence, u32 timeout_ms,
				      u64 *out_completed, u32 *out_elapsed_us);

struct volt_fmc_boot_result {
	u32 br_retcode;
	u32 mailbox0;
	u32 mailbox1;
	u32 riscv_cpuctl;
};

extern int volt_nv_linux_probe(const struct volt_linux_hal_ops *ops,
			       u16 pci_device_id,
			       struct volt_probe_summary *out);
extern int volt_nv_linux_parse_fw_layout(const struct volt_linux_hal_ops *ops,
					 u16 pci_device_id,
					 const u8 *gsp_fw,
					 size_t gsp_fw_len,
					 const u8 *bl_fw,
					 size_t bl_fw_len,
					 const u8 *fmc_fw,
					 size_t fmc_fw_len,
					 struct volt_bootloader_info *out);
extern int volt_nv_linux_fsp_cot_boot(const struct volt_linux_hal_ops *ops,
				      const u8 *fmc_fw,
				      size_t fmc_fw_len,
				      u64 fmc_image_dma,
				      u64 fmc_params_dma,
				      struct volt_fsp_cot_result *out);
extern int volt_nv_linux_prep_gsp_init(const struct volt_pci_info *pci,
				       u64 vram_bytes,
				       const struct volt_bootloader_info *bl_info,
				       u64 radix3_dma,
				       u64 bl_dma,
				       u64 sig_dma,
				       u64 bindata_radix3_dma,
				       u64 bindata_size,
				       u8 *meta_cpu,
				       u64 meta_dma,
				       u8 *shared_q_cpu,
				       u64 shared_q_dma,
				       size_t shared_q_bytes);
extern int volt_nv_linux_poll_gsp_init(const struct volt_linux_hal_ops *ops,
				       const struct volt_pci_info *pci,
				       u64 meta_dma,
				       u8 *shared_q_cpu,
				       size_t shared_q_bytes,
				       u8 *elem_buf,
				       size_t elem_buf_bytes,
				       u32 timeout_ms,
				       struct volt_gsp_init_summary *out);
extern int volt_nv_linux_gsp_suspend(const struct volt_linux_hal_ops *ops,
				     u8 *shared_q_cpu,
				     size_t shared_q_bytes,
				     u8 *elem_buf,
				     size_t elem_buf_bytes,
				     struct volt_gsp_init_summary *state,
				     u32 timeout_ms);
extern int volt_nv_linux_probe_rm_controls(const struct volt_linux_hal_ops *ops,
					   u8 *shared_q_cpu,
					   size_t shared_q_bytes,
					   u8 *elem_buf,
					   size_t elem_buf_bytes,
					   u8 *rpc_scratch,
					   size_t rpc_scratch_bytes,
					   struct volt_gsp_init_summary *state,
					   struct volt_rm_probe_summary *out);
extern int volt_nv_linux_init_mmu_bar1(const struct volt_linux_hal_ops *ops,
				       const struct volt_gsp_static_config *static_cfg,
				       u64 bar1_size,
				       struct volt_vram_pool *pool_out,
				       struct volt_bar1_identity_state *bar1_out,
				       u64 *heap_base_out,
				       u64 *heap_limit_out,
				       u64 *probe_va_out);
extern int volt_nv_linux_fini_mmu_bar1(const struct volt_linux_hal_ops *ops,
				       struct volt_vram_pool *pool,
				       struct volt_bar1_identity_state *bar1_st);
extern int volt_nv_linux_vram_rd32(const struct volt_linux_hal_ops *ops,
				   u64 fb_pa,
				   u32 *out_val);
extern int volt_nv_linux_vram_wr32(const struct volt_linux_hal_ops *ops,
				   u64 fb_pa,
				   u32 val);
extern int volt_nv_linux_ce_dma_selftest(const struct volt_linux_hal_ops *ops,
					 void (*doorbell_ring)(void *ctx, u32 token),
					 void *doorbell_ctx,
					 u8 *shared_q_cpu,
					 size_t shared_q_bytes,
					 u8 *elem_buf,
					 size_t elem_buf_bytes,
					 u8 *rpc_scratch,
					 size_t rpc_scratch_bytes,
					 u8 *ce_buf_cpu,
					 u64 ce_buf_dma,
					 size_t ce_buf_bytes,
					 u32 ce_index,
					 u32 runlist,
					 struct volt_vram_pool *pool,
					 struct volt_gsp_init_summary *state,
					 struct volt_ce_dma_result *out);
extern int volt_nv_linux_build_radix3_sg(u8 *table_cpu,
					 size_t table_bytes,
					 u64 table_dma,
					 const u64 *page_dmas,
					 size_t num_pages);
extern int volt_nv_linux_boot_fmc(const struct volt_linux_hal_ops *ops,
				  u64 vram_bytes,
				  const struct volt_bootloader_info *bl_info,
				  u64 radix3_dma,
				  u64 bl_dma,
				  u64 sig_dma,
				  u8 *wpr_meta_cpu,
				  u64 wpr_meta_dma,
				  u8 *boot_args_cpu,
				  u64 boot_args_dma,
				  u8 *fmc_params_cpu,
				  u64 fmc_params_dma,
				  u64 cmdq_dma,
				  u8 trigger_start,
				  struct volt_fmc_boot_result *out);
void __noreturn volt_nv_kernel_panic(void);

void __noreturn volt_nv_kernel_panic(void)
{
	panic("volt_nv: Rust no_std panic");
}

struct volt_nv_priv {
	struct pci_dev *pdev;
	void __iomem *bar0;
	resource_size_t bar0_len;

	/* Coherent DMA allocations kept alive while GSP runs (freed in remove()). */
	struct page **fw_pages;
	dma_addr_t *fw_page_dmas;
	size_t fw_num_pages;

	u8 *radix3_cpu;
	dma_addr_t radix3_dma;
	size_t radix3_bytes;

	u8 *bl_cpu;
	dma_addr_t bl_dma;
	size_t bl_bytes;

	u8 *fmc_cpu;
	dma_addr_t fmc_dma;
	size_t fmc_bytes;

	u8 *sig_cpu;
	dma_addr_t sig_dma;
	size_t sig_bytes;

	u8 *cmdq_cpu;
	dma_addr_t cmdq_dma;
	size_t cmdq_bytes;

	u8 *meta_cpu;
	dma_addr_t meta_dma;

	/* Optional external bindata (ucodes_ga10x.bin) Radix-3 backing store */
	struct page **bd_pages;
	dma_addr_t *bd_page_dmas;
	size_t bd_num_pages;
	u8 *bd_radix3_cpu;
	dma_addr_t bd_radix3_dma;
	size_t bd_radix3_bytes;
	u64 bd_size;

	/* 64 KiB heap staging buffer for multi-element MSGQ v2.0 records + 8 KiB RM RPC scratch */
	u8 *elem_buf;
	u8 *rpc_scratch;
	struct volt_linux_hal_ops hal_ops;
	struct volt_gsp_init_summary init_sum;
	struct volt_rm_probe_summary rm_probe;
	struct volt_vram_pool vram_pool;
	struct volt_bar1_identity_state bar1_state;
	u64 client_heap_base;
	u64 client_heap_limit;
	bool gsp_running;
	/* /dev/volt_nv UAPI state */
	struct miscdevice miscdev;
	struct mutex uapi_lock;
	bool misc_registered;
	struct volt_uapi_alloc allocs[VOLT_MAX_ALLOCS];
	struct volt_uapi_vm vms[VOLT_MAX_VMS];
	struct volt_uapi_channel channels[VOLT_MAX_CHANNELS];
	u64 vram_bytes;
	u8 arch_id;
	u8 impl_id;
	void __iomem *doorbell_map;
	u32 ce_index;
	u32 ce_runlist;
	bool ce_ready;
	u8 *ce_buf;
	dma_addr_t ce_buf_dma;
};

static void volt_bar1_doorbell_ring(void *ctx, u32 token)
{
	void __iomem *db_page = ctx;

	if (db_page) {
		writel(token, db_page + 0x90);
		wmb();
	}
}

static void volt_free_gsp_dma(struct volt_nv_priv *priv)
{
	struct device *dev = &priv->pdev->dev;
	size_t i;

	if (priv->rpc_scratch) {
		vfree(priv->rpc_scratch);
		priv->rpc_scratch = NULL;
	}
	if (priv->elem_buf) {
		vfree(priv->elem_buf);
		priv->elem_buf = NULL;
	}
	if (priv->bd_radix3_cpu) {
		dma_free_coherent(dev, priv->bd_radix3_bytes, priv->bd_radix3_cpu, priv->bd_radix3_dma);
		priv->bd_radix3_cpu = NULL;
	}
	if (priv->bd_pages) {
		for (i = 0; i < priv->bd_num_pages; i++) {
			if (priv->bd_page_dmas && priv->bd_page_dmas[i])
				dma_unmap_page(dev, priv->bd_page_dmas[i], PAGE_SIZE, DMA_TO_DEVICE);
			if (priv->bd_pages[i])
				__free_page(priv->bd_pages[i]);
		}
		vfree(priv->bd_pages);
		vfree(priv->bd_page_dmas);
		priv->bd_pages = NULL;
		priv->bd_page_dmas = NULL;
		priv->bd_num_pages = 0;
	}
	if (priv->meta_cpu) {
		dma_free_coherent(dev, VOLT_META_TOTAL_BYTES, priv->meta_cpu, priv->meta_dma);
		priv->meta_cpu = NULL;
	}
	if (priv->cmdq_cpu) {
		dma_free_coherent(dev, priv->cmdq_bytes, priv->cmdq_cpu, priv->cmdq_dma);
		priv->cmdq_cpu = NULL;
	}
	if (priv->sig_cpu) {
		dma_free_coherent(dev, priv->sig_bytes, priv->sig_cpu, priv->sig_dma);
		priv->sig_cpu = NULL;
	}
	if (priv->fmc_cpu) {
		dma_free_coherent(dev, priv->fmc_bytes, priv->fmc_cpu, priv->fmc_dma);
		priv->fmc_cpu = NULL;
	}
	if (priv->bl_cpu) {
		dma_free_coherent(dev, priv->bl_bytes, priv->bl_cpu, priv->bl_dma);
		priv->bl_cpu = NULL;
	}
	if (priv->radix3_cpu) {
		dma_free_coherent(dev, priv->radix3_bytes, priv->radix3_cpu, priv->radix3_dma);
		priv->radix3_cpu = NULL;
	}
	if (priv->fw_pages) {
		for (i = 0; i < priv->fw_num_pages; i++) {
			if (priv->fw_page_dmas && priv->fw_page_dmas[i])
				dma_unmap_page(dev, priv->fw_page_dmas[i], PAGE_SIZE, DMA_TO_DEVICE);
			if (priv->fw_pages[i])
				__free_page(priv->fw_pages[i]);
		}
		vfree(priv->fw_pages);
		vfree(priv->fw_page_dmas);
		priv->fw_pages = NULL;
		priv->fw_page_dmas = NULL;
		priv->fw_num_pages = 0;
	}
}

static u32 volt_bar0_read32(void *ctx, size_t offset)
{
	struct volt_nv_priv *priv = ctx;

	return ioread32(priv->bar0 + offset);
}

static void volt_bar0_write32(void *ctx, size_t offset, u32 val)
{
	struct volt_nv_priv *priv = ctx;

	iowrite32(val, priv->bar0 + offset);
}

static u64 volt_now_ns(void *ctx)
{
	(void)ctx;
	return ktime_get_ns();
}

static void volt_delay_us(void *ctx, u32 us)
{
	(void)ctx;
	udelay(us);
}

static void volt_sleep_us(void *ctx, u32 us)
{
	(void)ctx;
	usleep_range(us, us + (us >> 2) + 1);
}

static u8 *volt_dma_alloc_coherent(void *ctx, size_t size, u64 *out_dma)
{
	struct volt_nv_priv *priv = ctx;
	dma_addr_t handle = 0;
	void *cpu;

	cpu = dma_alloc_coherent(&priv->pdev->dev, size, &handle, GFP_KERNEL);
	if (!cpu)
		return NULL;
	*out_dma = (u64)handle;
	return cpu;
}

static void volt_dma_free_coherent(void *ctx, size_t size, u8 *cpu_ptr, u64 dma_addr)
{
	struct volt_nv_priv *priv = ctx;

	dma_free_coherent(&priv->pdev->dev, size, cpu_ptr, (dma_addr_t)dma_addr);
}

static const char *volt_arch_name(u8 arch_kind)
{
	switch (arch_kind) {
	case 1:
		return "Turing";
	case 2:
		return "Ampere";
	case 3:
		return "Ada";
	case 4:
		return "Hopper";
	case 5:
		return "Blackwell";
	default:
		return "Unknown";
	}
}

static int volt_stage_and_boot_gb20x(struct volt_nv_priv *priv,
				     const struct volt_linux_hal_ops *ops,
				     u64 vram_bytes)
{
	struct device *dev = &priv->pdev->dev;
	const struct firmware *gsp_fw = NULL;
	const struct firmware *bl_fw = NULL;
	const struct firmware *fmc_fw = NULL;
	const struct firmware *ucodes_fw = NULL;
	struct volt_bootloader_info bl_info;
	struct volt_fsp_cot_result cot_res;
	struct volt_pci_info pci_info;
	u16 devctl2_tmp = 0;
	u32 devcap_tmp = 0;
	u64 *page_dmas_u64 = NULL;
	size_t num_pages, l2_pages, l1_pages, total_r3_pages, i;
	int ret;

	ret = request_firmware(&gsp_fw, gsp_fw_path, dev);
	if (ret) {
		dev_warn(dev, "volt_nv: %s not found (%d)\n", gsp_fw_path, ret);
		return ret;
	}
	ret = request_firmware(&bl_fw, bl_fw_path, dev);
	if (ret) {
		dev_warn(dev, "volt_nv: %s not found (%d)\n", bl_fw_path, ret);
		goto out_release_fw;
	}
	ret = request_firmware(&fmc_fw, fmc_fw_path, dev);
	if (ret) {
		dev_warn(dev, "volt_nv: %s not found (%d)\n", fmc_fw_path, ret);
		goto out_release_fw;
	}

	memset(&bl_info, 0, sizeof(bl_info));
	ret = volt_nv_linux_parse_fw_layout(ops, priv->pdev->device,
					    gsp_fw->data, gsp_fw->size,
					    bl_fw->data, bl_fw->size,
					    fmc_fw->data, fmc_fw->size,
					    &bl_info);
	if (ret) {
		dev_err(dev, "volt_nv: firmware layout parse failed: %d\n", ret);
		goto out_release_fw;
	}

	dev_info(dev,
		 "volt_nv: bootloader v%u (data=%u B, manifest=0x%x, code=0x%x, bdata=0x%x), .fwimage=%u KiB, sig=%u B\n",
		 bl_info.desc_version, bl_info.data_size,
		 bl_info.manifest_offset, bl_info.monitor_code_offset,
		 bl_info.monitor_data_offset,
		 bl_info.gsp_fwimage_size >> 10, bl_info.gsp_sig_size);

	/* 1. Allocate scatter-gather 4 KiB pages for .fwimage and DMA-map each page. */
	num_pages = DIV_ROUND_UP(bl_info.gsp_fwimage_size, PAGE_SIZE);
	priv->fw_pages = vzalloc(num_pages * sizeof(*priv->fw_pages));
	priv->fw_page_dmas = vzalloc(num_pages * sizeof(*priv->fw_page_dmas));
	page_dmas_u64 = vzalloc(num_pages * sizeof(*page_dmas_u64));
	if (!priv->fw_pages || !priv->fw_page_dmas || !page_dmas_u64) {
		ret = -ENOMEM;
		goto out_err;
	}
	priv->fw_num_pages = num_pages;

	for (i = 0; i < num_pages; i++) {
		size_t off = i * PAGE_SIZE;
		size_t copy_len = min_t(size_t, PAGE_SIZE, bl_info.gsp_fwimage_size - off);
		void *kaddr;
		dma_addr_t dma;

		priv->fw_pages[i] = alloc_page(GFP_KERNEL | __GFP_ZERO);
		if (!priv->fw_pages[i]) {
			ret = -ENOMEM;
			goto out_err;
		}
		kaddr = page_address(priv->fw_pages[i]);
		memcpy(kaddr, gsp_fw->data + bl_info.gsp_fwimage_offset + off, copy_len);

		dma = dma_map_page(dev, priv->fw_pages[i], 0, PAGE_SIZE, DMA_TO_DEVICE);
		if (dma_mapping_error(dev, dma)) {
			ret = -EIO;
			goto out_err;
		}
		priv->fw_page_dmas[i] = dma;
		page_dmas_u64[i] = (u64)dma;
	}

	/* 2. Allocate coherent Radix-3 page table and populate via Rust scatter builder. */
	l2_pages = DIV_ROUND_UP(num_pages, 512);
	l1_pages = DIV_ROUND_UP(l2_pages, 512);
	total_r3_pages = 1 + l1_pages + l2_pages;
	priv->radix3_bytes = total_r3_pages * PAGE_SIZE;
	priv->radix3_cpu = dma_alloc_coherent(dev, priv->radix3_bytes, &priv->radix3_dma, GFP_KERNEL);
	if (!priv->radix3_cpu) {
		ret = -ENOMEM;
		goto out_err;
	}
	ret = volt_nv_linux_build_radix3_sg(priv->radix3_cpu, priv->radix3_bytes,
					    (u64)priv->radix3_dma, page_dmas_u64, num_pages);
	if (ret) {
		dev_err(dev, "volt_nv: Radix-3 scatter build failed: %d\n", ret);
		goto out_err;
	}

	/* 3. Allocate coherent DMA for bootloader, FMC image, signature, cmdq, and meta. */
	priv->bl_bytes = PAGE_ALIGN(bl_info.data_size);
	priv->bl_cpu = dma_alloc_coherent(dev, priv->bl_bytes, &priv->bl_dma, GFP_KERNEL);
	priv->fmc_bytes = PAGE_ALIGN(bl_info.fmc_image_size);
	priv->fmc_cpu = dma_alloc_coherent(dev, priv->fmc_bytes, &priv->fmc_dma, GFP_KERNEL);
	priv->sig_bytes = PAGE_ALIGN(bl_info.gsp_sig_size);
	priv->sig_cpu = dma_alloc_coherent(dev, priv->sig_bytes, &priv->sig_dma, GFP_KERNEL);
	priv->cmdq_bytes = VOLT_CMDQ_TOTAL_BYTES;
	priv->cmdq_cpu = dma_alloc_coherent(dev, priv->cmdq_bytes, &priv->cmdq_dma, GFP_KERNEL);
	priv->meta_cpu = dma_alloc_coherent(dev, VOLT_META_TOTAL_BYTES, &priv->meta_dma, GFP_KERNEL);
	priv->elem_buf = vzalloc(VOLT_ELEM_BUF_BYTES);
	priv->rpc_scratch = vzalloc(VOLT_RPC_SCRATCH_BYTES);
	if (!priv->bl_cpu || !priv->fmc_cpu || !priv->sig_cpu || !priv->cmdq_cpu || !priv->meta_cpu || !priv->elem_buf || !priv->rpc_scratch) {
		ret = -ENOMEM;
		goto out_err;
	}

	memcpy(priv->bl_cpu, bl_fw->data + bl_info.data_offset, bl_info.data_size);
	memcpy(priv->fmc_cpu, fmc_fw->data + bl_info.fmc_image_offset, bl_info.fmc_image_size);
	memcpy(priv->sig_cpu, gsp_fw->data + bl_info.gsp_sig_offset, bl_info.gsp_sig_size);
	memset(priv->cmdq_cpu, 0, priv->cmdq_bytes);
	memset(priv->meta_cpu, 0, VOLT_META_TOTAL_BYTES);

	/* 4. Populate shared queue page table, pre-boot RPCs (GspSetSystemInfo + SetRegistry), and RMARGS/FMC structs. */
	memset(&pci_info, 0, sizeof(pci_info));
	pci_info.bar0_phys = (u64)pci_resource_start(priv->pdev, 0);
	pci_info.bar1_phys = (u64)pci_resource_start(priv->pdev, 1);
	pci_info.bar2_phys = (u64)pci_resource_start(priv->pdev, 3);
	pci_info.domain = (u32)pci_domain_nr(priv->pdev->bus);
	pci_info.bus = priv->pdev->bus->number;
	pci_info.dev = PCI_SLOT(priv->pdev->devfn);
	pci_info.func = PCI_FUNC(priv->pdev->devfn);
	pci_info.vendor_id = priv->pdev->vendor;
	pci_info.device_id = priv->pdev->device;
	pci_info.sub_vendor_id = priv->pdev->subsystem_vendor;
	pci_info.sub_device_id = priv->pdev->subsystem_device;
	pci_info.revision = priv->pdev->revision;
	{
		int pcie_cap = pci_find_capability(priv->pdev, PCI_CAP_ID_EXP);

		if (pcie_cap) {
			pci_read_config_dword(priv->pdev, pcie_cap + PCI_EXP_DEVCAP, &devcap_tmp);
			pci_read_config_dword(priv->pdev, pcie_cap + PCI_EXP_LNKCAP, &pci_info.link_cap);
			pci_read_config_word(priv->pdev, pcie_cap + PCI_EXP_DEVCTL2, &devctl2_tmp);
		}
	}
	pci_info.devctl2 = devctl2_tmp;
	pci_info.flr_supported = (devcap_tmp & PCI_EXP_DEVCAP_FLR) ? 1 : 0;
	pci_info.bar0_64b_supported = (pci_resource_flags(priv->pdev, 0) & IORESOURCE_MEM_64) ? 1 : 0;
	pci_info.gpu_behind_bridge = (priv->pdev->bus && priv->pdev->bus->self) ? 1 : 0;
	pci_info.is_primary = 0;

	/* 3b. Optional R620 external bindata (`ucodes_ga10x.bin`) scatter-gather Radix-3 staging. */
	if (ucodes_fw_path && ucodes_fw_path[0] != '\0') {
		u64 *bd_dmas_u64 = NULL;
		size_t bd_pages, bd_l2, bd_l1, bd_r3_pages;

		ret = request_firmware(&ucodes_fw, ucodes_fw_path, dev);
		if (ret) {
			dev_warn(dev, "volt_nv: %s not found (%d)\n", ucodes_fw_path, ret);
			goto out_err;
		}
		bd_pages = DIV_ROUND_UP(ucodes_fw->size, PAGE_SIZE);
		priv->bd_pages = vzalloc(bd_pages * sizeof(*priv->bd_pages));
		priv->bd_page_dmas = vzalloc(bd_pages * sizeof(*priv->bd_page_dmas));
		bd_dmas_u64 = vzalloc(bd_pages * sizeof(*bd_dmas_u64));
		if (!priv->bd_pages || !priv->bd_page_dmas || !bd_dmas_u64) {
			vfree(bd_dmas_u64);
			ret = -ENOMEM;
			goto out_err;
		}
		priv->bd_num_pages = bd_pages;
		for (i = 0; i < bd_pages; i++) {
			size_t off = i * PAGE_SIZE;
			size_t copy_len = min_t(size_t, PAGE_SIZE, ucodes_fw->size - off);
			dma_addr_t dma;

			priv->bd_pages[i] = alloc_page(GFP_KERNEL | __GFP_ZERO);
			if (!priv->bd_pages[i]) {
				vfree(bd_dmas_u64);
				ret = -ENOMEM;
				goto out_err;
			}
			memcpy(page_address(priv->bd_pages[i]), ucodes_fw->data + off, copy_len);
			dma = dma_map_page(dev, priv->bd_pages[i], 0, PAGE_SIZE, DMA_TO_DEVICE);
			if (dma_mapping_error(dev, dma)) {
				vfree(bd_dmas_u64);
				ret = -EIO;
				goto out_err;
			}
			priv->bd_page_dmas[i] = dma;
			bd_dmas_u64[i] = (u64)dma;
		}
		bd_l2 = DIV_ROUND_UP(bd_pages, 512);
		bd_l1 = DIV_ROUND_UP(bd_l2, 512);
		bd_r3_pages = 1 + bd_l1 + bd_l2;
		priv->bd_radix3_bytes = bd_r3_pages * PAGE_SIZE;
		priv->bd_radix3_cpu = dma_alloc_coherent(dev, priv->bd_radix3_bytes,
							 &priv->bd_radix3_dma, GFP_KERNEL);
		if (!priv->bd_radix3_cpu) {
			vfree(bd_dmas_u64);
			ret = -ENOMEM;
			goto out_err;
		}
		ret = volt_nv_linux_build_radix3_sg(priv->bd_radix3_cpu, priv->bd_radix3_bytes,
						    (u64)priv->bd_radix3_dma, bd_dmas_u64, bd_pages);
		vfree(bd_dmas_u64);
		if (ret) {
			dev_err(dev, "volt_nv: bindata Radix-3 build failed: %d\n", ret);
			goto out_err;
		}
		priv->bd_size = (u64)ucodes_fw->size;
		dev_info(dev, "volt_nv: staged bindata %s (%llu KiB, %zu pages -> %zu tbl @ 0x%llx)\n",
			 ucodes_fw_path, (unsigned long long)(priv->bd_size >> 10),
			 bd_pages, bd_r3_pages, (unsigned long long)priv->bd_radix3_dma);
	}

	ret = volt_nv_linux_prep_gsp_init(&pci_info, vram_bytes, &bl_info,
					  (u64)priv->radix3_dma,
					  (u64)priv->bl_dma,
					  (u64)priv->sig_dma,
					  (u64)priv->bd_radix3_dma,
					  priv->bd_size,
					  priv->meta_cpu, (u64)priv->meta_dma,
					  priv->cmdq_cpu, (u64)priv->cmdq_dma,
					  priv->cmdq_bytes);
	if (ret) {
		dev_err(dev, "volt_nv: prep_gsp_init failed: %d\n", ret);
		goto out_err;
	}

	dev_info(dev,
		 "volt_nv: SG-Radix3 (%zu pages -> %zu tbl pages @ 0x%llx), bl_dma=0x%llx, fmc_dma=0x%llx, sig_dma=0x%llx, meta_dma=0x%llx, cmdq_dma=0x%llx\n",
		 num_pages, total_r3_pages,
		 (unsigned long long)priv->radix3_dma,
		 (unsigned long long)priv->bl_dma,
		 (unsigned long long)priv->fmc_dma,
		 (unsigned long long)priv->sig_dma,
		 (unsigned long long)priv->meta_dma,
		 (unsigned long long)priv->cmdq_dma);

	if (boot_gsp) {
		if (diag_mode == 1)
			*(u32 *)(priv->meta_cpu + 0x2000) = 0; /* corrupt GspFmcBootParams.magic */
		else if (diag_mode == 2)
			*(u64 *)(priv->meta_cpu + 0x0000) = 0; /* corrupt GspFwWprMeta.magic */
		else if (diag_mode == 3)
			*(u64 *)(priv->meta_cpu + 0x0050) = 0; /* zero GspFwWprMeta.sizeOfSignature */

		memset(&cot_res, 0, sizeof(cot_res));
		ret = volt_nv_linux_fsp_cot_boot(ops,
						 fmc_fw->data, fmc_fw->size,
						 (u64)priv->fmc_dma,
						 (u64)priv->meta_dma + 0x2000,
						 &cot_res);
		dev_info(dev,
			 "volt_nv: FSP CoT boot (diag=%u, ret=%d, scratch=0x%08x, err=0x%08x, CPUCTL=0x%08x, BR=0x%x, MBOX0=0x%08x, MBOX1=0x%08x, SW37=0x%08x, HWCFG2=0x%08x, WPR2=[0x%08x..0x%08x], wpr_ver=0x%llx)\n",
			 diag_mode, ret, cot_res.fsp_boot_scratch, cot_res.error_code,
			 cot_res.post_gsp_cpuctl, cot_res.post_br_retcode,
			 cot_res.post_mbox0, cot_res.post_mbox1, cot_res.fmc_sw_scratch_err,
			 cot_res.post_hwcfg2, cot_res.post_wpr2_lo, cot_res.post_wpr2_hi,
			 (unsigned long long)(*(u64 *)(priv->meta_cpu + 0xF8)));

		if (ret == 0 && cot_res.error_code == 0) {
			u32 post_cpuctl, post_mbox0, post_sw37;
			u64 put_init, put_intr, put_rm, put_root;

			memset(&priv->init_sum, 0, sizeof(priv->init_sum));
			ret = volt_nv_linux_poll_gsp_init(ops, &pci_info, (u64)priv->meta_dma,
							  priv->cmdq_cpu, priv->cmdq_bytes,
							  priv->elem_buf, VOLT_ELEM_BUF_BYTES,
							  5000, &priv->init_sum);
			post_cpuctl = volt_bar0_read32(priv, 0x00111388);
			post_mbox0 = volt_bar0_read32(priv, 0x00110040);
			post_sw37 = volt_bar0_read32(priv, 0x000014DC);
			put_init = *(volatile u64 *)(priv->meta_cpu + 0x04000);
			put_intr = *(volatile u64 *)(priv->meta_cpu + 0x14000);
			put_rm   = *(volatile u64 *)(priv->meta_cpu + 0x24000);
			put_root = *(volatile u64 *)(priv->meta_cpu + 0x54000);

			if (ret == 0 && priv->init_sum.init_done) {
				const struct volt_gsp_static_config *sc = &priv->init_sum.static_cfg;

				priv->gsp_running = true;
				dev_info(dev,
					 "volt_nv: GSP_INIT OK! (status=0x%x, resp=%u B, static_ok=%u, msgs=%u, cmdq=[t=%u,h=%u], msgq=[t=%u,h=%u])\n",
					 priv->init_sum.gsp_init_status,
					 priv->init_sum.gsp_init_resp_bytes,
					 priv->init_sum.static_config_ok,
					 priv->init_sum.msgs_received,
					 priv->init_sum.cmdq_read_ptr, priv->init_sum.cmdq_write_ptr,
					 priv->init_sum.msgq_read_ptr, priv->init_sum.msgq_write_ptr);
				dev_info(dev,
					 "volt_nv: GSP static: name=\"%.63s\" fb=%llu MiB regions=%u bar1_pde=0x%llx bar2_pde=0x%llx nonWprOff=0x%llx frtsOff=0x%llx\n",
					 (const char *)sc->gpu_name,
					 (unsigned long long)(sc->fb_length >> 20),
					 sc->num_fb_regions,
					 (unsigned long long)sc->bar1_pde_base,
					 (unsigned long long)sc->bar2_pde_base,
					 (unsigned long long)sc->non_wpr_heap_offset,
					 (unsigned long long)sc->frts_offset);
				dev_info(dev,
					 "volt_nv: GSP handles: client=0x%08x dev=0x%08x subdev=0x%08x vbios=%02x.%02x.%02x.%02x.%02x sku_board=0x%x pdi=0x%llx\n",
					 sc->internal_client, sc->internal_device, sc->internal_subdevice,
					 (sc->vbios_revision >> 24) & 0xff,
					 (sc->vbios_revision >> 16) & 0xff,
					 (sc->vbios_revision >> 8) & 0xff,
					 sc->vbios_revision & 0xff,
					 sc->vbios_oem_revision & 0xff,
					 sc->sku_board_id,
					 (unsigned long long)sc->pdi);

				if (probe_controls) {
					int pret;
					u32 ei;
					const struct volt_rm_probe_summary *rp = &priv->rm_probe;

					memset(&priv->rm_probe, 0, sizeof(priv->rm_probe));
					pret = volt_nv_linux_probe_rm_controls(
						ops,
						priv->cmdq_cpu, priv->cmdq_bytes,
						priv->elem_buf, VOLT_ELEM_BUF_BYTES,
						priv->rpc_scratch, VOLT_RPC_SCRATCH_BYTES,
						&priv->init_sum, &priv->rm_probe);
					dev_info(dev,
						 "volt_nv: RM controls probe (ret=%d): pstate=P%u(ok=%u,st=0x%x) temp=%d.%01dC(ok=%u,sensors=%u,st=0x%x) clk=[gpc=%u,mem=%u]MHz(mask=%u,st=0x%x) ce_stub=0x%x(st=0x%x)\n",
						 pret,
						 rp->pstate, rp->pstate_valid, rp->pstate_status,
						 rp->temp_millic / 1000,
						 (rp->temp_millic >= 0 ? rp->temp_millic : -rp->temp_millic) % 1000 / 100,
						 rp->temp_valid, rp->therm_sensors, rp->therm_status,
						 rp->gpc_mhz, rp->mem_mhz, rp->clk_valid, rp->clk_status,
						 rp->stubbed_ce_mask, rp->ce_db_status);
					dev_info(dev,
						 "volt_nv: RM display(st=0x%x): heads=%u winMask=0x%x feCap=0x%x edpMask=0x%x dispCh=%u mux=[ext=%u,int=%u]\n",
						 rp->disp_status,
						 rp->disp.num_heads, rp->disp.window_present_mask,
						 rp->disp.fe_hw_sys_cap, rp->disp.edp_mask,
						 rp->disp.num_disp_channels,
						 rp->disp.external_mux_supported,
						 rp->disp.internal_mux_supported);
					dev_info(dev,
						 "volt_nv: RM GR0 buffers(st=0x%x): main=%u(align=%u) pm=%u patch=%u bundle=%u pagepool=%u attrib=%u rtv=%u fecs=%u\n",
						 rp->gr_buf_status,
						 rp->gr0.main_size, rp->gr0.main_align,
						 rp->gr0.pm_size, rp->gr0.patch_size,
						 rp->gr0.bundle_cb_size, rp->gr0.pagepool_size,
						 rp->gr0.attrib_cb_size, rp->gr0.rtv_cb_size,
						 rp->gr0.fecs_event_size);
					dev_info(dev,
						 "volt_nv: RM FIFO engines(st=0x%x): count=%u\n",
						 rp->fifo_status, rp->num_engines);
					for (ei = 0; ei < rp->num_engines && ei < VOLT_MAX_FIFO_ENGINES; ei++) {
						const struct volt_fifo_engine_entry *e = &rp->engines[ei];

						dev_info(dev,
							 "volt_nv:   eng[%02u] name=\"%.15s\" rmType=%u runlist=%u rlPri=0x%x chram=0x%x host=%u pbdma=%u[%u,%u]\n",
							 ei, (const char *)e->engine_name,
							 e->rm_engine_type, e->runlist,
							 e->runlist_pri_base, e->chram_pri_base,
							 e->is_host_driven, e->num_pbdmas,
							 e->pbdma_ids[0], e->pbdma_ids[1]);
					}
				}

				/* Log GSP-reported FB regions and initialize Blackwell MMU V3 + BAR1 1:1 mapping. */
				{
					u32 ri;
					u64 bar1_len = (u64)pci_resource_len(priv->pdev, 1);
					u64 probe_va = 0;
					int mret;

					for (ri = 0; ri < sc->num_fb_regions && ri < VOLT_FB_REGION_MAX; ri++) {
						const struct volt_fb_region_info *r = &sc->fb_regions[ri];

						dev_info(dev,
							 "volt_nv:   fb_region[%u] [0x%llx..0x%llx] rsvd=0x%llx tag=%u flags=0x%x\n",
							 ri,
							 (unsigned long long)r->base,
							 (unsigned long long)r->limit,
							 (unsigned long long)r->reserved,
							 r->tag, r->flags);
					}
					memset(&priv->vram_pool, 0, sizeof(priv->vram_pool));
					memset(&priv->bar1_state, 0, sizeof(priv->bar1_state));
					mret = volt_nv_linux_init_mmu_bar1(
						ops, sc, bar1_len,
						&priv->vram_pool, &priv->bar1_state,
						&priv->client_heap_base, &priv->client_heap_limit,
						&probe_va);
					if (mret == 0) {
						void __iomem *b1_probe;
						u32 got_bar1 = 0, got_pramin = 0, flush_rd = 0;
						int pr_ok = 0;

						dev_info(dev,
							 "volt_nv: MMU V3 BAR1 1:1 active! mapped=%llu MiB doorbell_off=0x%llx pd1=0x%llx pd0=0x%llx(%u pgs) pool=[0x%llx..0x%llx] client=[0x%llx..0x%llx]\n",
							 (unsigned long long)(priv->bar1_state.vram_mapped >> 20),
							 (unsigned long long)priv->bar1_state.doorbell_bar1_off,
							 (unsigned long long)priv->bar1_state.pd1_pa,
							 (unsigned long long)priv->bar1_state.pd0_pa,
							 priv->bar1_state.n_pd0,
							 (unsigned long long)priv->vram_pool.base,
							 (unsigned long long)(priv->vram_pool.base + ((u64)priv->vram_pool.total_pages << 12) - 1),
							 (unsigned long long)priv->client_heap_base,
							 (unsigned long long)priv->client_heap_limit);

						b1_probe = ioremap_wc(pci_resource_start(priv->pdev, 1) + probe_va, PAGE_SIZE);
						if (b1_probe) {
							volt_nv_linux_vram_wr32(ops, probe_va, 0x6a102b1aU);
							got_bar1 = readl(b1_probe);
							writel(0x51de0ba1U, b1_probe + 4);
							flush_rd = readl(b1_probe + 4);
							(void)flush_rd;
							volt_nv_linux_vram_rd32(ops, probe_va + 4, &got_pramin);
							volt_nv_linux_vram_wr32(ops, probe_va, 0);
							volt_nv_linux_vram_wr32(ops, probe_va + 4, 0);
							iounmap(b1_probe);
							pr_ok = (got_bar1 == 0x6a102b1aU && got_pramin == 0x51de0ba1U);
						}
						dev_info(dev,
							 "volt_nv: BAR1<->PRAMIN live check @ 0x%llx: %s (pramin->bar1=0x%08x want 0x6a102b1a, bar1->pramin=0x%08x want 0x51de0ba1)\n",
							 (unsigned long long)probe_va,
							 pr_ok ? "PASS" : "FAIL",
							 got_bar1, got_pramin);

						/* Run live Blackwell Copy Engine H2D + D2H hardware DMA self-test. */
						if (pr_ok) {
							u32 ce_idx = 4, ce_rl = 13;
							u32 ei;
							void __iomem *db_map;
							u8 *ce_cpu;
							dma_addr_t ce_dma = 0;
							struct volt_ce_dma_result ce_res;
							int cret;

							/* Pick lowest exposed async non-GRCE copy engine from device info table if available. */
							for (ei = 0; ei < priv->rm_probe.num_engines && ei < VOLT_MAX_FIFO_ENGINES; ei++) {
								const struct volt_fifo_engine_entry *e = &priv->rm_probe.engines[ei];

								if (e->rm_engine_type >= 9 && e->rm_engine_type <= 28 && e->runlist != 0) {
									u32 idx = e->rm_engine_type - 9;

									if ((priv->rm_probe.stubbed_ce_mask & (1U << idx)) == 0) {
										ce_idx = idx;
										ce_rl = e->runlist;
										break;
									}
								}
							}

							db_map = ioremap(pci_resource_start(priv->pdev, 1) + priv->bar1_state.doorbell_bar1_off, PAGE_SIZE);
							ce_cpu = dma_alloc_coherent(dev, 64 * 1024, &ce_dma, GFP_KERNEL);
							if (db_map) {
								priv->doorbell_map = db_map;
								priv->ce_index = ce_idx;
								priv->ce_runlist = ce_rl;
								priv->ce_ready = true;
								dev_info(dev, "volt_nv: CE%u (rl=%u) ready for UAPI copies (doorbell BAR1+0x%llx)\n",
									 ce_idx, ce_rl,
									 (unsigned long long)priv->bar1_state.doorbell_bar1_off);
							}
							if (test_ce_dma && db_map && ce_cpu) {
								memset(ce_cpu, 0, 64 * 1024);
								memset(&ce_res, 0, sizeof(ce_res));
								cret = volt_nv_linux_ce_dma_selftest(
									ops,
									volt_bar1_doorbell_ring, db_map,
									priv->cmdq_cpu, priv->cmdq_bytes,
									priv->elem_buf, VOLT_ELEM_BUF_BYTES,
									priv->rpc_scratch, VOLT_RPC_SCRATCH_BYTES,
									ce_cpu, (u64)ce_dma, 64 * 1024,
									ce_idx, ce_rl,
									&priv->vram_pool, &priv->init_sum,
									&ce_res);
								dev_info(dev,
									 "volt_nv: CE%u (rl=%u) H2D+D2H DMA self-test: %s (ret=%d, step=%u, rm_st=0x%x, token=0x%08x, mthd=%u B, sema=0x%08x, checked=%u, mismatch=%u, vram=[0x%08x..0x%08x], free_st=0x%x, %u us)\n",
									 ce_res.ce_index, ce_res.runlist,
									 (cret == 0 && ce_res.passed) ? "PASS" : "FAIL",
									 cret, ce_res.step, ce_res.rm_status,
									 ce_res.work_submit_token, ce_res.mthd_buf_size,
									 ce_res.sema_value, ce_res.dwords_checked,
									 ce_res.dwords_mismatched,
									 ce_res.vram_word0, ce_res.vram_word_last,
									 ce_res.free_status, ce_res.elapsed_us);
							} else if (test_ce_dma) {
								dev_err(dev, "volt_nv: CE DMA self-test alloc/ioremap failed\n");
							}
							if (ce_cpu)
								dma_free_coherent(dev, 64 * 1024, ce_cpu, ce_dma);
							if (db_map && !priv->ce_ready)
								iounmap(db_map);
						}
					} else {
						dev_err(dev, "volt_nv: init_mmu_bar1 failed: %d\n", mret);
					}
				}
			} else {
				const u64 *lrm = (const u64 *)(priv->meta_cpu + 0x24000);
				u64 prm = put_rm;
				u32 ri;

				dma_rmb();
				for (ri = prm > 200 ? (u32)(prm - 199) : 1; ri <= prm && ri < 8192; ri++)
					dev_info(dev, "volt_nv: LOGRM[%u]=%016llx\n", ri, READ_ONCE(lrm[ri]));
				dev_info(dev,
					 "volt_nv: GSP-RM init poll FAILED (ret=%d, status=0x%x, resp=%u B, msgs=%u, last=0x%x, cmdq=[t=%u,h=%u], msgq=[t=%u,h=%u], CPUCTL=0x%x, MBOX0=0x%x, SW37=0x%x, LOG=[init=%llu,intr=%llu,rm=%llu,root=%llu])\n",
					 ret, priv->init_sum.gsp_init_status,
					 priv->init_sum.gsp_init_resp_bytes,
					 priv->init_sum.msgs_received,
					 priv->init_sum.last_rpc_fn,
					 priv->init_sum.cmdq_read_ptr, priv->init_sum.cmdq_write_ptr,
					 priv->init_sum.msgq_read_ptr, priv->init_sum.msgq_write_ptr,
					 post_cpuctl, post_mbox0, post_sw37,
					 (unsigned long long)put_init, (unsigned long long)put_intr,
					 (unsigned long long)put_rm, (unsigned long long)put_root);
			}
		}
	}

	vfree(page_dmas_u64);
	if (ucodes_fw)
		release_firmware(ucodes_fw);
	release_firmware(fmc_fw);
	release_firmware(bl_fw);
	release_firmware(gsp_fw);
	return 0;

out_err:
	vfree(page_dmas_u64);
	volt_free_gsp_dma(priv);
out_release_fw:
	if (ucodes_fw)
		release_firmware(ucodes_fw);
	if (fmc_fw)
		release_firmware(fmc_fw);
	if (bl_fw)
		release_firmware(bl_fw);
	if (gsp_fw)
		release_firmware(gsp_fw);
	return ret;
}

/* ---- /dev/volt_nv file operations ---- */

static struct volt_uapi_alloc *volt_uapi_find(struct volt_nv_priv *priv, u32 handle)
{
	if (handle == 0 || handle > VOLT_MAX_ALLOCS)
		return NULL;
	if (!priv->allocs[handle - 1].used)
		return NULL;
	return &priv->allocs[handle - 1];
}

static int volt_uapi_open(struct inode *inode, struct file *file)
{
	struct miscdevice *misc = file->private_data;
	struct volt_nv_priv *priv = container_of(misc, struct volt_nv_priv, miscdev);

	file->private_data = priv;
	return 0;
}

static struct volt_uapi_vm *volt_uapi_get_or_create_vm(struct volt_nv_priv *priv,
						       struct file *file,
						       int *out_ret)
{
	int i, free_idx = -1;
	u32 rm_st = 0;
	int ret;

	for (i = 0; i < VOLT_MAX_VMS; i++) {
		if (priv->vms[i].used && priv->vms[i].owner == file) {
			*out_ret = 0;
			return &priv->vms[i];
		}
		if (!priv->vms[i].used && free_idx < 0)
			free_idx = i;
	}
	if (free_idx < 0) {
		*out_ret = -ENOMEM;
		return NULL;
	}
	if (!priv->gsp_running || !priv->bar1_state.active || !priv->cmdq_cpu ||
	    !priv->elem_buf || !priv->rpc_scratch) {
		*out_ret = -ENODEV;
		return NULL;
	}
	memset(&priv->vms[free_idx], 0, sizeof(priv->vms[free_idx]));
	ret = volt_nv_linux_vm_create(&priv->hal_ops, priv->cmdq_cpu, priv->cmdq_bytes,
				      priv->elem_buf, VOLT_ELEM_BUF_BYTES,
				      priv->rpc_scratch, VOLT_RPC_SCRATCH_BYTES,
				      &priv->vram_pool, &priv->init_sum, (u32)free_idx,
				      &priv->vms[free_idx].state, &rm_st);
	if (ret) {
		dev_err(&priv->pdev->dev,
			"volt_nv: vm_create slot=%d failed ret=%d rm_status=0x%x\n",
			free_idx, ret, rm_st);
		*out_ret = ret;
		return NULL;
	}
	priv->vms[free_idx].owner = file;
	priv->vms[free_idx].used = true;
	*out_ret = 0;
	return &priv->vms[free_idx];
}

static void volt_uapi_destroy_channel_locked(struct volt_nv_priv *priv,
					     struct volt_uapi_channel *ch)
{
	struct volt_uapi_vm *vm;

	if (!ch->used)
		return;
	vm = (ch->vm_slot < VOLT_MAX_VMS) ? &priv->vms[ch->vm_slot] : NULL;
	if (priv->gsp_running && priv->cmdq_cpu && priv->elem_buf && vm) {
		volt_nv_linux_channel_destroy(&priv->hal_ops, priv->cmdq_cpu,
					      priv->cmdq_bytes, priv->elem_buf,
					      VOLT_ELEM_BUF_BYTES, ch->buf_cpu,
					      64 * 1024, &priv->vram_pool,
					      &priv->init_sum, &vm->state, &ch->state);
	}
	if (ch->buf_cpu) {
		dma_free_coherent(&priv->pdev->dev, 64 * 1024, ch->buf_cpu, ch->buf_dma);
		ch->buf_cpu = NULL;
	}
	memset(ch, 0, sizeof(*ch));
}

static void volt_uapi_destroy_vm_locked(struct volt_nv_priv *priv,
					struct volt_uapi_vm *vm)
{
	if (!vm->used)
		return;
	if (priv->gsp_running && priv->cmdq_cpu && priv->elem_buf) {
		volt_nv_linux_vm_destroy(&priv->hal_ops, priv->cmdq_cpu,
					 priv->cmdq_bytes, priv->elem_buf,
					 VOLT_ELEM_BUF_BYTES, &priv->vram_pool,
					 &priv->init_sum, &vm->state);
	}
	memset(vm, 0, sizeof(*vm));
}

static int volt_uapi_release(struct inode *inode, struct file *file)
{
	struct volt_nv_priv *priv = file->private_data;
	int i;

	if (!priv)
		return 0;
	mutex_lock(&priv->uapi_lock);
	/* 1. Destroy persistent channels owned by this fd before VM and buffers. */
	for (i = 0; i < VOLT_MAX_CHANNELS; i++) {
		if (priv->channels[i].used && priv->channels[i].owner == file)
			volt_uapi_destroy_channel_locked(priv, &priv->channels[i]);
	}
	/* 2. Destroy fd's GPU VM (releases RM client + all tracked VAS page tables). */
	for (i = 0; i < VOLT_MAX_VMS; i++) {
		if (priv->vms[i].used && priv->vms[i].owner == file)
			volt_uapi_destroy_vm_locked(priv, &priv->vms[i]);
	}
	/* 3. Free remaining buffer allocations owned by this fd. */
	for (i = 0; i < VOLT_MAX_ALLOCS; i++) {
		struct volt_uapi_alloc *a = &priv->allocs[i];

		if (!a->used || a->owner != file)
			continue;
		if (a->is_vram) {
			volt_nv_linux_vram_pool_free(&priv->vram_pool, a->dma_addr, a->size);
		} else if (a->cpu) {
			dma_free_coherent(&priv->pdev->dev, (size_t)a->size, a->cpu,
					  (dma_addr_t)a->dma_addr);
		}
		memset(a, 0, sizeof(*a));
	}
	mutex_unlock(&priv->uapi_lock);
	return 0;
}

static int volt_uapi_query(struct volt_nv_priv *priv, unsigned long arg)
{
	struct volt_uapi_query_device q;

	memset(&q, 0, sizeof(q));
	q.uapi_major = VOLT_NV_UAPI_MAJOR;
	q.uapi_minor = VOLT_NV_UAPI_MINOR;
	q.pci_vendor_id = priv->pdev->vendor;
	q.pci_device_id = priv->pdev->device;
	q.pci_sub_vendor_id = priv->pdev->subsystem_vendor;
	q.pci_sub_device_id = priv->pdev->subsystem_device;
	q.pci_revision = priv->pdev->revision;
	q.arch_id = priv->arch_id;
	q.impl_id = priv->impl_id;
	q.gsp_ready = priv->init_sum.init_done;
	q.vram_bytes = priv->vram_bytes;
	q.bar0_bytes = (u64)pci_resource_len(priv->pdev, 0);
	q.bar1_bytes = (u64)pci_resource_len(priv->pdev, 1);
	memcpy(q.gpu_name, priv->init_sum.static_cfg.gpu_name, sizeof(q.gpu_name));
	q.fb_heap_base = priv->client_heap_base;
	q.fb_heap_limit = priv->client_heap_limit;
	if (copy_to_user((void __user *)arg, &q, sizeof(q)))
		return -EFAULT;
	return 0;
}

static int volt_uapi_telemetry(struct volt_nv_priv *priv, unsigned long arg)
{
	struct volt_uapi_telemetry t;

	memset(&t, 0, sizeof(t));
	mutex_lock(&priv->uapi_lock);
	/* Refresh live P-state / temperature / clocks through GSP-RM. */
	if (priv->gsp_running && priv->cmdq_cpu && priv->elem_buf && priv->rpc_scratch) {
		volt_nv_linux_query_telemetry(&priv->hal_ops, priv->cmdq_cpu,
					      priv->cmdq_bytes, priv->elem_buf,
					      VOLT_ELEM_BUF_BYTES, priv->rpc_scratch,
					      VOLT_RPC_SCRATCH_BYTES, &priv->init_sum,
					      &priv->rm_probe);
	}
	if (priv->rm_probe.pstate_valid) {
		t.valid_mask |= VOLT_TELEM_VALID_PSTATE;
		t.pstate = priv->rm_probe.pstate;
	}
	if (priv->rm_probe.temp_valid) {
		t.valid_mask |= VOLT_TELEM_VALID_TEMP;
		t.temp_millic = priv->rm_probe.temp_millic;
	}
	if (priv->rm_probe.clk_valid) {
		t.valid_mask |= VOLT_TELEM_VALID_GPC_CLK | VOLT_TELEM_VALID_MEM_CLK;
		t.gpc_mhz = priv->rm_probe.gpc_mhz;
		t.mem_mhz = priv->rm_probe.mem_mhz;
	}
	mutex_unlock(&priv->uapi_lock);
	if (copy_to_user((void __user *)arg, &t, sizeof(t)))
		return -EFAULT;
	return 0;
}

static int volt_uapi_mem_alloc(struct volt_nv_priv *priv, struct file *file, unsigned long arg)
{
	struct volt_uapi_mem_alloc a;
	struct volt_uapi_alloc *slot = NULL;
	u64 rounded, align;
	bool is_vram;
	int i, ret = 0;

	if (copy_from_user(&a, (void __user *)arg, sizeof(a)))
		return -EFAULT;
	is_vram = (a.flags & VOLT_MEM_FLAG_VRAM) != 0;
	if (is_vram == ((a.flags & VOLT_MEM_FLAG_SYSMEM) != 0))
		return -EINVAL;
	if (a.size == 0 || a.size > (64ULL << 20))
		return -EINVAL;
	align = a.align ? a.align : PAGE_SIZE;
	if ((align & (align - 1)) != 0 || align > (2ULL << 20))
		return -EINVAL;
	rounded = PAGE_ALIGN(a.size);

	mutex_lock(&priv->uapi_lock);
	for (i = 0; i < VOLT_MAX_ALLOCS; i++) {
		if (!priv->allocs[i].used) {
			slot = &priv->allocs[i];
			break;
		}
	}
	if (!slot) {
		ret = -ENOMEM;
		goto out_unlock;
	}
	memset(slot, 0, sizeof(*slot));
	slot->is_vram = is_vram;
	slot->size = rounded;
	if (is_vram) {
		u64 fb_pa = 0;

		if (!priv->bar1_state.active) {
			ret = -ENODEV;
			goto out_unlock;
		}
		ret = volt_nv_linux_vram_pool_alloc(&priv->hal_ops, &priv->vram_pool,
						    a.size, align, &fb_pa);
		if (ret)
			goto out_unlock;
		slot->dma_addr = fb_pa;
		a.gpu_va = fb_pa;
	} else {
		dma_addr_t dma = 0;
		void *cpu = dma_alloc_coherent(&priv->pdev->dev, (size_t)rounded, &dma, GFP_KERNEL);

		if (!cpu) {
			ret = -ENOMEM;
			goto out_unlock;
		}
		memset(cpu, 0, (size_t)rounded);
		slot->cpu = cpu;
		slot->dma_addr = (u64)dma;
		a.gpu_va = (u64)dma;
	}
	slot->owner = file;
	slot->used = true;
	a.handle = (u32)(slot - priv->allocs) + 1;
	a.dma_addr = slot->dma_addr;
	a.mmap_offset = ((u64)a.handle) << 32;
	if (copy_to_user((void __user *)arg, &a, sizeof(a)))
		ret = -EFAULT;
out_unlock:
	if (ret && slot && slot->used) {
		/* copy_to_user failed after a live allocation: roll back below via free path */
		if (slot->is_vram) {
			volt_nv_linux_vram_pool_free(&priv->vram_pool, slot->dma_addr, slot->size);
		} else if (slot->cpu) {
			dma_free_coherent(&priv->pdev->dev, (size_t)slot->size, slot->cpu,
					  (dma_addr_t)slot->dma_addr);
		}
		memset(slot, 0, sizeof(*slot));
	}
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static int volt_uapi_mem_free(struct volt_nv_priv *priv, unsigned long arg)
{
	struct volt_uapi_mem_free f;
	struct volt_uapi_alloc *a;
	int ret = 0;

	if (copy_from_user(&f, (void __user *)arg, sizeof(f)))
		return -EFAULT;
	mutex_lock(&priv->uapi_lock);
	a = volt_uapi_find(priv, f.handle);
	if (!a) {
		ret = -EINVAL;
	} else {
		if (a->is_vram) {
			volt_nv_linux_vram_pool_free(&priv->vram_pool, a->dma_addr, a->size);
		} else if (a->cpu) {
			dma_free_coherent(&priv->pdev->dev, (size_t)a->size, a->cpu,
					  (dma_addr_t)a->dma_addr);
		}
		memset(a, 0, sizeof(*a));
	}
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static int volt_uapi_ce_copy(struct volt_nv_priv *priv, unsigned long arg)
{
	struct volt_uapi_ce_copy c;
	struct volt_ce_copy_result res;
	struct volt_uapi_alloc *src, *dst;
	int ret;

	if (copy_from_user(&c, (void __user *)arg, sizeof(c)))
		return -EFAULT;
	if (c.size == 0 || c.size > 64 * 1024)
		return -EINVAL;
	memset(&res, 0, sizeof(res));
	mutex_lock(&priv->uapi_lock);
	src = volt_uapi_find(priv, c.src_handle);
	dst = volt_uapi_find(priv, c.dst_handle);
	if (!src || !dst || (u64)c.src_offset + c.size > src->size ||
	    (u64)c.dst_offset + c.size > dst->size) {
		ret = -EINVAL;
		goto out;
	}
	if (!priv->ce_ready || !priv->doorbell_map || !priv->gsp_running) {
		ret = -ENODEV;
		goto out;
	}
	if (!priv->ce_buf) {
		priv->ce_buf = dma_alloc_coherent(&priv->pdev->dev, 64 * 1024,
						   &priv->ce_buf_dma, GFP_KERNEL);
		if (!priv->ce_buf) {
			ret = -ENOMEM;
			goto out;
		}
	}
	memset(priv->ce_buf, 0, 64 * 1024);
	ret = volt_nv_linux_ce_copy(&priv->hal_ops, volt_bar1_doorbell_ring,
				    priv->doorbell_map, priv->cmdq_cpu, priv->cmdq_bytes,
				    priv->elem_buf, VOLT_ELEM_BUF_BYTES, priv->rpc_scratch,
				    VOLT_RPC_SCRATCH_BYTES, priv->ce_buf,
				    (u64)priv->ce_buf_dma, 64 * 1024, priv->ce_index,
				    priv->ce_runlist, &priv->vram_pool, &priv->init_sum,
				    src->is_vram ? 1 : 0, src->dma_addr + c.src_offset,
				    dst->is_vram ? 1 : 0, dst->dma_addr + c.dst_offset,
				    c.size, c.timeout_ms, &res);
	if (ret)
		dev_err(&priv->pdev->dev,
			"volt_nv: CE copy failed ret=%d step=%u rm_status=0x%x token=0x%08x sema=0x%08x free=0x%x %u us (src h=%u vid=%u dma=0x%llx off=%u, dst h=%u vid=%u dma=0x%llx off=%u, size=%u)\n",
			ret, res.step, res.rm_status, res.work_submit_token,
			res.sema_value, res.free_status, res.elapsed_us,
			c.src_handle, src->is_vram, (unsigned long long)(src->dma_addr + c.src_offset), c.src_offset,
			c.dst_handle, dst->is_vram, (unsigned long long)(dst->dma_addr + c.dst_offset), c.dst_offset,
			c.size);
	c.status = (ret == 0) ? 0 : (res.rm_status ? res.rm_status : (u32)(-ret));
	c.elapsed_us = res.elapsed_us;
	c.fence_value = res.sema_value;
	if (copy_to_user((void __user *)arg, &c, sizeof(c)) && ret == 0)
		ret = -EFAULT;
out:
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static int volt_uapi_vm_bind(struct volt_nv_priv *priv, struct file *file, unsigned long arg)
{
	struct volt_uapi_vm_bind b;
	struct volt_uapi_vm *vm;
	int ret = 0;

	if (copy_from_user(&b, (void __user *)arg, sizeof(b)))
		return -EFAULT;
	if (b.vm_id != 0 || b.size == 0 || b.size > (64ULL << 20) ||
	    (b.gpu_va & ~PAGE_MASK) != 0 || (b.size & ~PAGE_MASK) != 0 ||
	    b.gpu_va < VOLT_USER_VA_MIN || b.gpu_va + b.size < b.gpu_va ||
	    b.gpu_va + b.size > VOLT_USER_VA_MAX + PAGE_SIZE)
		return -EINVAL;
	if (b.op != VOLT_VM_BIND_OP_MAP && b.op != VOLT_VM_BIND_OP_UNMAP)
		return -EINVAL;

	mutex_lock(&priv->uapi_lock);
	vm = volt_uapi_get_or_create_vm(priv, file, &ret);
	if (!vm)
		goto out;
	if (b.op == VOLT_VM_BIND_OP_MAP) {
		struct volt_uapi_alloc *a = volt_uapi_find(priv, b.handle);

		if (!a || a->owner != file || (b.obj_offset & ~PAGE_MASK) != 0 ||
		    b.obj_offset + b.size < b.obj_offset || b.obj_offset + b.size > a->size) {
			ret = -EINVAL;
			goto out;
		}
		ret = volt_nv_linux_vm_bind(&priv->hal_ops, &priv->vram_pool, &vm->state,
					    0, a->is_vram ? 0 : 1,
					    (b.flags & VOLT_VM_BIND_FLAG_READONLY) ? 1 : 0,
					    b.gpu_va, a->dma_addr + b.obj_offset, b.size);
	} else {
		ret = volt_nv_linux_vm_bind(&priv->hal_ops, &priv->vram_pool, &vm->state,
					    1, 0, 0, b.gpu_va, 0, b.size);
	}
out:
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static int volt_uapi_channel_create(struct volt_nv_priv *priv, struct file *file,
				    unsigned long arg)
{
	struct volt_uapi_channel_create c;
	struct volt_uapi_vm *vm;
	struct volt_uapi_channel *ch = NULL;
	int i, ch_slot = -1, ret = 0;
	u32 rm_st = 0;

	if (copy_from_user(&c, (void __user *)arg, sizeof(c)))
		return -EFAULT;
	if (c.vm_id != 0 || c.flags != 0)
		return -EINVAL;
	if (c.engine_type != VOLT_ENGINE_CE)
		return -EOPNOTSUPP;

	mutex_lock(&priv->uapi_lock);
	if (!priv->ce_ready || !priv->doorbell_map || !priv->gsp_running) {
		ret = -ENODEV;
		goto out;
	}
	vm = volt_uapi_get_or_create_vm(priv, file, &ret);
	if (!vm)
		goto out;
	for (i = 0; i < VOLT_MAX_CHANNELS; i++) {
		if (!priv->channels[i].used) {
			ch_slot = i;
			ch = &priv->channels[i];
			break;
		}
	}
	if (!ch) {
		ret = -ENOMEM;
		goto out;
	}
	memset(ch, 0, sizeof(*ch));
	ch->buf_cpu = dma_alloc_coherent(&priv->pdev->dev, 64 * 1024, &ch->buf_dma, GFP_KERNEL);
	if (!ch->buf_cpu) {
		ret = -ENOMEM;
		goto out;
	}
	memset(ch->buf_cpu, 0, 64 * 1024);
	ret = volt_nv_linux_channel_create(&priv->hal_ops, priv->cmdq_cpu, priv->cmdq_bytes,
					   priv->elem_buf, VOLT_ELEM_BUF_BYTES,
					   priv->rpc_scratch, VOLT_RPC_SCRATCH_BYTES,
					   ch->buf_cpu, (u64)ch->buf_dma, 64 * 1024,
					   priv->ce_index, priv->ce_runlist, &priv->vram_pool,
					   &priv->init_sum, &vm->state, (u32)ch_slot,
					   c.engine_type, &ch->state, &rm_st);
	if (ret) {
		dev_err(&priv->pdev->dev,
			"volt_nv: channel_create slot=%d failed ret=%d rm_status=0x%x\n",
			ch_slot, ret, rm_st);
		dma_free_coherent(&priv->pdev->dev, 64 * 1024, ch->buf_cpu, ch->buf_dma);
		memset(ch, 0, sizeof(*ch));
		goto out;
	}
	ch->owner = file;
	ch->vm_slot = vm->state.slot;
	ch->used = true;

	c.channel_id = (u32)ch_slot + 1;
	c.engine_class = ch->state.engine_class;
	c.subchannel = ch->state.subchannel;
	c.work_submit_token = ch->state.work_submit_token;
	c.gpfifo_entries = ch->state.gpfifo_entries;
	if (copy_to_user((void __user *)arg, &c, sizeof(c))) {
		volt_uapi_destroy_channel_locked(priv, ch);
		ret = -EFAULT;
	}
out:
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static int volt_uapi_channel_destroy(struct volt_nv_priv *priv, struct file *file,
				     unsigned long arg)
{
	struct volt_uapi_channel_destroy d;
	struct volt_uapi_channel *ch;
	int ret = 0;

	if (copy_from_user(&d, (void __user *)arg, sizeof(d)))
		return -EFAULT;
	if (d.channel_id == 0 || d.channel_id > VOLT_MAX_CHANNELS)
		return -EINVAL;

	mutex_lock(&priv->uapi_lock);
	ch = &priv->channels[d.channel_id - 1];
	if (!ch->used || ch->owner != file) {
		ret = -EINVAL;
	} else {
		volt_uapi_destroy_channel_locked(priv, ch);
	}
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static int volt_uapi_submit(struct volt_nv_priv *priv, struct file *file, unsigned long arg)
{
	struct volt_uapi_submit s;
	struct volt_uapi_pushbuf_entry entries[VOLT_SUBMIT_MAX_ENTRIES];
	struct volt_uapi_channel *ch;
	u64 fence = 0, completed = 0;
	u32 elapsed_us = 0;
	int ret;

	if (copy_from_user(&s, (void __user *)arg, sizeof(s)))
		return -EFAULT;
	if (s.channel_id == 0 || s.channel_id > VOLT_MAX_CHANNELS ||
	    s.num_entries == 0 || s.num_entries > VOLT_SUBMIT_MAX_ENTRIES ||
	    s.entries_ptr == 0)
		return -EINVAL;
	if (copy_from_user(entries, (const void __user *)(uintptr_t)s.entries_ptr,
			   s.num_entries * sizeof(entries[0])))
		return -EFAULT;

	mutex_lock(&priv->uapi_lock);
	ch = &priv->channels[s.channel_id - 1];
	if (!ch->used || ch->owner != file || !ch->buf_cpu || !priv->doorbell_map) {
		ret = -EINVAL;
		goto out;
	}
	ret = volt_nv_linux_channel_submit(&priv->hal_ops, volt_bar1_doorbell_ring,
					   priv->doorbell_map, ch->buf_cpu, 64 * 1024,
					   &ch->state, entries, s.num_entries,
					   (s.flags & VOLT_SUBMIT_FLAG_SYNC) ? 1 : 0,
					   s.timeout_ms, &fence, &completed, &elapsed_us);
	if (ret && ret != -EBUSY)
		dev_err(&priv->pdev->dev,
			"volt_nv: submit ch=%u ret=%d fence=%llu completed=%llu %u us\n",
			s.channel_id, ret, (unsigned long long)fence,
			(unsigned long long)completed, elapsed_us);
	s.fence = fence;
	s.completed_fence = completed;
	s.elapsed_us = elapsed_us;
	if (copy_to_user((void __user *)arg, &s, sizeof(s)) && ret == 0)
		ret = -EFAULT;
out:
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static int volt_uapi_wait(struct volt_nv_priv *priv, struct file *file, unsigned long arg)
{
	struct volt_uapi_wait w;
	struct volt_uapi_channel *ch;
	u64 completed = 0;
	u32 elapsed_us = 0;
	int ret;

	if (copy_from_user(&w, (void __user *)arg, sizeof(w)))
		return -EFAULT;
	if (w.channel_id == 0 || w.channel_id > VOLT_MAX_CHANNELS)
		return -EINVAL;

	mutex_lock(&priv->uapi_lock);
	ch = &priv->channels[w.channel_id - 1];
	if (!ch->used || ch->owner != file || !ch->buf_cpu) {
		ret = -EINVAL;
		goto out;
	}
	ret = volt_nv_linux_channel_wait(&priv->hal_ops, ch->buf_cpu, 64 * 1024,
					 &ch->state, w.fence, w.timeout_ms,
					 &completed, &elapsed_us);
	w.completed_fence = completed;
	w.elapsed_us = elapsed_us;
	if (copy_to_user((void __user *)arg, &w, sizeof(w)) && ret == 0)
		ret = -EFAULT;
out:
	mutex_unlock(&priv->uapi_lock);
	return ret;
}

static long volt_uapi_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	struct volt_nv_priv *priv = file->private_data;

	switch (cmd) {
	case VOLT_NV_IOCTL_QUERY_DEVICE:
		return volt_uapi_query(priv, arg);
	case VOLT_NV_IOCTL_TELEMETRY:
		return volt_uapi_telemetry(priv, arg);
	case VOLT_NV_IOCTL_MEM_ALLOC:
		return volt_uapi_mem_alloc(priv, file, arg);
	case VOLT_NV_IOCTL_MEM_FREE:
		return volt_uapi_mem_free(priv, arg);
	case VOLT_NV_IOCTL_CE_COPY:
		return volt_uapi_ce_copy(priv, arg);
	case VOLT_NV_IOCTL_VM_BIND:
		return volt_uapi_vm_bind(priv, file, arg);
	case VOLT_NV_IOCTL_CHANNEL_CREATE:
		return volt_uapi_channel_create(priv, file, arg);
	case VOLT_NV_IOCTL_CHANNEL_DESTROY:
		return volt_uapi_channel_destroy(priv, file, arg);
	case VOLT_NV_IOCTL_SUBMIT:
		return volt_uapi_submit(priv, file, arg);
	case VOLT_NV_IOCTL_WAIT:
		return volt_uapi_wait(priv, file, arg);
	default:
		return -ENOTTY;
	}
}

static int volt_uapi_mmap(struct file *file, struct vm_area_struct *vma)
{
	struct volt_nv_priv *priv = file->private_data;
	unsigned long pgoff = vma->vm_pgoff;
	u32 handle = (u32)(pgoff >> 20);
	unsigned long inner_pgoff = pgoff & ((1UL << 20) - 1);
	struct volt_uapi_alloc *a;
	unsigned long phys_pfn;
	pgprot_t prot;

	if (handle == 0 || handle > VOLT_MAX_ALLOCS)
		return -EINVAL;
	a = &priv->allocs[handle - 1];
	if (!a->used)
		return -EINVAL;
	if (((u64)inner_pgoff << PAGE_SHIFT) + (vma->vm_end - vma->vm_start) > a->size)
		return -EINVAL;
	if (a->is_vram) {
		phys_pfn = (pci_resource_start(priv->pdev, 1) >> PAGE_SHIFT) +
			   (unsigned long)(a->dma_addr >> PAGE_SHIFT) + inner_pgoff;
		prot = pgprot_writecombine(vma->vm_page_prot);
		vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTCOPY);
		return remap_pfn_range(vma, vma->vm_start, phys_pfn,
				       vma->vm_end - vma->vm_start, prot);
	} else {
		unsigned long saved_pgoff = vma->vm_pgoff;
		int mret;

		vma->vm_pgoff = inner_pgoff;
		mret = dma_mmap_coherent(&priv->pdev->dev, vma, a->cpu,
					 (dma_addr_t)a->dma_addr, (size_t)a->size);
		if (mret)
			vma->vm_pgoff = saved_pgoff;
		return mret;
	}
}

static const struct file_operations volt_uapi_fops = {
	.owner = THIS_MODULE,
	.open = volt_uapi_open,
	.release = volt_uapi_release,
	.unlocked_ioctl = volt_uapi_ioctl,
	.compat_ioctl = volt_uapi_ioctl,
	.mmap = volt_uapi_mmap,
};

static int volt_nv_pci_probe(struct pci_dev *pdev,
			     const struct pci_device_id *id)
{
	struct volt_nv_priv *priv;
	struct volt_linux_hal_ops ops;
	struct volt_probe_summary summary;
	int ret;

	(void)id;

	priv = devm_kzalloc(&pdev->dev, sizeof(*priv), GFP_KERNEL);
	if (!priv)
		return -ENOMEM;

	priv->pdev = pdev;

	ret = pcim_enable_device(pdev);
	if (ret) {
		dev_err(&pdev->dev, "volt_nv: pcim_enable_device failed: %d\n", ret);
		return ret;
	}
	pci_set_master(pdev);

	priv->bar0_len = pci_resource_len(pdev, 0);
	if (priv->bar0_len < 0x200000) {
		dev_err(&pdev->dev, "volt_nv: BAR0 too small (%pa)\n", &priv->bar0_len);
		return -ENODEV;
	}

	priv->bar0 = pcim_iomap(pdev, 0, priv->bar0_len);
	if (!priv->bar0) {
		dev_err(&pdev->dev, "volt_nv: pcim_iomap BAR0 failed\n");
		return -ENOMEM;
	}

	ops.ctx = priv;
	ops.bar0_len = (size_t)priv->bar0_len;
	ops.bar0_read32 = volt_bar0_read32;
	ops.bar0_write32 = volt_bar0_write32;
	ops.now_ns = volt_now_ns;
	ops.delay_us = volt_delay_us;
	ops.sleep_us = volt_sleep_us;
	ops.dma_alloc_coherent = volt_dma_alloc_coherent;
	ops.dma_free_coherent = volt_dma_free_coherent;
	priv->hal_ops = ops;

	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(47));
	if (ret) {
		dev_warn(&pdev->dev, "volt_nv: 47-bit DMA mask failed (%d), falling back\n", ret);
		dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
	}

	memset(&summary, 0, sizeof(summary));
	ret = volt_nv_linux_probe(&ops, pdev->device, &summary);
	if (ret) {
		dev_err(&pdev->dev,
			"volt_nv: Rust KMD probe failed for 10de:%04x: %d (BOOT_0=0x%08x, BOOT_42=0x%08x)\n",
			pdev->device, ret, summary.boot0, summary.boot42);
		return ret;
	}

	pci_set_drvdata(pdev, priv);

	dev_info(&pdev->dev,
		 "volt_nv: probed NVIDIA %s (arch=0x%02x impl=0x%x rev=%x.%x, gb20x=%u, hopper_boot=%u) PCI 10de:%04x\n",
		 volt_arch_name(summary.arch_kind),
		 summary.arch_id, summary.impl_id,
		 summary.major_rev, summary.minor_rev,
		 summary.is_blackwell_gb20x, summary.uses_hopper_gsp_boot,
		 pdev->device);

	dev_info(&pdev->dev,
		 "volt_nv: VRAM=%llu MiB, GSP RISCV_CPUCTL=0x%08x, WPR2=%s [0x%llx..0x%llx]\n",
		 (unsigned long long)(summary.vram_bytes >> 20),
		 summary.gsp_riscv_cpuctl,
		 summary.wpr_layout_ok ? "ok" : "unavailable",
		 (unsigned long long)summary.wpr2_start,
		 (unsigned long long)summary.wpr2_end);

	priv->vram_bytes = summary.vram_bytes;
	priv->arch_id = summary.arch_id;
	priv->impl_id = summary.impl_id;

	if (summary.is_blackwell_gb20x)
		volt_stage_and_boot_gb20x(priv, &ops, summary.vram_bytes);

	mutex_init(&priv->uapi_lock);
	priv->miscdev.name = "volt_nv";
	priv->miscdev.minor = MISC_DYNAMIC_MINOR;
	priv->miscdev.parent = &pdev->dev;
	priv->miscdev.fops = &volt_uapi_fops;
	priv->miscdev.mode = 0666;
	ret = misc_register(&priv->miscdev);
	if (ret) {
		dev_warn(&pdev->dev, "volt_nv: misc_register /dev/volt_nv failed: %d (UAPI unavailable)\n", ret);
	} else {
		priv->misc_registered = true;
		dev_info(&pdev->dev, "volt_nv: registered /dev/volt_nv (UAPI v%u.%u)\n",
			 VOLT_NV_UAPI_MAJOR, VOLT_NV_UAPI_MINOR);
	}

	return 0;
}

static void volt_nv_pci_remove(struct pci_dev *pdev)
{
	struct volt_nv_priv *priv = pci_get_drvdata(pdev);

	if (priv) {
		int ai;

		if (priv->misc_registered)
			misc_deregister(&priv->miscdev);
		for (ai = 0; ai < VOLT_MAX_CHANNELS; ai++)
			volt_uapi_destroy_channel_locked(priv, &priv->channels[ai]);
		for (ai = 0; ai < VOLT_MAX_VMS; ai++)
			volt_uapi_destroy_vm_locked(priv, &priv->vms[ai]);
		for (ai = 0; ai < VOLT_MAX_ALLOCS; ai++) {
			struct volt_uapi_alloc *a = &priv->allocs[ai];

			if (!a->used)
				continue;
			if (a->is_vram) {
				volt_nv_linux_vram_pool_free(&priv->vram_pool, a->dma_addr, a->size);
			} else if (a->cpu) {
				dma_free_coherent(&pdev->dev, (size_t)a->size, a->cpu, (dma_addr_t)a->dma_addr);
			}
			memset(a, 0, sizeof(*a));
		}
		if (priv->doorbell_map) {
			iounmap(priv->doorbell_map);
			priv->doorbell_map = NULL;
		}
		if (priv->ce_buf) {
			dma_free_coherent(&pdev->dev, 64 * 1024, priv->ce_buf, priv->ce_buf_dma);
			priv->ce_buf = NULL;
		}
		if (priv->bar1_state.active) {
			int bret = volt_nv_linux_fini_mmu_bar1(&priv->hal_ops,
							       &priv->vram_pool,
							       &priv->bar1_state);
			dev_info(&pdev->dev, "volt_nv: MMU V3 BAR1 restore on remove: ret=%d\n", bret);
		}
		if (priv->gsp_running && priv->cmdq_cpu && priv->elem_buf) {
			int sret = volt_nv_linux_gsp_suspend(&priv->hal_ops,
							     priv->cmdq_cpu, priv->cmdq_bytes,
							     priv->elem_buf, VOLT_ELEM_BUF_BYTES,
							     &priv->init_sum, 3000);
			dev_info(&pdev->dev, "volt_nv: GSP_SUSPEND on remove: ret=%d (MBOX0=0x%08x)\n",
				 sret, volt_bar0_read32(priv, 0x00110040));
			priv->gsp_running = false;
		}
		volt_free_gsp_dma(priv);
	}
	dev_info(&pdev->dev, "volt_nv: removing NVIDIA device 10de:%04x\n",
		 pdev->device);
}

static const struct pci_device_id volt_nv_pci_ids[] = {
	/* NVIDIA VGA-compatible controllers */
	{ PCI_VENDOR_ID_NVIDIA, PCI_ANY_ID, PCI_ANY_ID, PCI_ANY_ID,
	  PCI_CLASS_DISPLAY_VGA << 8, 0xffff00, 0 },
	/* NVIDIA 3D controllers */
	{ PCI_VENDOR_ID_NVIDIA, PCI_ANY_ID, PCI_ANY_ID, PCI_ANY_ID,
	  PCI_CLASS_DISPLAY_3D << 8, 0xffff00, 0 },
	{ 0, }
};
MODULE_DEVICE_TABLE(pci, volt_nv_pci_ids);

static struct pci_driver volt_nv_pci_driver = {
	.name = "volt_nv",
	.id_table = volt_nv_pci_ids,
	.probe = volt_nv_pci_probe,
	.remove = volt_nv_pci_remove,
};

module_pci_driver(volt_nv_pci_driver);

MODULE_AUTHOR("Volt Project");
MODULE_DESCRIPTION("Volt zero-copy GSP-backed NVIDIA GPU kernel driver");
MODULE_LICENSE("Dual MIT/GPL");
