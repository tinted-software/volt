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
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/types.h>
#include <linux/vmalloc.h>

#define VOLT_PCI_VENDOR_NVIDIA 0x10DE
#define VOLT_CMDQ_TOTAL_BYTES (512 * 1024)

static bool boot_gsp;
module_param(boot_gsp, bool, 0444);
MODULE_PARM_DESC(boot_gsp, "Program Hopper/Blackwell FMC BootROM regs and start GSP RISC-V core (default: false)");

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
};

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
};

static void volt_free_gsp_dma(struct volt_nv_priv *priv)
{
	struct device *dev = &priv->pdev->dev;
	size_t i;

	if (priv->meta_cpu) {
		dma_free_coherent(dev, 4096, priv->meta_cpu, priv->meta_dma);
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
	struct volt_bootloader_info bl_info;
	struct volt_fmc_boot_result bres;
	struct volt_fsp_cot_result cot_res;
	u64 *page_dmas_u64 = NULL;
	size_t num_pages, l2_pages, l1_pages, total_r3_pages, i;
	int ret;

	ret = request_firmware(&gsp_fw, "nvidia/gb207/gsp/gsp-570.144.bin", dev);
	if (ret) {
		dev_warn(dev, "volt_nv: gsp-570.144.bin not found (%d)\n", ret);
		return ret;
	}
	ret = request_firmware(&bl_fw, "nvidia/gb207/gsp/bootloader-570.144.bin", dev);
	if (ret) {
		dev_warn(dev, "volt_nv: bootloader-570.144.bin not found (%d)\n", ret);
		goto out_release_fw;
	}
	ret = request_firmware(&fmc_fw, "nvidia/gb207/gsp/fmc-570.144.bin", dev);
	if (ret) {
		dev_warn(dev, "volt_nv: fmc-570.144.bin not found (%d)\n", ret);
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
	priv->meta_cpu = dma_alloc_coherent(dev, 4096, &priv->meta_dma, GFP_KERNEL);
	if (!priv->bl_cpu || !priv->fmc_cpu || !priv->sig_cpu || !priv->cmdq_cpu || !priv->meta_cpu) {
		ret = -ENOMEM;
		goto out_err;
	}

	memcpy(priv->bl_cpu, bl_fw->data + bl_info.data_offset, bl_info.data_size);
	memcpy(priv->fmc_cpu, fmc_fw->data + bl_info.fmc_image_offset, bl_info.fmc_image_size);
	memcpy(priv->sig_cpu, gsp_fw->data + bl_info.gsp_sig_offset, bl_info.gsp_sig_size);
	memset(priv->cmdq_cpu, 0, priv->cmdq_bytes);
	memset(priv->meta_cpu, 0, 4096);

	/* 4. Encode WPR2/LibOS/FMC structs (dry-run encode first; on Blackwell boot via FSP CoT). */
	memset(&bres, 0, sizeof(bres));
	ret = volt_nv_linux_boot_fmc(ops, vram_bytes, &bl_info,
				     (u64)priv->radix3_dma,
				     (u64)priv->bl_dma,
				     (u64)priv->sig_dma,
				     priv->meta_cpu, (u64)priv->meta_dma,
				     priv->meta_cpu + 0x100, (u64)priv->meta_dma + 0x100,
				     priv->meta_cpu + 0x200, (u64)priv->meta_dma + 0x200,
				     (u64)priv->cmdq_dma,
				     0,
				     &bres);

	dev_info(dev,
		 "volt_nv: SG-Radix3 (%zu pages -> %zu tbl pages @ 0x%llx), bl_dma=0x%llx, fmc_dma=0x%llx, sig_dma=0x%llx\n",
		 num_pages, total_r3_pages,
		 (unsigned long long)priv->radix3_dma,
		 (unsigned long long)priv->bl_dma,
		 (unsigned long long)priv->fmc_dma,
		 (unsigned long long)priv->sig_dma);

	if (boot_gsp) {
		memset(&cot_res, 0, sizeof(cot_res));
		ret = volt_nv_linux_fsp_cot_boot(ops,
						 fmc_fw->data, fmc_fw->size,
						 (u64)priv->fmc_dma,
						 (u64)priv->meta_dma + 0x200,
						 &cot_res);
		dev_info(dev,
			 "volt_nv: FSP CoT boot (ret=%d, scratch=0x%08x, task=0x%x, cmd=0x%x, err=0x%08x, post_CPUCTL=0x%08x)\n",
			 ret, cot_res.fsp_boot_scratch,
			 cot_res.task_id, cot_res.cmd_nvdm_type, cot_res.error_code,
			 cot_res.post_gsp_cpuctl);
	}

	vfree(page_dmas_u64);
	release_firmware(fmc_fw);
	release_firmware(bl_fw);
	release_firmware(gsp_fw);
	return 0;

out_err:
	vfree(page_dmas_u64);
	volt_free_gsp_dma(priv);
out_release_fw:
	if (fmc_fw)
		release_firmware(fmc_fw);
	if (bl_fw)
		release_firmware(bl_fw);
	if (gsp_fw)
		release_firmware(gsp_fw);
	return ret;
}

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

	if (summary.is_blackwell_gb20x)
		volt_stage_and_boot_gb20x(priv, &ops, summary.vram_bytes);

	return 0;
}

static void volt_nv_pci_remove(struct pci_dev *pdev)
{
	struct volt_nv_priv *priv = pci_get_drvdata(pdev);

	if (priv)
		volt_free_gsp_dma(priv);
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
