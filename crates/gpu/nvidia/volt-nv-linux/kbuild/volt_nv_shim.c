// SPDX-License-Identifier: GPL-2.0 OR MIT
/*
 * Volt NVIDIA GSP Linux kbuild shim.
 *
 * Provides minimal PCI / BAR0 / Clock / PM glue so the pure `#![no_std]`
 * Rust driver core (`volt-nv-kmd` + `volt-nv-gsp` + `volt-nv-linux`) builds
 * cleanly against stock distro `linux-headers` via kbuild.
 */

#include <linux/delay.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/types.h>

#define VOLT_PCI_VENDOR_NVIDIA 0x10DE

struct volt_linux_hal_ops {
	void *ctx;
	size_t bar0_len;
	u32 (*bar0_read32)(void *ctx, size_t offset);
	void (*bar0_write32)(void *ctx, size_t offset, u32 val);
	u64 (*now_ns)(void *ctx);
	void (*delay_us)(void *ctx, u32 us);
	void (*sleep_us)(void *ctx, u32 us);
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

extern int volt_nv_linux_probe(const struct volt_linux_hal_ops *ops,
			       u16 pci_device_id,
			       struct volt_probe_summary *out);
void __noreturn volt_nv_kernel_panic(void);

void __noreturn volt_nv_kernel_panic(void)
{
	panic("volt_nv: Rust no_std panic");
}

struct volt_nv_priv {
	struct pci_dev *pdev;
	void __iomem *bar0;
	resource_size_t bar0_len;
};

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

	return 0;
}

static void volt_nv_pci_remove(struct pci_dev *pdev)
{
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
