// fpga_dma_buf.c -- minimal, purpose-built kernel module providing one
// physically-contiguous, DMA-able buffer to userspace.
//
// Deliberately narrow in scope (unlike zocl): allocates one CMA buffer
// at load time via dma_alloc_coherent(), exposes its physical address
// via a sysfs attribute, and supports mmap() for userspace read/write
// access to the same memory. Userspace code (dma_buffer.c) is expected
// to sub-allocate fixed offsets within this one buffer for its various
// logical buffers (input/output/weights/etc.), the same pattern already
// used against the raw CMA region before this module existed.
//
// Build: see accompanying Makefile.
// Load:  sudo insmod fpga_dma_buf.ko [buf_size_kb=N]
// Use:   cat /sys/devices/platform/fpga_dma_buf.0/phys_addr
//        mmap() /dev/fpga_dma_buf

#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/dma-mapping.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/fs.h>
#include <linux/device.h>

#define DEVICE_NAME "fpga_dma_buf"

static unsigned long buf_size_kb = 16384; // default 16 MB
module_param(buf_size_kb, ulong, 0444);
MODULE_PARM_DESC(buf_size_kb, "Size of the allocated DMA buffer, in KB (default 16384 = 16MB)");

static struct platform_device *pdev;
static void *cpu_addr;
static dma_addr_t dma_handle;
static size_t buf_size;

// ---------------------------------------------------------------------
// mmap: hand the same coherent buffer to userspace via the standard
// dma_mmap_coherent() helper, which sets up page tables/cache
// attributes correctly for this memory type.
// ---------------------------------------------------------------------
static int fpga_dma_buf_mmap(struct file *filp, struct vm_area_struct *vma)
{
    size_t requested_size = vma->vm_end - vma->vm_start;

    if (requested_size > buf_size) {
        pr_err(DEVICE_NAME ": mmap request (%zu bytes) exceeds buffer size (%zu bytes)\n",
               requested_size, buf_size);
        return -EINVAL;
    }

    return dma_mmap_coherent(&pdev->dev, vma, cpu_addr, dma_handle, buf_size);
}

static const struct file_operations fpga_dma_buf_fops = {
    .owner = THIS_MODULE,
    .mmap = fpga_dma_buf_mmap,
};

// ---------------------------------------------------------------------
// sysfs: expose the physical address and size so userspace can read
// them without needing any ioctl.
// ---------------------------------------------------------------------
static ssize_t phys_addr_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    return scnprintf(buf, PAGE_SIZE, "0x%llx\n", (unsigned long long)dma_handle);
}
static DEVICE_ATTR_RO(phys_addr);

static ssize_t size_show(struct device *dev, struct device_attribute *attr, char *buf)
{
    return scnprintf(buf, PAGE_SIZE, "%zu\n", buf_size);
}
static DEVICE_ATTR_RO(size);

static struct attribute *fpga_dma_buf_attrs[] = {
    &dev_attr_phys_addr.attr,
    &dev_attr_size.attr,
    NULL,
};
ATTRIBUTE_GROUPS(fpga_dma_buf);

static struct miscdevice fpga_dma_buf_miscdev = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = DEVICE_NAME,
    .fops = &fpga_dma_buf_fops,
};

// ---------------------------------------------------------------------
// Module init/exit
// ---------------------------------------------------------------------
static int __init fpga_dma_buf_init(void)
{
    int ret;

    buf_size = buf_size_kb * 1024;

    // A plain virtual platform device, just to have a struct device to
    // associate the DMA mask and allocation with -- not bound to any
    // real hardware, since this module's only job is memory allocation.
    pdev = platform_device_register_simple(DEVICE_NAME, -1, NULL, 0);
    if (IS_ERR(pdev)) {
        pr_err(DEVICE_NAME ": failed to register platform device\n");
        return PTR_ERR(pdev);
    }

    // 32-bit mask: matches our AXI DMA engines' configured address width.
    ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
    if (ret) {
        pr_err(DEVICE_NAME ": dma_set_mask_and_coherent failed: %d\n", ret);
        goto err_unregister_pdev;
    }

    cpu_addr = dma_alloc_coherent(&pdev->dev, buf_size, &dma_handle, GFP_KERNEL);
    if (!cpu_addr) {
        pr_err(DEVICE_NAME ": dma_alloc_coherent failed (size=%zu)\n", buf_size);
        ret = -ENOMEM;
        goto err_unregister_pdev;
    }

    fpga_dma_buf_miscdev.groups = fpga_dma_buf_groups;
    ret = misc_register(&fpga_dma_buf_miscdev);
    if (ret) {
        pr_err(DEVICE_NAME ": misc_register failed: %d\n", ret);
        goto err_free_dma;
    }

    pr_info(DEVICE_NAME ": allocated %zu bytes at phys 0x%llx (cpu_addr=%p)\n",
            buf_size, (unsigned long long)dma_handle, cpu_addr);
    pr_info(DEVICE_NAME ": ready -- /dev/%s for mmap, phys_addr in /sys/devices/platform/%s/phys_addr\n",
            DEVICE_NAME, DEVICE_NAME);

    return 0;

err_free_dma:
    dma_free_coherent(&pdev->dev, buf_size, cpu_addr, dma_handle);
err_unregister_pdev:
    platform_device_unregister(pdev);
    return ret;
}

static void __exit fpga_dma_buf_exit(void)
{
    misc_deregister(&fpga_dma_buf_miscdev);
    dma_free_coherent(&pdev->dev, buf_size, cpu_addr, dma_handle);
    platform_device_unregister(pdev);
    pr_info(DEVICE_NAME ": unloaded\n");
}

module_init(fpga_dma_buf_init);
module_exit(fpga_dma_buf_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Orchestrator project");
MODULE_DESCRIPTION("Minimal CMA-backed DMA buffer allocator for userspace mmap access");
