// fpga_dma_buf.c - one physically contiguous DDR buffer for the KV260 accelerator.
//
// Creates   /dev/fpga_dma_buf                       (mmap it: the whole buffer, read/write)
//           /sys/class/misc/fpga_dma_buf/phys_addr  ("0x<hex>\n", physical start address)
//           /sys/class/misc/fpga_dma_buf/size       (bytes, decimal)
// which is exactly what ../host/dma_buffer.c reads.
//
// The buffer comes from dma_alloc_coherent() (CMA), restricted to 32-bit physical
// addresses because the accelerator's address registers are 32 bit. The CPU mapping is
// non-cached, which is correct: the PL reaches DDR through the non-coherent HP ports.
//
// Load:  sudo insmod fpga_dma_buf.ko buf_size_kb=131072
#include <linux/module.h>
#include <linux/init.h>
#include <linux/fs.h>
#include <linux/mm.h>
#include <linux/miscdevice.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>

static unsigned long buf_size_kb = 131072;           /* 128 MB; the network needs about 50 MB */
module_param(buf_size_kb, ulong, 0444);
MODULE_PARM_DESC(buf_size_kb, "size of the contiguous buffer in KiB (default 131072)");

static void       *cpu_addr;
static dma_addr_t  dma_handle;
static size_t      buf_size;

static int fdb_mmap(struct file *f, struct vm_area_struct *vma)
{
	size_t len = vma->vm_end - vma->vm_start;

	if (vma->vm_pgoff != 0 || len > PAGE_ALIGN(buf_size))
		return -EINVAL;
	return dma_mmap_coherent((struct device *)f->private_data, vma, cpu_addr, dma_handle, len);
}

static struct miscdevice fdb_misc;

static int fdb_open(struct inode *i, struct file *f)
{
	f->private_data = fdb_misc.this_device;
	return 0;
}

static const struct file_operations fdb_fops = {
	.owner = THIS_MODULE,
	.open  = fdb_open,
	.mmap  = fdb_mmap,
};

static ssize_t phys_addr_show(struct device *d, struct device_attribute *a, char *b)
{
	return sprintf(b, "0x%llx\n", (unsigned long long)dma_handle);
}
static ssize_t size_show(struct device *d, struct device_attribute *a, char *b)
{
	return sprintf(b, "%zu\n", buf_size);
}
static DEVICE_ATTR_RO(phys_addr);
static DEVICE_ATTR_RO(size);

static int __init fdb_init(void)
{
	struct device *dev;
	int ret;

	buf_size = (size_t)buf_size_kb * 1024;
	fdb_misc.minor = MISC_DYNAMIC_MINOR;
	fdb_misc.name  = "fpga_dma_buf";
	fdb_misc.fops  = &fdb_fops;
	ret = misc_register(&fdb_misc);
	if (ret)
		return ret;

	dev = fdb_misc.this_device;
	dev->coherent_dma_mask = DMA_BIT_MASK(32);       /* a misc device has no DMA mask yet */
	dev->dma_mask = &dev->coherent_dma_mask;

	cpu_addr = dma_alloc_coherent(dev, buf_size, &dma_handle, GFP_KERNEL);
	if (!cpu_addr) {
		pr_err("fpga_dma_buf: cannot allocate %zu KiB contiguous memory (CMA too small? try a smaller buf_size_kb)\n",
		       buf_size / 1024);
		misc_deregister(&fdb_misc);
		return -ENOMEM;
	}
	memset(cpu_addr, 0, buf_size);

	ret = device_create_file(dev, &dev_attr_phys_addr);
	if (!ret)
		ret = device_create_file(dev, &dev_attr_size);
	if (ret) {
		dma_free_coherent(dev, buf_size, cpu_addr, dma_handle);
		misc_deregister(&fdb_misc);
		return ret;
	}
	pr_info("fpga_dma_buf: %zu KiB at physical 0x%llx\n", buf_size / 1024, (unsigned long long)dma_handle);
	return 0;
}

static void __exit fdb_exit(void)
{
	struct device *dev = fdb_misc.this_device;

	device_remove_file(dev, &dev_attr_size);
	device_remove_file(dev, &dev_attr_phys_addr);
	dma_free_coherent(dev, buf_size, cpu_addr, dma_handle);
	misc_deregister(&fdb_misc);
}

module_init(fdb_init);
module_exit(fdb_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Contiguous 32-bit DMA buffer for the KV260 YOLO accelerator");
