#include "dma_buffer.h"

#include <stdio.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#define SYSFS_PHYS_ADDR "/sys/class/misc/fpga_dma_buf/phys_addr"
#define SYSFS_SIZE      "/sys/class/misc/fpga_dma_buf/size"
#define DEV_PATH        "/dev/fpga_dma_buf"

static void *base_vaddr = NULL;
static uint32_t base_paddr = 0;
static size_t total_size = 0;
static int dev_fd = -1;

int dma_buffer_init(void) {
    FILE *f;
    unsigned long long paddr_val, size_val;

    f = fopen(SYSFS_PHYS_ADDR, "r");
    if (!f) {
        perror("dma_buffer_init: fopen phys_addr (is fpga_dma_buf.ko loaded?)");
        return -1;
    }
    if (fscanf(f, "0x%llx", &paddr_val) != 1) {
        fprintf(stderr, "dma_buffer_init: failed to parse phys_addr\n");
        fclose(f);
        return -1;
    }
    fclose(f);

    f = fopen(SYSFS_SIZE, "r");
    if (!f) {
        perror("dma_buffer_init: fopen size");
        return -1;
    }
    if (fscanf(f, "%llu", &size_val) != 1) {
        fprintf(stderr, "dma_buffer_init: failed to parse size\n");
        fclose(f);
        return -1;
    }
    fclose(f);

    dev_fd = open(DEV_PATH, O_RDWR);
    if (dev_fd < 0) {
        perror("dma_buffer_init: open /dev/fpga_dma_buf");
        return -1;
    }

    void *mapped = mmap(NULL, (size_t)size_val, PROT_READ | PROT_WRITE, MAP_SHARED, dev_fd, 0);
    if (mapped == MAP_FAILED) {
        perror("dma_buffer_init: mmap");
        close(dev_fd);
        dev_fd = -1;
        return -1;
    }

    base_vaddr = mapped;
    base_paddr = (uint32_t)paddr_val;
    total_size = (size_t)size_val;

    printf("dma_buffer_init: mapped %zu bytes, base phys=0x%x, vaddr=%p\n",
           total_size, base_paddr, base_vaddr);

    return 0;
}

int dma_buffer_alloc_fixed(uint32_t offset, size_t size, dma_buffer_t *out) {
    if (base_vaddr == NULL) {
        fprintf(stderr, "dma_buffer_alloc_fixed: dma_buffer_init was not called successfully\n");
        return -1;
    }
    if ((uint64_t)offset + size > total_size) {
        fprintf(stderr, "dma_buffer_alloc_fixed: offset+size exceeds mapped buffer size\n");
        return -1;
    }

    out->vaddr = (char *)base_vaddr + offset;
    out->paddr = base_paddr + offset;
    out->size = size;
    return 0;
}

void dma_buffer_close(void) {
    if (base_vaddr != NULL) {
        munmap(base_vaddr, total_size);
        base_vaddr = NULL;
    }
    if (dev_fd >= 0) {
        close(dev_fd);
        dev_fd = -1;
    }
}

uint32_t dma_buffer_base_paddr(void) { return base_paddr; }
size_t   dma_buffer_total_size(void) { return total_size; }

void *dma_buffer_ptr(uint32_t offset) {
    if (base_vaddr == NULL || offset >= total_size) return NULL;
    return (char *)base_vaddr + offset;
}

void *dma_buffer_phys_to_virt(uint32_t paddr) {
    if (base_vaddr == NULL || paddr < base_paddr || paddr - base_paddr >= total_size) return NULL;
    return (char *)base_vaddr + (paddr - base_paddr);
}
