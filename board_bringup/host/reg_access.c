#include "reg_access.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>

int reg_region_open(reg_region_t *region, uint32_t phys_base, size_t size) {
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        perror("open(/dev/mem)");
        return -1;
    }

    // /dev/mem mmap requires page-aligned offsets; our peripheral
    // windows (0x10000-aligned) already satisfy this on typical 4K/64K
    // page systems, but we compute the page-aligned base defensively
    // in case size or base ever changes.
    long page_size = sysconf(_SC_PAGESIZE);
    uint32_t page_mask = (uint32_t)(page_size - 1);
    uint32_t aligned_base = phys_base & ~page_mask;
    uint32_t offset_within_page = phys_base - aligned_base;
    size_t map_size = size + offset_within_page;

    void *mapped = mmap(NULL, map_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, aligned_base);
    close(fd);   // fd not needed after mmap

    if (mapped == MAP_FAILED) {
        perror("mmap");
        return -1;
    }

    region->virt_base = (uint8_t *)mapped + offset_within_page;
    region->phys_base = phys_base;
    region->size = size;
    return 0;
}

void reg_region_close(reg_region_t *region) {
    if (region->virt_base != NULL) {
        // Re-derive the page-aligned mapping start/size to unmap correctly.
        long page_size = sysconf(_SC_PAGESIZE);
        uint32_t page_mask = (uint32_t)(page_size - 1);
        uint32_t offset_within_page = region->phys_base & page_mask;
        void *aligned_virt = (uint8_t *)region->virt_base - offset_within_page;
        munmap(aligned_virt, region->size + offset_within_page);
        region->virt_base = NULL;
    }
}

uint32_t reg_read32(const reg_region_t *region, uint32_t offset) {
    volatile uint32_t *ptr = (volatile uint32_t *)((uint8_t *)region->virt_base + offset);
    return *ptr;
}

void reg_write32(reg_region_t *region, uint32_t offset, uint32_t value) {
    volatile uint32_t *ptr = (volatile uint32_t *)((uint8_t *)region->virt_base + offset);
    *ptr = value;
}
