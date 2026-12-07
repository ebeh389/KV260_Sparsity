#ifndef REG_ACCESS_H
#define REG_ACCESS_H

#include <stdint.h>
#include <stddef.h>

// ---------------------------------------------------------------------
// Thin wrapper around /dev/mem + mmap for direct physical-address
// register access from Linux user space. This is the standard,
// well-established approach for talking to AXI-Lite peripherals
// without writing a custom kernel driver -- appropriate here since we
// deliberately chose AXI DMA's Direct Register Mode (non-scatter-
// gather), which needs no descriptor management, just register writes.
//
// Requires root (or CAP_SYS_RAWIO) to open /dev/mem.
// ---------------------------------------------------------------------

typedef struct {
    void *virt_base;      // mmap'd virtual address corresponding to phys_base
    uint32_t phys_base;   // physical base address this mapping covers
    size_t size;          // size of the mapping in bytes
} reg_region_t;

// Opens /dev/mem and maps `size` bytes starting at `phys_base`.
// Returns 0 on success, -1 on failure (check errno).
int reg_region_open(reg_region_t *region, uint32_t phys_base, size_t size);

// Unmaps and releases a previously-opened region.
void reg_region_close(reg_region_t *region);

// Reads/writes a 32-bit register at byte offset `offset` within region.
uint32_t reg_read32(const reg_region_t *region, uint32_t offset);
void reg_write32(reg_region_t *region, uint32_t offset, uint32_t value);

#endif // REG_ACCESS_H
