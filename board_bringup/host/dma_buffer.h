#ifndef DMA_BUFFER_H
#define DMA_BUFFER_H

#include <stdint.h>
#include <stddef.h>

// ---------------------------------------------------------------------
// DMA-able data buffer allocation via our own fpga_dma_buf kernel
// module: reads the module's CMA buffer's physical address and size
// from sysfs, maps the whole buffer once via /dev/fpga_dma_buf, and
// hands out fixed-offset sub-buffers within it.
//
// This replaces the earlier raw-/dev/mem approach, which CONFIG_STRICT_
// DEVMEM blocks for real RAM-backed addresses (confirmed on this board).
// ---------------------------------------------------------------------

typedef struct {
    void *vaddr;    // virtual pointer: CPU reads/writes data here
    uint32_t paddr;  // physical address: program this into DMA registers
    size_t size;
} dma_buffer_t;

// Opens /dev/fpga_dma_buf, reads the module's phys_addr/size from sysfs,
// and maps the whole buffer once. Call once at startup. Returns 0 on
// success, -1 on failure (e.g. the kernel module isn't loaded).
int dma_buffer_init(void);

// Returns a sub-buffer at `offset` bytes into the already-mapped region.
// Caller must ensure offset+size fits within the module's buffer and
// does not overlap another sub-buffer in concurrent use. Returns 0 on
// success, -1 on failure.
int dma_buffer_alloc_fixed(uint32_t offset, size_t size, dma_buffer_t *out);

// Unmaps and closes the underlying device. Call once at shutdown.
void dma_buffer_close(void);

// ---- whole-region accessors (valid after dma_buffer_init) ----
// The region is addressed by BYTE OFFSET from its start; an offset maps to
// a physical address (what the DMA/kernel registers need) and to a virtual
// pointer (what the CPU reads/writes) at a fixed distance.
uint32_t dma_buffer_base_paddr(void);
size_t   dma_buffer_total_size(void);
void    *dma_buffer_ptr(uint32_t offset);           // virtual pointer for a byte offset
void    *dma_buffer_phys_to_virt(uint32_t paddr);   // NULL if outside the region

#endif // DMA_BUFFER_H
