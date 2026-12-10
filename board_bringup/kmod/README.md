# kmod/ — Linux kernel module `fpga_dma_buf`

The host program (`../host/dma_buffer.c`) needs a physically contiguous DDR buffer whose physical address the accelerator can use.
`fpga_dma_buf.c` provides it: it allocates one CMA buffer below 4 GB and exposes it as `/dev/fpga_dma_buf` (mmap) plus
`/sys/class/misc/fpga_dma_buf/phys_addr` and `.../size`.

Build and load **on the KV260** (commands: top-level README, Step 16):

    board$ sudo apt install -y build-essential linux-headers-$(uname -r)
    board$ cd ~/kmod && make
    board$ sudo insmod fpga_dma_buf.ko buf_size_kb=131072        # 128 MB; the network needs about 50 MB

Notes
* Needs CMA (contiguous memory) of at least `buf_size_kb`: `grep -i cma /proc/meminfo` (`CmaTotal`). If `insmod` says "Cannot allocate memory", read `dmesg | tail`, and use a smaller `buf_size_kb` (65536 is enough) or enlarge CMA with `cma=` on the kernel command line.
* The source was written for the repository from the interface that `dma_buffer.c` expects; check on your board that Step 18 ends with `RESULT OK (bit-identical)`. If the original module of the first bring-up still exists on a board (`~/kmod`), it can be used in its place.
* Do not commit `*.ko`, `*.o`, `*.mod*`, `modules.order`, `Module.symvers` (see `.gitignore`).
