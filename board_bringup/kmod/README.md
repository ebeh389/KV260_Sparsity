# kmod/ — Linux kernel module `fpga_dma_buf` (TODO: add the source)

The host program (`../host/dma_buffer.c`) needs a physically contiguous DDR buffer that the accelerator can address. This is provided by a small
kernel module, `fpga_dma_buf.ko`, which creates `/dev/fpga_dma_buf` and `/sys/class/misc/fpga_dma_buf/{phys_addr,size}`:

    sudo insmod fpga_dma_buf.ko buf_size_kb=131072      # 128 MB (the network needs about 50 MB)

**The source of this module is not in the repository yet.** It exists on the author's board in `~/kmod/`. To complete this folder:

    scp -r ubuntu@<board-ip>:~/kmod/*  board_bringup/kmod/      # *.c, Makefile, ...; do not commit *.ko

then document the build (`make` against the headers of the running kernel: `sudo apt install linux-headers-$(uname -r)`) and any CMA
reservation it needs here.
