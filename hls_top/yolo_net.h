// yolo_net.h -- hardware sequencer: runs a whole network from a descriptor table in DDR, no Arm involvement between layers.
#ifndef YOLO_NET_H
#define YOLO_NET_H
#include "engine_common.h"
// arena_rd / arena_wr : the same DDR feature-map arena through two AXI masters (set both address registers to the same base)
// wgt/bias/mult       : packed weight blobs (see net_pack.h); plan: nops descriptors of 16 x int32 (see net_def.h)
void yolo_net(rd_port_t arena_rd, word_t *arena_wr, const wword_t *wgt, const ap_int<32> *bias, const ap_int<16> *mult,
              const ap_int<32> *plan, ap_uint<8> nops);
#endif
