// conv1x1.h -- 1x1 convolution engine (192 MAC = 3 pixels x 8 x 8), library version of hls_conv1x1/conv1x1_layer.
// DDR formats and limits: see hls_conv1x1/conv1x1_layer.h
#ifndef CONV1X1_H
#define CONV1X1_H
#include "engine_common.h"
namespace c1 {
constexpr int NPIX = 3;                // pixels per clock
constexpr int MAX_TH = 16, MAX_TW = 16;
constexpr int MAX_PX3 = 86;            // ceil(256/3)
constexpr int IN_B_DEPTH = 4096;       // icg  * ceil(R*Wt/3) <= IN_B_DEPTH
constexpr int OUT_B_DEPTH = 2048;      // ocg  * ceil(R*Wt/3) <= OUT_B_DEPTH
constexpr int MAX_OCG = 32;
constexpr int NW = OC_P * IC_P;        // 64
constexpr int W_WORDS = NW / 8;        // 8
constexpr int MIN_SCAN = 24;
void conv1x1_run(rd_port_t &in_mem, int in_off, const wword_t *wgt_mem, const ap_int<32> *bias_mem, const ap_int<16> *mult_mem,
                 word_t *out_mem, ap_uint<11> H, ap_uint<11> W, ap_uint<8> icg, ap_uint<7> ocg, ap_uint<6> R, ap_uint<6> Wt,
                 bool leaky);
}
#endif
