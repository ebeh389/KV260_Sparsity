// conv3x3.h -- 3x3 stride-1 convolution engine (576 MAC), library version of hls_conv3x3/conv3x3_layer (no interface pragmas).
// DDR formats and limits: see hls_conv3x3/conv3x3_layer.h
#ifndef CONV3X3_H
#define CONV3X3_H
#include "engine_common.h"
namespace c3 {
constexpr int KS = 3;
constexpr int MAX_TH = 16, MAX_TW = 16;
constexpr int MAX_ICG = 64;            // up to 512 input channels
constexpr int IN_WORDS = 16384;        // icg * (R+2) * (Wt+2) <= IN_WORDS
constexpr int MAX_OCG = 32;            // output groups per call (the sequencer splits larger layers into chunks)
constexpr int NW = OC_P * IC_P * KS * KS;   // 576 weights per pass
constexpr int W_WORDS = NW / 8;             // 72 words of 64 bit per pass
void conv3x3_run(rd_port_t &in_mem, int in_off, const wword_t *wgt_mem, const ap_int<32> *bias_mem, const ap_int<16> *mult_mem,
                 word_t *out_mem, ap_uint<11> H, ap_uint<11> W, ap_uint<7> icg, ap_uint<7> ocg, ap_uint<6> R, ap_uint<6> Wt,
                 bool leaky, bool pool);
}
#endif
