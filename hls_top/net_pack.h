// net_pack.h -- host-side packers: plain integer tensors / weights -> the DDR formats of the engines (shared by the test bench and the future model exporter).
#ifndef NET_PACK_H
#define NET_PACK_H
#include <vector>
#include "engine_common.h"
#include "net_def.h"

// feature map [C][H][W] (C multiple of 8) -> words at dst[(g*H+y)*W+x]
static inline void pack_fm(const std::vector<int> &t, int C, int H, int W, word_t *dst) {
    for (int g = 0; g < C / 8; g++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        pix_t p = 0;
        for (int c = 0; c < 8; c++) { ap_int<10> v = t[((g * 8 + c) * H + y) * W + x]; p.range(c * 10 + 9, c * 10) = v.range(9, 0); }
        dst[((size_t)g * H + y) * W + x] = word_t(p);
    }
}
static inline std::vector<int> unpack_fm(const word_t *src, int C, int H, int W) {
    std::vector<int> t((size_t)C * H * W);
    for (int g = 0; g < C / 8; g++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        pix_t p = src[((size_t)g * H + y) * W + x].range(79, 0);
        for (int c = 0; c < 8; c++) { ap_int<10> v; v.range(9, 0) = p.range(c * 10 + 9, c * 10); t[((size_t)(g * 8 + c) * H + y) * W + x] = (int)v; }
    }
    return t;
}
// 3x3 weights wt[o][c][ky][kx] (CO x CI x 9) -> passes (og*icg+ig) of 72 words
static inline void pack_w3(const std::vector<int> &wt, int CO, int CI, wword_t *dst) {
    const int icg = CI / 8, ocg = CO / 8;
    for (int og = 0; og < ocg; og++) for (int ig = 0; ig < icg; ig++) {
        size_t pass = (size_t)og * icg + ig;
        for (int i = 0; i < 576; i++) {
            int o = i / 72, c = (i / 9) % 8, k = i % 9;
            ap_int<8> v = wt[(((size_t)(og * 8 + o) * CI) + ig * 8 + c) * 9 + k];
            dst[pass * 72 + i / 8].range((i % 8) * 8 + 7, (i % 8) * 8) = v.range(7, 0);
        }
    }
}
// 1x1 weights wt[o][c] (CO x CI) -> passes of 8 words (word o = 8 input-channel weights)
static inline void pack_w1(const std::vector<int> &wt, int CO, int CI, wword_t *dst) {
    const int icg = CI / 8, ocg = CO / 8;
    for (int og = 0; og < ocg; og++) for (int ig = 0; ig < icg; ig++) {
        size_t pass = (size_t)og * icg + ig;
        for (int o = 0; o < 8; o++) for (int c = 0; c < 8; c++) {
            ap_int<8> v = wt[(size_t)(og * 8 + o) * CI + ig * 8 + c];
            dst[pass * 8 + o].range(c * 8 + 7, c * 8) = v.range(7, 0);
        }
    }
}
#endif
