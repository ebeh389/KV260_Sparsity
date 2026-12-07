// resample.h -- feature-map resampling on DDR data: 2x2/2 max-pool, 2x2/1 max-pool (darknet: window x..x+1, right/bottom clipped), 2x nearest upsample.
// Same DDR format as the conv engines: word index = (group*H + y)*W + x, 128-bit words, low 80 bits = 8 channels x 10 bit.
#ifndef RESAMPLE_H
#define RESAMPLE_H
#include "engine_common.h"
namespace rs {
constexpr int MAXW = 512;          // widest input row (words)
enum { MODE_POOL2 = 0, MODE_POOL1 = 1, MODE_UP2 = 2 };
// mode POOL2: out is (H/2)x(W/2)   (H, W even)
// mode POOL1: out is H x W
// mode UP2  : out is (2H)x(2W)
void resample_run(rd_port_t &in_mem, int in_off, word_t *out_mem, ap_uint<2> mode, ap_uint<11> H, ap_uint<11> W, ap_uint<8> groups);
}
#endif
