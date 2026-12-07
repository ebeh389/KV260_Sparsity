// engine_common.h -- types and constants shared by the 3x3 engine, the 1x1 engine and the resample unit.
#ifndef ENGINE_COMMON_H
#define ENGINE_COMMON_H
#include <ap_int.h>
#include <hls_stream.h>

#define IC_P      8            // input channels per group
#define OC_P      8            // output channels per group
#define OUT_SHIFT 16           // requantisation: (acc + bias) * mult >> 16
#define LEAKY_NUM 205          // leaky ReLU slope 205/2048
#define LEAKY_SH  11

typedef ap_int<10>   act_t;    // activation, 10 bit signed
typedef ap_int<8>    wt_t;     // weight, 8 bit signed
typedef ap_int<32>   acc_t;    // accumulator
typedef ap_uint<80>  pix_t;    // 8 channels x 10 bit
typedef ap_uint<64>  wword_t;  // 8 weights x 8 bit
typedef ap_uint<128> word_t;   // one DDR word: one pixel, 8 channels (low 80 bits used)


// row requests kept in flight by the tile loaders (the m_axi port must allow more than RD_AHEAD outstanding bursts)
constexpr int RD_AHEAD = 12;

// ---- read port of the feature-map arena.
// Synthesis: hls::burst_maxi (separate "request" and "data" steps, so several row requests can be in flight and their DDR latencies overlap).
// C simulation: plain pointer + a queue of requested bursts (same call sequence, same results).
#ifdef __SYNTHESIS__
#include "hls_burst_maxi.h"
typedef hls::burst_maxi<word_t> rd_port_t;
static inline void rd_request(rd_port_t &p, int off, int len) { p.read_request(off, len); }
static inline word_t rd_get(rd_port_t &p) { return p.read(); }
#else
#include <deque>
#include <utility>
struct rd_port_t {
    const word_t *base;
    std::deque<std::pair<const word_t *, int> > q;
    rd_port_t(const word_t *b = 0) : base(b) {}
};
static inline void rd_request(rd_port_t &p, int off, int len) { p.q.push_back(std::make_pair(p.base + off, len)); }
static inline word_t rd_get(rd_port_t &p) {
    std::pair<const word_t *, int> &f = p.q.front();
    word_t v = *f.first; f.first++;
    if (--f.second == 0) p.q.pop_front();
    return v;
}
#endif

#endif
