#include "resample.h"
namespace rs {

static pix_t pmax(const pix_t &a, const pix_t &b) {
    pix_t r = 0;
    for (int c = 0; c < IC_P; c++) {
        #pragma HLS UNROLL
        act_t va, vb;
        va.range(9, 0) = a.range(c * 10 + 9, c * 10);
        vb.range(9, 0) = b.range(c * 10 + 9, c * 10);
        act_t m = va > vb ? va : vb;
        r.range(c * 10 + 9, c * 10) = m.range(9, 0);
    }
    return r;
}

static void read_row(rd_port_t &in_mem, int in_off, pix_t row[MAXW], int base, int W) {
    rd_request(in_mem, in_off + base, W);
    for (int x = 0; x < W; x++) {
        #pragma HLS PIPELINE II=1
        row[x] = rd_get(in_mem).range(79, 0);
    }
}
static void write_row(word_t *out_mem, const pix_t row[2 * MAXW], int base, int W) {
    for (int x = 0; x < W; x++) {
        #pragma HLS PIPELINE II=1
        out_mem[base + x] = word_t(row[x]);
    }
}

void resample_run(rd_port_t &in_mem, int in_off, word_t *out_mem, ap_uint<2> mode_in, ap_uint<11> H_in, ap_uint<11> W_in, ap_uint<8> groups_in) {
    const int mode = mode_in, H = H_in, W = W_in, groups = groups_in;
    pix_t rowA[MAXW], rowB[MAXW], orow[2 * MAXW];
    #pragma HLS BIND_STORAGE variable=rowA type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=rowB type=ram_2p impl=bram
    #pragma HLS BIND_STORAGE variable=orow type=ram_2p impl=bram

    if (mode == MODE_POOL2) {
        const int Ho = H / 2, Wo = W / 2;
        for (int g = 0; g < groups; g++)
            for (int yo = 0; yo < Ho; yo++) {
                read_row(in_mem, in_off, rowA, (g * H + 2 * yo) * W, W);
                read_row(in_mem, in_off, rowB, (g * H + 2 * yo + 1) * W, W);
                for (int xo = 0; xo < Wo; xo++) {
                    #pragma HLS PIPELINE II=1
                    orow[xo] = pmax(pmax(rowA[2 * xo], rowA[2 * xo + 1]), pmax(rowB[2 * xo], rowB[2 * xo + 1]));
                }
                write_row(out_mem, orow, (g * Ho + yo) * Wo, Wo);
            }
    } else if (mode == MODE_POOL1) {
        for (int g = 0; g < groups; g++)
            for (int y = 0; y < H; y++) {
                const int y1 = (y + 1 < H) ? y + 1 : y;
                read_row(in_mem, in_off, rowA, (g * H + y) * W, W);
                read_row(in_mem, in_off, rowB, (g * H + y1) * W, W);
                for (int x = 0; x < W; x++) {
                    #pragma HLS PIPELINE II=1
                    const int x1 = (x + 1 < W) ? x + 1 : x;
                    orow[x] = pmax(pmax(rowA[x], rowA[x1]), pmax(rowB[x], rowB[x1]));
                }
                write_row(out_mem, orow, (g * H + y) * W, W);
            }
    } else {
        const int Ho = 2 * H, Wo = 2 * W;
        for (int g = 0; g < groups; g++)
            for (int y = 0; y < H; y++) {
                read_row(in_mem, in_off, rowA, (g * H + y) * W, W);
                for (int xo = 0; xo < Wo; xo++) {
                    #pragma HLS PIPELINE II=1
                    orow[xo] = rowA[xo >> 1];
                }
                write_row(out_mem, orow, (g * Ho + 2 * y) * Wo, Wo);
                write_row(out_mem, orow, (g * Ho + 2 * y + 1) * Wo, Wo);
            }
    }
}
}
