#include "yolo_net.h"
#include "conv3x3.h"
#include "conv1x1.h"
#include "resample.h"

enum { D_TYPE = 0, D_H, D_W, D_ICG, D_OCG, D_R, D_WT, D_LEAKY, D_POOL, D_IN_OFF, D_OUT_OFF, D_W_OFF, D_B_OFF, DESC_WORDS = 16 };
enum { OP_CONV3 = 0, OP_CONV1 = 1, OP_POOL2 = 2, OP_POOL1 = 3, OP_UP2 = 4 };

void yolo_net(rd_port_t arena_rd, word_t *arena_wr, const wword_t *wgt, const ap_int<32> *bias, const ap_int<16> *mult,
              const ap_int<32> *plan, ap_uint<8> nops) {
    #pragma HLS INTERFACE m_axi port=arena_rd offset=slave bundle=gmem0 depth=4194304 max_read_burst_length=32 num_read_outstanding=16
    #pragma HLS INTERFACE m_axi port=wgt      offset=slave bundle=gmem1 depth=2097152
    #pragma HLS INTERFACE m_axi port=bias     offset=slave bundle=gmem1 depth=4096
    #pragma HLS INTERFACE m_axi port=mult     offset=slave bundle=gmem1 depth=4096
    #pragma HLS INTERFACE m_axi port=arena_wr offset=slave bundle=gmem2 depth=4194304
    #pragma HLS INTERFACE m_axi port=plan     offset=slave bundle=gmem3 depth=256
    #pragma HLS INTERFACE s_axilite port=arena_rd
    #pragma HLS INTERFACE s_axilite port=arena_wr
    #pragma HLS INTERFACE s_axilite port=wgt
    #pragma HLS INTERFACE s_axilite port=bias
    #pragma HLS INTERFACE s_axilite port=mult
    #pragma HLS INTERFACE s_axilite port=plan
    #pragma HLS INTERFACE s_axilite port=nops
    #pragma HLS INTERFACE s_axilite port=return

    ops: for (int i = 0; i < (int)nops; i++) {
        int d[DESC_WORDS];
        for (int k = 0; k < DESC_WORDS; k++) {
            #pragma HLS PIPELINE II=1
            d[k] = plan[i * DESC_WORDS + k];
        }
        const int type = d[D_TYPE], H = d[D_H], W = d[D_W], icg = d[D_ICG], ocg = d[D_OCG];
        const int R = d[D_R], Wt = d[D_WT];
        const bool leaky = d[D_LEAKY] != 0, pool = d[D_POOL] != 0;
        const int in_off = d[D_IN_OFF], out_off = d[D_OUT_OFF], w_off = d[D_W_OFF], b_off = d[D_B_OFF];

        if (type == OP_CONV3) {
            // up to c3::MAX_OCG output groups per call: bigger layers run as several calls over output-group chunks.
            // Offsets advance by addition (no 64-bit multiplies in the sequencer, they limited the clock).
            const int out_plane = pool ? (H / 2) * (W / 2) : H * W;
            const int w_step = icg * c3::W_WORDS * c3::MAX_OCG;      // weight words per full chunk
            const int o_step = out_plane * c3::MAX_OCG;              // output words per full chunk
            int w_cur = w_off, b_cur = b_off, o_cur = out_off;
            chunks3: for (int og0 = 0; og0 < ocg; og0 += c3::MAX_OCG) {
                const int n = (ocg - og0) < c3::MAX_OCG ? (ocg - og0) : c3::MAX_OCG;
                c3::conv3x3_run(arena_rd, in_off, wgt + w_cur, bias + b_cur, mult + b_cur, arena_wr + o_cur,
                                H, W, icg, n, R, Wt, leaky, pool);
                w_cur += w_step; b_cur += c3::MAX_OCG * OC_P; o_cur += o_step;
            }
        } else if (type == OP_CONV1) {
            c1::conv1x1_run(arena_rd, in_off, wgt + w_off, bias + b_off, mult + b_off, arena_wr + out_off, H, W, icg, ocg, R, Wt, leaky);
        } else {
            rs::resample_run(arena_rd, in_off, arena_wr + out_off, type - OP_POOL2, H, W, icg);
        }
    }
}
