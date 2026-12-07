#include "conv3x3.h"
#ifndef USE_DSP
#define USE_DSP 1
#endif
namespace c3 {

static inline act_t get_act(const pix_t &p, int c) {
    ap_uint<10> b = p.range(c * 10 + 9, c * 10);
    act_t v; v.range(9, 0) = b;
    return v;
}

// ------------------------------------------------------------------------------------------------ tile loader
// A tile needs icg*(th+2) rows of the input (each row is one separate burst in DDR). Every burst has a start-up latency of ~50 clocks, so
// the requests are issued RD_AHEAD rows ahead of the data being consumed: the latencies overlap and a row costs ~its own length.
static void load_tile(rd_port_t &in_mem, int in_off, pix_t in_tile[IN_WORDS],
                      int H, int W, int icg, int y0, int x0, int th, int tw) {
    const int pw = tw + 2;
    const int nrows = th + 2;
    const int gstride = nrows * pw;                          // words per channel group in the tile buffer
    const int total = icg * nrows;                           // rows of the whole tile, all groups
    const int xs = x0 - 1;
    const int xa = xs < 0 ? 0 : xs;                          // first column inside the image
    const int xb = (xs + pw - 1 > W - 1) ? W - 1 : xs + pw - 1; // last column inside the image
    const int len = xb - xa + 1;                             // words requested per row
    const int lead = xa - xs;                                // 1 when the tile starts left of the image

    // Addresses advance by addition (no multiplies in the request path: they limited the clock).
    const int hw = H * W;
    const int wrap_add = hw - nrows * W;                     // from the last row of a group to the first row of the next one
    int raddr = in_off + (y0 - 1) * W + xa;                  // address of the request cursor (group rg, tile row ry)
    int rg = 0, ry = 0;                                      // request cursor
    prologue: for (int k = 0; k < RD_AHEAD; k++) {
        if (k < total) {
            const int y = y0 + ry - 1;
            if (y >= 0 && y < H) rd_request(in_mem, raddr, len);
            if (++ry == nrows) { ry = 0; raddr += wrap_add + W; } else raddr += W;
        }
    }
    int row = 0, yy = 0;                                     // consume cursor (row = start of the tile row in the buffer)
    rows: for (int q = 0; q < total; q++) {
        if (q + RD_AHEAD < total) {                          // keep RD_AHEAD requests ahead of the data
            const int yr = y0 + ry - 1;
            if (yr >= 0 && yr < H) rd_request(in_mem, raddr, len);
            if (++ry == nrows) { ry = 0; raddr += wrap_add + W; } else raddr += W;
        }
        const int y = y0 + yy - 1;
        if (y < 0 || y >= H) {
            for (int k = 0; k < pw; k++) { in_tile[row + k] = 0; }
        } else {
            for (int k = 0; k < lead; k++) { in_tile[row + k] = 0; }
            for (int k = 0; k < len; k++) {
                #pragma HLS PIPELINE II=1
                pix_t v = rd_get(in_mem).range(79, 0);
                in_tile[row + lead + k] = v;
            }
            for (int k = lead + len; k < pw; k++) { in_tile[row + k] = 0; }
        }
        row += pw;
        if (++yy == nrows) yy = 0;
    }
}

// ------------------------------------------------------------------------------------------------ weight fetch
static void weight_fetch(const wword_t *wgt_mem, hls::stream<wword_t> &s, int nwords) {
    for (int i = 0; i < nwords; i++) {
        #pragma HLS PIPELINE II=1
        s.write(wgt_mem[i]);
    }
}

// ------------------------------------------------------------------------------------------------ the core (see conv_core.cpp, measured II=1)
static void conv_core_tile(const pix_t in_tile[IN_WORDS], hls::stream<wword_t> &wstream,
                           const ap_int<32> bias[MAX_OCG][OC_P], const ap_int<16> mult[MAX_OCG][OC_P],
                           int icg, int ocg, int th, int tw, bool leaky, pix_t out_tile[MAX_OCG][MAX_TH * MAX_TW]) {
    #pragma HLS ARRAY_PARTITION variable=bias complete dim=2
    #pragma HLS ARRAY_PARTITION variable=mult complete dim=2
    static acc_t acc_buf[MAX_TH * MAX_TW][OC_P];
    #pragma HLS ARRAY_PARTITION variable=acc_buf complete dim=2
    static pix_t lb0[MAX_TW + 2], lb1[MAX_TW + 2];
    act_t win[KS][IC_P][KS];
    #pragma HLS ARRAY_PARTITION variable=win complete dim=0
    wt_t w_cur[NW], w_next[NW];
    #pragma HLS ARRAY_PARTITION variable=w_cur complete dim=1
    #pragma HLS ARRAY_PARTITION variable=w_next complete dim=1

    const int pw = tw + 2;
    const int npix = (th + 2) * pw;
    const int nscan = npix > W_WORDS ? npix : W_WORDS;     // small edge tiles: keep scanning (no pixels) until the next weights are in
    const int total = ocg * icg;

    preload: for (int i = 0; i < W_WORDS; i++) {
        #pragma HLS PIPELINE II=1
        wword_t w = wstream.read();
        for (int k = 0; k < NW - 8; k++) w_next[k] = w_next[k + 8];
        for (int j = 0; j < 8; j++) {
            ap_uint<8> b = w.range(j * 8 + 7, j * 8);
            wt_t v; v.range(7, 0) = b;
            w_next[NW - 8 + j] = v;
        }
    }

    og_loop: for (int og = 0; og < ocg; og++) {
        ig_loop: for (int ig = 0; ig < icg; ig++) {
            const int p = og * icg + ig;
            const bool has_next = (p + 1 < total);
            const int ibase = ig * npix;                       // start of input group ig in the flat tile buffer
            const bool first = (ig == 0);
            const bool last = (ig == icg - 1);
            copy_w: for (int k = 0; k < NW; k++) {
                #pragma HLS UNROLL
                w_cur[k] = w_next[k];
            }
            int row = 0, col = 0;
            scan: for (int t = 0; t < nscan; t++) {
                #pragma HLS PIPELINE II=1
                #pragma HLS DEPENDENCE variable=acc_buf inter false
                #pragma HLS DEPENDENCE variable=lb0 inter false
                #pragma HLS DEPENDENCE variable=lb1 inter false
                if (has_next && t < W_WORDS) {
                    wword_t w = wstream.read();
                    for (int k = 0; k < NW - 8; k++) w_next[k] = w_next[k + 8];
                    for (int j = 0; j < 8; j++) {
                        ap_uint<8> b = w.range(j * 8 + 7, j * 8);
                        wt_t v; v.range(7, 0) = b;
                        w_next[NW - 8 + j] = v;
                    }
                }
                if (t < npix) {
                    pix_t px = in_tile[ibase + t];
                    pix_t top = lb1[col];
                    pix_t mid = lb0[col];
                    lb1[col] = mid;
                    lb0[col] = px;
                    for (int ky = 0; ky < KS; ky++)
                        for (int c = 0; c < IC_P; c++) {
                            win[ky][c][0] = win[ky][c][1];
                            win[ky][c][1] = win[ky][c][2];
                        }
                    for (int c = 0; c < IC_P; c++) {
                        win[0][c][2] = get_act(top, c);
                        win[1][c][2] = get_act(mid, c);
                        win[2][c][2] = get_act(px, c);
                    }
                    if (row >= 2 && col >= 2) {
                        const int oidx = (row - 2) * tw + (col - 2);
                        pix_t outpx = 0;
                        lanes: for (int o = 0; o < OC_P; o++) {
                            #pragma HLS UNROLL
                            acc_t csum[IC_P];
                            for (int c = 0; c < IC_P; c++) {
                                ap_int<18> pr[KS * KS];
                                for (int ky = 0; ky < KS; ky++)
                                    for (int kx = 0; kx < KS; kx++) {
                                        ap_int<18> prod = win[ky][c][kx] * w_cur[((o * IC_P + c) * KS + ky) * KS + kx];
                                        #if USE_DSP
                                        #pragma HLS BIND_OP variable=prod op=mul impl=dsp
                                        #endif
                                        pr[ky * KS + kx] = prod;
                                    }
                                csum[c] = ((acc_t(pr[0]) + pr[1]) + (acc_t(pr[2]) + pr[3])) +
                                          ((acc_t(pr[4]) + pr[5]) + (acc_t(pr[6]) + pr[7])) + pr[8];
                            }
                            acc_t s = (((csum[0] + csum[1]) + (csum[2] + csum[3])) +
                                       ((csum[4] + csum[5]) + (csum[6] + csum[7])));
                            acc_t base = first ? acc_t(0) : acc_buf[oidx][o];
                            acc_t tot = base + s;
                            if (last) {
                                ap_int<48> m = ap_int<48>(tot + bias[og][o]) * mult[og][o];
                                ap_int<48> r = (m + ap_int<48>(1 << (OUT_SHIFT - 1))) >> OUT_SHIFT;
                                ap_int<48> v = r;
                                if (v > 511) v = 511;
                                if (v < -512) v = -512;
                                if (leaky && v < 0) v = (v * LEAKY_NUM + (1 << (LEAKY_SH - 1))) >> LEAKY_SH;
                                ap_int<10> v10 = v;
                                outpx.range(o * 10 + 9, o * 10) = v10.range(9, 0);
                            } else {
                                acc_buf[oidx][o] = tot;
                            }
                        }
                        if (last) out_tile[og][oidx] = outpx;
                    }
                    col++;
                    if (col == pw) { col = 0; row++; }
                }
            }
        }
    }
}

// tile i of the layer: position and size (edge tiles are smaller)
struct tile_geom { int y0, x0, th, tw; };
static inline tile_geom get_geom(int H, int W, int R, int Wt, int nTx, int i) {
    tile_geom g;
    const int ty = i / nTx;
    const int tx = i - ty * nTx;
    g.y0 = ty * R;
    g.x0 = tx * Wt;
    g.th = (H - g.y0 < R) ? (H - g.y0) : R;
    g.tw = (W - g.x0 < Wt) ? (W - g.x0) : Wt;
    return g;
}

static void load_stage(rd_port_t &in_mem, int in_off, pix_t in_tile[IN_WORDS],
                       int H, int W, int icg, int R, int Wt, int nTx, int i) {
    tile_geom g = get_geom(H, W, R, Wt, nTx, i);
    load_tile(in_mem, in_off, in_tile, H, W, icg, g.y0, g.x0, g.th, g.tw);
}

static void compute_tile(const pix_t in_tile[IN_WORDS], const wword_t *wgt_mem,
                         const ap_int<32> bias[MAX_OCG][OC_P], const ap_int<16> mult[MAX_OCG][OC_P],
                         int icg, int ocg, int H, int W, int R, int Wt, int nTx, int i, bool leaky,
                         pix_t out_tile[MAX_OCG][MAX_TH * MAX_TW]) {
    #pragma HLS DATAFLOW
    hls::stream<wword_t> wstream("wstream");
    #pragma HLS STREAM variable=wstream depth=256
    tile_geom g = get_geom(H, W, R, Wt, nTx, i);
    weight_fetch(wgt_mem, wstream, icg * ocg * W_WORDS);
    conv_core_tile(in_tile, wstream, bias, mult, icg, ocg, g.th, g.tw, leaky, out_tile);
}

// ------------------------------------------------------------------------------------------------ write-back (+ optional pooling)
static void write_back(const pix_t out_tile[MAX_OCG][MAX_TH * MAX_TW], word_t *out_mem,
                       int Hout, int Wout, int ocg, int oy0, int ox0, int th, int tw, bool pool) {
    for (int og = 0; og < ocg; og++) {
        if (!pool) {
            for (int y = 0; y < th; y++) {
                const int base = (og * Hout + oy0 + y) * Wout + ox0;
                for (int x = 0; x < tw; x++) {
                    #pragma HLS PIPELINE II=1
                    out_mem[base + x] = word_t(out_tile[og][y * tw + x]);
                }
            }
        } else {
            for (int py = 0; py < th / 2; py++) {
                const int base = (og * Hout + oy0 + py) * Wout + ox0;
                for (int px = 0; px < tw / 2; px++) {
                    #pragma HLS PIPELINE II=4
                    pix_t a = out_tile[og][(2 * py) * tw + 2 * px];
                    pix_t b = out_tile[og][(2 * py) * tw + 2 * px + 1];
                    pix_t c = out_tile[og][(2 * py + 1) * tw + 2 * px];
                    pix_t d = out_tile[og][(2 * py + 1) * tw + 2 * px + 1];
                    pix_t r = 0;
                    for (int ch = 0; ch < IC_P; ch++) {
                        int m = (int)get_act(a, ch);
                        int vb = (int)get_act(b, ch), vc = (int)get_act(c, ch), vd = (int)get_act(d, ch);
                        if (vb > m) m = vb;
                        if (vc > m) m = vc;
                        if (vd > m) m = vd;
                        act_t mm = m;
                        r.range(ch * 10 + 9, ch * 10) = mm.range(9, 0);
                    }
                    out_mem[base + px] = word_t(r);
                }
            }
        }
    }
}

static void write_stage(const pix_t out_tile[MAX_OCG][MAX_TH * MAX_TW], word_t *out_mem,
                        int H, int W, int ocg, int R, int Wt, int nTx, int i, bool pool) {
    tile_geom g = get_geom(H, W, R, Wt, nTx, i);
    const int Hout = pool ? H / 2 : H, Wout = pool ? W / 2 : W;
    write_back(out_tile, out_mem, Hout, Wout, ocg, pool ? g.y0 / 2 : g.y0, pool ? g.x0 / 2 : g.x0, g.th, g.tw, pool);
}

// ------------------------------------------------------------------------------------------------ top
void conv3x3_run(rd_port_t &in_mem, int in_off, const wword_t *wgt_mem, const ap_int<32> *bias_mem, const ap_int<16> *mult_mem,
                word_t *out_mem,
                ap_uint<11> H_in, ap_uint<11> W_in, ap_uint<7> icg_in, ap_uint<7> ocg_in, ap_uint<6> R_in, ap_uint<6> Wt_in,
                bool leaky, bool pool) {

    static ap_int<32> bias_loc[MAX_OCG][OC_P];
    static ap_int<16> mult_loc[MAX_OCG][OC_P];
    #pragma HLS ARRAY_PARTITION variable=bias_loc complete dim=2
    #pragma HLS ARRAY_PARTITION variable=mult_loc complete dim=2

    const int H = H_in, W = W_in, icg = icg_in, ocg = ocg_in, R = R_in, Wt = Wt_in;

    for (int og = 0; og < ocg; og++)
        for (int o = 0; o < OC_P; o++) {
            #pragma HLS PIPELINE II=1
            bias_loc[og][o] = bias_mem[og * OC_P + o];
            mult_loc[og][o] = mult_mem[og * OC_P + o];
        }

    // tiles are processed as a task-level pipeline: while tile i is computed, tile i+1 is loaded and tile i-1 is written back.
    // The tile buffers are ping-pong (PIPO) channels between the three stages; they live in UltraRAM.
    const int nTx = (W + Wt - 1) / Wt;
    const int nTy = (H + R - 1) / R;
    const int ntiles = nTx * nTy;
    tile_loop: for (int i = 0; i < ntiles; i++) {
        #pragma HLS DATAFLOW
        pix_t in_tile[IN_WORDS];
        pix_t out_tile[MAX_OCG][MAX_TH * MAX_TW];
        #pragma HLS BIND_STORAGE variable=in_tile  type=ram_2p impl=uram
        #pragma HLS BIND_STORAGE variable=out_tile type=ram_2p impl=uram
        load_stage(in_mem, in_off, in_tile, H, W, icg, R, Wt, nTx, i);
        compute_tile(in_tile, wgt_mem, bias_loc, mult_loc, icg, ocg, H, W, R, Wt, nTx, i, leaky, out_tile);
        write_stage(out_tile, out_mem, H, W, ocg, R, Wt, nTx, i, pool);
    }
}
} // namespace c3
