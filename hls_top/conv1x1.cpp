#include "conv1x1.h"
namespace c1 {

static inline act_t get_act(const pix_t &p, int c) {
    ap_uint<10> b = p.range(c * 10 + 9, c * 10);
    act_t v; v.range(9, 0) = b;
    return v;
}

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

// number of pixel triples of a tile: th*tw <= 256, so everything fits in 9 bits (a 32-bit multiply + divide-by-3 limited the clock)
static inline int triples(int th, int tw) {
    ap_uint<5> a = th, b = tw;
    ap_uint<9> npx = a * b;
    ap_uint<9> r = (npx + 2) / 3;
    return (int)r;
}

// ------------------------------------------------------------------------------------------------ loader
// pixel p of a tile (row-major) lives in bank p%3 at address g*npx3 + p/3
static void load_tile(rd_port_t &in_mem, int in_off, pix_t in_b[NPIX][IN_B_DEPTH], int H, int W, int icg, const tile_geom &t) {
    const int npx3 = triples(t.th, t.tw);
    const int total = icg * t.th;                            // rows of the whole tile, all groups
    const int wrap_add = H * W - t.th * W;                   // last row of a group -> same row of the next group, minus the row step
    int raddr = in_off + t.y0 * W + t.x0;                    // address by addition only (multiplies limited the clock)
    int ry = 0;                                              // request cursor
    prologue: for (int k = 0; k < RD_AHEAD; k++) {
        if (k < total) {
            rd_request(in_mem, raddr, t.tw);
            if (++ry == t.th) { ry = 0; raddr += wrap_add + W; } else raddr += W;
        }
    }
    int g = 0, yy = 0, bank = 0, addr = 0;                   // consume cursor
    rows: for (int q = 0; q < total; q++) {
        if (q + RD_AHEAD < total) {
            rd_request(in_mem, raddr, t.tw);
            if (++ry == t.th) { ry = 0; raddr += wrap_add + W; } else raddr += W;
        }
        for (int xx = 0; xx < t.tw; xx++) {
            #pragma HLS PIPELINE II=1
            pix_t v = rd_get(in_mem).range(79, 0);
            in_b[bank][addr] = v;
            if (bank == 2) { bank = 0; addr++; } else bank++;
        }
        if (++yy == t.th) {                                  // group finished: zero the unused lanes of the last triple, next group
            if (bank == 1) { in_b[1][addr] = 0; in_b[2][addr] = 0; }
            if (bank == 2) { in_b[2][addr] = 0; }
            yy = 0; g++; bank = 0; addr = g * npx3;
        }
    }
}

static void load_stage(bool en, rd_port_t &in_mem, int in_off, pix_t in_b[NPIX][IN_B_DEPTH], int H, int W, int icg, int R, int Wt, int nTx, int i) {
    if (!en) return;
    tile_geom g = get_geom(H, W, R, Wt, nTx, i);
    load_tile(in_mem, in_off, in_b, H, W, icg, g);
}

// ------------------------------------------------------------------------------------------------ weights
static void weight_fetch(const wword_t *wgt_mem, hls::stream<wword_t> &s, int nwords) {
    for (int i = 0; i < nwords; i++) {
        #pragma HLS PIPELINE II=1
        s.write(wgt_mem[i]);
    }
}

// ------------------------------------------------------------------------------------------------ core
static void core1x1(const pix_t in_b[NPIX][IN_B_DEPTH], hls::stream<wword_t> &ws,
                    const ap_int<32> bias[MAX_OCG][OC_P], const ap_int<16> mult[MAX_OCG][OC_P],
                    int icg, int ocg, int npx3, bool leaky, pix_t out_b[NPIX][OUT_B_DEPTH]) {
    #pragma HLS ARRAY_PARTITION variable=bias complete dim=2
    #pragma HLS ARRAY_PARTITION variable=mult complete dim=2
    static acc_t acc_buf[NPIX][MAX_PX3][OC_P];
    #pragma HLS ARRAY_PARTITION variable=acc_buf complete dim=1
    #pragma HLS ARRAY_PARTITION variable=acc_buf complete dim=3
    wt_t w_cur[NW], w_next[NW];
    #pragma HLS ARRAY_PARTITION variable=w_cur complete dim=1
    #pragma HLS ARRAY_PARTITION variable=w_next complete dim=1

    // Minimum scan length: (a) the next pass's 8 weight words must be loaded during the scan, and (b) the accumulator of
    // triple t is written ~16 clocks after it is read, so the next pass must not read it earlier (pipeline depth, see report).
    const int nscan = npx3 > MIN_SCAN ? npx3 : MIN_SCAN;
    const int total = ocg * icg;

    preload: for (int i = 0; i < (total > 0 ? W_WORDS : 0); i++) {   // total == 0: idle slot of the software pipeline
        #pragma HLS PIPELINE II=1
        wword_t w = ws.read();
        for (int k = 0; k < NW - 8; k++) w_next[k] = w_next[k + 8];
        for (int j = 0; j < 8; j++) { ap_uint<8> b = w.range(j * 8 + 7, j * 8); wt_t v; v.range(7, 0) = b; w_next[NW - 8 + j] = v; }
    }

    og_loop: for (int og = 0; og < ocg; og++) {
        ig_loop: for (int ig = 0; ig < icg; ig++) {
            const int p = og * icg + ig;
            const bool has_next = (p + 1 < total);
            const bool first = (ig == 0);
            const bool last = (ig == icg - 1);
            // bias/mult of this output group into registers: the 3 pixel lanes would otherwise read the same RAM 3x per clock (II=2)
            ap_int<32> bias_r[OC_P];
            ap_int<16> mult_r[OC_P];
            #pragma HLS ARRAY_PARTITION variable=bias_r complete dim=1
            #pragma HLS ARRAY_PARTITION variable=mult_r complete dim=1
            for (int o = 0; o < OC_P; o++) {
                #pragma HLS UNROLL
                bias_r[o] = bias[og][o];
                mult_r[o] = mult[og][o];
            }
            copy_w: for (int k = 0; k < NW; k++) {
                #pragma HLS UNROLL
                w_cur[k] = w_next[k];
            }
            scan: for (int t = 0; t < nscan; t++) {
                #pragma HLS PIPELINE II=1
                #pragma HLS DEPENDENCE variable=acc_buf inter false
                if (has_next && t < W_WORDS) {
                    wword_t w = ws.read();
                    for (int k = 0; k < NW - 8; k++) w_next[k] = w_next[k + 8];
                    for (int j = 0; j < 8; j++) { ap_uint<8> b = w.range(j * 8 + 7, j * 8); wt_t v; v.range(7, 0) = b; w_next[NW - 8 + j] = v; }
                }
                if (t < npx3) {
                    const int a = ig * npx3 + t;
                    for (int l = 0; l < NPIX; l++) {
                        #pragma HLS UNROLL
                        pix_t px = in_b[l][a];
                        pix_t outpx = 0;
                        for (int o = 0; o < OC_P; o++) {
                            #pragma HLS UNROLL
                            acc_t s = 0;
                            ap_int<18> pr[IC_P];
                            for (int c = 0; c < IC_P; c++) {
                                ap_int<18> prod = get_act(px, c) * w_cur[o * IC_P + c];
                                #pragma HLS BIND_OP variable=prod op=mul impl=dsp
                                pr[c] = prod;
                            }
                            s = ((acc_t(pr[0]) + pr[1]) + (acc_t(pr[2]) + pr[3])) + ((acc_t(pr[4]) + pr[5]) + (acc_t(pr[6]) + pr[7]));
                            acc_t base = first ? acc_t(0) : acc_buf[l][t][o];
                            acc_t tot = base + s;
                            if (last) {
                                ap_int<48> m = ap_int<48>(tot + bias_r[o]) * mult_r[o];
                                ap_int<48> r = (m + ap_int<48>(1 << (OUT_SHIFT - 1))) >> OUT_SHIFT;
                                ap_int<48> v = r;
                                if (v > 511) v = 511;
                                if (v < -512) v = -512;
                                if (leaky && v < 0) v = (v * LEAKY_NUM + (1 << (LEAKY_SH - 1))) >> LEAKY_SH;
                                ap_int<10> v10 = v;
                                outpx.range(o * 10 + 9, o * 10) = v10.range(9, 0);
                            } else {
                                acc_buf[l][t][o] = tot;
                            }
                        }
                        if (last) out_b[l][og * npx3 + t] = outpx;
                    }
                }
            }
        }
    }
}

static void compute_tile(bool en, const pix_t in_b[NPIX][IN_B_DEPTH], const wword_t *wgt_mem,
                         const ap_int<32> bias[MAX_OCG][OC_P], const ap_int<16> mult[MAX_OCG][OC_P],
                         int icg, int ocg, int H, int W, int R, int Wt, int nTx, int i, bool leaky,
                         pix_t out_b[NPIX][OUT_B_DEPTH]) {
    #pragma HLS DATAFLOW
    hls::stream<wword_t> ws("ws");
    #pragma HLS STREAM variable=ws depth=64
    tile_geom g = get_geom(H, W, R, Wt, nTx, i);
    const int npx3 = triples(g.th, g.tw);
    const int icg_e = en ? icg : 0;                          // idle slot: nothing fetched, nothing scanned
    weight_fetch(wgt_mem, ws, icg_e * ocg * W_WORDS);
    core1x1(in_b, ws, bias, mult, icg_e, ocg, npx3, leaky, out_b);
}

// ------------------------------------------------------------------------------------------------ write-back
static void write_stage(bool en, const pix_t out_b[NPIX][OUT_B_DEPTH], word_t *out_mem, int H, int W, int ocg, int R, int Wt, int nTx, int i) {
    if (!en) return;
    tile_geom t = get_geom(H, W, R, Wt, nTx, i);
    const int npx3 = triples(t.th, t.tw);
    for (int og = 0; og < ocg; og++) {
        int bank = 0, addr = og * npx3;
        for (int yy = 0; yy < t.th; yy++) {
            const int base = (og * H + t.y0 + yy) * W + t.x0;
            for (int xx = 0; xx < t.tw; xx++) {
                #pragma HLS PIPELINE II=1
                out_mem[base + xx] = word_t(out_b[bank][addr]);
                if (bank == 2) { bank = 0; addr++; } else bank++;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ one region of the software pipeline
static void tile_region(int k, int ntiles, rd_port_t &in_mem, int in_off, const wword_t *wgt_mem,
                        const ap_int<32> bias[MAX_OCG][OC_P], const ap_int<16> mult[MAX_OCG][OC_P], word_t *out_mem,
                        pix_t ld_b[NPIX][IN_B_DEPTH], const pix_t cp_in[NPIX][IN_B_DEPTH],
                        pix_t cp_out[NPIX][OUT_B_DEPTH], const pix_t wr_b[NPIX][OUT_B_DEPTH],
                        int H, int W, int icg, int ocg, int R, int Wt, int nTx, bool leaky) {
    #pragma HLS DATAFLOW
    const bool en_l = (k < ntiles);
    const bool en_c = (k >= 1 && k - 1 < ntiles);
    const bool en_w = (k >= 2 && k - 2 < ntiles);
    load_stage(en_l, in_mem, in_off, ld_b, H, W, icg, R, Wt, nTx, en_l ? k : 0);
    compute_tile(en_c, cp_in, wgt_mem, bias, mult, icg, ocg, H, W, R, Wt, nTx, en_c ? k - 1 : 0, leaky, cp_out);
    write_stage(en_w, wr_b, out_mem, H, W, ocg, R, Wt, nTx, en_w ? k - 2 : 0);
}

// ------------------------------------------------------------------------------------------------ top
void conv1x1_run(rd_port_t &in_mem, int in_off, const wword_t *wgt_mem, const ap_int<32> *bias_mem, const ap_int<16> *mult_mem,
                   word_t *out_mem,
                   ap_uint<11> H_in, ap_uint<11> W_in, ap_uint<8> icg_in, ap_uint<7> ocg_in, ap_uint<6> R_in, ap_uint<6> Wt_in, bool leaky) {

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

    const int nTx = (W + Wt - 1) / Wt;
    const int nTy = (H + R - 1) / R;
    const int ntiles = nTx * nTy;
    // software pipeline of regions (see conv3x3.cpp): load tile k, compute tile k-1 and write tile k-2 run at the same time
    static pix_t in0[NPIX][IN_B_DEPTH], in1[NPIX][IN_B_DEPTH];
    static pix_t out0[NPIX][OUT_B_DEPTH], out1[NPIX][OUT_B_DEPTH];
    #pragma HLS ARRAY_PARTITION variable=in0  complete dim=1
    #pragma HLS ARRAY_PARTITION variable=in1  complete dim=1
    #pragma HLS ARRAY_PARTITION variable=out0 complete dim=1
    #pragma HLS ARRAY_PARTITION variable=out1 complete dim=1
    #pragma HLS BIND_STORAGE variable=in0  type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=in1  type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=out0 type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=out1 type=ram_2p impl=uram
    #pragma HLS ALLOCATION function instances=tile_region limit=1
    region_loop: for (int k = 0; k < ntiles + 2; k += 2) {
        tile_region(k, ntiles, in_mem, in_off, wgt_mem, bias_loc, mult_loc, out_mem, in0, in1, out1, out0, H, W, icg, ocg, R, Wt, nTx, leaky);
        if (k + 1 < ntiles + 2)
            tile_region(k + 1, ntiles, in_mem, in_off, wgt_mem, bias_loc, mult_loc, out_mem, in1, in0, out0, out1, H, W, icg, ocg, R, Wt, nTx, leaky);
    }
}
} // namespace c1
