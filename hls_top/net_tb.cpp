// net_tb.cpp -- whole-network test: random weights, 64x96 input, every operation's output compared with a plain integer reference.
#include "yolo_net.h"
#include "net_pack.h"
#include <cmath>
#include <algorithm>

static int rnd(int lo, int hi) { return lo + rand() % (hi - lo + 1); }
typedef std::vector<int> T;

static T conv_ref(const T &in, int CI, int CO, int H, int W, int K, const T &wt, const T &bias, const T &mult, bool leaky) {
    T out((size_t)CO * H * W);
    const int pad = K / 2;
    for (int o = 0; o < CO; o++) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        long long acc = 0;
        for (int c = 0; c < CI; c++) for (int ky = 0; ky < K; ky++) for (int kx = 0; kx < K; kx++) {
            int yy = y + ky - pad, xx = x + kx - pad;
            if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            acc += (long long)in[((size_t)c * H + yy) * W + xx] * wt[(((size_t)o * CI + c) * K + ky) * K + kx];
        }
        long long r = (((acc + bias[o]) * mult[o]) + (1 << 15)) >> 16;
        if (r > 511) r = 511; if (r < -512) r = -512;
        if (leaky && r < 0) r = (r * LEAKY_NUM + (1 << (LEAKY_SH - 1))) >> LEAKY_SH;
        out[((size_t)o * H + y) * W + x] = (int)r;
    }
    return out;
}
static T pool_ref(const T &in, int C, int H, int W, int stride) {
    const int Ho = stride == 2 ? H / 2 : H, Wo = stride == 2 ? W / 2 : W;
    T out((size_t)C * Ho * Wo);
    for (int c = 0; c < C; c++) for (int y = 0; y < Ho; y++) for (int x = 0; x < Wo; x++) {
        int m = -100000;
        for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
            int yy = y * stride + dy, xx = x * stride + dx;
            if (yy < H && xx < W) m = std::max(m, in[((size_t)c * H + yy) * W + xx]);
        }
        out[((size_t)c * Ho + y) * Wo + x] = m;
    }
    return out;
}
static T up_ref(const T &in, int C, int H, int W) {
    T out((size_t)C * 4 * H * W);
    for (int c = 0; c < C; c++) for (int y = 0; y < 2 * H; y++) for (int x = 0; x < 2 * W; x++) out[((size_t)c * 2 * H + y) * 2 * W + x] = in[((size_t)c * H + y / 2) * W + x / 2];
    return out;
}

int main() {
#ifndef TB_H
#define TB_H 64
#endif
#ifndef TB_W
#define TB_W 96
#endif
    const int H0 = TB_H, W0 = TB_W;      // override with -DTB_H=.. -DTB_W=.. (multiples of 32) to test other tile/edge geometries
    Plan plan;
    if (!build_plan(H0, W0, plan)) { printf("bad input size\n"); return 1; }
    printf("arena %ld words (%.1f MB), weights %ld words, bias entries %ld\n", plan.arena_words, plan.arena_words * 16 / 1e6, plan.wgt_words, plan.bias_entries);
    srand(1234);

    // ---- random network
    std::vector<T> wts(NUM_OPS), bias(NUM_OPS), mult(NUM_OPS);
    std::vector<wword_t> wgt_mem(plan.wgt_words);
    std::vector<ap_int<32>> bias_mem(plan.bias_entries);
    std::vector<ap_int<16>> mult_mem(plan.bias_entries);
    for (int i = 0; i < NUM_OPS; i++) {
        const OpSpec &o = OPS[i];
        if (o.type != OP_CONV3 && o.type != OP_CONV1) continue;
        const int K = o.type == OP_CONV3 ? 3 : 1, CI = o.icg * 8, CO = o.ocg * 8;
        wts[i].resize((size_t)CO * CI * K * K); bias[i].resize(CO); mult[i].resize(CO);
        for (auto &v : wts[i]) v = rnd(-64, 63);
        const int m0 = std::max(1, (int)(65536.0 / (std::sqrt((double)CI * K * K) * 37.0)));    // keeps the output spread near the input spread
        for (int c = 0; c < CO; c++) { bias[i][c] = rnd(-3000, 3000); mult[i][c] = std::max(1, m0 + rnd(-m0 / 4, m0 / 4)); }
        const int ci = conv_index(i);
        (void)ci;
        const long w_off = plan.desc[i][D_W_OFF], b_off = plan.desc[i][D_B_OFF];
        if (K == 3) pack_w3(wts[i], CO, CI, wgt_mem.data() + w_off); else pack_w1(wts[i], CO, CI, wgt_mem.data() + w_off);
        for (int c = 0; c < CO; c++) { bias_mem[b_off + c] = bias[i][c]; mult_mem[b_off + c] = mult[i][c]; }
    }

    // ---- input image: 3 real channels, 5 padding channels
    T img((size_t)8 * H0 * W0, 0);
    for (int c = 0; c < 3; c++) for (int k = 0; k < H0 * W0; k++) img[(size_t)c * H0 * W0 + k] = rnd(-300, 300);
    std::vector<word_t> arena(plan.arena_words + 16);
    pack_fm(img, 8, H0, W0, arena.data() + plan.tensor_off[T_IMG]);
    std::vector<ap_int<32>> desc_mem((size_t)NUM_OPS * DESC_WORDS);
    for (int i = 0; i < NUM_OPS; i++) for (int k = 0; k < DESC_WORDS; k++) desc_mem[i * DESC_WORDS + k] = plan.desc[i][k];

    // ---- hardware model: both arena ports point at the same memory
    yolo_net(arena.data(), arena.data(), wgt_mem.data(), bias_mem.data(), mult_mem.data(), desc_mem.data(), NUM_OPS);

    // ---- reference, operation by operation (each op's reference input is the reference output of the previous one -> errors do not propagate)
    std::vector<T> tens(NUM_T);   // reference tensors (concat is assembled below)
    tens[T_IMG] = img;
    T cat((size_t)48 * plan.H[T_CAT] * plan.W[T_CAT], 0);
    int errs = 0;
    auto check = [&](int op, const T &ref, int out_t, int out_g, int groups) {
        const int H = plan.H[out_t], W = plan.W[out_t];
        T got = unpack_fm(arena.data() + plan.tensor_off[out_t] + (size_t)out_g * H * W, groups * 8, H, W);
        int e = 0, mn = 1 << 30, mx = -(1 << 30); long nz = 0;
        for (size_t k = 0; k < ref.size(); k++) { if (got[k] != ref[k]) { if (e < 3) printf("   mismatch op%d idx %zu got %d exp %d\n", op, k, got[k], ref[k]); e++; } mn = std::min(mn, ref[k]); mx = std::max(mx, ref[k]); nz += ref[k] != 0; }
        printf("op %2d  out %dx%dx%d  ref range [%d,%d] nonzero %.0f%%  : %s (%d errors)\n", op, groups * 8, H, W, mn, mx, 100.0 * nz / ref.size(), e ? "FAIL" : "PASS", e);
        errs += e;
    };
    auto fetch = [&](int t, int g0, int groups) { return unpack_fm(arena.data() + plan.tensor_off[t] + (size_t)g0 * plan.H[t] * plan.W[t], groups * 8, plan.H[t], plan.W[t]); };
    for (int i = 0; i < NUM_OPS; i++) {
        const OpSpec &o = OPS[i];
        const int H = H0 >> o.shift, W = W0 >> o.shift;
        // reference input = what the hardware wrote earlier (already verified) -> each op is tested on its own
        T in = fetch(o.in_t, o.in_g, o.icg);
        if (i == 0) in = img;
        T ref;
        int out_groups = o.ocg;
        if (o.type == OP_CONV3 || o.type == OP_CONV1) {
            ref = conv_ref(in, o.icg * 8, o.ocg * 8, H, W, o.type == OP_CONV3 ? 3 : 1, wts[i], bias[i], mult[i], o.leaky);
            if (o.pool) ref = pool_ref(ref, o.ocg * 8, H, W, 2);
        } else if (o.type == OP_POOL2) ref = pool_ref(in, o.icg * 8, H, W, 2), out_groups = o.icg;
        else if (o.type == OP_POOL1) ref = pool_ref(in, o.icg * 8, H, W, 1), out_groups = o.icg;
        else ref = up_ref(in, o.icg * 8, H, W), out_groups = o.icg;
        check(i, ref, o.out_t, o.out_g, out_groups);
    }
    printf("tiles chosen:"); for (int i = 0; i < NUM_OPS; i++) if (OPS[i].type <= OP_CONV1) printf(" op%d=%dx%d", i, plan.desc[i][D_R], plan.desc[i][D_WT]); printf("\n");
    // tile choice for the real input size
    Plan big; build_plan(1280, 736 + 0, big);
    printf("1280x736 tiles:"); for (int i = 0; i < NUM_OPS; i++) if (OPS[i].type <= OP_CONV1) printf(" op%d=%dx%d", i, big.desc[i][D_R], big.desc[i][D_WT]);
    printf("\n1280x736 arena %.1f MB, weights %.2f MB\n", big.arena_words * 16 / 1e6, big.wgt_words * 8 / 1e6);
    printf(errs ? "TEST FAILED\n" : "TEST PASSED\n");
    return errs ? 1 : 0;
}
