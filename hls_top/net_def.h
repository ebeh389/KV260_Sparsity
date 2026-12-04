// net_def.h -- YOLOv3-tiny layer table, DDR memory plan, tile choice and the descriptor format for the sequencer (yolo_net).
// Host-side / test-bench code (std::vector free, so a bare-metal or Linux host can use it too). The hardware only sees the descriptor array.
//
// Operations (16) for the standard YOLOv3-tiny cfg (13 conv layers):
//   c0 3x3 3->16 +pool | c1 16->32 +pool | c2 32->64 +pool | c3 64->128 +pool | c4 128->256 (no pool; written into the concat buffer)
//   pool2 (c4 -> 13x13) | c5 3x3 256->512 | pool1 (2x2 stride 1) | c6 3x3 512->1024 | c7 1x1 1024->256 | c8 3x3 256->512
//   head1 1x1 512->255(256) linear | c10 1x1 256->128 (from c7) | upsample x2 -> concat buffer | c11 3x3 384->256 | head2 1x1 256->255(256) linear
// Channels are padded to multiples of 8 (input 3->8, heads 255->256, or 18->24 for the person-only network (HEAD_G)).
#ifndef NET_DEF_H
#define NET_DEF_H
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Output groups (8 channels each) of the two detection heads: 32 = COCO (255 -> 256 channels); 3 = person only (3 anchors x 6 = 18 -> 24 channels).
// Only the descriptors change: the engines take the group count at run time, so the same bitstream runs both.
#ifndef HEAD_G
#define HEAD_G 3
#endif

enum OpType { OP_CONV3 = 0, OP_CONV1 = 1, OP_POOL2 = 2, OP_POOL1 = 3, OP_UP2 = 4 };

constexpr int NUM_OPS = 16;
constexpr int DESC_WORDS = 16;       // 32-bit words per descriptor
// descriptor word indices
enum { D_TYPE = 0, D_H, D_W, D_ICG, D_OCG, D_R, D_WT, D_LEAKY, D_POOL, D_IN_OFF, D_OUT_OFF, D_W_OFF, D_B_OFF };

// tensors (each gets its own DDR region -> nothing is overwritten, every layer output can be inspected afterwards)
enum { T_IMG, T_C0, T_C1, T_C2, T_C3, T_CAT, T_P4, T_C5, T_P5, T_C6, T_C7, T_C8, T_Y1, T_C10, T_C11, T_Y2, NUM_T };
struct TensorSpec { int groups; int shift; };            // size = (H0>>shift) x (W0>>shift)
static const TensorSpec TSPEC[NUM_T] = {
    {1, 0}, {2, 1}, {4, 2}, {8, 3}, {16, 4}, {48, 4}, {32, 5}, {64, 5}, {64, 5}, {128, 5}, {32, 5}, {64, 5}, {HEAD_G, 5}, {16, 5}, {32, 4}, {HEAD_G, 4}};

struct OpSpec { int type, in_t, in_g, out_t, out_g, icg, ocg, leaky, pool, shift; };   // shift: input size = H0>>shift
static const OpSpec OPS[NUM_OPS] = {
    {OP_CONV3, T_IMG, 0,  T_C0,  0,  1,   2, 1, 1, 0},   // c0
    {OP_CONV3, T_C0,  0,  T_C1,  0,  2,   4, 1, 1, 1},   // c1
    {OP_CONV3, T_C1,  0,  T_C2,  0,  4,   8, 1, 1, 2},   // c2
    {OP_CONV3, T_C2,  0,  T_C3,  0,  8,  16, 1, 1, 3},   // c3
    {OP_CONV3, T_C3,  0,  T_CAT, 16, 16, 32, 1, 0, 4},   // c4 (unpooled, into the concat buffer behind the 16 upsampled groups)
    {OP_POOL2, T_CAT, 16, T_P4,  0,  32, 32, 0, 0, 4},   // pool2 of c4
    {OP_CONV3, T_P4,  0,  T_C5,  0,  32, 64, 1, 0, 5},   // c5
    {OP_POOL1, T_C5,  0,  T_P5,  0,  64, 64, 0, 0, 5},   // 2x2 stride-1 pool
    {OP_CONV3, T_P5,  0,  T_C6,  0,  64, 128, 1, 0, 5},  // c6
    {OP_CONV1, T_C6,  0,  T_C7,  0,  128, 32, 1, 0, 5},  // c7
    {OP_CONV3, T_C7,  0,  T_C8,  0,  32, 64, 1, 0, 5},   // c8
    {OP_CONV1, T_C8,  0,  T_Y1,  0,  64, HEAD_G, 0, 0, 5},   // head 1 (linear)
    {OP_CONV1, T_C7,  0,  T_C10, 0,  32, 16, 1, 0, 5},   // c10
    {OP_UP2,   T_C10, 0,  T_CAT, 0,  16, 16, 0, 0, 5},   // upsample x2 -> first 16 groups of the concat buffer
    {OP_CONV3, T_CAT, 0,  T_C11, 0,  48, 32, 1, 0, 4},   // c11
    {OP_CONV1, T_C11, 0,  T_Y2,  0,  32, HEAD_G, 0, 0, 4}};  // head 2 (linear)

// hardware limits of the engines (see conv3x3.h / conv1x1.h)
constexpr int C3_IN_WORDS = 16384, C3_MAX_OCG = 32, C3_W_WORDS = 72;
constexpr int C1_IN_B = 4096, C1_OUT_B = 2048, C1_W_WORDS = 8;

// largest tile (R x Wt, each <= 16) that fits the engine buffers; pool needs even sizes
static inline void pick_tile(int type, int H, int W, int icg, int ocg_chunk, bool pool, int &R, int &Wt) {
    int best = -1; R = 1; Wt = 1;
    for (int r = (H < 16 ? H : 16); r >= 1; r--) {
        if (pool && (r & 1)) continue;
        for (int w = (W < 16 ? W : 16); w >= 1; w--) {
            if (pool && (w & 1)) continue;
            bool ok;
            if (type == OP_CONV3) ok = (long)icg * (r + 2) * (w + 2) <= C3_IN_WORDS;
            else { int tr = (r * w + 2) / 3; ok = (long)icg * tr <= C1_IN_B && (long)ocg_chunk * tr <= C1_OUT_B; }
            if (ok && r * w > best) { best = r * w; R = r; Wt = w; }
        }
    }
}

struct Plan {
    int32_t desc[NUM_OPS][DESC_WORDS];
    long tensor_off[NUM_T];     // DDR word offset of every tensor
    long arena_words;           // total size of the feature-map arena (words of 128 bit)
    long wgt_words;             // size of the weight blob (64-bit words)
    long bias_entries;          // size of the bias / mult blobs
    int H[NUM_T], W[NUM_T];
};

// H0, W0 must be multiples of 32
static inline bool build_plan(int H0, int W0, Plan &p) {
    if ((H0 % 32) || (W0 % 32)) return false;
    long off = 0;
    for (int t = 0; t < NUM_T; t++) {
        p.H[t] = H0 >> TSPEC[t].shift; p.W[t] = W0 >> TSPEC[t].shift;
        p.tensor_off[t] = off;
        off += (long)TSPEC[t].groups * p.H[t] * p.W[t];
    }
    p.arena_words = off;
    long wo = 0, bo = 0;
    for (int i = 0; i < NUM_OPS; i++) {
        const OpSpec &o = OPS[i];
        int *d = p.desc[i];
        for (int k = 0; k < DESC_WORDS; k++) d[k] = 0;
        const int H = H0 >> o.shift, W = W0 >> o.shift;
        d[D_TYPE] = o.type; d[D_H] = H; d[D_W] = W; d[D_ICG] = o.icg; d[D_OCG] = o.ocg; d[D_LEAKY] = o.leaky; d[D_POOL] = o.pool;
        d[D_IN_OFF]  = (int)(p.tensor_off[o.in_t]  + (long)o.in_g  * p.H[o.in_t]  * p.W[o.in_t]);
        d[D_OUT_OFF] = (int)(p.tensor_off[o.out_t] + (long)o.out_g * p.H[o.out_t] * p.W[o.out_t]);
        if (o.type == OP_CONV3 || o.type == OP_CONV1) {
            int R, Wt;
            const int chunk = o.type == OP_CONV3 ? (o.ocg < C3_MAX_OCG ? o.ocg : C3_MAX_OCG) : o.ocg;
            pick_tile(o.type, H, W, o.icg, chunk, o.pool, R, Wt);
            d[D_R] = R; d[D_WT] = Wt;
            d[D_W_OFF] = (int)wo; d[D_B_OFF] = (int)bo;
            wo += (long)o.ocg * o.icg * (o.type == OP_CONV3 ? C3_W_WORDS : C1_W_WORDS);
            bo += (long)o.ocg * 8;
        }
    }
    p.wgt_words = wo; p.bias_entries = bo;
    return true;
}

// indices of the 13 convolutions among the 16 operations
static inline int conv_index(int op) { int n = 0; for (int i = 0; i < op; i++) if (OPS[i].type <= OP_CONV1) n++; return n; }

#endif
