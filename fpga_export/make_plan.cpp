// make_plan.cpp -- host tool (plain C++, no HLS headers): writes the descriptor table and prints the DDR layout for one input size.
//   g++ -I../hls_top make_plan.cpp -o make_plan && ./make_plan 736 1280        (height first)
// outputs plan_<H>x<W>.bin (16 x int32 per operation) and layout_<H>x<W>.txt (tensor offsets in 128-bit words, tiles, blob sizes)
#include "net_def.h"
int main(int argc, char **argv) {
    int H = argc > 1 ? atoi(argv[1]) : 736, W = argc > 2 ? atoi(argv[2]) : 1280;
    Plan p;
    if (!build_plan(H, W, p)) { printf("height and width must be multiples of 32\n"); return 1; }
    char n[128];
    sprintf(n, "plan_%dx%d.bin", H, W); FILE *f = fopen(n, "wb"); fwrite(p.desc, 4, NUM_OPS * DESC_WORDS, f); fclose(f);
    sprintf(n, "layout_%dx%d.txt", H, W); f = fopen(n, "w");
    fprintf(f, "input %dx%d  arena %ld words (x16 bytes = %.1f MB)  weights %ld words (%.2f MB)  bias/mult entries %ld\n", H, W, p.arena_words, p.arena_words * 16 / 1e6, p.wgt_words, p.wgt_words * 8 / 1e6, p.bias_entries);
    const char *tn[NUM_T] = {"IMG", "C0", "C1", "C2", "C3", "CAT", "P4", "C5", "P5", "C6", "C7", "C8", "Y1(head1)", "C10", "C11", "Y2(head2)"};
    for (int t = 0; t < NUM_T; t++) fprintf(f, "tensor %-10s offset %9ld words  groups %3d  size %dx%d\n", tn[t], p.tensor_off[t], TSPEC[t].groups, p.H[t], p.W[t]);
    for (int i = 0; i < NUM_OPS; i++) fprintf(f, "op %2d type %d H %4d W %4d icg %3d ocg %3d tile %2dx%-2d leaky %d pool %d in %ld out %ld w_off %ld b_off %ld\n", i, p.desc[i][D_TYPE], p.desc[i][D_H], p.desc[i][D_W], p.desc[i][D_ICG], p.desc[i][D_OCG], p.desc[i][D_R], p.desc[i][D_WT], p.desc[i][D_LEAKY], p.desc[i][D_POOL], (long)p.desc[i][D_IN_OFF], (long)p.desc[i][D_OUT_OFF], (long)p.desc[i][D_W_OFF], (long)p.desc[i][D_B_OFF]);
    fclose(f);
    printf("wrote plan_%dx%d.bin and layout_%dx%d.txt\n", H, W, H, W);
    return 0;
}
