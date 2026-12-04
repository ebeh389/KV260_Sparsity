// net_tb_real.cpp -- csim test bench with the REAL exported network: reads weights.bin / bias.bin / mult.bin / input.bin written by export_fpga.py,
// runs yolo_net, writes head1.bin / head2.bin (int16 [HEAD_G*8][h][w]).  Python then compares them bit for bit with its integer model.
// Folder with the files: environment variable FPGA_BLOBS (default "fpga_blobs").  Input size: macros NET_H / NET_W (default 736 x 1280)
// or the file size_hw.txt in that folder ("H W").
#include "yolo_net.h"
#include "net_pack.h"
#include <string>
#include <cstring>
#include <fstream>

static bool read_file(const std::string &p, std::vector<char> &v) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { printf("cannot open %s\n", p.c_str()); return false; }
    v.resize((size_t)f.tellg()); f.seekg(0); f.read(v.data(), v.size()); return true;
}

int main() {
    const char *e = getenv("FPGA_BLOBS");
    const std::string dir = e ? e : "fpga_blobs";
    int H0 = 0, W0 = 0;
    { std::ifstream s(dir + "/size_hw.txt"); if (!(s >> H0 >> W0)) { printf("missing %s/size_hw.txt\n", dir.c_str()); return 1; } }
    Plan plan;
    if (!build_plan(H0, W0, plan)) { printf("size must be a multiple of 32\n"); return 1; }
    std::vector<char> wb, bb, mb, ib;
    if (!read_file(dir + "/weights.bin", wb) || !read_file(dir + "/bias.bin", bb) || !read_file(dir + "/mult.bin", mb) || !read_file(dir + "/input.bin", ib)) return 1;
    if ((long)wb.size() != plan.wgt_words * 8 || (long)bb.size() != plan.bias_entries * 4 || (long)mb.size() != plan.bias_entries * 2 ||
        (long)ib.size() != 8L * H0 * W0 * 2) { printf("blob sizes do not match the plan (weights %zu/%ld bias %zu/%ld mult %zu/%ld input %zu/%ld)\n", wb.size(), plan.wgt_words * 8, bb.size(), plan.bias_entries * 4, mb.size(), plan.bias_entries * 2, ib.size(), 8L * H0 * W0 * 2); return 1; }

    std::vector<wword_t> wgt(plan.wgt_words);
    for (long i = 0; i < plan.wgt_words; i++) { wword_t w = 0; for (int b = 0; b < 8; b++) w.range(b * 8 + 7, b * 8) = ap_uint<8>((unsigned char)wb[i * 8 + b]); wgt[i] = w; }
    std::vector<ap_int<32>> bias(plan.bias_entries); std::vector<ap_int<16>> mult(plan.bias_entries);
    for (long i = 0; i < plan.bias_entries; i++) {
        int32_t b; int16_t m; memcpy(&b, &bb[i * 4], 4); memcpy(&m, &mb[i * 2], 2); bias[i] = b; mult[i] = m;
    }
    std::vector<int> img((size_t)8 * H0 * W0);
    for (size_t i = 0; i < img.size(); i++) { int16_t v; memcpy(&v, &ib[i * 2], 2); img[i] = v; }
    std::vector<word_t> arena(plan.arena_words + 16);
    pack_fm(img, 8, H0, W0, arena.data() + plan.tensor_off[T_IMG]);
    std::vector<ap_int<32>> desc((size_t)NUM_OPS * DESC_WORDS);
    for (int i = 0; i < NUM_OPS; i++) for (int k = 0; k < DESC_WORDS; k++) desc[i * DESC_WORDS + k] = plan.desc[i][k];

    yolo_net(arena.data(), arena.data(), wgt.data(), bias.data(), mult.data(), desc.data(), NUM_OPS);

    const int outs[2] = {T_Y1, T_Y2}; const char *names[2] = {"head1.bin", "head2.bin"};
    for (int k = 0; k < 2; k++) {
        const int t = outs[k];
        std::vector<int> h = unpack_fm(arena.data() + plan.tensor_off[t], HEAD_G * 8, plan.H[t], plan.W[t]);
        std::vector<int16_t> o(h.begin(), h.end());
        std::ofstream f(dir + "/" + names[k], std::ios::binary); f.write((const char *)o.data(), o.size() * 2);
        printf("wrote %s (%d x %d x %d)\n", names[k], HEAD_G * 8, plan.H[t], plan.W[t]);
    }
    return 0;
}
