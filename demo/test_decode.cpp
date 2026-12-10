// PC test of host/decode_person.h:  g++ -O2 -std=c++14 -I../board_bringup/host test_decode.cpp -o test_decode
//   ./test_decode decode.txt head1.bin head2.bin 23 40 46 80     -> prints the detections as "x1 y1 x2 y2 score"
#include "decode_person.h"
static std::vector<int16_t> rd16(const char *p) { std::ifstream f(p, std::ios::binary | std::ios::ate); std::vector<int16_t> v((size_t)f.tellg() / 2); f.seekg(0); f.read((char *)v.data(), v.size() * 2); return v; }
int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "usage: test_decode decode.txt head1.bin head2.bin H1 W1 H2 W2\n"); return 1; }
    DecodeCfg c; if (!load_decode_cfg(argv[1], c)) { fprintf(stderr, "bad decode.txt\n"); return 1; }
    auto a = rd16(argv[2]), b = rd16(argv[3]);
    auto d = decode_person(a.data(), atoi(argv[4]), atoi(argv[5]), b.data(), atoi(argv[6]), atoi(argv[7]), c);
    for (auto &x : d) printf("%.3f %.3f %.3f %.3f %.5f\n", x.x1, x.y1, x.x2, x.y2, x.score);
    return 0;
}
