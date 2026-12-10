// yolo_board.cpp -- runs yolo_net on the KV260 (Linux, root):  loads the exported blobs and the plan, starts the accelerator, times it, checks the heads.
//   (on the board)  gcc -c reg_access.c dma_buffer.c ; g++ -O2 -std=c++14 yolo_board.cpp reg_access.o dma_buffer.o -o yolo_board
//   sudo ./yolo_board <blob_dir> [--runs N] [--frames DIR --out DIR [--max-frames N]] [--per-op] [--tile OP:R:W ...] [--seconds S --power <hwmon file>] [--ctrl 0xA0000000]
//   --tile OP:R:W  overrides the tile (R rows x W columns, pooled ops need even sizes) of operation OP (0 = c0 ...) for tile-size experiments
// blob_dir: weights.bin bias.bin mult.bin input.bin size_hw.txt (+ head1_expected.bin head2_expected.bin).
// Needs the fpga_dma_buf.ko module loaded with buf_size_kb >= 96000 (see README) and the bitstream loaded.
extern "C" {
#include "reg_access.h"
#include "dma_buffer.h"
}
#include "net_def.h"
#include "decode_person.h"
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <fstream>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool rd(const std::string &p, std::vector<char> &v) {
    std::ifstream f(p, std::ios::binary | std::ios::ate); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); return false; }
    v.resize((size_t)f.tellg()); f.seekg(0); f.read(v.data(), v.size()); return true;
}
// register map (csynth report): 0x00 CTRL, 0x10/0x1c/0x28/0x34/0x40/0x4c = arena_rd, arena_wr, wgt, bias, mult, plan (64 bit: lo, hi), 0x58 nops
enum { R_CTRL = 0x00, R_RD = 0x10, R_WR = 0x1c, R_WGT = 0x28, R_BIAS = 0x34, R_MULT = 0x40, R_PLAN = 0x4c, R_NOPS = 0x58 };
static void set_ptr(reg_region_t *r, uint32_t off, uint32_t paddr) { reg_write32(r, off, paddr); reg_write32(r, off + 4, 0); }

static reg_region_t g_reg;
// one frame (first `nops` operations); returns seconds, <0 on timeout
static double run_once(int nops) {
    reg_write32(&g_reg, R_NOPS, nops);
    double t0 = now();
    reg_write32(&g_reg, R_CTRL, 1);                              // ap_start
    while (!(reg_read32(&g_reg, R_CTRL) & 0x2)) {                // ap_done (read clears it)
        if (now() - t0 > 20.0) return -1;
    }
    return now() - t0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <blob_dir> [--runs N] [--per-op] [--seconds S --power file] [--ctrl 0xA0000000]\n", argv[0]); return 1; }
    std::string dir = argv[1]; int runs = 10; bool per_op = false; std::vector<int> tl; double seconds = 0; std::string power_file; uint32_t ctrl = 0xA0000000u; std::string frames_dir, out_dir = "."; int max_frames = 0;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--runs" && i + 1 < argc) runs = atoi(argv[++i]);
        else if (a == "--per-op") per_op = true;
        else if (a == "--tile" && i + 1 < argc) { int o, r, w; if (sscanf(argv[++i], "%d:%d:%d", &o, &r, &w) != 3 || o < 0 || o >= NUM_OPS || r < 1 || w < 1 || r > 16 || w > 16) { fprintf(stderr, "bad --tile (use OP:R:W, R,W <= 16)\n"); return 1; } tl.push_back(o); tl.push_back(r); tl.push_back(w); }
        else if (a == "--seconds" && i + 1 < argc) seconds = atof(argv[++i]);
        else if (a == "--power" && i + 1 < argc) power_file = argv[++i];
        else if (a == "--frames" && i + 1 < argc) frames_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--max-frames" && i + 1 < argc) max_frames = atoi(argv[++i]);
        else if (a == "--ctrl" && i + 1 < argc) ctrl = (uint32_t)strtoul(argv[++i], nullptr, 0);
    }
    int H0 = 0, W0 = 0; { std::ifstream s(dir + "/size_hw.txt"); if (!(s >> H0 >> W0)) { fprintf(stderr, "missing size_hw.txt\n"); return 1; } }
    Plan plan; if (!build_plan(H0, W0, plan)) { fprintf(stderr, "size must be a multiple of 32\n"); return 1; }
    for (size_t k = 0; k + 2 < tl.size(); k += 3) {
        plan.desc[tl[k]][D_R] = tl[k + 1]; plan.desc[tl[k]][D_WT] = tl[k + 2];
        printf("tile override: op %d -> %d x %d\n", tl[k], tl[k + 1], tl[k + 2]);
    }
    std::vector<char> wb, bb, mb, ib;
    if (!rd(dir + "/weights.bin", wb) || !rd(dir + "/bias.bin", bb) || !rd(dir + "/mult.bin", mb) || !rd(dir + "/input.bin", ib)) return 1;
    if ((long)wb.size() != plan.wgt_words * 8 || (long)bb.size() != plan.bias_entries * 4 || (long)mb.size() != plan.bias_entries * 2 || (long)ib.size() != 8L * H0 * W0 * 2) { fprintf(stderr, "blob sizes do not match the plan\n"); return 1; }

    // ---- DDR layout inside the fpga_dma_buf region (byte offsets, 4 KB aligned)
    auto al = [](size_t x) { return (x + 4095) & ~(size_t)4095; };
    const size_t arena_bytes = (size_t)plan.arena_words * 16;
    const uint32_t o_arena = 0, o_wgt = (uint32_t)al(arena_bytes), o_bias = (uint32_t)(o_wgt + al(wb.size())), o_mult = (uint32_t)(o_bias + al(bb.size())),
                   o_plan = (uint32_t)(o_mult + al(mb.size()));
    const size_t need = o_plan + 4096;
    if (dma_buffer_init() != 0) return 1;
    if (need > dma_buffer_total_size()) { fprintf(stderr, "need %zu bytes, fpga_dma_buf has %zu: reload it with buf_size_kb=%zu\n", need, dma_buffer_total_size(), need / 1024 + 1024); return 1; }
    char *base = (char *)dma_buffer_ptr(0);
    const uint32_t pbase = dma_buffer_base_paddr();
    memset(base, 0, need);
    memcpy(base + o_wgt, wb.data(), wb.size()); memcpy(base + o_bias, bb.data(), bb.size()); memcpy(base + o_mult, mb.data(), mb.size());
    memcpy(base + o_plan, plan.desc, sizeof(plan.desc));
    // input image -> T_IMG as 128-bit words (8 channels x 10 bit in the low 80 bits)
    {
        const int16_t *img = (const int16_t *)ib.data();
        uint64_t *dst = (uint64_t *)(base + o_arena + (size_t)plan.tensor_off[T_IMG] * 16);
        for (int p = 0; p < H0 * W0; p++) {
            unsigned __int128 w = 0;
            for (int c = 0; c < 8; c++) w |= (unsigned __int128)((uint32_t)img[(size_t)c * H0 * W0 + p] & 0x3FF) << (c * 10);
            dst[2 * p] = (uint64_t)w; dst[2 * p + 1] = (uint64_t)(w >> 64);
        }
    }
    if (reg_region_open(&g_reg, ctrl, 0x10000) != 0) { perror("reg_region_open"); return 1; }
    set_ptr(&g_reg, R_RD, pbase + o_arena); set_ptr(&g_reg, R_WR, pbase + o_arena);
    set_ptr(&g_reg, R_WGT, pbase + o_wgt); set_ptr(&g_reg, R_BIAS, pbase + o_bias); set_ptr(&g_reg, R_MULT, pbase + o_mult); set_ptr(&g_reg, R_PLAN, pbase + o_plan);
    printf("input %dx%d, arena %.1f MB, weights %.2f MB, buffer phys 0x%x, control regs at 0x%x\n", H0, W0, arena_bytes / 1e6, wb.size() / 1e6, pbase, ctrl);

    // ---- first run + correctness
    double t = run_once(NUM_OPS);
    if (t < 0) { fprintf(stderr, "TIMEOUT: accelerator did not finish in 20 s (check the bitstream, clock and the control base address)\n"); return 2; }
    printf("first run: %.2f ms\n", t * 1e3);
    int bad = 0;
    const int outs[2] = {T_Y1, T_Y2};
    for (int k = 0; k < 2; k++) {
        const int tt = outs[k], h = plan.H[tt], w = plan.W[tt];
        std::vector<int16_t> o((size_t)HEAD_G * 8 * h * w);
        const uint64_t *src = (const uint64_t *)(base + o_arena + (size_t)plan.tensor_off[tt] * 16);
        for (int g = 0; g < HEAD_G; g++) for (int p = 0; p < h * w; p++) {
            unsigned __int128 wd = ((unsigned __int128)src[2 * ((size_t)g * h * w + p) + 1] << 64) | src[2 * ((size_t)g * h * w + p)];
            for (int c = 0; c < 8; c++) { int v = (int)((wd >> (c * 10)) & 0x3FF); if (v & 0x200) v -= 1024; o[((size_t)(g * 8 + c) * h * w) + p] = (int16_t)v; }
        }
        char nm[64]; sprintf(nm, "/head%d.bin", k + 1);
        std::ofstream(dir + nm, std::ios::binary).write((const char *)o.data(), o.size() * 2);
        std::vector<char> ex; sprintf(nm, "/head%d_expected.bin", k + 1);
        if (rd(dir + nm, ex) && ex.size() == o.size() * 2) {
            size_t n = 0; const int16_t *e = (const int16_t *)ex.data(); for (size_t i = 0; i < o.size(); i++) n += o[i] != e[i];
            printf("head%d: %zu of %zu values differ from the expected (C++/Python) result\n", k + 1, n, o.size()); bad += n != 0;
        } else printf("head%d written (no expected file to compare)\n", k + 1);
    }
    printf(bad ? "RESULT MISMATCH\n" : "RESULT OK (bit-identical)\n");

    // ---- frames mode: detect people in every frame listed in DIR/frames.txt (raw uint8 RGB [3][H0][W0] files made by demo/prep_frames.py)
    if (!frames_dir.empty()) {
        std::vector<char> lutb; DecodeCfg dc;
        if (!rd(frames_dir + "/input_lut.bin", lutb) || lutb.size() != 512 || !load_decode_cfg(frames_dir + "/decode.txt", dc)) { fprintf(stderr, "need input_lut.bin and decode.txt in %s (run demo/prep_frames.py)\n", frames_dir.c_str()); return 1; }
        const int16_t *lut = (const int16_t *)lutb.data();
        std::ifstream fl(frames_dir + "/frames.txt"); std::string name; std::vector<std::string> names;
        while (std::getline(fl, name)) if (!name.empty()) names.push_back(name);
        if (max_frames > 0 && (int)names.size() > max_frames) names.resize(max_frames);
        FILE *fd = fopen((out_dir + "/detections.csv").c_str(), "w"), *ft = fopen((out_dir + "/timings.csv").c_str(), "w");
        if (!fd || !ft) { fprintf(stderr, "cannot write to %s\n", out_dir.c_str()); return 1; }
        fprintf(fd, "frame,x1,y1,x2,y2,score\n"); fprintf(ft, "frame,load_ms,accel_ms,decode_ms,dets\n");
        std::vector<uint8_t> rgb((size_t)3 * H0 * W0);
        const int h1 = plan.H[T_Y1], w1 = plan.W[T_Y1], h2 = plan.H[T_Y2], w2 = plan.W[T_Y2];
        std::vector<int16_t> o1((size_t)HEAD_G * 8 * h1 * w1), o2((size_t)HEAD_G * 8 * h2 * w2);
        auto unpack = [&](int tt, std::vector<int16_t> &o) {
            const int h = plan.H[tt], w = plan.W[tt];
            const uint64_t *src = (const uint64_t *)(base + o_arena + (size_t)plan.tensor_off[tt] * 16);
            for (int g = 0; g < HEAD_G; g++) for (int p = 0; p < h * w; p++) {
                unsigned __int128 wd = ((unsigned __int128)src[2 * ((size_t)g * h * w + p) + 1] << 64) | src[2 * ((size_t)g * h * w + p)];
                for (int c = 0; c < 8; c++) { int v = (int)((wd >> (c * 10)) & 0x3FF); if (v & 0x200) v -= 1024; o[((size_t)(g * 8 + c) * h * w) + p] = (int16_t)v; }
            }
        };
        uint64_t *dst = (uint64_t *)(base + o_arena + (size_t)plan.tensor_off[T_IMG] * 16);
        for (size_t f = 0; f < names.size(); f++) {
            double t0 = now();
            std::ifstream in(frames_dir + "/" + names[f], std::ios::binary); in.read((char *)rgb.data(), rgb.size());
            if (!in) { fprintf(stderr, "cannot read frame %s\n", names[f].c_str()); return 1; }
            const size_t pl = (size_t)H0 * W0;
            for (size_t p = 0; p < pl; p++) {   // 3 colour channels through the LUT, 5 padding channels stay 0
                const uint32_t r = (uint32_t)lut[rgb[p]] & 0x3FF, g = (uint32_t)lut[rgb[pl + p]] & 0x3FF, b = (uint32_t)lut[rgb[2 * pl + p]] & 0x3FF;
                dst[2 * p] = (uint64_t)r | ((uint64_t)g << 10) | ((uint64_t)b << 20); dst[2 * p + 1] = 0;
            }
            const double t1 = now();
            const double ta = run_once(NUM_OPS);
            if (ta < 0) { fprintf(stderr, "timeout on frame %zu\n", f); return 2; }
            const double t2 = now();
            unpack(T_Y1, o1); unpack(T_Y2, o2);
            std::vector<Det> d = decode_person(o1.data(), h1, w1, o2.data(), h2, w2, dc);
            const double t3 = now();
            for (const Det &x : d) fprintf(fd, "%zu,%.2f,%.2f,%.2f,%.2f,%.5f\n", f, x.x1, x.y1, x.x2, x.y2, x.score);
            fprintf(ft, "%zu,%.2f,%.2f,%.2f,%zu\n", f, (t1 - t0) * 1e3, ta * 1e3, (t3 - t2) * 1e3, d.size());
            if (f % 20 == 0) { printf("frame %zu/%zu: accelerator %.1f ms, %zu detections\n", f + 1, names.size(), ta * 1e3, d.size()); fflush(stdout); }
        }
        fclose(fd); fclose(ft);
        printf("done: %zu frames -> %s/detections.csv, timings.csv\n", names.size(), out_dir.c_str());
        return 0;
    }

    // ---- timing
    std::vector<double> ts;
    for (int i = 0; i < runs; i++) { t = run_once(NUM_OPS); if (t < 0) { fprintf(stderr, "timeout\n"); return 2; } ts.push_back(t * 1e3); }
    std::sort(ts.begin(), ts.end());
    double sum = 0; for (double x : ts) sum += x;
    printf("latency over %d runs: min %.2f ms, median %.2f ms, mean %.2f ms, max %.2f ms\n", runs, ts.front(), ts[ts.size() / 2], sum / ts.size(), ts.back());

    if (per_op) {                                    // cumulative time of the first k operations; the differences are the per-operation times
        printf("per-operation time (ms), from runs of the first k operations:\n");
        double prev = 0;
        for (int k = 1; k <= NUM_OPS; k++) {
            double best = 1e9; for (int r = 0; r < 5; r++) { double x = run_once(k); if (x < 0) return 2; best = std::min(best, x * 1e3); }
            static const char *nm[NUM_OPS] = {"c0", "c1", "c2", "c3", "c4", "pool2", "c5", "pool1", "c6", "c7", "c8", "head1", "c10", "up2", "c11", "head2"};
            printf("  op %2d %-6s %8.2f ms\n", k - 1, nm[k - 1], best - prev); prev = best;
        }
    }
    if (seconds > 0) {                               // sustained run with power sampling (INA260 through hwmon: file in microwatts)
        std::atomic<bool> stop(false); std::vector<double> idle, busy; std::atomic<int> phase(0);
        auto rdpow = [&]() { std::ifstream f(power_file); double v = -1; f >> v; return v / 1e6; };
        std::thread th([&]() { while (!stop) { if (!power_file.empty()) { double p = rdpow(); if (p >= 0) (phase == 0 ? idle : busy).push_back(p); } std::this_thread::sleep_for(std::chrono::milliseconds(100)); } });
        std::this_thread::sleep_for(std::chrono::seconds(3)); phase = 1;
        double t0 = now(); long n = 0; while (now() - t0 < seconds) { if (run_once(NUM_OPS) < 0) break; n++; }
        double el = now() - t0; stop = true; th.join();
        printf("sustained: %ld frames in %.1f s = %.2f fps (%.1f ms/frame)\n", n, el, n / el, el / n * 1e3);
        auto mean = [](const std::vector<double> &v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / v.size(); };
        if (!power_file.empty()) printf("board power: idle %.2f W, running %.2f W, difference %.2f W -> %.1f mJ per frame (difference), %.1f mJ (total)\n", mean(idle), mean(busy), mean(busy) - mean(idle), (mean(busy) - mean(idle)) * el / n * 1e3, mean(busy) * el / n * 1e3);
    }
    return bad ? 3 : 0;
}
