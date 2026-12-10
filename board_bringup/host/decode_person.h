// decode_person.h -- decode and non-maximum suppression of the two raw integer heads of the person-only network (plain C++, no board code).
// Same arithmetic as training/train_person.py decode() + eval_coco.postprocess(): logit = int16 * scale; cx = (sigmoid(tx)+gx)*stride, w = exp(tw)*anchor_w,
// score = sigmoid(obj)*sigmoid(cls); candidates with score > conf, greedy NMS (a box is dropped when IoU > nms), at most max_det boxes.
// Head layout (as written by yolo_board): int16 [24][H][W], channel = anchor*6 + [tx, ty, tw, th, obj, cls] (channels 18..23 are padding).
#ifndef DECODE_PERSON_H
#define DECODE_PERSON_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

struct HeadCfg { int stride = 32; float scale = 1.f; float aw[3] = {0, 0, 0}, ah[3] = {0, 0, 0}; };
struct DecodeCfg { HeadCfg h[2]; float conf = 0.005f, nms = 0.45f; int max_det = 100; };
struct Det { float x1, y1, x2, y2, score; };

// decode.txt (written by demo/prep_frames.py): one line per head: stride scale aw0 ah0 aw1 ah1 aw2 ah2
inline bool load_decode_cfg(const std::string &path, DecodeCfg &c) {
    std::ifstream f(path); if (!f) return false;
    for (int k = 0; k < 2; k++) {
        HeadCfg &h = c.h[k];
        if (!(f >> h.stride >> h.scale >> h.aw[0] >> h.ah[0] >> h.aw[1] >> h.ah[1] >> h.aw[2] >> h.ah[2])) return false;
    }
    return true;
}

static inline float dp_sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

inline void decode_head(const int16_t *y, int H, int W, const HeadCfg &hc, float conf, std::vector<Det> &out) {
    for (int a = 0; a < 3; a++)
        for (int gy = 0; gy < H; gy++)
            for (int gx = 0; gx < W; gx++) {
                const size_t p = (size_t)gy * W + gx, plane = (size_t)H * W;
                const float obj = (float)y[(size_t)(a * 6 + 4) * plane + p] * hc.scale, cls = (float)y[(size_t)(a * 6 + 5) * plane + p] * hc.scale;
                const float sc = dp_sigmoid(obj) * dp_sigmoid(cls);
                if (!(sc > conf)) continue;
                const float tx = (float)y[(size_t)(a * 6 + 0) * plane + p] * hc.scale, ty = (float)y[(size_t)(a * 6 + 1) * plane + p] * hc.scale;
                float tw = (float)y[(size_t)(a * 6 + 2) * plane + p] * hc.scale, th = (float)y[(size_t)(a * 6 + 3) * plane + p] * hc.scale;
                tw = std::min(6.f, std::max(-6.f, tw)); th = std::min(6.f, std::max(-6.f, th));
                const float cx = (dp_sigmoid(tx) + gx) * hc.stride, cy = (dp_sigmoid(ty) + gy) * hc.stride;
                const float w = std::exp(tw) * hc.aw[a], h = std::exp(th) * hc.ah[a];
                out.push_back({cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc});
            }
}

// greedy NMS, best first (stable for equal scores), like eval_coco.nms_indices
inline std::vector<Det> nms_dets(const std::vector<Det> &d, float thr, int max_det) {
    std::vector<int> order(d.size()); std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return d[i].score > d[j].score; });
    std::vector<Det> keep;
    std::vector<char> dead(d.size(), 0);
    for (size_t oi = 0; oi < order.size() && (int)keep.size() < max_det; oi++) {
        const int i = order[oi]; if (dead[i]) continue;
        keep.push_back(d[i]);
        const float ai = (d[i].x2 - d[i].x1) * (d[i].y2 - d[i].y1);
        for (size_t oj = oi + 1; oj < order.size(); oj++) {
            const int j = order[oj]; if (dead[j]) continue;
            const float iw = std::max(0.f, std::min(d[i].x2, d[j].x2) - std::max(d[i].x1, d[j].x1)), ih = std::max(0.f, std::min(d[i].y2, d[j].y2) - std::max(d[i].y1, d[j].y1));
            const float inter = iw * ih, aj = (d[j].x2 - d[j].x1) * (d[j].y2 - d[j].y1);
            if (inter / std::max(ai + aj - inter, 1e-12f) > thr) dead[j] = 1;
        }
    }
    return keep;
}

// h1: stride 32 head [24][H1][W1], h2: stride 16 head [24][H2][W2]
inline std::vector<Det> decode_person(const int16_t *h1, int H1, int W1, const int16_t *h2, int H2, int W2, const DecodeCfg &c) {
    std::vector<Det> cand;
    decode_head(h1, H1, W1, c.h[0], c.conf, cand);
    decode_head(h2, H2, W2, c.h[1], c.conf, cand);
    return nms_dets(cand, c.nms, c.max_det);
}
#endif
