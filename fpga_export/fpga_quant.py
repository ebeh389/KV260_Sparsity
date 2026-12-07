"""fpga_quant.py -- turns the BN-folded float YOLOv3-tiny into the integer network that the FPGA runs, and mirrors that integer
arithmetic exactly in numpy (hw_forward).  Pure numpy: no torch needed here.

Hardware arithmetic per convolution (hls_top engines):
    acc   = sum(x_int * w_int)                          x: 10-bit activation, w: 8-bit weight, acc: 32 bit
    y_int = ((acc + bias_int) * mult + 32768) >> 16     mult: int16 per output channel, bias_int: int32 per output channel
    y_int = saturate(y_int, -512 .. 511);  leaky: y_int<0 -> (y_int*205 + 1024) >> 11
    (2x2 max-pool, nearest upsample and concat do not change values.)
Scales: every tensor has one scale s = range/511 (value per integer step; range from calibration).  The concat feeds conv19 with two
different scales (the upsampled conv17 output and the conv8 output); that is folded exactly into conv19's weights (w * s_in[c]), so the
hardware needs no rescale.  Weights: per-output-channel scale, 8 bit.  Heads are 10 bit (the engines saturate to 10 bit).
"""
import json, os
import numpy as np

SLOPE_FLOAT = 0.1
LEAKY_NUM, LEAKY_SH = 205, 11
QMAX_ACT = 511
# (name, K, cin, cout, leaky) -- same order as ptq_coco.SPECS and the 13 conv operations of net_def.h
# heads: 255 outputs = COCO; the person-only network has 18 (quantise_network takes cout from the weights)
SPECS = [("conv0", 3, 3, 16, 1), ("conv2", 3, 16, 32, 1), ("conv4", 3, 32, 64, 1), ("conv6", 3, 64, 128, 1),
         ("conv8", 3, 128, 256, 1), ("conv10", 3, 256, 512, 1), ("conv12", 3, 512, 1024, 1), ("conv13", 1, 1024, 256, 1),
         ("conv14", 3, 256, 512, 1), ("conv15", 1, 512, 255, 0), ("conv17", 1, 256, 128, 1), ("conv19", 3, 384, 256, 1),
         ("conv20", 1, 256, 255, 0)]
SRC = [None, 0, 1, 2, 3, 4, 5, 6, 7, 8, 7, "cat", 11]      # which layer's output feeds conv i (None = image)
HEADS = (9, 12)
pad8 = lambda n: (n + 7) // 8 * 8


# ------------------------------------------------------------------------------------------------ float reference (numpy)
def _conv(x, w, b, k):
    """x [C,H,W] float64, w [O,C,k,k], b [O] -> [O,H,W] (zero padding)."""
    C, H, W = x.shape
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    out = np.zeros((w.shape[0], H, W), dtype=np.float64)
    for ky in range(k):
        for kx in range(k):
            out += np.tensordot(w[:, :, ky, kx], xp[:, ky:ky + H, kx:kx + W], axes=(1, 0))
    return out + b[:, None, None]


def _pool2(x):
    C, H, W = x.shape
    return x.reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))


def _pool1(x):
    xp = np.pad(x, ((0, 0), (0, 1), (0, 1)), mode="edge")
    return np.maximum.reduce([xp[:, :-1, :-1], xp[:, :-1, 1:], xp[:, 1:, :-1], xp[:, 1:, 1:]])


def _up(x):
    return x.repeat(2, axis=1).repeat(2, axis=2)


def _skeleton(x, cv):
    """the network graph, shared by the float and the integer forward; cv(i, tensor) -> conv output of layer i"""
    s0 = cv(0, x); s1 = _pool2(s0)
    s2 = cv(1, s1); s3 = _pool2(s2)
    s4 = cv(2, s3); s5 = _pool2(s4)
    s6 = cv(3, s5); s7 = _pool2(s6)
    s8 = cv(4, s7); s9 = _pool2(s8)
    s10 = cv(5, s9); s11 = _pool1(s10)
    s12 = cv(6, s11)
    s13 = cv(7, s12)
    s14 = cv(8, s13)
    h0 = cv(9, s14)
    s16 = cv(10, s13)
    s19 = cv(11, np.concatenate([_up(s16), s8], axis=0))
    h1 = cv(12, s19)
    return h0, h1


def float_forward(layers, x, record=None):
    """layers: list of dict(w,b,act) float numpy; x [3,H,W] in 0..1.  record: dict collecting (max, 99.99 percentile) of |tensor|."""
    def stat(key, t):
        if record is not None:
            a = np.abs(t).reshape(-1)
            k = max(1, int(a.size * 0.9999))
            record.setdefault(key, []).append((float(a.max()), float(np.partition(a, k - 1)[k - 1])))
    stat("in0", x)
    def cv(i, t):
        L = layers[i]
        y = _conv(t, L["w"].astype(np.float64), L["b"].astype(np.float64), SPECS[i][1])
        if L["act"]:
            y = np.where(y >= 0, y, y * SLOPE_FLOAT)
        stat(f"out{i}", y)
        return y
    return _skeleton(x.astype(np.float64), cv)


def calibrate(layers, images, method="percentile"):
    """ranges: {'in0': r, 'out0': r, ...}; same statistics as ptq_coco.calibrate (max of per-image maxima, or mean of per-image 99.99th percentiles)"""
    rec = {}
    for x in images:
        float_forward(layers, x, record=rec)
    out = {}
    for k, v in rec.items():
        mx = max(a for a, _ in v); pc = float(np.mean([b for _, b in v]))
        out[k] = max(pc if method == "percentile" else mx, 1e-6)
    return out


# ------------------------------------------------------------------------------------------------ quantisation
def quantise_network(layers, ranges):
    """-> list of dict per conv: w_int [CO,CI,K,K] int8 (channels padded to multiples of 8), bias_int int32, mult int16, leaky, K, s_out, ..."""
    s_out = [ranges[f"out{i}"] / QMAX_ACT for i in range(13)]
    s_img = ranges["in0"] / QMAX_ACT
    q, warns, ws_all = [], [], []
    for i, (name, K, cin, cout, leaky) in enumerate(SPECS):
        w = layers[i]["w"].astype(np.float64); b = layers[i]["b"].astype(np.float64)
        cout = w.shape[0]                                            # heads: 255 (COCO) or 18 (person only)
        assert w.shape[1:] == (cin, K, K), (name, w.shape)
        # per-input-channel scale of the tensor feeding this layer
        if SRC[i] is None: s_in = np.full(cin, s_img)
        elif SRC[i] == "cat": s_in = np.concatenate([np.full(128, s_out[10]), np.full(256, s_out[4])])
        else: s_in = np.full(cin, s_out[SRC[i]])
        w_eff = w * s_in[None, :, None, None]                        # real value per integer input step
        ws = np.maximum(np.abs(w_eff).reshape(cout, -1).max(axis=1), 1e-30) / 127.0
        w_int = np.clip(np.round(w_eff / ws[:, None, None, None]), -128, 127)
        bias_int = np.round(b / ws)
        ws_all.append(ws)
        mult = np.round(ws / s_out[i] * 65536.0)
        if mult.max() > 32767: warns.append(f"{name}: mult up to {mult.max():.0f} exceeds int16 -> output range too small for this layer")
        if mult.min() < 1: warns.append(f"{name}: mult rounds to {mult.min():.0f} for some channels (weights negligible vs output scale)")
        pos = mult[mult > 0]
        rel = float(np.max(0.5 / pos)) if pos.size else 0.0
        mult = np.clip(mult, 0, 32767)
        if rel > 0.02: warns.append(f"{name}: mult is small ({mult[mult > 0].min():.0f}), rounding error up to {100 * rel:.1f}% of that channel's gain")
        bound = (np.abs(w_int).reshape(cout, -1).sum(axis=1) * 512 + np.abs(bias_int)).max()
        if bound >= 2 ** 31: warns.append(f"{name}: accumulator bound {bound:.3g} exceeds 32 bit")
        cop, cip = pad8(cout), pad8(cin)
        wp = np.zeros((cop, cip, K, K), np.int8); wp[:cout, :cin] = w_int
        bp = np.zeros(cop, np.int32); bp[:cout] = bias_int
        mp = np.ones(cop, np.int16); mp[:cout] = mult
        q.append(dict(name=name, K=K, cin=cin, cout=cout, cin_p=cip, cout_p=cop, leaky=leaky, w=wp, bias=bp, mult=mp,
                      s_out=s_out[i], mult_min=int(mult.min()), mult_max=int(mult.max()), mult_rel_err=rel))
    return q, dict(s_img=s_img, s_out=s_out, warnings=warns, ws=ws_all)


# ------------------------------------------------------------------------------------------------ integer forward = the hardware
def quantise_input(x, s_img):
    """x [3,H,W] float 0..1 -> int [8,H,W] (5 padding channels are zero)"""
    xi = np.clip(np.round(x / s_img), -512, 511).astype(np.int64)
    out = np.zeros((8,) + xi.shape[1:], np.int64); out[:3] = xi
    return out


def hw_forward(q, x_int):
    """bit-exact model of yolo_net.  x_int [8,H,W] ints.  Returns the two head tensors as int [256,h,w]."""
    def cv(i, t):
        L = q[i]
        acc = np.rint(_conv(t.astype(np.float64), L["w"].astype(np.float64), np.zeros(L["cout_p"]), L["K"])).astype(np.int64)   # exact: |acc| < 2^53
        r = (((acc + L["bias"][:, None, None].astype(np.int64)) * L["mult"][:, None, None].astype(np.int64)) + 32768) >> 16
        r = np.clip(r, -512, 511)
        if L["leaky"]:
            r = np.where(r < 0, (r * LEAKY_NUM + (1 << (LEAKY_SH - 1))) >> LEAKY_SH, r)
        return r
    return _skeleton(x_int.astype(np.int64), cv)


def dequant_heads(q, heads_int):
    """-> two float arrays [255,h,w] in the units of the float network's head outputs"""
    return [h[:q[i]["cout"]].astype(np.float64) * q[i]["s_out"] for h, i in zip(heads_int, HEADS)]


# ------------------------------------------------------------------------------------------------ blobs
def pack_blobs(q):
    """weights.bin (64-bit words, little endian), bias.bin (int32), mult.bin (int16): conv layers in order; layout as net_pack.h"""
    wparts, bparts, mparts = [], [], []
    for L in q:
        cop, cip, K = L["cout_p"], L["cin_p"], L["K"]
        ocg, icg = cop // 8, cip // 8
        if K == 3:    # [og, ig, o, c, ky*3+kx] -> index i = ((o*8+c)*3+ky)*3+kx
            a = L["w"].reshape(ocg, 8, icg, 8, 9).transpose(0, 2, 1, 3, 4)
        else:         # [og, ig, o, c]: word o = the 8 input-channel weights
            a = L["w"].reshape(ocg, 8, icg, 8).transpose(0, 2, 1, 3)
        wparts.append(np.ascontiguousarray(a).astype(np.int8).reshape(-1))
        bparts.append(L["bias"].astype("<i4")); mparts.append(L["mult"].astype("<i2"))
    return np.concatenate(wparts).tobytes(), np.concatenate(bparts).tobytes(), np.concatenate(mparts).tobytes()


def write_blobs(q, info, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    w, b, m = pack_blobs(q)
    for n, d in (("weights.bin", w), ("bias.bin", b), ("mult.bin", m)):
        open(os.path.join(out_dir, n), "wb").write(d)
    meta = dict(layers=[{k: (v if not isinstance(v, np.generic) else v.item()) for k, v in L.items() if k not in ("w", "bias", "mult")} for L in q],
                s_img=info["s_img"], s_out=info["s_out"], warnings=info["warnings"],
                weights_words=len(w) // 8, bias_entries=len(b) // 4)
    json.dump(meta, open(os.path.join(out_dir, "quant_info.json"), "w"), indent=1)
    return meta


def write_input(x_int, path):
    np.ascontiguousarray(x_int.astype("<i2")).tofile(path)


def read_heads(path_y1, path_y2, H0, W0, ch=256):
    h1 = np.fromfile(path_y1, "<i2").reshape(ch, H0 // 32, W0 // 32).astype(np.int64)
    h2 = np.fromfile(path_y2, "<i2").reshape(ch, H0 // 16, W0 // 16).astype(np.int64)
    return [h1, h2]


def head_metrics(float_heads, deq_heads):
    out = []
    for f, d in zip(float_heads, deq_heads):
        err = f - d
        out.append(dict(max_abs_err=float(np.abs(err).max()), rms_err=float(np.sqrt((err ** 2).mean())),
                        rms_signal=float(np.sqrt((f ** 2).mean())), sqnr_db=float(10 * np.log10((f ** 2).mean() / max((err ** 2).mean(), 1e-30)))))
    return out
