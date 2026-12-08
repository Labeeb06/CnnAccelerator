import argparse
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


#Frozen network geometry
IMG = 28
K = 3
NF = 4
CONV_OUT = IMG - K + 1
POOL_OUT = CONV_OUT // 2
NFLAT = NF * POOL_OUT * POOL_OUT
NCLS = 10
SX = 1.0 / 127.0



# DATA -------------------------
def load_mnist(data_dir):
    """Returns uint8 images (N, 28, 28) and labels for train and test."""
    from torchvision import datasets #imported lazily so the rest can be tested without torch

    tr = datasets.MNIST(data_dir, train=True, download=True)
    te = datasets.MNIST(data_dir, train=False, download=True)

    return (tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy())

def to_q8(u8_images):
    """uint8 0..255 to int64 0..127 (what the pc will send to FPGA)"""

    return u8_images.astype(np.int64) >> 1


#FLOAT TRAINING (pytorch) ----------------------
def train_float(xtr_q, ytr, xte_q, yte, epochs, seed):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)


    model = nn.Sequential(
        nn.Conv2d(1, NF, K),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(NFLAT, NCLS),
    )

    Xtr = torch.from_numpy(xtr_q * SX).float().unsqueeze(1)
    Ytr = torch.from_numpy(ytr).long()
    Xte = torch.from_numpy(xte_q * SX).float().unsqueeze(1)
    Yte = torch.from_numpy(yte).long()


    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossf = nn.CrossEntropyLoss()
    n = Xtr.shape[0]
    bs = 128
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0

        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == Yte).float().mean().item()

        print(f" epoch {ep + 1:2d}/{epochs} train loss {tot / n:.4f} float test acc {acc * 100:.2f}%")


    p = {
        "w1": model[0].weight.detach().numpy()[:, 0, :, :].astype(np.float64), 

        "b1":model[0].bias.detach().numpy().astype(np.float64),

        "w2":model[4].weight.detach().numpy().astype(np.float64),

        "b2":model[4].bias.detach().numpy().astype(np.float64),

        "float_acc": acc,
    }

    return p


#Integer Golden Model -- vectorised -----------------------------
def conv_acc(imgs_q, w1, b1):
    """imgs_q (N, 28, 28) int64 to accumulators (N, 4, 26, 26) int64 (before shift)"""
    win = sliding_window_view(imgs_q, (K, K), axis=(1,2))
    acc = np.einsum("nijkl,fkl->nfij", win, w1) + b1[None, :, None, None]
    
    return acc

def golden_vec(imgs_q, q):
    acc = conv_acc(imgs_q, q["w1"], q["b1"])
    v = np.clip(acc >> q["S1"], 0, 127)

    n = v.shape[0]
    pool = v.reshape(n, NF, POOL_OUT, 2, POOL_OUT, 2).max(axis=(3, 5))
    flat = pool.reshape(n, NFLAT)

    logits = flat @ q["w2"].T + q["b2"][None, :]
    pred = logits.argmax(axis=1)

    return flat, logits, pred


#Integer Golden Model - Slow loops that mirror the VHDL FSM exactly
def golden_loop(img_q_flat, q):
    """img_q_flat: list/array of 784 ints. Returns (pool[676], logits[10], pred)."""
    w1, b1, w2, b2, S1 = q["w1"], q["b1"], q["w2"], q["b2"], q["S1"]
    pool = [0] * NFLAT
    for f in range(NF):
        for py in range(POOL_OUT):
            for px in range(POOL_OUT):
                m = 0

                for dy in range(2):
                    for dx in range(2):
                        acc = int(b1[f])
                        for ky in range(K):
                            for kx in range(K):
                                r = 2 * py + dy + ky
                                c = 2 * px + dx + kx
                                acc += int(w1[f, ky, kx]) * int(img_q_flat[r * IMG + c])

                        val = acc >> S1
                        if val > 127:
                            val = 127

                        if val > m:
                            m = val

                pool[f * POOL_OUT * POOL_OUT + py * POOL_OUT + px] = m

    logits = []
    best, best_i = None, 0
    for c in range(NCLS):
        acc = int(b2[c])
        for i in range(NFLAT):
            acc += int(w2[c, i]) * pool[i]
        logits.append(acc)
        if best is None or acc > best:
            best, best_i = acc, c

    return pool, logits, best_i




# Quantization ----------------------------

def quantize(p, xcal_q):
    """Float params -> integer params + shift S1 (calibrated on xcal_q)."""
    s_w1 = np.abs(p["w1"]).max() / 127.0
    w1 = np.clip(np.rint(p["w1"] / s_w1), -127, 127).astype(np.int64)
    b1 = np.rint(p["b1"] / (s_w1 * SX)).astype(np.int64)
 
    acc = conv_acc(xcal_q, w1, b1)
    pos = acc[acc > 0]
    p999 = float(np.percentile(pos, 99.9)) if pos.size else 127.0
    S1 = max(0, int(np.ceil(np.log2(max(p999, 1.0) / 127.0))))
    s_a = s_w1 * SX * (2 ** S1)                    
 
    s_w2 = np.abs(p["w2"]).max() / 127.0
    w2 = np.clip(np.rint(p["w2"] / s_w2), -127, 127).astype(np.int64)
    b2 = np.rint(p["b2"] / (s_w2 * s_a)).astype(np.int64)
 
    q = {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "S1": S1}
    info = {"s_w1": s_w1, "s_w2": s_w2, "s_a": s_a, "p999": p999}
    return q, info

#VHDL File export ------------------------------
def vhdl_int_list(vals, per_line=9):
    lines = []
    vals = [int(v) for v in vals]
    for i in range(0, len(vals), per_line):
        lines.append("    " + ", ".join(str(v) for v in vals[i:i + per_line]))
    return ",\n".join(lines)
 
 
def write_cnn_pkg(path, q):
    w1_flat = q["w1"].reshape(-1)       # index f*9 + ky*3 + kx
    with open(path, "w") as fh:
        fh.write("-- AUTO-GENERATED by gen_cnn.py - do not edit by hand\n")
        fh.write("library ieee;\nuse ieee.std_logic_1164.all;\n\n")
        fh.write("package cnn_pkg is\n")
        fh.write(f"  constant IMG_W    : integer := {IMG};\n")
        fh.write(f"  constant KSIZE    : integer := {K};\n")
        fh.write(f"  constant NFILT    : integer := {NF};\n")
        fh.write(f"  constant POOL_W   : integer := {POOL_OUT};\n")
        fh.write(f"  constant NFLAT    : integer := {NFLAT};\n")
        fh.write(f"  constant NCLASS   : integer := {NCLS};\n")
        fh.write(f"  constant SHIFT1   : integer := {q['S1']};\n\n")
        fh.write("  type int_arr_t is array (natural range <>) of integer;\n\n")
        fh.write("  -- conv weights, index = f*9 + ky*3 + kx\n")
        fh.write(f"  constant CONV_W : int_arr_t(0 to {len(w1_flat) - 1}) := (\n")
        fh.write(vhdl_int_list(w1_flat) + "\n  );\n\n")
        fh.write(f"  constant CONV_B : int_arr_t(0 to {NF - 1}) := (\n")
        fh.write(vhdl_int_list(q["b1"]) + "\n  );\n\n")
        fh.write(f"  constant DENSE_B : int_arr_t(0 to {NCLS - 1}) := (\n")
        fh.write(vhdl_int_list(q["b2"]) + "\n  );\n")
        fh.write("end package cnn_pkg;\n")
 
 
def write_dense_pkg(path, q):
    w = q["w2"].reshape(-1)             # address = class*676 + i  (row-major)
    n = len(w)
    with open(path, "w") as fh:
        fh.write("-- AUTO-GENERATED by gen_cnn.py - do not edit by hand\n")
        fh.write("library ieee;\nuse ieee.std_logic_1164.all;\n\n")
        fh.write("package dense_weights_pkg is\n")
        fh.write(f"  constant DENSE_W_LEN : integer := {n};\n")
        fh.write(f"  type dense_rom_t is array (0 to {n - 1}) of std_logic_vector(7 downto 0);\n")
        fh.write("  -- two's-complement int8, address = class*676 + i\n")
        fh.write("  constant DENSE_W : dense_rom_t := (\n")
        for i in range(0, n, 16):
            chunk = ", ".join('x"%02X"' % (int(v) & 0xFF) for v in w[i:i + 16])
            fh.write("    " + chunk + (",\n" if i + 16 < n else "\n"))
        fh.write("  );\nend package dense_weights_pkg;\n")
 
 
def write_lines(path, values):
    with open(path, "w") as fh:
        for v in values:
            fh.write(f"{int(v)}\n")
 
 
def pick_test_images(labels):
    """first test image of each digit 0..9"""
    return [int(np.where(labels == d)[0][0]) for d in range(10)]
 
 
def export_all(out_dir, q, info, xte_q, yte, acc_float, acc_int, n_loop_checked, sel):
    n_test = len(yte)
    os.makedirs(out_dir, exist_ok=True)
    tv = os.path.join(out_dir, "test_vectors")
    os.makedirs(tv, exist_ok=True)
 
    write_cnn_pkg(os.path.join(out_dir, "cnn_pkg.vhd"), q)
    write_dense_pkg(os.path.join(out_dir, "dense_weights_pkg.vhd"), q)
    np.savez(os.path.join(out_dir, "quantized_params.npz"), **{k: np.asarray(v) for k, v in q.items()})
 
    imgs = xte_q[sel]
    pool, logits, pred = golden_vec(imgs, q)
    write_lines(os.path.join(tv, "tv_images.txt"), imgs.reshape(-1))     # N*784 lines, 0..127
    write_lines(os.path.join(tv, "tv_pool.txt"), pool.reshape(-1))       # N*676 lines
    write_lines(os.path.join(tv, "tv_logits.txt"), logits.reshape(-1))   # N*10 lines
    write_lines(os.path.join(tv, "tv_pred.txt"), pred)                   # N lines
    write_lines(os.path.join(tv, "tv_labels.txt"), yte[sel])             # N lines (true digit)
 
    worst_dense = int(np.abs(q["b2"]).max()) + 127 * 127 * NFLAT
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(f"float test accuracy        : {acc_float * 100:.2f}%\n")
        fh.write(f"integer golden accuracy    : {acc_int * 100:.2f}%  ({n_test} test images)\n")
        fh.write(f"loop-vs-vector check       : {n_loop_checked} images identical\n")
        fh.write(f"S1 (conv requant shift)    : {q['S1']}\n")
        fh.write(f"conv weights int8 range    : {q['w1'].min()} .. {q['w1'].max()}\n")
        fh.write(f"conv bias                  : {q['b1'].tolist()}\n")
        fh.write(f"dense bias                 : {q['b2'].tolist()}\n")
        fh.write(f"dense worst-case |acc|     : {worst_dense} (int32 limit 2147483647)\n")
        fh.write(f"scales s_w1,s_w2,s_a       : {info['s_w1']:.6g}, {info['s_w2']:.6g}, {info['s_a']:.6g}\n")
        fh.write(f"test vector image indices  : {sel}\n")
        fh.write(f"test vector true labels    : {yte[sel].tolist()}\n")
        fh.write(f"test vector golden preds   : {pred.tolist()}\n")

#Build everything from float params (separate from main() so can be tested w/o torch) ------------------------

def build(p, xtr_q, xte_q, yte, out_dir):
    print("Quantizing ...")
    q, info = quantize(p, xtr_q[:5000])
    print(f"  S1 = {q['S1']}   (99.9th pct conv acc = {info['p999']:.0f})")
 
    print("Running integer golden model on the full test set ...")
    flat, logits, pred = golden_vec(xte_q, q)
    acc_int = float((pred == yte).mean())
    print(f"  integer accuracy = {acc_int * 100:.2f}%   (float was {p['float_acc'] * 100:.2f}%)")
 
    # overflow guard: everything must fit in the 32-bit accumulator
    worst_dense = int(np.abs(q["b2"]).max()) + 127 * 127 * NFLAT
    assert worst_dense < 2 ** 31, "dense accumulator could overflow int32"
    assert np.abs(logits).max() < 2 ** 31
 
    # slow loop model must agree exactly with the vector model
    sel = pick_test_images(yte)
    n_chk = 0
    print("Cross-checking loop model against vector model ...")
    v_pool, v_logits, v_pred = golden_vec(xte_q[sel], q)
    for k, idx in enumerate(sel):
        l_pool, l_logits, l_pred = golden_loop(xte_q[idx].reshape(-1), q)
        assert l_pool == v_pool[k].tolist(), f"pool mismatch on image {idx}"
        assert l_logits == v_logits[k].tolist(), f"logit mismatch on image {idx}"
        assert l_pred == int(v_pred[k]), f"pred mismatch on image {idx}"
        n_chk += 1
    print(f"  {n_chk} images identical")
 
    export_all(out_dir, q, info, xte_q, yte, p["float_acc"], acc_int, n_chk, sel)
    print(f"\nDone. Files written to ./{out_dir}/  (see summary.txt)")
    if acc_int < 0.95:
        print("WARNING: integer accuracy < 95%. Try --epochs 12 or another --seed before moving on.")
    return q


#Main ------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="export")
    ap.add_argument("--data-dir", default="data")
    a = ap.parse_args()
 
    print("Loading MNIST ...")
    xtr, ytr, xte, yte = load_mnist(a.data_dir)
    xtr_q, xte_q = to_q8(xtr), to_q8(xte)
 
    print("Training float model ...")
    p = train_float(xtr_q, ytr, xte_q, yte, a.epochs, a.seed)
    build(p, xtr_q, xte_q, yte, a.out)
 
 
if __name__ == "__main__":
    sys.exit(main())