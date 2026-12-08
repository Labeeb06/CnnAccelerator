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

    tr = datasets.MNIST(data_dir, train=TRUE, download=TRUE)
    te = datasets.MNIST(data_dir, train=FALSE, download=TRUE)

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

        print(f" epoch {ep + 1.:2d}/{epochs} train loss {tot / n:.4f} float test acc {acc * 100:.2f}%")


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
    for c in range(NCLS):
        if logits(c) > best:
            best, best_i = logits[c], c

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


