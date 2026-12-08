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
