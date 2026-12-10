#!/usr/bin/env python3
"""
run_hw_test.py  -  host-side test of the CNN accelerator on the Nexys A7-100T.

Sends MNIST test images to the FPGA over the USB-UART, reads back the predicted digit
and compares it with (a) the Python integer golden model and (b) the true label.

Protocol (taken from the VHDL):
    115200 baud, 8N1.
    PC -> FPGA : 784 bytes per image, row-major, each byte = pixel >> 1  (0..127)
    FPGA -> PC : 1 ASCII byte '0'..'9' when inference is finished (~1.3 ms later)
    The FPGA has no handshake: bytes sent while it is busy are dropped, so this script always
    waits for the reply before sending the next image. Press BTNR (reset) before every run so
    the board's byte counter starts at 0.

Install:   pip install pyserial numpy
Examples:
    python run_hw_test.py --list
    python run_hw_test.py --dry-run --n 200                       # no board needed
    python run_hw_test.py --port COM5 --n 10                      # Windows
    python run_hw_test.py --port /dev/ttyUSB1 --n 1000 --csv out.csv   # Linux
"""
import argparse
import csv
import os
import struct
import sys
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

IMG = 28
NPIX = IMG * IMG          # 784
K = 3
NF = 4
POOL = 13
NFLAT = NF * POOL * POOL  # 676
NCLS = 10
PRECHECK_INDEX = 3        # test image #3 is a clean "0" -> board must answer '0'


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_idx(path):
    """Read an MNIST idx file (images -> (N,28,28) uint8, labels -> (N,) uint8)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    magic, n = struct.unpack(">II", raw[:8])
    if magic == 2051:                                   # images
        rows, cols = struct.unpack(">II", raw[8:16])
        return np.frombuffer(raw, np.uint8, offset=16).reshape(n, rows, cols)
    if magic == 2049:                                   # labels
        return np.frombuffer(raw, np.uint8, offset=8)
    raise ValueError(f"{path}: not an MNIST idx file (magic {magic})")


def to_q(images_u8):
    """uint8 0..255 -> 0..127, exactly what the network was trained on and the FPGA expects."""
    return images_u8.astype(np.int64) >> 1


# ----------------------------------------------------------------------------
# Integer golden model (same maths as gen_cnn.py)
# ----------------------------------------------------------------------------
def load_params(path):
    z = np.load(path)
    q = {k: z[k] for k in ("w1", "b1", "w2", "b2")}
    q = {k: v.astype(np.int64) for k, v in q.items()}
    q["S1"] = int(z["S1"])
    return q


def golden_predict(imgs_q, q):
    """imgs_q: (N,28,28) int64 in 0..127 -> predicted classes (N,)."""
    win = sliding_window_view(imgs_q, (K, K), axis=(1, 2))                 # (N,26,26,3,3)
    acc = np.einsum("nijkl,fkl->nfij", win, q["w1"]) + q["b1"][None, :, None, None]
    v = np.clip(acc >> q["S1"], 0, 127)                                    # arithmetic shift + ReLU
    n = v.shape[0]
    pool = v.reshape(n, NF, POOL, 2, POOL, 2).max(axis=(3, 5)).reshape(n, NFLAT)
    logits = pool @ q["w2"].T + q["b2"][None, :]
    return logits.argmax(axis=1)                                           # ties -> lowest index


# ----------------------------------------------------------------------------
# Serial helpers
# ----------------------------------------------------------------------------
def list_ports():
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        print("pyserial is not installed:  pip install pyserial")
        return
    ports = list(lp.comports())
    if not ports:
        print("No serial ports found.")
    for p in ports:
        print(f"  {p.device:<14} {p.description}")
    print("\nThe Nexys A7 may appear as two ports; the UART one is usually the higher-numbered one.")


def open_port(name, baud, timeout):
    try:
        import serial
    except ImportError:
        sys.exit("pyserial is not installed:  pip install pyserial")
    try:
        port = serial.Serial(name, baud, bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                             stopbits=serial.STOPBITS_ONE, timeout=timeout, write_timeout=5)
    except (serial.SerialException, OSError) as exc:
        sys.exit(f"Could not open {name}: {exc}\n"
                 "  - wrong port name? run with --list\n"
                 "  - port busy? close PuTTY / other serial terminals / Vivado Hardware Manager sessions")
    port.reset_input_buffer()
    port.reset_output_buffer()
    return port


def send_image(port, img_q):
    """Send one image (784 values 0..127) as 784 raw bytes."""
    data = img_q.astype(np.uint8).reshape(-1).tobytes()
    assert len(data) == NPIX
    try:
        port.write(data)
        port.flush()
    except OSError as exc:
        if type(exc).__name__ == "SerialTimeoutException":
            raise TimeoutError(f"write timeout: {exc}") from exc
        raise


def read_reply(port):
    """Read one reply byte and return the digit 0..9. Raises TimeoutError / ValueError."""
    b = port.read(1)
    if len(b) == 0:
        raise TimeoutError("no reply from the board")
    code = b[0]
    if not (0x30 <= code <= 0x39):
        raise ValueError(f"unexpected reply byte 0x{code:02X} (expected ASCII '0'..'9')")
    return code - 0x30


def resync(port, short_timeout=0.05):
    """
    Realign the board's byte counter after a lost/extra byte: send zero bytes in small chunks
    until a reply comes back (at most one image's worth is ever needed). Returns True on success.
    """
    port.reset_input_buffer()
    old = port.timeout
    port.timeout = short_timeout
    try:
        for _ in range(NPIX // 16 + 2):
            port.write(bytes(16))
            port.flush()
            if port.read(1):
                time.sleep(0.05)
                port.reset_input_buffer()
                return True
    finally:
        port.timeout = old
    return False


# ----------------------------------------------------------------------------
# Software stand-in for the board (for --dry-run): the same 784-bytes-in / 1-byte-out protocol,
# computed from the bytes it actually receives, so it also checks what the script sends.
# ----------------------------------------------------------------------------
class FakeBoard:
    def __init__(self, params, fault_index=None):
        self.q = params
        self.buf = bytearray()
        self.out = bytearray()
        self.count = 0
        self.fault_index = fault_index
        self.timeout = 1.0

    def write(self, data):
        for byte in data:
            self.buf.append(byte)
            if len(self.buf) == NPIX:
                img = np.frombuffer(bytes(self.buf), np.uint8).astype(np.int64).reshape(1, IMG, IMG)
                pred = int(golden_predict(img, self.q)[0])
                if self.fault_index is not None and self.count == self.fault_index:
                    pred = (pred + 1) % 10
                self.out.append(0x30 + pred)
                self.buf.clear()
                self.count += 1
        return len(data)

    def read(self, n=1):
        res = bytes(self.out[:n])
        del self.out[:n]
        return res

    def flush(self):
        pass

    def reset_input_buffer(self):
        self.out.clear()

    def reset_output_buffer(self):
        pass

    def close(self):
        pass


# ----------------------------------------------------------------------------
# Test run and report
# ----------------------------------------------------------------------------
def precheck(port, images_q, params):
    """Send one known image first so a wiring/port/baud/reset problem is obvious immediately."""
    if PRECHECK_INDEX >= len(images_q):
        return
    send_image(port, images_q[PRECHECK_INDEX])
    got = read_reply(port)
    want = int(golden_predict(images_q[PRECHECK_INDEX:PRECHECK_INDEX + 1], params)[0])
    print(f"Pre-check on test image {PRECHECK_INDEX}: board says {got}, golden model says {want}")
    if got != want:
        sys.exit("Pre-check FAILED. Check: correct port, BTNR pressed before the run, pixel >> 1 "
                 "applied, bitstream loaded.")


def run_test(port, images_q, labels, golden, indices, do_resync):
    results = []                       # (index, label, golden, hardware, seconds)
    t_start = time.time()
    for n, idx in enumerate(indices, 1):
        t0 = time.time()
        for attempt in (0, 1):
            try:
                send_image(port, images_q[idx])
                hw = read_reply(port)
                break
            except TimeoutError:
                if attempt == 0 and do_resync:
                    print(f"  image {idx}: timeout - trying to resync the board ...")
                    if resync(port):
                        continue
                sys.exit(f"\nTimeout on image {idx}. Press BTNR on the board and rerun "
                         "(or use --resync to try automatic recovery).")
            except ValueError as exc:
                sys.exit(f"\nImage {idx}: {exc}")
        results.append((int(idx), int(labels[idx]), int(golden[n - 1]), hw, time.time() - t0))
        if n % 50 == 0 or n == len(indices):
            print(f"  {n}/{len(indices)} images done  ({time.time() - t_start:.1f} s)")
    return results, time.time() - t_start


def report(results, total_time, csv_path, params, images_q, indices, dry_run=False):
    idxs = np.array([r[0] for r in results])
    labels = np.array([r[1] for r in results])
    gold = np.array([r[2] for r in results])
    hw = np.array([r[3] for r in results])
    n = len(results)

    agree = (hw == gold)
    print("\n================ RESULTS ================")
    print(f"images tested                 : {n}")
    print(f"hardware == golden model      : {agree.sum()}/{n}  ({agree.mean() * 100:.2f}%)")
    print(f"hardware accuracy vs labels   : {(hw == labels).mean() * 100:.2f}%")
    print(f"golden model accuracy         : {(gold == labels).mean() * 100:.2f}%")
    link_note = "dry-run fake board" if dry_run else "limited by the 115200-baud serial link"
    print(f"time                          : {total_time:.1f} s  ({total_time / n * 1000:.1f} ms/image, "
          f"{link_note})")

    bad = np.where(~agree)[0]
    if bad.size:
        print(f"\nMISMATCHES with the golden model ({bad.size}):")
        for b in bad[:20]:
            print(f"  test image {idxs[b]}: hardware {hw[b]}, golden {gold[b]}, label {labels[b]}")
        if bad.size > 20:
            print(f"  ... and {bad.size - 20} more (see CSV)")
    else:
        print("\nNo mismatches: the hardware is bit-exact with the integer model on these images.")

    cm = np.zeros((NCLS, NCLS), dtype=int)
    for t, p in zip(labels, hw):
        cm[t, p] += 1
    print("\nConfusion matrix (rows = true digit, columns = hardware prediction):")
    print("      " + " ".join(f"{c:4d}" for c in range(NCLS)))
    for t in range(NCLS):
        print(f"  {t:2d}  " + " ".join(f"{cm[t, c]:4d}" for c in range(NCLS)))

    # PC-side timing for context (batched numpy; not comparable to a one-MAC hardware design)
    t0 = time.time()
    golden_predict(images_q[indices[:min(200, len(indices))]], params)
    per = (time.time() - t0) / min(200, len(indices))
    print(f"\nFor reference: numpy integer model on this PC: {per * 1000:.3f} ms/image (batched). "
          "FPGA compute latency is 127,767 cycles = 1.278 ms at 100 MHz; the ~70 ms/image above "
          "is the time to send 784 bytes at 115200 baud.")

    if csv_path:
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "label", "golden", "hardware", "match", "seconds"])
            for (i, l, g, h, s) in results:
                w.writerow([i, l, g, h, int(g == h), f"{s:.4f}"])
        print(f"Per-image results written to {csv_path}")
    return bad.size


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Test the FPGA CNN accelerator over UART.")
    ap.add_argument("--port", help="serial port, e.g. COM5 or /dev/ttyUSB1")
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    ap.add_argument("--dry-run", action="store_true", help="use a software fake board (no hardware)")
    ap.add_argument("--fake-fault", type=int, default=None, metavar="K",
                    help="dry-run only: make the fake board answer wrongly on its K-th image")
    ap.add_argument("--n", type=int, default=100, help="number of images (default 100)")
    ap.add_argument("--start", type=int, default=0, help="first test-image index (default 0)")
    ap.add_argument("--images-path",
                    default=os.path.join("data", "MNIST", "raw", "t10k-images-idx3-ubyte"))
    ap.add_argument("--labels-path",
                    default=os.path.join("data", "MNIST", "raw", "t10k-labels-idx1-ubyte"))
    ap.add_argument("--params", default=os.path.join("export", "quantized_params.npz"))
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--timeout", type=float, default=2.0, help="seconds to wait for each reply")
    ap.add_argument("--csv", default="hw_results.csv", help="per-image results file ('' to disable)")
    ap.add_argument("--no-precheck", action="store_true", help="skip the single-image check")
    ap.add_argument("--resync", action="store_true", help="try to recover automatically on a timeout")
    ap.add_argument("--yes", action="store_true", help="do not wait for Enter before starting")
    a = ap.parse_args()

    if a.list:
        list_ports()
        return 0
    if not a.dry_run and not a.port:
        ap.error("--port is required (use --list to see ports, or --dry-run to test without a board)")

    print("Loading MNIST test set and model parameters ...")
    images = load_idx(a.images_path)
    labels = load_idx(a.labels_path)
    params = load_params(a.params)
    if a.n <= 0 or a.start < 0 or a.start + a.n > len(images):
        sys.exit(f"--start/--n out of range (n must be >= 1; test set has {len(images)} images)")
    images_q = to_q(images)
    indices = np.arange(a.start, a.start + a.n)

    print("Computing golden predictions ...")
    golden = golden_predict(images_q[indices], params)

    if a.dry_run:
        print("DRY RUN: using the software fake board.")
        port = FakeBoard(params, fault_index=a.fake_fault)
    else:
        port = open_port(a.port, a.baud, a.timeout)
        if not a.yes:
            input("Press BTNR on the board (reset), then press Enter here ... ")

    try:
        if not a.no_precheck:
            precheck(port, images_q, params)
        # The pre-check consumed one image on the board; the byte counter is back at 0 afterwards,
        # so the real run starts clean.
        print(f"Running {a.n} images (indices {a.start}..{a.start + a.n - 1}) ...")
        results, total = run_test(port, images_q, labels, golden, indices, a.resync)
    finally:
        port.close()

    n_bad = report(results, total, a.csv or None, params, images_q, indices, dry_run=a.dry_run)
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())