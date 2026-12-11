# Quantized CNN Inference Accelerator for MNIST Digit Recognition

**Course:** CSEN 203L — Digital Systems Design Laboratory  
**Author:** Labeeb Abuzaroor (ID: `100000321`)  
**Target Board:** Digilent Nexys A7-100T (`XC7A100T-1CSG324C`, 100 MHz)

An end-to-end int8 Convolutional Neural Network (CNN) inference accelerator implemented in VHDL for the Digilent Nexys A7-100T FPGA. Training and static post-training integer quantization are performed offline in PyTorch, while full inference (`Conv2D -> Requant/ReLU -> MaxPool2D -> Dense -> Argmax`) runs on the FPGA under finite-state-machine control and is verified bit-exact against a Python integer golden model over USB-UART.

---

## Key Verified Results

| Metric | Result |
|---|---|
| Float PyTorch Test Accuracy (10,000 MNIST images) | **96.82%** |
| Integer Golden Model Accuracy (10,000 MNIST images) | **96.88%** |
| Real Hardware vs. Golden Agreement (`COM6`) | **10/10**, **100/100**, **1,000/1,000** (**100.00%** bit-exact) |
| Exact On-Chip Compute Latency | **127,767 cycles** (`0x0001F317`) = **1.278 ms** @ 100 MHz |
| End-to-End USB-UART Latency (115200 8N1) | **~80.0 ms/image** (serial-link bound) |
| Vivado Post-Implementation Timing (100 MHz) | **WNS = +0.136 ns**, **WHS = +0.064 ns**, **WPWS = +3.750 ns** (`0` failing / `2,747` endpoints) |
| Vivado Resource Utilization (`XC7A100T`) | **1,679 LUTs** (2.65%), **192 LUTRAM** (1.01%), **368 FFs** (0.29%), **2 DSP48E1** (0.83%), **32 IOB** (15.24%), **0 BRAM** |

---

## Repository Structure

```text
CnnAccelerator/
├── gen_cnn.py                     # Offline PyTorch training, int8 quantization & VHDL/test-vector export
├── run_hw_test.py                 # Host-side USB-UART test harness, golden comparison & CSV logger
├── CSEN203L_Project_Report.pdf    # Final project report with diagrams & Vivado screenshots
├── hw_results.csv                 # Real-board 10-image run log (10/10 match)
├── run100.csv                     # Real-board 100-image run log (100/100 match, 97.00% acc)
├── run1000.csv                    # Real-board 1,000-image run log (1,000/1,000 match, 96.10% sample acc)
├── data/MNIST/raw/                # Uncompressed MNIST IDX test/train files
├── export/
│   ├── cnn_pkg.vhd                # Auto-generated conv weights, biases, SHIFT1=8 & dimensions
│   ├── dense_weights_pkg.vhd      # Auto-generated 6,760-byte int8 dense weight ROM package
│   ├── quantized_params.npz       # Quantized integer parameters for run_hw_test.py
│   ├── summary.txt                # Training, quantization, overflow & test-vector summary
│   └── test_vectors/              # Golden test vectors (tv_images, tv_pool, tv_logits, tv_pred, tv_labels)
└── FPGA/
    ├── top.vhd                    # Top-level integration, 2-FF sync, UART-to-RAM arbiter & LEDs
    ├── cnn_core.vhd               # 15-state compute FSM, conv/pool/dense/argmax datapath
    ├── simple_ram.vhd             # 1-cycle synchronous RAM (784x8 image RAM & 676x8 pool RAM)
    ├── dense_rom.vhd              # 1-cycle synchronous ROM (6,760x8 dense weights)
    ├── uart_rx.vhd                # 115200 8N1 UART receiver (4-state FSM, DIV=868)
    ├── uart_tx.vhd                # 115200 8N1 UART transmitter (4-state FSM, DIV=868)
    ├── seg7_driver.vhd            # ~190 Hz multiplexed 8-digit active-low 7-segment display driver
    ├── nexys_a7_100t.xdc          # Pinout & timing constraints for XC7A100T-1CSG324C
    ├── tb_cnn_core.vhd            # VHDL-2008 self-checking core testbench (checks 676/676 pool + pred)
    └── tb_top.vhd                 # VHDL-2008 system testbench (UART TX/RX + LEDs + BTNC re-run)
```

---

## Network Architecture & Quantization

| Layer | Output Shape | Precision & Operation |
|---|---|---|
| Input | `1 × 28 × 28` (784 B) | `uint8 >> 1` → `0..127` (non-negative signed int8) |
| Conv2D + ReLU + Requant | `4 × 26 × 26` | 3×3 int8 weights (`-127..101`), int32 acc + bias, arithmetic `>> 8`, clamp `[0, 127]` |
| MaxPool2D (`2×2`) | `4 × 13 × 13` (676 B) | On-the-fly 2×2 unsigned max stored in `u_pool_ram` |
| Dense + Argmax | `10` logits → `1` digit | `676×10` int8 weights, int32 acc (max `|acc| = 10,903,391 << 2^31`), strict `>` argmax |

---

## Board Controls & UART Protocol

- **UART:** `115200` baud, `8N1`.
  - **PC → FPGA:** 784 raw bytes per image (row-major, each byte = `pixel >> 1`).
  - **FPGA → PC:** 1 ASCII byte (`'0'`–`'9'`, i.e., `0x30 + result`) once inference finishes (~1.28 ms later).
- **`BTNR` (Pin `M17`):** Synchronous reset (zeroes the UART byte counter and FSM — press before each run).
- **`BTNC` (Pin `N17`):** Re-run inference on the image currently stored in `u_img_ram`.
- **`SW0` (Pin `J15`):** Display mode — `0` shows the predicted digit on `AN0`; `1` shows the 32-bit hex cycle count (`0001F317`).
- **`LED[9:0]`:** One-hot encoding of the predicted digit (`0..9`) when `done = '1'`.

---

## Quick Start

### 1. Python Dependencies

```bash
# Host UART testing & dry-run
pip install numpy pyserial

# Only needed if retraining/re-exporting with gen_cnn.py
pip install torch torchvision
```

### 2. Retrain & Export Weights (Optional)

Pre-exported weights and test vectors are already in `export/`. To retrain and regenerate them:

```bash
python gen_cnn.py --epochs 8 --seed 0 --out export --data-dir data
```

### 3. Simulation & Bitstream Build (Vivado)

1. Create a Vivado project targeting **`xc7a100tcsg324-1`**.
2. Add all design sources from `FPGA/` (`top.vhd`, `cnn_core.vhd`, `simple_ram.vhd`, `dense_rom.vhd`, `uart_rx.vhd`, `uart_tx.vhd`, `seg7_driver.vhd`) plus `export/cnn_pkg.vhd` and `export/dense_weights_pkg.vhd`.
3. Add `FPGA/nexys_a7_100t.xdc` as the constraints file and set `top` as the design top.
4. Add `FPGA/tb_cnn_core.vhd` and `FPGA/tb_top.vhd` as simulation sources, set both to **VHDL 2008**, and place `export/test_vectors/` into the simulator's `xsim` working directory.
   - `tb_cnn_core`: run `run 20 ms` → expect `=== tb_cnn_core PASS: 10 images ===` (`127767` cycles/image).
   - `tb_top`: run `run 30 ms` → expect `=== tb_top PASS: 10 images over UART + re-run ===`.
5. Run **Synthesis → Implementation → Generate Bitstream** and program the Nexys A7-100T via **Hardware Manager**.

### 4. Run Host Verification (`run_hw_test.py`)

```bash
# Dry-run without hardware (uses software FakeBoard)
python run_hw_test.py --dry-run --n 200 --csv=

# List serial ports (look for "USB Serial Port", e.g. COM6 on Windows)
python run_hw_test.py --list

# Run on the programmed Nexys A7-100T (press BTNR when prompted)
python run_hw_test.py --port COM6 --n 10 --csv hw_results.csv
python run_hw_test.py --port COM6 --n 100 --csv run100.csv
python run_hw_test.py --port COM6 --n 1000 --csv run1000.csv
```

> **Hardware Testing Tips:**
> - Close PuTTY or any other serial terminal holding the COM port before running.
> - Always press **`BTNR`** (not the red CPU RESET button) before starting a run so the FPGA's byte counter begins at 0.
> - `run_hw_test.py` automatically runs a pre-check on MNIST test image `#3` (`'0'`) to catch wrong COM port, unreset stream, or missing `pixel >> 1` immediately.
