# 01 — Set up the PC (Windows 11 + WSL2) and the board

Do this once. Everything later assumes it. Which parts you need depends on what you want to do:

| goal | needs |
|---|---|
| A. run the ready-made network on the board | board only (section 5), docs/04 |
| B. re-export the network from `best.pt` and check it | WSL2 + Python (sections 1-3) |
| C. retrain | WSL2 + Python + NVIDIA GPU + data (sections 1-3, docs/02) |
| D. rebuild the FPGA design | Windows + Vitis HLS + Vivado 2025.2 (section 4), docs/03 |

Conventions used in all documents: `PS>` = Windows PowerShell, `$` = Linux bash inside WSL, `board$` = shell on the KV260 (over ssh).

## 1. WSL2 with Ubuntu 20.04 (for training and export)
```powershell
PS> wsl --install -d Ubuntu-20.04        # run PowerShell as Administrator; reboot when asked, then create the Linux user
PS> wsl -l -v                            # must show Ubuntu-20.04 with VERSION 2
```
Open the Ubuntu shell (Start menu > Ubuntu 20.04, or `wsl -d Ubuntu-20.04`) and install the basics:
```bash
$ sudo apt update && sudo apt install -y git python3 python3-venv python3-pip build-essential unzip wget
```
GPU for training: install the current **NVIDIA driver on Windows** (not inside WSL). Then check inside WSL:
```bash
$ nvidia-smi          # must list your GPU (tested: NVIDIA T400 4 GB)
```
Training also runs on the CPU, but about 50 times slower; export and the sparsity measurement are fine on the CPU.

## 2. Get the repository
In WSL (training and export; keep it in the Linux home, not under `/mnt/c`, because reading thousands of images from `/mnt/c` is slow):
```bash
$ cd ~
$ git clone -b dense_fpga https://github.com/<user>/<repo>.git kv260_person_fpga
$ cd kv260_person_fpga && ls
```
In Windows (Vitis/Vivado), a second clone:
```powershell
PS> cd C:\code
PS> git clone -b dense_fpga https://github.com/<user>/<repo>.git kv260_person_fpga
```
(Replace `<user>/<repo>`.) The two copies are independent; docs/03 step 6 shows how to move files between them.

## 3. Python environment (WSL)
```bash
$ cd ~/kv260_person_fpga
$ python3 -m venv ~/venv
$ source ~/venv/bin/activate                   # repeat in every new WSL terminal
$ pip install --upgrade pip
$ pip install -r training/requirements.txt
$ pip install torch --index-url https://download.pytorch.org/whl/cu121     # CUDA build; pip picks the newest one that supports your Python
$ python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # True = GPU usable (False: CPU only, see section 1)
```
Check that the repository's scripts work (takes seconds, needs no data):
```bash
$ cd ~/kv260_person_fpga/fpga_export && python3 selftest_export.py     # prints SQNR/error figures and ends without a Traceback
```

## 4. Windows tools (only for goal D)
1. **AMD Vitis HLS 2025.2 and Vivado 2025.2** (same version for both; select the device support for Zynq UltraScale+ MPSoC, which contains the XCK26 of the KV260). Installer: https://www.xilinx.com/support/download.html (AMD account needed). Typical install folder `C:\AMD\2025.2` (or `C:\Xilinx\...`).
2. **Kria KV260 board files** in Vivado (needed for the PS/DDR preset): start Vivado > Tools > Settings > Board Repository, or from the Tcl console `xhub::refresh_catalog [xhub::get_xstores xilinx_board_store]` then `xhub::install [xhub::get_xitems *kv260*]`. The board part used is `xilinx.com:kv260_som:part0:1.4`.
3. Put the tools on the PATH for the current PowerShell (adapt the install folder):
```powershell
PS> & "C:\AMD\2025.2\Vivado\settings64.bat"      # or open "Vivado 2025.2 Tcl Shell" / "Vitis HLS 2025.2 Command Prompt" from the Start menu
PS> vivado -version ; vitis-run --version ; bootgen -help | Select-Object -First 1
```
All three must answer. If `settings64.bat` does not carry over to PowerShell, use the Start-menu command prompts (they are cmd.exe: replace `$env:NAME = "x"` below by `set NAME=x`).
4. Python for Windows (only for `check_cpp_heads.py`): `PS> py -m pip install numpy`.

## 5. The KV260 board (goals A and D)
1. Flash the **Ubuntu image for Kria KV260** (Canonical, "Ubuntu for AMD Kria" / Ubuntu 22.04 image) to a 32 GB or larger microSD with balenaEtcher or Raspberry Pi Imager. Boot the board with Ethernet connected.
2. First login (serial USB or ssh): user `ubuntu`, you are asked to set a password. Find the IP address (router page or `ip a` on the board).
3. From the PC: `PS> ssh ubuntu@<board-ip>`.
4. On the board, install what the later steps need:
```bash
board$ sudo apt update && sudo apt install -y gcc g++ make device-tree-compiler linux-headers-$(uname -r)
board$ sudo xmutil listapps          # lists the Kria apps; the board is ready if this runs
```
5. Power measurement uses the on-board INA260 sensor (no extra hardware): `board$ grep . /sys/class/hwmon/*/name` shows `ina260_u14`; its folder (e.g. `/sys/class/hwmon/hwmon2`) is used in docs/04.

Next: docs/02-train-and-export.md (goals B, C) or docs/04-board.md (goal A).
