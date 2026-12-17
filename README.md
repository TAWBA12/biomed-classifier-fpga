# 🧬 BioMed Classifier — Breast Tumor Classification (Python → VHDL / FPGA)

> **End-to-end Machine Learning to Hardware (FPGA) pipeline** for breast tumor classification on the Wisconsin Breast Cancer Dataset (569 cases), achieving **96.49% accuracy**, **100% hardware-software concordance (114/114 GHDL test vectors)**, and **< 1% LUT usage on Xilinx Artix-7**, paired with an interactive **Streamlit** dashboard.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)]()
[![VHDL](https://img.shields.io/badge/Hardware-VHDL_%2F_FPGA_Artix--7-0f4c81?style=flat-square)]()
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)]()
[![Portfolio](https://img.shields.io/badge/Portfolio-tawba12.github.io-0d6e6e?style=flat-square)](https://tawba12.github.io)

---

## 🎯 Key Results / Résultats Clés

| Metric | Value |
| :--- | :--- |
| **Software Model Accuracy (Python)** | **96.49%** (Malignant Precision: **97.50%**) |
| **VHDL Hardware Validation (GHDL)** | **114 / 114 tests passed (100% concordance)** |
| **FPGA Resources (Artix-7 XC7A35T)** | **174 / 20,800 LUTs (0.84%)** • 10 DSP48E1 (11.1%) • 8 CARRY4 |
| **Reference Static Power** | 136.60 mW • 13.66 nJ / classification (@ 10 MHz study) |

---

## 🏗️ Hardware Architecture & Verification

### 1. Synthesized RTL Architecture (Yosys)
![RTL Schematic](interface/images/schema_rtl.png)

### 2. GHDL / GTKWave Hardware Simulation (114 Test Vectors)
![GTKWave Simulation](docs/resultat_gtkwave.png)

---

## ⚙️ Methodology

1. **Software Modeling (`python/`)**: Feature selection (5 discriminant morphological features) and Logistic Regression training on the Wisconsin Breast Cancer dataset (`dataset/data.csv`).
2. **Fixed-Point / Integer Quantization**: Conversion of trained weights and bias into integer arithmetic suitable for hardware synthesis:
   $$z = 2307 x_1 + 1384 x_2 + 1649 x_3 + 363 x_4 + 1908 x_5 - 9911076$$
3. **VHDL Implementation (`vhdl/classificateur.vhd`)**: Behavioral RTL entity outputting `z_score` and binary `prediction` (`0` = Benign, `1` = Malignant).
4. **Verification & Synthesis**: Automated testbench (`vhdl/tb_classificateur.vhd`) verified in **GHDL / GTKWave**, synthesized with **Yosys** (`results/classificateur.v`, `results/rapport_synthese.txt`), plus switching activity and power estimation (`python/07`–`12`).
5. **Interactive Interface (`interface/app.py`)**: Streamlit web app allowing real-time prediction and visualization of FPGA metrics.

---

## 📁 Project Structure

```text
biomed-classifier-fpga/
├── dataset/
│   └── data.csv                   # Wisconsin Breast Cancer Dataset (569 cases)
├── python/                        # Training, quantization, switching & power analysis scripts
├── vhdl/
│   ├── classificateur.vhd         # Quantized Logistic Regression hardware entity
│   └── tb_classificateur.vhd      # 114-vector VHDL verification testbench
├── interface/
│   ├── app.py                     # Interactive Streamlit dashboard
│   └── images/                    # RTL schematic & waveform visuals
├── results/                       # Verilog netlist, Yosys synthesis report, test vectors
├── docs/                          # GTKWave capture & presentation deck
└── run.bat                        # Full pipeline runner (Windows)
```

---

## 🚀 Quick Start

### Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Run the Streamlit Interface
```bash
streamlit run interface/app.py
```

### Run VHDL Simulation (GHDL)
```bash
ghdl -a --std=08 vhdl/classificateur.vhd vhdl/tb_classificateur.vhd
ghdl -e --std=08 tb_classificateur
ghdl -r --std=08 tb_classificateur --vcd=results/simulation.vcd
```

---

## 👤 Author
**Tawba Gaidi** — Biomedical Engineering Student @ INTeK  
🌐 Portfolio: [tawba12.github.io](https://tawba12.github.io) • 💼 LinkedIn: [tawba-gaidi](https://www.linkedin.com/in/tawba-gaidi)
