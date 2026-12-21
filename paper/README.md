# Paper: High-Frequency Dependence and Scale Equivariance in RAEs

NeurIPS-format, 4 pages including references (no appendix).

## Build
1. Download the NeurIPS 2025 style files (https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip)
   and place `neurips_2025.sty` in this directory.
2. `pdflatex main && pdflatex main` (or `tectonic main.tex`).

## Contents
- `main.tex` — paper source (bibliography is inline).
- `figs/fig1.pdf`, `figs/fig2.pdf` — vector figures; regenerate with
  `python src/hfreq/make_paper_figs.py` (reads results under `/mnt/nvme/duhoekim/rae/results` and the DiT logs).
- `figs/fids.json` — FID-10K values plotted in Fig. 2c.
