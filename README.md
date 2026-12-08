# HN closure: hyperbolic machine learning moment closure for the 2D linear Boltzmann equation

Code, trained weights and training manifests for

> B. Kim, J. Zhang and G. Lin, *Hyperbolic machine learning moment closure for the Boltzmann transport equation* (submitted). Preprint: [arXiv:2611.14894](https://arxiv.org/abs/2611.14894).

The HN (hyperbolic neural) closure closes the third-order Hermite moment system (ten moments) of the
two-dimensional linear Boltzmann equation

$$\partial_t f + \mathbf v\cdot\nabla_{\mathbf x} f = \sigma\,(\rho M - f),\qquad \mathbf x\in[0,1]^2\ \text{(periodic)}.$$

The network outputs one symmetric positive-definite inverse symmetrizer that is shared by both
coordinate Jacobians and is restricted to the subspace that keeps the known transport rows exact. The
unresolved rows follow from a symmetric completion. As a result, **for every network output, every
directional Jacobian $n_xA_x+n_yA_y$ has real eigenvalues and a complete eigenbasis**. The closure is
trained only on spatial derivatives of the unresolved moments from kinetic (DVM) reference solutions,
with no solver in the training loop. It is evolved by a partially conservative DG1 method whose
dissipation uses the exact characteristic speeds of the learned Jacobians.

## Results in the paper

The table below gives the relative density-variation error $E_{\delta\rho}$ averaged over $t=0.1,\dots,0.5$.
All runs use a $50\times50$ DG1 mesh on one NVIDIA RTX 4090 GPU, and the times exclude output.

| Experiment | HN ($N=3$, 10 moments) | $P_3$ (10) | $P_7$ (36) | $P_{15}$ (136) |
|---|---|---|---|---|
| 1: Maxwellian mixture, $\sigma=2$ | **0.77 %** (288 s) | 83 % (9 s) | 15 % (61 s) | 2.8 % (622 s) |
| 2: Gaussian pulse, $\sigma=10$   | **0.088 %** (294 s) | 15 % | 4.3 % | 0.86 % |
| 3: Ring pulse, $\sigma=8$        | **0.67 %** (308 s) | 31 % | 12 % | 4.7 % |

## Repository layout

```
checkpoints/
  hn_closure_n3.pt                 trained HN closure used for all results in the paper
  training_history/stage{1,2}/     loss histories and full training configurations
data/optionC/
  manifest.json                    48 randomized trajectories (16 per family) + initial references
  manifest_v2.json                 + 16 mixture trajectories, experiment windows (sample-level split)
  manifest_v3.json                 final training manifest (67 trajectories; Experiment 3 with sigma = 8)
  dvm_timing.json, dvm_dg1_timing.json   DVM wall-clock times reported in the paper
scripts/
  01_generate_data.sh              DVM reference data and manifests
  02_train.sh                      two-stage training of the HN closure
  03_evaluate.sh                   DG simulations of Experiments 1-3 (HN, P3, P7, P15)
  04_make_figures.sh               figures and error tables
src/                               Python modules (run from the repository root)
```

| File in `src/` | Purpose |
|---|---|
| `train_linear_bte_hnc_2d_n3.py` | HN network (shared symmetrizer, symmetric completion, bounded speeds), loss and training loop |
| `bte_hnc_path_dg_2d.py` | partially conservative DG solver with learned or classical $P_N$ closures |
| `run_hnc_path_dg_2d_snapshots.py` | runs one DG simulation and compares it with the DVM reference |
| `dg_element_matrices.py` | modal DG element matrices (tensor-product Legendre basis) |
| `generate_linear_bte_2d_family_dvm.py` | DVM solver (polar Gauss–Legendre velocity grid, Fourier in space) and Hermite projection |
| `generate_linear_bte_2d_multimode_density_dvm_deg7.py` | Hermite basis and moment index helpers |
| `generate_family_dataset.py`, `make_manifest_v2.py`, `make_manifest_v3.py` | randomized initial-condition families and training manifests |
| `make_test_refs_p15.py` | experiment references with moments through degree 15 (needed for $P_{15}$) |
| `make_paper_results.py`, `plot_closure_loss.py`, `plot_optionC_dvm_overview.py` | paper figures and tables |
| `time_dvm_refs.py`, `time_dvm_dg1.py` | DVM timings |
| `summarize_dg.py` | text summary of an evaluation directory |

## Installation

Tested with Python 3.12.9, PyTorch 2.6.0 (CUDA 12.4), NumPy 1.26.4, SciPy 1.15.2 and Matplotlib 3.10.1.

```bash
conda create -n hnclosure python=3.12 -y && conda activate hnclosure
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Usage

All commands are run from the repository root.

**1. Kinetic reference data** (about 1 GB, CPU, parallel over trajectories):

```bash
scripts/01_generate_data.sh 12        # 12 worker processes
```

A Zenodo archive of the generated data will be linked here at publication.

**2. Training** (two stages of 160 epochs, about 4.1 h on one RTX 4090):

```bash
scripts/02_train.sh hn_closure 0      # run name, GPU index -> runs/hn_closure/stage2/checkpoints/hnc_2d_n3_final.pt
```

Stage 2 also writes the a priori comparison of predicted and reference derivatives (Fig. 2) to
`runs/<name>/stage2/figures/actual_vs_predicted_final.pdf`.

**3. Moment simulations** with the released or a newly trained checkpoint:

```bash
scripts/03_evaluate.sh checkpoints/hn_closure_n3.pt runs/eval 0
```

A single run, for example the HN closure in Experiment 2:

```bash
python src/run_hnc_path_dg_2d_snapshots.py --checkpoint checkpoints/hn_closure_n3.pt \
  --data data/optionC/test_p15/ex2_blob/solution_snapshots.npz --sigma 10 --size 50 --degree 1 --cfl 0.15 \
  --closure hnc --order 3 --times 0.1 0.2 0.3 0.4 0.5 --output-dir runs/ex2_hn
```

Use `--closure pn --order N` for the classical $P_N$ truncation. Each output directory contains
`metrics.json` (errors $E_\rho$, $E_{\delta\rho}$, mass drift and wall-clock time at each output time)
and `solution_t*.npz`.

**4. Figures and tables:**

```bash
scripts/04_make_figures.sh runs/eval checkpoints/training_history results
```

| Output | Paper item |
|---|---|
| `results/Figures/[Ex1-3]_density_comparison.pdf` | Figs. 3–5 |
| `results/tables/ex{1,2,3}_errors.tex` | Extended Data Tables 4–6 (Table 1 lists their $E_{\delta\rho}$ rows) |
| `results/Figures/closure_loss_history.pdf` | Extended Data Fig. 1 |
| `results/Figures/dvm_overview_ex123.pdf` | Extended Data Fig. 2 |

## Notes

- The training uses a single seed (20260906). The DG solver uses double precision for the solution
  and fluxes and single precision for the network and the closure linear algebra.
- On a CPU-only machine, pass `--device cpu` to the DG runner. In some environments the CPU builds of
  PyTorch and Matplotlib load conflicting OpenMP runtimes, which can crash the plotting step. Set
  `OMP_NUM_THREADS=1` if that happens.

## Citation

```bibtex
@article{KimZhangLin2026HN,
  author  = {Kim, Bongseok and Zhang, Jiahao and Lin, Guang},
  title   = {Hyperbolic machine learning moment closure for the Boltzmann transport equation},
  journal = {arXiv preprint arXiv:2611.14894},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).

## Contact

Guang Lin (guanglin@purdue.edu), Purdue University.
