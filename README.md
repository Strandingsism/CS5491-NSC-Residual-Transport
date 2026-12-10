# Where Should Capacity Count? Residual Transport and the Embedding Path in NSC

CS5491 Artificial Intelligence course project (CityU, 2026/27 Semester A).
Team: Kaiwen Wang, Leao Wang, Lei Gao.

## Task

[Neural Spectral Capacity (NSC)](https://arxiv.org/abs/2609.23087) scores a neural architecture from its
specification alone: it sums the Marchenko–Pastur capacity `psi_MP` of every attention and FFN weight
matrix, with **equal weight across layers**, and **ignores the embedding**. The course topic asks for one
motivated change that makes NSC sensitive to a computational-graph mechanism, and an evaluation of whether it
improves ranking and budgeted selection of 200 archived, trained decoder Transformers (LiteTransformerSearch
panel, perplexity outcomes).

**Study 1 (v2, tag `v2-frozen`): residual transport weights.** We derive, from the specification only, how
strongly each sublayer's output is transported to the network output at initialization (`T_s`), for Post-LN,
Pre-LN and unnormalized residual networks, with a mean-field recursion that accounts for token correlation
and Transformer-XL's detached memory. Score `S = sum_s T_s * Psi_s`; ablation `T_s = 1` = original NSC.
- The prediction matches Monte Carlo on random residual networks (0.8% RMS error, Post-LN).
- In Post-LN, which every archived model uses, LayerNorm divides out residual growth, so `T_s` is almost
  uniform (0.84–1.00). Final-split Spearman rho 0.9667 vs NSC 0.9659: a supported negative result.

**Study 2 (v3, tag `v3-frozen`): capacity of the embedding path.** Every token enters through a tied
adaptive-embedding table (v tokens x w columns) and a w x d_model projection. Using Study 1's result that
Post-LN removes the projection's scale, the path's capacity is `psi_MP(w, d, 0.02*sqrt(v/w))` per table.
Score = NSC + this term; ablation = NSC.
- In the archive, embedding width explains much of what NSC misses within each model width. Study 3
  below tests the predicted saturation near `d_embed = d_model` using controlled training.
- The formula matches Monte Carlo spectra within 0.4% RMS.
- Final split (pre-registered, run once): rho **0.9802** vs NSC 0.9659, bootstrap delta +0.015
  [+0.006, +0.028]; within d=512, 0.749 vs 0.659. Budgeted selection is unchanged.
- Disclosure: the final split was used twice (v2, then v3). v3 was designed on development data only.

**Study 3 (v4): controlled training test of the embedding term.** We trained 47 Transformer-XL models
on WikiText-103 with GPT-2 BPE, keeping the decoder fixed within each panel and varying `d_embed` and
`div_val`. The configurations, hypotheses and analysis were pre-registered.
- Larger embeddings improve validation perplexity. In panel A, v3 ranks configurations with rho 0.825
  (one-sided permutation p = 0.001), while total parameter count reaches rho 0.993.
- At `2e7` tokens, two structural predictions fail: `d_embed = 512` beats `256`, and
  `div_val = 2` gives worse perplexity than `div_val = 1` at every tested embedding width.
- The 64-vs-256 embedding effect persists at three times the training budget (log-PPL gap ratio 0.95).

**Study 4: pre-registered mechanistic follow-ups (Panels D and E, 36 runs).** Two controlled panels on the
same WikiText-103 setup test Study 1's normalization prediction and resolve Study 3's two failures.
- **Panel D (normalization x FFN reordering, 18 runs):** At identical projection parameters (`d=256`, `L=8`,
  `sum(d_inner)=8192`), Post-LN is near-symmetric (`back` 77.8 vs `front` 79.0; z = -1.20), whereas Pre-LN
  breaks symmetry strongly in the exact direction predicted by Study 1's `v2_pre` (`back` 80.6 beats `front`
  84.0 by -0.041 log PPL, z = -4.36; 2.66x larger asymmetry than Post-LN), while challenging NSC's uniform-FFN
  optimality in Pre-LN (`unif` 81.3).
- **Panel E (embedding dissection, 18 runs):** Tying the head projection at `d_embed = 512` (strict shared
  rank-256 bottleneck, +13M params) never beats `d_embed = 256` (85.8 vs 77.0 at `2e7`; 49.7 vs 44.7 at `6e7`).
  Untying it saves -0.145 log PPL (z = -8.58) at `2e7`, driving Study 3's short-training lead (74.3 vs 77.0);
  at `6e7` tokens that lead reverses (45.7 vs 44.7), reconciling Study 3 with Study 2's archive saturation.
  Per-cluster NLL shows 73.2% of `div_val = 2`'s loss (+0.103) occurs in head cluster c0 (width still 256),
  primarily (~57%) from the factorized-projection optimization tax (`e256 decoupled` loses +0.059, 94.5% in c0).

Report: [`report/report.pdf`](report/report.pdf) (source `report/report.tex`), including all four studies.

## Repository layout

| Path | Contents |
|---|---|
| `nsc-starter/` | Course starter: NSC scorer (`nsc.py`), evaluator (`evaluate.py`), self-check, data |
| `nsc-starter/residual_transport.py` | **Study 1**: specification-only transport factors `T_s` (standard library only) |
| `nsc-starter/student_score.py` | **Study 1**: `score` = transport-weighted NSC (Post-LN); `ablation` = original NSC |
| `nsc-starter/embedding_path.py` | **Study 2**: embedding path capacity (standard library only) |
| `nsc-starter/v3_score.py` | **Study 2**: `score` = NSC + embedding path capacity; `ablation` = original NSC |
| `analysis/v3_embedding_path/` | Study 2: data analysis, mechanism checks, every development variant examined, final results |
| `analysis/meanfield_transport/` | NumPy reference of the recursion, Monte Carlo validation, mechanism checks |
| `analysis/postln_transport/` | Earlier i.i.d.-token version (v1), kept as a documented baseline of the derivation |
| `analysis/residual_foundations/` | Small controlled checks on residual learning (motivation, scope) |
| `analysis/starter_audit/` | Reproduction of the unmodified starter |
| `analysis/dev_eval/` | Extended evaluation with all baselines/controls (`--split development` or `final`) |
| `analysis/final_eval/` | One-shot final-split results |
| `controlled/` | Studies 3–4: data preparation, Transformer-XL training, pre-registered panels and analyses |
| `controlled/runs/` | Results of 47 Study 3 runs, 36 Study 4 runs and 3 timing pilots |
| `controlled/README.md` | Studies 3–4 setup, pre-registrations, execution records and interpretations |
| `report/` | Report source, figure script and PDF (public build lists names only) |

The notes in `analysis/*/README.md` are in Chinese. They record the assumptions, intermediate results and
decisions behind each step.

## Environment

- The scorer and evaluator (`nsc-starter/`) need **Python 3.9+, standard library only**.
- The analysis scripts need NumPy and Matplotlib. Tested with Python 3.12.14, numpy 2.5.4 and
  matplotlib 3.11.2 on Windows 11.
- Building the report needs XeLaTeX (TeX Live 2026) and the Times New Roman font.
- Studies 3–4 training additionally needs the packages in `controlled/requirements.txt` and a CUDA GPU.
  The recorded runs used PyTorch 2.9.1 with CUDA 12.8; analysis of the saved results needs only NumPy.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Every command below runs from the repository root. CPU analysis times were measured on an Intel Core Ultra 9
290HX (24 threads). Study 3 GPU timings are listed separately below.

## Reproducing every result

### 1. Starter self-check and evaluation (seconds)

```sh
python nsc-starter/check_starter.py
python nsc-starter/evaluate.py --split development --output analysis/dev_eval/development_results.json
```

Expected output: `PASS: MP identities/convergence, ...`. The development evaluation prints:

```
original_nsc         rho=  0.969745 tau=  0.861414 controlled_tau=  0.622222
position_example     rho=  0.970069 tau=  0.865051 controlled_tau=  0.622222
student              rho=  0.969913 tau=  0.861414 controlled_tau=  0.622222
ablation             rho=  0.969745 tau=  0.861414 controlled_tau=  0.622222
reported_parameters  rho=  0.727873 tau=  0.575758 controlled_tau=  0.133333
reference_flops      rho=  0.967948 tau=  0.858471 controlled_tau=  0.622222
```

### 2. Extended baselines and controls (about 5 s per split; Study 1 rows of Tables 1–2)

```sh
python analysis/dev_eval/extended_eval.py --split development
python analysis/dev_eval/extended_eval.py --split final
```

These write `analysis/dev_eval/{development,final}_extended.json` and print ranking, ties, regret, best
selected PPL and scoring time (Section 4 of the report; scoring time in Section 5).

### 3. Study 1 final split (run once at `v2-frozen`; seconds)

```sh
python nsc-starter/evaluate.py --split final --output analysis/final_eval/final_results.json
```

Expected `student rho=0.966661`, `ablation rho=0.965941`. The method was frozen at git tag `v2-frozen`
before this command was first run. See `analysis/final_eval/README.md`.

### 4. Study 1 derivation checks (no labels read)

| Command | Time | Output | Report |
|---|---|---|---|
| `python analysis/meanfield_transport/strengthen.py` | ~27 min (22 processes) | `strengthen.json`, `strengthen_rows.json` | Section 2, Fig. 1a |
| `python analysis/meanfield_transport/mechanism_checks.py` | ~1 min | `mechanism_checks.json` (reorder pair, panel weights, strong-signal regime) | Section 2 (panel weights) |
| `python analysis/meanfield_transport/meanfield.py` | ~12 min | `validation.json` (first validation at n=64; v1 vs v2) | notes only (v1 vs v2) |
| `python analysis/postln_transport/transport.py` | ~3.5 min | v1 results | notes only |
| `python analysis/residual_foundations/verify.py` | ~2 s | zero-output-branch counterexample and related checks | notes only (scope) |

Monte Carlo seeds are fixed, so reruns reproduce the stored JSON up to floating-point noise.
`strengthen.py` uses all but two CPU cores; with fewer cores it runs proportionally longer.

### 5. Study 2 (v3): embedding path capacity

Evaluation (seconds each; Tables 1–2 of the report):

```sh
python nsc-starter/evaluate.py --split development --student nsc-starter/v3_score.py
python analysis/v3_embedding_path/v3_final_eval.py --split development
python nsc-starter/evaluate.py --split final --student nsc-starter/v3_score.py --output analysis/v3_embedding_path/v3_final_results.json
python analysis/v3_embedding_path/v3_final_eval.py --split final
```

Expected: development `student rho= 0.983174`; final `student rho= 0.980246`, `ablation rho= 0.965941`, and
`bootstrap rho(v3) - rho(NSC): +0.0151  95% CI [+0.0064, +0.0281]`. The final commands were run once, at tag
`v3-frozen`, following the plan in `analysis/v3_embedding_path/README.md` section 10.

Analysis behind the method (development labels only, except the label-free mechanism check):

| Command | Time | What it shows | Report |
|---|---|---|---|
| `python analysis/v3_embedding_path/explore.py` | ~2 s | residual of log PPL vs structural features, by width | Section 3 |
| `python analysis/v3_embedding_path/mechanism_check.py` | ~50 s | label-free: Monte Carlo path spectra vs formula, controlled pair | Section 3 |
| `python analysis/v3_embedding_path/embedding_capacity.py` | ~2 s | uncapped embedding (ablation of the bottleneck) and early variants | Section 4 |
| `python analysis/v3_embedding_path/dev_eval_path.py` | ~2 s | development evaluation of the chosen formula, bootstrap | Section 4 |
| `python analysis/v3_embedding_path/failures.py` | ~2 s | where NSC and v3 still fail | Section 5 |

The notes in `analysis/v3_embedding_path/README.md` record every variant examined on development labels and
the series-aggregation test (pre-registered, failed), in order.

### 6. Study 3 (v4): controlled training and analysis

Analyze the committed results without retraining (seconds):

```sh
python controlled/analyze.py
```

This writes `controlled/analysis.json`. Expected results include panel A rho(v3) = 0.825,
rho(total parameters) = 0.993, pooled seed standard deviation = 0.0150, H1 and H4 passing,
H2 and H3 failing, and training-length gap ratio = 0.95. The report's Study 3 table uses these results.
See [`controlled/README.md`](controlled/README.md) for the full pre-registration and results.

To reproduce training, install the CUDA build of PyTorch and the remaining dependencies, then prepare data:

```sh
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r controlled/requirements.txt
python controlled/prepare_data.py
```

Preparation downloads SHA-256-verified WikiText-103 files and tokenizes them with GPT-2 BPE, producing
`controlled/data/{train,valid,test}.npy` (about 0.5 GB). Expected token counts are 117,920,140 / 247,289 /
283,287. Download time depends on the network; tokenization takes a few minutes. Outcomes use validation
perplexity; the test split is unused.

`run_panel.py` skips any run whose JSON already exists. To retrain the full panel, first move the 47
`A_*.json`, `B_*.json` and `C_*.json` files from `controlled/runs/` to a backup directory, then run:

```sh
python controlled/run_panel.py --dry
python controlled/run_panel.py
python controlled/analyze.py
```

The dry run should list 47 pending runs (36 in A, 9 in B, 2 in C). The recorded panel took 6.3 GPU-hours
on an RTX 4080 SUPER: A runs took 326–513 s each, B 476–589 s and C 1019–1248 s. Two concurrent workers
using `--shard 0/2` and `--shard 1/2` completed it in about 3.3 hours. Seeded GPU reruns may differ
numerically across hardware and software environments.

### 7. Study 4: normalization x reordering and embedding dissection (Panels D and E)

Analyze the committed Study 4 results without retraining (seconds):

```sh
python controlled/analyze_study4.py
```

This writes `controlled/analysis_study4.json`. Expected results include pooled seed SD = 0.0148,
Panel D HD2 (Post-LN near-symmetry, z = -1.20) and HD3 (Pre-LN `back` beats `front` by -0.041, z = -4.36)
passing, HD1 failing, Panel E `e512 tied` worse than `e256 direct` at both `2e7` (85.8 vs 77.0) and `6e7`
(49.7 vs 44.7), `e512 untied` reversing at `6e7` (45.7 vs 44.7), and 73.2% of `div_val = 2`'s NLL penalty
falling in head cluster c0. See [`controlled/README.md`](controlled/README.md) Sections 5–6.

To retrain Panels D and E (36 runs), move `D_*.json` and `E_*.json` out of `controlled/runs/` and run:

```sh
python controlled/run_study4.py --dry
python controlled/run_study4.py
python controlled/analyze_study4.py
```

The dry run should list 36 pending runs (18 in D, 18 in E). On a single RTX 5070 Ti Laptop GPU,
the 33 `2e7`-token runs took ~362–418 s each and the 3 `6e7`-token runs took ~1123–1242 s each
(single-worker execution was faster than 2-way sharding on this GPU).

### 8. Report figure and PDF

```sh
python report/make_figure.py       # writes report/figure1.pdf (panel b reads development labels)
cd report && xelatex report.tex && xelatex report.tex
```

## Data and provenance

`nsc-starter/data/` is the course-supplied archive. `provenance.json` describes its sources and SHA-256
hashes, which `check_starter.py` verifies. Git stores these files byte-exact (see `.gitattributes`). Outcome
labels are read by evaluation and outcome-analysis scripts. The scorer receives the configuration only.
Studies 3 and 4 use independently trained outcomes and do not use the archive's final-split labels.

## Use of LLMs

Claude (Anthropic) and ChatGPT/Codex (OpenAI) assisted with literature reading, code, analysis scripts and
drafting. No LLM is called by any experiment.
