# Cross-Language Validation (`validation/`)

This directory holds clean-room reference scripts in **R** and **Python** that generate
provenance-stamped JSON fixtures under `test/fixtures/validation/`. `Pkg.test()` reads
only those JSON fixtures, so the Julia test suite has zero runtime dependency on R or
Python.

## Clean-room policy

No GPL-licensed R package source code is copied into `ExpertElicitation.jl`. Every
algorithm in `src/` is implemented from primary peer-reviewed mathematical specifications
(Cooke 1991; Hemming et al. 2018; Oakley & O'Hagan 2019; Cain 2001; Henrion 1989;
Díez 1993; Fenton, Neil & Caballero 2007; Saaty 1980; von Winterfeldt & Edwards 1986;
Edwards & Barron 1994), and only numerical outputs are compared against independent
implementations.

## Reference packages & generated fixtures

| Script | Reference stack | Fixture generated | Scope |
|:--|:--|:--|:--|
| `elicitation_reference.R` | R `SHELF` 1.13.0 | `test/fixtures/validation/shelf_reference.json` | Least-squares CDF fitting (`Normal`, `Student-t`, `Gamma`, `LogNormal`, `Beta`), shifted bounds, roulette histograms, multi-expert `LinearPool` CDFs & quantiles |
| `elicitation_reference.R` | R `ahpsurvey` 0.4.3 | `test/fixtures/validation/ahpsurvey_reference.json` | AHP principal eigenvector & row geometric mean weights, `lambda_max`, `CI`, `CR` (Saaty & Alonso–Lamata RI), AIJ & AIP group aggregation |
| `scipy_elicitation_reference.py` | Python `numpy` 2.0.2 / `scipy` 1.13.1 | `test/fixtures/validation/scipy_elicitation_reference.json` | Cooke Classical Model (3- & 5-quantile, global & item weights, optimal `alpha*`), Modified Beta-PERT, IDEA 4-step linear/log-odds rescaling, heterogeneous `LogarithmicPool` & divergences (`KL`, `JS`, `TV`, `W1`), Cain / Noisy-OR / Noisy-MAX / Ranked-Node CPTs, Swing & SMARTER ROC weights |
| `parity_check.jl` | Live Python `scipy.stats`/`scipy.interpolate` + R `stats`/`boot` | (live assertions `< 1e-8`) | `PERT`/`ModifiedPERT`, `Metalog`, `mc_summary`, `mc_prob`, `tornado_variability`, `tornado_uncertainty`, `mc_evsi` importance-sampling weights/ESS/EVSI/ENBS, conditional-quantile PCHIP, and proxy-taxon transfer-bias bounded Beta |

## Regenerating fixtures & running live parity checks

```sh
Rscript validation/elicitation_reference.R
python3 validation/scipy_elicitation_reference.py
julia +1.13 --project=. validation/parity_check.jl
```
