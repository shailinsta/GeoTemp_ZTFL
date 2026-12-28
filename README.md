# GeoTemp-ZTFL

Evaluation code and results for GeoTemp-ZTFL, a trust-weighted aggregation method for federated intrusion detection. Client scores combine temporal graph-curvature drift (CCT), neighbourhood persistence (NP) and update-direction drift.

## Install

    pip install -r requirements.txt

Python 3.8 or later. A CUDA GPU is the default; use `--device cpu` otherwise.

## Quick check (no datasets needed)

    python geotemp_ztfl_evaluation_final_v6.py --mode smoke --synthetic --device cpu --workers 2

Synthetic output is a code check only.

## Datasets

Not included. Obtain each from its authors, follow their terms and place the files beside the script:

| Dataset | Expected path |
|---|---|
| NF-ToN-IoT-v2 | `NF-ToN-IoT-V2.parquet` (any subfolder) |
| Edge-IIoTset | `Custom-Dataset-EdgeIOT/ML-EdgeIIoT-dataset.csv` |
| CICIoT2023 | `cic iot 23/CICIOT23/{train,validation,test}/{train,validation,test}.csv` |
| WUSTL-IIoT-2021 | `wustl_iiot_2021/wustl_iiot_2021.csv` |

## Reproduce

    python geotemp_ztfl_evaluation_final_v6.py --mode screen
    python geotemp_ztfl_evaluation_final_v6.py --mode tune --resume
    python geotemp_ztfl_evaluation_final_v6.py --mode all --resume --tuned

Detector settings are selected on seeds 0-2; test seeds are 10-19 by default.

## Included results

`results/tables` holds the ablation, attack-type and cross-dataset tables. `results/figures` holds the figures.

Mean attack success rate (ASR) under continuous backdoor, 10 seeds:

| Dataset | FedAvg | ClipOnly | MultiKrum | FLTrust | GeoTemp-ZTFL |
|---|---|---|---|---|---|
| CICIoT2023 | 0.994 | 0.983 | 0.672 | 0.025 | 0.976 |
| Edge-IIoTset | 1.000 | 1.000 | 0.300 | 0.438 | 1.000 |
| NF-ToN-IoT-v2 | 1.000 | 1.000 | 1.000 | 0.986 | 1.000 |
| WUSTL-IIoT-2021 | 0.809 | 0.310 | 0.200 | 0.189 | 0.254 |

## Known limitations

- GeoTemp-ZTFL does not stop the continuous backdoor on three of the four datasets.
- On NF-ToN-IoT-v2 (first seed, convergence figure) ASR is about 0.95 before the attack starts, so the trigger alone changes predictions. ASR on this dataset does not measure the backdoor.
- The `Full` and `Additive-fusion` ablation rows are identical, so these results do not show a benefit from conjunctive fusion.
- Under label flipping, use `miss_rate`; trigger ASR does not measure that attack.

## License

MIT (see `LICENSE`).
