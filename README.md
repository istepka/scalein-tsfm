# Scale-Invariant Training for Time Series Foundation Models

<p align="center">
  <img src="assets/overview.png" width="920" alt="Figure 2. ScaleCon undoes scaling before computing the loss. ScaleIn computes the loss on normalized targets and undoes scaling only at inference.">
</p>
<p align="center">
  Ignacy Stępka<sup>1</sup>, Willa Potosnak<sup>1,2</sup>,
  Kin G. Olivares<sup>2,3</sup>, Artur Dubrawski<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Carnegie Mellon University &nbsp; · &nbsp;
  <sup>2</sup> Amazon<sup>∗</sup> &nbsp; · &nbsp;
  <sup>3</sup> Nixtla
</p>


[Paper](https://arxiv.org/abs/2610.07324v3) · [Reproducibility](#reproducibility) · [Citation](#citation)

Reporting that a model uses instance normalization leaves the training objective
ambiguous. Researchers trying to reproduce the experiment still need to know
whether the loss was computed on normalized targets or in the original units.

We find that reporting on this choice in the time series foundation model literature
is often incomplete or inconsistent. Some papers omit it entirely, while others
use the same terminology for different objectives. Training code is rarely
released, so readers often have no way to verify which objective was used.

We formalize the distinction
between **scale-invariant training (ScaleIn)** and **scale-contaminated training
(ScaleCon)** and show how computing the loss in original units gives larger-scale
series more weight. Across four forecasting architectures, ScaleIn lowers MASE
in 23 of 24 architecture–benchmark comparisons.

## Reproducibility

Run from the repository root with Python 3.12 and uv. Results are saved in `outputs/`.

```sh
uv sync --locked
bash scripts/synthetic.sh
```

### Scale swap

The preparation script downloads the eight public GluonTS datasets. It takes
the first 128 observations from up to 500 training series per dataset and writes
`data/scale_swap/128_<dataset>.npz`. Run it once before training.

```sh
uv run --script scripts/prepare_scale_swap.py
bash scripts/scale_swap.sh
```

The sweep covers 15 complementary assignment pairs with five seeds. The
aggregate plot shows the mean across pairs of the median across eight datasets.
`outputs/scale_swap/summary.json` reports the time-averaged errors and paired tests.

### Pretraining

| Directory under data/ | Contents |
| --- | --- |
| giftevalpretrain_full | GiftEvalPretrain, one Hugging Face dataset saved to disk per dataset directory |
| monash_eval | Monash M1, M3 and Tourism subsets in TSF format |
| m4_official | Official M4 Train and Test directories |
| gift-eval | GIFT-Eval short configurations saved to disk by configuration name |

The training split links the original corpus and adds benchmark training prefixes.
Build it once before training. The first run builds `outputs/windows.parquet`.
If you change the corpus, split or geometry, choose a fresh cache path or
rebuild the index. The schedule seed controls which training windows are sampled.

```sh
uv run python -m src.scripts.build_train_regions --out-root data/giftevalpretrain_trainsplit
bash scripts/tsfm.sh
bash scripts/evaluate.sh
bash scripts/tables.sh
```

The default sweep trains Chronos-2, Moirai 2.0, TimesFM 2.5 and PatchTST for
500,000 updates each with batch size 512, paired losses and seeds 0 through 3.
To run one model and seed, use `bash scripts/tsfm.sh chronos2 0`.
Set the corpus and evaluation paths in `conf/tsfm_base.yaml` and `conf/eval.yaml`.

Training replaces `checkpoint_latest.pt` every 10,000 updates and saves the
final checkpoint separately. Resume an interrupted run with its model, seed
and condition, for example `bash scripts/tsfm.sh chronos2 0 chronos2_normalized`.

### Within-series scale variation

Use the same training split and index as the forecasting models.

```sh
uv run python -m src.scripts.within_series_scale
```

The script samples a dataset uniformly, then a series from that dataset, until
it has 1,000 training series. It samples 50 windows from each series. The median and 90th percentile of the squared scale
ratios are in `outputs/within_series/within_series_window_scale.csv`.

### MOMENT

Use the original GiftEvalPretrain corpus in `data/giftevalpretrain_full/`.
MOMENT uses its own index with fixed 512-step contexts and 128-step targets.
The paper uses 55 eligible datasets and 60,000 updates per run.

```sh
bash scripts/tsfm.sh moment
uv run python -m src.plotting.scripts.plot_moment_reconstruction
```

### Supervised forecasting

Place the Monash and M4 files as above. Training uses 20,000 updates per run
and selects the checkpoint with the lowest validation MAE in original units.

```sh
bash scripts/supervised.sh
```

The sweep trains N-HiTS, N-BEATS, PatchTST, TCN and LSTM across four seeds.
It also evaluates seasonal naive, ETS and ARIMA. Set `WORKERS` to control the
statistical models' CPU worker count. Results under `outputs/supervised/` include
per-seed and frequency scores, benchmark means and sample standard deviations
in `summary.csv`, and reference scores in `baselines.csv`.

## License

ScaleIn uses the [MIT License](LICENSE). The vendored
[MOMENT](src/models/vendor/moment/LICENSE), [Moirai](src/models/vendor/moirai2/LICENSE.txt)
and [TimesFM](src/models/vendor/timesfm_2p5/LICENSE) code retains its upstream terms.

# Citation
ICLR 2027
```
@inproceedings{stepka2027scaleIn,
  title={Scale-Invariant Training for Time Series Foundation Models},
  author={Stepka, Ignacy and Potosnak, Willa and Olivares, Kin G. and Dubrawski, Artur},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=FAEnE1rPnF}
}
```

FMTS Workshop @ NeurIPS 2026
```
@inproceedings{stepka2026scalein,
  title = {Scale-Invariant Training for Time Series Foundation Models},
  author = {St\k{e}pka, Ignacy and Potosnak, Willa and Olivares, Kin G. and Dubrawski, Artur},
  year = {2026},
  location = {Syndey, Australia},
  booktitle = {Workshop on Foundation Models for Temporal Systems From Forecasting to World Modeling at The Fourieth Annual Conference on Neural Information Processing Systems}
}
```

---

<p align="center">
  <sub>*The code in this repository is not affiliated with Amazon.</sub>
</p>
