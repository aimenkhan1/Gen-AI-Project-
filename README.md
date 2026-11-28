# Generating Realistic Household Electricity Usage with Recurrent GANs (RCGAN vs RCWGAN)

**Course:** AI4009 – Generative AI, Fall 2026 (course project)
**Group members:** [Member 1 – Roll No.], [Member 2 – Roll No.], [Member 3 – Roll No.]

## What this project does

Household electricity data is useful for testing energy-management systems, but it is private and costly to collect. We train two recurrent GANs to generate **whole synthetic days** of household electricity use (144 readings, one every 10 minutes), conditioned on whether the day is a weekday or weekend and on the time of day:

- **RCGAN** – Recurrent Conditional GAN (the baseline GAN).
- **RCWGAN** – the same generator, trained with the Wasserstein loss and a gradient penalty (WGAN-GP).

Both are compared with three simple non-GAN baselines (copy, per-slot Gaussian, per-slot bootstrap) on 45 held-out real days, using distribution metrics, a forecasting-usefulness test and a nearest-training-day privacy check.

The work is based on the reference paper in `paper/`:
B. Yilmaz and R. Korn, "Synthetic demand data generation for individual electricity consumers: Generative Adversarial Networks (GANs)," *Energy and AI*, vol. 9, art. 100161, 2022. https://doi.org/10.1016/j.egyai.2022.100161

## Main result (45 real test days, one seed)

| Method | W1 (Wh) | Skew diff | Kurtosis diff | ACF dist | Profile RMSE (Wh) |
|---|---|---|---|---|---|
| RCGAN | 18.20 | 0.35 | **3.89** | 0.63 | 39.93 |
| **RCWGAN** | **11.99** | **0.29** | 11.23 | **0.51** | **36.61** |
| gaussian baseline | 14.11 | 2.60 | 98.82 | 0.99 | 41.46 |
| bootstrap baseline | 10.81 | 0.49 | 4.23 | 1.00 | 40.37 |
| copy baseline | 9.84 | 0.43 | 3.70 | 0.37 | 39.25 |

Lower is better. Bold marks the better of RCGAN and RCWGAN. RCWGAN was lower on 4 of 5 distribution metrics and tied RCGAN on forecasting (MAE 26.58 vs 26.79 Wh). Its clear weakness is kurtosis (rare extreme days). Results come from a single seed and 45 test days, so they should not be read as statistically significant. See the report for the full discussion and limitations.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── github_link.txt              link to this repo (for the GCR submission)
├── data/
│   └── README.md                where to put energydata_complete.csv (UCI dataset)
├── notebooks/
│   ├── 01_RCGAN_final_v2.ipynb  RCGAN: data pipeline, training, evaluation
│   └── 02_RCWGAN_final.ipynb    RCWGAN: training, evaluation, RCGAN comparison
├── results/
│   ├── RCWGAN_vs_RCGAN_project_summary.pdf   results summary used for the report
│   └── figures/                 figures used in the report
├── paper/                       reference research paper
├── proposal/                    project proposal (.md and .docx)
└── report/                      final project report (.docx and .pdf)
```

## How to run

1. Put `energydata_complete.csv` in the same folder as the notebook you are running (see `data/README.md` for the download link). In Google Colab, upload it to the session storage next to the notebook.
2. Install the requirements: `pip install -r requirements.txt` (Colab already has most of them).
3. Run **`01_RCGAN_final_v2.ipynb`** first, from top to bottom (about 15 minutes on a Colab GPU). It saves `rcgan_synthetic_chosen.npz`.
4. Keep `rcgan_synthetic_chosen.npz` next to the second notebook, then run **`02_RCWGAN_final.ipynb`** from top to bottom (about 70 minutes on a Colab GPU). It loads the RCGAN output and produces the head-to-head comparison.
5. Both notebooks use seed 42. GPU training is not exactly repeatable, so small differences in numbers between runs are normal.

Colab storage is wiped when the runtime disconnects, so copy the generated `.npz` files and checkpoint folders to Google Drive.

## What is not stored in this repository

The saved generator checkpoints (`ckpt_*` folders) and the generated `.npz` files are produced by the notebooks and are not included here. Re-running the notebooks recreates them.

## Credits and licences

- **Dataset:** UCI Appliances Energy Prediction (CC BY 4.0). Cite the dataset and its paper (Candanedo, Feldheim and Deramaix, *Energy and Buildings*, 2017).
- **Reference paper:** Yilmaz and Korn (2022), open access under CC BY-NC-ND 4.0. It is included unmodified for reference only.
- **Libraries:** TensorFlow/Keras, NumPy, pandas, SciPy, scikit-learn, Matplotlib.

The generated data are experimental artefacts for education and research. They must not be used for decisions about real households.
