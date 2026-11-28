# **Generating Realistic Household Electricity Usage with Recurrent GANs (RCGAN vs RCWGAN)**

**Course:** AI4009 – Generative AI, Fall 2026 (Course Project)\
**Group Members:** Romeesa Amir, Gul-e-Zehra, Aiman Nadeem

## **1. Project Overview**

Household electricity consumption data is useful for testing energy-management systems. However, collecting real household data can be expensive and raises privacy concerns.

In this project, we train two Recurrent Generative Adversarial Networks (GANs) to generate **complete synthetic daily electricity-consumption profiles**. Each day contains 144 readings, with one reading every 10 minutes.

The models are conditioned on whether the day is a weekday or weekend and the time of day.

We compare two models:

- **RCGAN (Recurrent Conditional GAN):** The baseline GAN model.
- **RCWGAN (Recurrent Conditional Wasserstein GAN):** Uses the same generator architecture but replaces the standard GAN loss with Wasserstein loss and Gradient Penalty (WGAN-GP).

We also compare both models against three non-GAN baselines:

1. Copy baseline.
2. Per-slot Gaussian baseline.
3. Per-slot Bootstrap baseline.

The evaluation uses 45 held-out real test days and includes distribution metrics, a forecasting-usefulness test, and a nearest-training-day privacy check.

## **2. Reference Research Paper**

B. Yilmaz and R. Korn, "Synthetic demand data generation for individual electricity consumers: Generative Adversarial Networks (GANs)," *Energy and AI*, vol. 9, Article 100161, 2022.

[https://doi.org/10.1016/j.egyai.2022.100161](https://doi.org/10.1016/j.egyai.2022.100161?utm_source=chatgpt.com)

## **3. Main Results**

The following results were obtained using 45 real test days and one random seed.

| Method             | W1 (Wh)   | Skew Diff | Kurtosis Diff | ACF Dist | Profile RMSE (Wh) |
| ------------------ | --------- | --------- | ------------- | -------- | ----------------- |
| RCGAN              | 18.20     | 0.35      | **3.89**      | 0.63     | 39.93             |
| **RCWGAN**         | **11.99** | **0.29**  | 11.23         | **0.51** | **36.61**         |
| Gaussian Baseline  | 14.11     | 2.60      | 98.82         | 0.99     | 41.46             |
| Bootstrap Baseline | 10.81     | 0.49      | 4.23          | 1.00     | 40.37             |
| Copy Baseline      | 9.84      | 0.43      | 3.70          | 0.37     | 39.25             |

*Lower values indicate better performance. Bold values highlight the better result between RCGAN and RCWGAN.*

### **Key Findings**

- RCWGAN performed better than RCGAN on 4 out of 5 distribution metrics.
- RCWGAN achieved lower Wasserstein distance (W1), skewness difference, ACF distance, and profile RMSE.
- RCGAN performed better in kurtosis difference, meaning it represented rare extreme consumption patterns more accurately.
- Forecasting performance was almost identical:
  - RCGAN MAE: 26.79 Wh
  - RCWGAN MAE: 26.58 Wh

**Overall:** RCWGAN showed better performance on most evaluation metrics, but struggled to reproduce rare extreme consumption days.

These results are based on one seed and 45 test days. Therefore, they should not be considered statistically significant. The complete discussion and limitations are available in the final report.

## **4. Repository Structure**

```
.
├── README.md
├── requirements.txt
├── github_link.txt
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_RCGAN_final_v2.ipynb
│   └── 02_RCWGAN_final.ipynb
├── results/
│   ├── RCWGAN_vs_RCGAN_project_summary.pdf
│   └── figures/
├── paper/
├── proposal/
│   ├── project_proposal.md
│   └── project_proposal.docx
└── report/
    ├── final_report.docx
    └── final_report.pdf
```

### **Folder Description**

- **data/** – Instructions for downloading and preparing the UCI electricity dataset.
- **notebooks/** – Implementation, training, and evaluation of both GAN models.
- **results/** – Project results, summary PDF, and report figures.
- **paper/** – Reference research paper.
- **proposal/** – Original project proposal.
- **report/** – Final project report in DOCX and PDF formats.

## **5. How to Run the Project**

**Step 1: Download the dataset**

Download `energydata_complete.csv` from the UCI Appliances Energy Prediction dataset and place it in the same folder as the notebook being executed.

For Google Colab, upload the dataset to the session storage.

**Step 2: Install dependencies**

```
pip install -r requirements.txt
```

Google Colab already includes most required libraries.

**Step 3: Train RCGAN**

Open and run:

`01_RCGAN_final_v2.ipynb`

Run all cells from top to bottom. Training takes approximately 15 minutes on a Colab GPU.

The notebook generates:

`rcgan_synthetic_chosen.npz`

**Step 4: Train and evaluate RCWGAN**

Place `rcgan_synthetic_chosen.npz` next to the second notebook.

Open and run:

`02_RCWGAN_final.ipynb`

Run all cells from top to bottom. Training takes approximately 70 minutes on a Colab GPU.

This notebook loads the RCGAN output and performs the final comparison between both models.

**Step 5: Reproducibility**

- Both notebooks use random seed 42.
- GPU training is not perfectly deterministic, so small variations in results are expected.
- Google Colab storage is temporary. Save generated `.npz` files and checkpoint folders to Google Drive before disconnecting the runtime.

## **6. Files Not Included in the Repository**

The following files are generated during notebook execution and are not included in the GitHub repository:

- Saved generator checkpoints (`ckpt_*` folders).
- Generated synthetic datasets (`.npz` files).

Running the notebooks again recreates these files.

## **7. Credits and Licences**

**Dataset:** UCI Appliances Energy Prediction dataset, licensed under CC BY 4.0. The dataset and its associated research paper by Candanedo, Feldheim, and Deramaix (*Energy and Buildings*, 2017) should be cited.

**Reference Research Paper:** Yilmaz and Korn (2022), published under CC BY-NC-ND 4.0. The paper is included unmodified for academic reference.

**Libraries and Technologies:**

- TensorFlow / Keras
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib

## **8. Ethical Considerations and Disclaimer**

The generated synthetic electricity-consumption data are experimental outputs intended for educational and research purposes only.

They should not be used to make decisions about real households or individuals. Synthetic data should also not automatically be assumed to be completely privacy-preserving without further privacy evaluation.