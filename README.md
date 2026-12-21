# Predicting cancer drug response (GDSC) · the full project

**Data science course project, DS24**

**By:** Kelly Lipczyc and Sagiv Kronenfeld

**Business question:** for a given cancer drug, can we tell which tumours will respond, better than by looking at the cancer type alone? A drug company could use such a model to enrol the right patients in its clinical trials.

**Data:** 231,548 drug tests (295 drugs × 928 cancer cell lines) from GDSC2, plus each cell line's details, mutations, copy number and RNA from Cell Model Passports (Sanger Institute).

**Target:** `LN_IC50`, the log of the dose that kills half of the cells (low = sensitive, high = resistant).

The whole project is in **one notebook**: [`gdsc_ML_project_DS24.ipynb`](gdsc_ML_project_DS24.ipynb). Every block of code has an explanation before it, every result an explanation after it, and there are 45 graphs and a glossary of the machine learning words at the end.

## What's in this folder

```
gdsc_ML_project_DS24/
    README.md                       (this file)
    gdsc_ML_project_DS24.ipynb      (the whole project, already run: all outputs and graphs are visible)
    data/
        gdsc_dataset.csv                          drug response (GDSC2): one row per (cell line, drug)
        raw/
            model_list_latest.csv.gz              cell line details (cancer type, tissue, ...)
            screened_compounds_rel_8.5_inchi.csv  drug list (target, pathway)
            mutations_summary_latest.csv.gz       mutations
            cnv_summary_latest.csv.gz             copy number
            rnaseq_merged_20260323.zip            RNA (gene activity), 1.3 GB: NOT in the repo, download it (see below)
```

### Download the RNA file first

The RNA file is too big for GitHub (1.3 GB), so it is not in this repo. Without it the notebook stops in Part 4.

1. Download [`rnaseq_merged_20260323.zip`](https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_20260323.zip) from the Sanger Institute. It is also on the [Cell Model Passports downloads page](https://cellmodelpassports.sanger.ac.uk/downloads): "Expression Data" → "RNA-Seq Summary" (not "RNA-Seq All"). If a newer version is shown there, choose the 20260323 one under "View all versions".
2. Put it in `data/raw/`. **Do not unzip or rename it**: the notebook reads it straight from the zip.

## The notebook, part by part

| Part | What happens | Run time* |
|---|---|---|
| 1 | Setup: libraries, and where the files are | seconds |
| 2 | Load and merge the 3 main tables, remove columns with too many missing values and the non-cancerous cell lines, choose the features | seconds |
| 3 | EDA, part 1: who was tested with what, the target (measured vs estimated), data leakage (`AUC`), drug vs cancer type, cancer types (rare ones grouped into "Other"), categorical and numerical features | ~1 min |
| 4 | DNA and RNA reshaped to one row per cell line; keep the 928 cell lines that have all the data | ~2 min |
| 5 | Split by cell line, each cancer type separately: train 650 / validation 139 / test 139 cell lines (70 / 15 / 15); keep the 5,000 most variable RNA genes | seconds |
| 6 | EDA, part 2: outliers, the drug explains 72% vs the cell line 11%, cancer type within each drug, correlations, mutated genes, three biology checks (Dabrafenib, Lapatinib, Nutlin-3a), RNA PCA, BCL2 and Venetoclax | ~30 s |
| 7 | Feature preparation: feature engineering, missing values and one-hot encoding (scikit-learn `Pipeline` + `ColumnTransformer`), feature selection for DNA, scaling; everything learned on the train cell lines only | ~30 s |
| 8 | How we score (per-drug correlation), three baselines, one model for all drugs vs **one model per drug**, stage 1 models (Linear, Ridge, Random Forest, Gradient Boosting) | ~6 min |
| 9 | Stage 2: + DNA; which drugs gain from DNA | ~4 min |
| 10 | Stage 3: + RNA; how many genes and how strong a penalty; is DNA still needed; the stages side by side; the final model | ~8 min |
| 11 | All 11 models from the course compared under the same conditions (GBM, Naive Bayes, AdaBoost, XGB, Logistic regression, Random Forest, Decision Tree, SVM, KNN, Extra Trees, Linear regression) | ~20 min |
| 12 | The final model scored **once** on the test set; drug by drug; by pathway; cross-validation; the model's weights; business value | ~4 min |
| 13 | Extra: the doctor's question, *which drugs for a new tumour?* Scoring with z-scores, a top-10 drug list, an example report | seconds |
| 14 | Conclusions, limitations, next steps, glossary | seconds |

*On a laptop: about **40 minutes** in total. On Google Colab it can be 2 to 3 times slower.

## How to run it

First, [download the RNA file](#download-the-rna-file-first) into `data/raw/`.

**On our own computer:** open the notebook from this folder (the `data` folder must stay next to it) and use "Run all". It needs Python with:

```
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

**On Google Colab:**
1. Upload the whole `gdsc_ML_project_DS24` folder (with the RNA file in it) to the top of Google Drive ("My Drive").
2. Open the notebook in Colab.
3. Runtime → Change runtime type → **CPU**. A GPU does not make it faster: scikit-learn only uses the processor.
4. Runtime → Run all, and accept the Google Drive pop-up. Keep the browser tab open during the run.

The notebook detects Colab by itself and reads the data from `My Drive/gdsc_ML_project_DS24/data/`. Colab already has all the libraries.

To look only at the data and the EDA (parts 1 to 7, about 5 minutes), click on the Part 8 heading and use "Run before".

## Main results

Our main score is the **per-drug correlation**: for each drug, do the predictions put the cell lines in the right order? (0 = random, 1 = perfect.) We use it because the drug alone explains 72% of the variation in `LN_IC50`, so R² mostly rewards knowing which drugs are strong, not which patients respond.

**Validation set, stage by stage** (used for every choice):

| | Per-drug correlation |
|---|---|
| Drug average (same guess for everyone) | 0.00 |
| Cancer type average (the baseline to beat) | 0.39 |
| Stage 1 · cell line details (best: Random Forest) | 0.44 |
| Stage 2 · + DNA (best: Gradient Boosting) | 0.45 |
| Stage 3 · + RNA (Ridge, 5,000 genes) | **0.52** |

Once RNA is in, DNA adds nothing (0.524 without DNA, 0.523 with it), so the final model leaves it out.

**Final model:** Ridge (linear regression with a penalty), one model per drug, the cell line details + the 5,000 most variable RNA genes, `alpha` = 3,000.

**Test set** (139 cell lines no model had seen, used once):

| | Per-drug correlation | R² |
|---|---|---|
| Drug average | 0.00 | 0.71 |
| Cancer type average | 0.47 | 0.78 |
| **Final model** | **0.58** | **0.82** |

- The model beats the cancer type baseline for **287 of 295 drugs**.
- 5-fold cross-validation agrees: 0.546 ± 0.018 against 0.429 ± 0.011, the model wins in all 5 folds.
- **All course models** (validation, 500 genes): Ridge (0.510) and SVM (0.506) share first place, then Extra Trees, XGB, GBM and Random Forest (0.48 to 0.49). With the final model's 5,000 genes Ridge stays best (0.524 against 0.513 for SVM) and is 10 times faster. Plain Linear regression overfits badly (0.17).
- **Business value:** picking the top 20% of patients per drug finds **55%** true responders with the model, 49% by cancer type and 20% at random: 183 patients to screen for 100 responders, instead of 203 by cancer type.
- **The doctor's view:** for each new tumour, the model's 10 recommended drugs include **51%** true responders, against 41% by cancer type and 20% at random. Ranking drugs by raw `LN_IC50` is barely better than random (24%).
- The model's weights match known biology: `BCL2` for Venetoclax, genes switched on by a working p53 for Nutlin-3a.

## Limitations

- Cell lines are not patients (no immune system, grown in plastic dishes).
- 72% of the `LN_IC50` values are estimates beyond the highest dose tested.
- Small data per drug (about 550 to 790 cell lines) against thousands of genes.
- GDSC data is licensed for research and teaching, not for a commercial service.

## Data sources

- Drug response: [Genomics of Drug Sensitivity in Cancer (GDSC2)](https://www.cancerrxgene.org/), Sanger Institute and Massachusetts General Hospital.
- Cell lines, mutations, copy number, RNA: [Cell Model Passports](https://cellmodelpassports.sanger.ac.uk/), Sanger Institute.
