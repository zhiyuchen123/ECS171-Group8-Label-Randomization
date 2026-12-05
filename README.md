# Memorization vs. Generalization under Training-Label Randomization

**ECS 171 – Machine Learning · UC Davis · Group 8** — Tianying Chen, Linjie Yang, Elsey Chen

[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**[Live demo](https://ecs171-group8-label-randomization-8es2wglcaqgwgqjgvjuxbj.streamlit.app/)** · **[Notebook](ECS171_Group8_Project.ipynb)** · **[Tests](tests/)**

Zhang et al. (ICLR 2017), [*Understanding Deep Learning Requires Rethinking Generalization*](https://arxiv.org/abs/1611.03530), showed that deep networks can fit completely random labels, so a model's training fit alone says little about how well it generalizes. We ask the same question on tabular data. On the [UCI Dry Bean dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), we randomize an increasing share of the training labels and compare how three classifiers fit the labels they were given and how they score on clean labels they have never seen:

- Logistic Regression (LR)
- Random Forest (RF)
- Multilayer Perceptron (MLP)

![Test Macro-F1 as training labels are randomized](macro_f1_vs_noise.png)

## Main Result

| Model | Clean-label test Macro-F1 (`p = 0`) | Test Macro-F1 at `p = 0.75` | Test Macro-F1 at `p = 1` | Training accuracy at `p = 1`, on the randomized labels | Training accuracy at `p = 1`, on the original labels |
|---|---:|---:|---:|---:|---:|
| LR | 0.9423 ± 0.0000 | **0.9079** | 0.0976 | 0.1597 | 0.1060 |
| RF | 0.9331 ± 0.0010 | 0.8490 | 0.1222 | **0.8461** | 0.1388 |
| MLP | **0.9436** ± 0.0011 | 0.7960 | 0.1264 | 0.2750 | 0.1377 |

Means over three seeds; ± is the sample standard deviation. Source: [`summary_by_noise.csv`](summary_by_noise.csv).

- **Fitting is not generalizing.** At `p = 1` the random forest still reproduces about 85% of the randomized training labels, yet its clean-test Macro-F1 falls to 0.12.
- **Always say which labels a training score uses.** Scored against the original labels, the same forest's training accuracy is only 0.14. "84.6% training accuracy" is only true against the randomized labels.
- **Robustness depends on the model and its settings.** At `p = 0.75`, LR keeps 0.91 Macro-F1, compared with 0.85 for RF and 0.80 for MLP. This ranking holds only for the configurations tested here and is not a general ranking of the three model families.
- **Final model:** with clean labels, the MLP has the best validation Macro-F1 (0.9393). It is the model used in the demo, with about 93% test accuracy and 0.94 test Macro-F1.

## Experimental Design

- **Data:** 13,611 observations, 16 numerical shape features, and 7 bean classes. We removed 68 exact duplicates before splitting, leaving 13,543 rows. The source column names `AspectRation` and `roundness` are kept as published.
- **Split:** a stratified 70/15/15 split (`random_state = 17`), the same for every condition.

  | Dataset | Samples |
  |---|---:|
  | Training | 9,480 |
  | Validation | 2,031 |
  | Testing | 2,032 |

- **Label randomization:** with probability `p`, each training label is replaced by a uniform draw from all seven classes. Because a draw can return the original class, `p` is **not** the share of changed labels. The expected changed share is `6p/7`. The recorded changed shares for `p = 0.25, 0.5, 0.75, 1` are 0.214, 0.430, 0.647, and 0.858. Validation and test labels are never changed. For a given seed and `p`, all three models are trained on the same randomized label vector.
- **Preprocessing:** LR and the MLP standardize features inside the training pipeline, so scaling is fitted on the training data only. RF uses the raw features.
- **Tuning:** 18 configurations were compared on clean-label validation Macro-F1. `SelectKBest` with `k ∈ {10, 16}` was part of the search, and all three models selected `k = 16`. The test set was not used to choose any setting.

  | Model | Selected setting |
  |---|---|
  | LR | `C = 10`, `max_iter = 800` |
  | RF | 200 trees, `max_depth = 12`, `min_samples_leaf = 1` |
  | MLP | hidden layers (128, 64), `alpha = 0.01`, learning rate 0.001, at most 180 iterations, no early stopping |

- **Main experiment:** 3 models × `p ∈ {0, 0.25, 0.5, 0.75, 1}` × seeds `{17, 29, 43}` = 45 fits. The selected settings were reused at every noise level and not re-tuned for each one.
- **Metrics:** clean-test Macro-F1 (the primary metric), accuracy, balanced accuracy, training accuracy against both the randomized and the original labels, and fit time.

## Limitations

- **One dataset and one fixed split.** Each seed controls both the label randomization and the model's `random_state`, so data randomness and model randomness are not separated.
- **Small number of seeds.** The standard deviations describe run-to-run variation over three seeds. They are not confidence intervals, and no significance tests were run.
- **Training budget and depth limit affect memorization.** The 180-iteration MLP budget and the depth-12 forest limit how much each model can memorize. Longer training or deeper trees would fit more of the random labels.
- **Simple noise model.** Uniform resampling does not resemble real labeling mistakes, which tend to confuse visually similar varieties.

## Repository Layout

| Path | Contents |
|---|---|
| [`ECS171_Group8_Project.ipynb`](ECS171_Group8_Project.ipynb) | Full pipeline: download, cleaning, EDA, tuning, label randomization, evaluation, model export |
| [`app.py`](app.py) | Streamlit demo |
| [`tests/`](tests/) | Data-quality, preprocessing, label-randomization, and result-consistency tests |
| `all_experiments.csv` | One row per run (45 runs) |
| `summary_by_noise.csv` | Mean and SD for each model and noise level |
| `hyperparameter_tuning.csv` | The 18 validation configurations |
| `best_model.joblib`, `best_model_metadata.json` | Selected clean-label MLP pipeline used by the demo |
| `*.png` | Figures exported by the notebook |

## Installation

Clone the repository:

```bash
git clone https://github.com/zhiyuchen123/ECS171-Group8-Label-Randomization.git
cd ECS171-Group8-Label-Randomization
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Reproducing the Experiments

From the repository root, open the notebook:

```bash
python -m notebook ECS171_Group8_Project.ipynb
```

Use a kernel from the Python environment where you installed the requirements. Restart the kernel and run all cells from top to bottom. Wait for the final model-saving cell to finish; opening the notebook alone only shows the saved outputs.

The notebook automatically downloads the UCI Dry Bean dataset and performs data preprocessing, exploratory data analysis, feature selection, model training, hyperparameter tuning, label-randomization experiments, and model evaluation.

Running the notebook generates experimental results, figures, and the trained model in the `outputs_notebook/` directory.

For convenience, selected results and visualizations are also included in the root directory of this GitHub repository.

Key output files include:

- `all_experiments.csv` – Results from 45 experimental runs.
- `summary_by_noise.csv` – Aggregated performance across noise levels.
- `hyperparameter_tuning.csv` – Hyperparameter tuning results.
- `macro_f1_vs_noise.png` – Generalization performance under label randomization.
- `best_clean_confusion_matrix.png` – Confusion matrix of the selected model.
- `best_model.joblib` – Saved final classification model.

### Using a new run in the demo

The app reads `best_model.joblib` and `summary_by_noise.csv` from the repository root, not from `outputs_notebook/`. To use a completed new run, stop the local app and copy the new files to the root. Copy the matching experiment records and figures too, so they stay together.

On macOS or Linux, run this from the repository root after the notebook finishes:

```bash
cp outputs_notebook/best_model.joblib \
   outputs_notebook/best_model_metadata.json \
   outputs_notebook/all_experiments.csv \
   outputs_notebook/summary_by_noise.csv \
   outputs_notebook/hyperparameter_tuning.csv \
   outputs_notebook/*.png .
```

This replaces the saved files in the root with the new run. Skip this step if you want to keep using the results already included in the repository. Run the tests below after copying, then restart the app so its cached model and results are reloaded. Copying files locally does not update the hosted demo; that requires updating its connected deployment repository.

## Tests

Run all tests from the repository root:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

- [Data quality](tests/test_data_quality.py): duplicate removal, missing values, feature columns, and classes.
- [Preprocessing](tests/test_preprocessing.py): split overlap, label alignment, and training-only preprocessing.
- [Label randomization](tests/test_label_randomization.py): reproducibility, unchanged input labels, and the random redraw rule.
- [Experiment results](tests/test_experiment_results.py): complete experiment combinations, recorded noise fractions, metric ranges, and summary means and standard deviations.

The data and preprocessing tests need the UCI dataset; see [tests/README.md](tests/README.md) for the download and offline options. These tests do not rerun the full model experiments or verify the saved demo model's predictions.

## Web Demo

**[Try the Dry Bean Classifier](https://ecs171-group8-label-randomization-8es2wglcaqgwgqjgvjuxbj.streamlit.app/)**

The Streamlit app has three tabs:

1. **Experiment Results:** test Macro-F1 against the label-randomization probability, with results for each noise level.
2. **Memorization vs. Generalization:** training fit on the randomized labels next to clean-test performance.
3. **Live Classification:** enter the 16 features, or press **Load Example Bean** to fill in a held-out SEKER observation, and get the predicted class and class probabilities from the selected clean-label MLP.

The app shows results that were already recorded and only runs inference; it never retrains a model. The probabilities are raw model outputs and have not been calibrated, so they are not guaranteed correctness rates. The demo is for teaching and is not a validated inspection tool.

To run the app locally, use the same Python environment as above and run this from the repository root:

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal. The app uses the saved model and results, so you do not need to retrain before trying it. Press `Ctrl+C` in the terminal to stop it.

## Team Members

| Name | Contributions |
|------|---------------|
| Tianying Chen | Data cleaning, EDA, feature analysis, project coordination, and [tests](tests/) for data quality, preprocessing, label randomization, and experiment result consistency |
| Linjie Yang | Model implementation, hyperparameter tuning, experimental development, and web application development |
| Elsey Chen | Model evaluation, visualization, model comparison, result interpretation, GitHub repository management|

## License

| Material | License |
|---|---|
| Source code: `ECS171_Group8_Project.ipynb`, `app.py`, `tests/` | [Apache License 2.0](LICENSE) |
| Result tables (`*.csv`), figures (`*.png`), and the trained model (`best_model.joblib`, `best_model_metadata.json`), all derived from the Dry Bean dataset | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with attribution to the UCI Machine Learning Repository and Koklu & Ozkan (2020) |

The Dry Bean dataset itself is published by UCI under CC BY 4.0. The notebook downloads it at run time, and this repository does not store a copy. The Apache License covers only the code the authors wrote. See [NOTICE](NOTICE) for full attribution.

## References

1. Zhang, C., Bengio, S., Hardt, M., Recht, B., and Vinyals, O. (2017). [Understanding Deep Learning Requires Rethinking Generalization](https://arxiv.org/abs/1611.03530). International Conference on Learning Representations.

2. UCI Machine Learning Repository. (2020). [Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset). [doi:10.24432/C50S4B](https://doi.org/10.24432/C50S4B).

3. Koklu, M., and Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507.

4. Frénay, B., and Verleysen, M. (2014). Classification in the presence of label noise: A survey. *IEEE Transactions on Neural Networks and Learning Systems*, 25(5), 845–869.
