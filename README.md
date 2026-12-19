# CareerLens · AI Career Path Prediction

**Hasan Muhtaseb & Obada Jabari** · Machine Learning · Palestine Polytechnic University

Can we infer the category of an AI job advertisement from the skills it mentions, without exposing its title? We compare five categories of postings. A user can enter a set of skills to explore which kinds of ads resemble it.

**Open [CareerLens.html](CareerLens.html) locally in a browser** after downloading the repository. The demo runs offline. Try Analytics and then Data pipelines. Remove one skill to see the ranking change. The browser evaluates the fitted logistic coefficients using softmax. It explains the first two roles using differences between their skill coefficients.

## Results

We chose the family with the best mean validation Macro F1 before scoring the test set.

| Model | Selected settings | CV Macro F1 | Test Macro F1 | Test accuracy |
|---|---|---:|---:|---:|
| Logistic regression | C 0.1, no class weighting | 0.693 | 0.691 | 73.30% |
| Bernoulli Naive Bayes | alpha 0.1, empirical priors | 0.646 | 0.632 | 67.73% |
| Decision tree | depth 24, min leaf 25 | 0.613 | 0.588 | 65.00% |
| Most frequent category | Always Data Engineering | — | 0.099 | 33.01% |

The selected model ranked the correct category in the first two for 90.41% of 4,329 held-out ads. The primary metric gives each category equal weight. Accuracy weights each ad equally. See [all 18 configurations](results/tuning.csv) and [test results](results/test.csv).

![Training and validation Macro F1 with one standard deviation across folds](results/tuning.png)

For unweighted logistic regression, increasing C from 0.1 to 10 weakened regularization. Training Macro F1 increased from 0.730 to 0.756 while validation fell from 0.693 to 0.675. At tree depth 24, raising the minimum leaf size from 5 to 25 reduced the train–validation gap from 0.162 to 0.043. These observations suggest overfitting in the more flexible settings.

![Confusion matrix with counts and percentages by actual category](results/confusion.png)

The strongest category was Data Engineering (F1 0.890). Of 810 Machine Learning ads, 149 were predicted as AI Research and 127 as Data Science. Overlapping skills are a plausible explanation. The confusion matrix alone cannot establish why. See [class metrics](results/classes.csv).

## Data and evaluation

- [Global AI Job Market: Real Jobs & Skills on Kaggle](https://www.kaggle.com/datasets/irfanahmad1/global-ai-job-market-real-jobs-and-skills), December 3, 2026 snapshot. Credit to Global AI Jobs Observatory and Stapply Open Job Market Data. [Data licence](data/LICENSE.txt).
- The offline CSV contains only job_category and all_skills for 36,250 distinct job IDs. The source derives categories from titles and extracts skills automatically. Skills may be required, preferred or merely mentioned.
- We restricted scope to five technical paths with enough examples to compare. Of 21,839 selected rows, 196 had no remaining skills after blank and exact category tags were removed. For example, MLOps is excluded as an input. The remaining 21,643 ads have 18,548 distinct skill sets.
- The five categories contain 7,144 Data Engineering ads, 5,276 Data Science, 4,051 Machine Learning, 3,451 AI Research and 1,721 MLOps. [Split counts](results/counts.csv).
- Group equal sorted skill sets together to prevent identical inputs appearing on both sides of a split. Hold out one of five stratified group folds. Use the remaining 17,314 ads for four-fold grouped grid search. A pipeline learns a binary skill vocabulary inside each training fold. Fitting on all training rows produces 462 columns. No job titles or employer fields enter the classifier.
- Logistic regression combines weighted skill indicators. Bernoulli NB models presence and absence under conditional independence. The tree learns yes/no skill rules. Each uses six configurations, giving 72 validation fits plus three refits. The majority baseline has no tuning.
- This is a single snapshot with automatically assigned labels. Similar ads and employers may still cross folds. Generalization to new employers or future markets is untested. Scores represent similarity to ad categories. Personal skill lists can be much shorter than job ads. We have no hiring outcomes or human-verified career advice.

## Reproduce locally

Tested on Python 3.12. Use a terminal in the extracted project directory. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe export.py
.\.venv\Scripts\python.exe charts.py
Start-Process .\CareerLens.html
```

On Linux or macOS create a Python 3.12 environment and use its Python interpreter for the same scripts. Running export.py already runs train.py and regenerates the results. Running train.py alone only updates the metrics. The demo exporter supports the selected logistic model. The optional prepare.py script verifies the downloaded original ai_jobs.csv by SHA-256 and rebuilds the included subset when called with its file path.

The generated HTML contains a summary of this snapshot. Update that caption if changing the experiment.
