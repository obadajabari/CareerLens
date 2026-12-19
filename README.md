# CareerLens – AI Career Path Prediction

Hasan Muhtaseb and Obada Jabari  
Machine Learning, Palestine Polytechnic University

We wanted to see if we could predict the category of a job ad using only the skills it lists. We used five categories from [Global AI Job Market: Real Jobs & Skills](https://www.kaggle.com/datasets/irfanahmad1/global-ai-job-market-real-jobs-and-skills) on Kaggle.

## Our approach

We kept 21,643 ads after filtering and cleaning. Each skill is represented by 1 if the ad mentions it and 0 otherwise. We kept ads with identical skill sets together when splitting the data.

We tried six settings for each model using 4-fold cross-validation. We used Macro F1 because some categories had many more ads than others.

## Results on 4,329 test ads

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Logistic Regression | 73.30% | 0.691 |
| Bernoulli Naive Bayes | 67.73% | 0.632 |
| Decision Tree | 65.00% | 0.588 |

Logistic Regression worked best with `C=0.1` and no class weighting. Increasing C to 10 improved its training score, but the validation score dropped.

[All 18 settings](results/tuning.csv) · [Training and validation scores](results/tuning.png) · [Confusion matrix](results/confusion.png)

## How to run

Open `CareerLens.html` in a browser and try different skills. The scores show how closely the skills match job ads in each category.

To retrain the models and update the demo and charts, run these commands in the project folder using Python 3.12.

```bash
python -m pip install -r requirements.txt
python export.py
python charts.py
```

The two columns used for training are included in `data/jobs.csv.gz`. The [dataset licence](data/LICENSE.txt) came with the Kaggle download.
