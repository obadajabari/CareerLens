"""Compare three classifiers using training-only model selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, top_k_accuracy_score)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
ROLES = ["Data Engineering (AI/ML)", "Data Science", "Machine Learning", "MLOps", "AI Research"]
SEED = 42


def clean(text):
    # A skill may contain spaces, slashes or plus signs. Preserve its full name.
    tags = {v.strip() for v in text.split(";")} - set(ROLES) - {""}
    return ";".join(sorted(tags))


def load():
    df = pd.read_csv(ROOT / "data/jobs.csv.gz", keep_default_na=False)
    df = df[df.job_category.isin(ROLES)].copy()
    print("Selected before cleaning:", len(df))
    df["skills"] = df.all_skills.map(clean)
    df = df[df.skills != ""].reset_index(drop=True)
    return df.skills, df.job_category


def tags(text):
    return text.split(";")


def split(X, y):
    # A group is an entire sorted skill set. One fold becomes the untouched test set.
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    tr, te = next(outer.split(X, y, groups=X))
    assert set(X.iloc[tr]).isdisjoint(X.iloc[te])
    return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]


def tune(X, y):
    models = {
        "Logistic regression": (LogisticRegression(max_iter=1500, random_state=SEED),
                                {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]}),
        "Bernoulli NB": (BernoulliNB(), {"alpha": [0.1, 1, 5], "fit_prior": [True, False]}),
        "Decision tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [6, 12, 24], "min_samples_leaf": [5, 25]})
    }
    inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED)
    folds = list(inner.split(X, y, groups=X))
    for a, b in folds:
        assert set(X.iloc[a]).isdisjoint(X.iloc[b])
    trials, fitted, scores = [], {}, {}
    for name, (model, grid) in models.items():
        # Learn a binary column for each skill within a training fold only.
        pipe = Pipeline([("encode", CountVectorizer(analyzer=tags, binary=True)),
                         ("clf", model)])
        params = {"clf__" + key: values for key, values in grid.items()}
        search = GridSearchCV(pipe, params, scoring="f1_macro", cv=folds,
                              return_train_score=True, error_score="raise")
        search.fit(X, y)
        fitted[name] = search.best_estimator_
        scores[name] = search.best_score_
        r = search.cv_results_
        for i, setting in enumerate(r["params"]):
            trials.append(dict(model=name, settings=", ".join(
                f"{k[5:]}={v}" for k, v in setting.items()),
                train_f1=r["mean_train_score"][i], cv_f1=r["mean_test_score"][i],
                cv_sd=r["std_test_score"][i], best=i == search.best_index_))
        print(name, search.best_params_, search.best_score_, flush=True)
    pd.DataFrame(trials).to_csv(OUT / "tuning.csv", index=False)
    return fitted, max(scores, key=scores.get)


def main():
    OUT.mkdir(exist_ok=True)
    Xtr, Xte, ytr, yte = split(*load())
    counts = pd.DataFrame({"train": ytr.value_counts(), "test": yte.value_counts()})
    counts.to_csv(OUT / "counts.csv")
    print(len(Xtr), len(Xte), counts)
    with threadpool_limits(limits=1):
        fitted, winner = tune(Xtr, ytr)
    print("Selected on CV:", winner)
    # Only now evaluate the fixed configurations and majority baseline on test.
    fitted["Majority"] = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    metrics = []
    for name, model in fitted.items():
        pred = model.predict(Xte)
        metrics.append(dict(model=name, accuracy=accuracy_score(yte, pred),
                            macro_f1=f1_score(yte, pred, average="macro")))
    table = pd.DataFrame(metrics)
    print(table)
    table.to_csv(OUT / "test.csv", index=False)
    best = fitted[winner]
    labels = best.classes_
    pred = best.predict(Xte)
    report = classification_report(yte, pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(OUT / "classes.csv")
    cm = confusion_matrix(yte, pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(OUT / "confusion.csv")
    top2 = top_k_accuracy_score(yte, best.predict_proba(Xte), k=2, labels=labels)
    print("Top 2", top2, "skills", len(best[0].vocabulary_))
    (OUT / "selected.txt").write_text(f"{winner}\nTop-2 accuracy {top2:.6f}\n")
    return best, Xtr, ytr


if __name__ == "__main__":
    main()
