"""Export the winning logistic model as readable coefficients for offline inference."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from train import ROOT, OUT, main


def export(model, X, y):
    enc, clf = model.steps[0][1], model.steps[1][1]
    if not isinstance(clf, LogisticRegression):
        raise ValueError("This browser demo implements multinomial logistic regression only.")
    skills = enc.get_feature_names_out()
    data = dict(terms=skills.tolist(), classes=clf.classes_.tolist(),
                bias=clf.intercept_.tolist(), weights=clf.coef_.tolist(),
                frequency=enc.transform(X).sum(axis=0).A1.tolist())
    # Check the formula used in the browser against scikit-learn.
    z = enc.transform(X) @ clf.coef_.T + clf.intercept_
    e = np.exp(z - z.max(axis=1, keepdims=True))
    np.testing.assert_allclose(e / e.sum(axis=1, keepdims=True), model.predict_proba(X))
    template = (ROOT / "template.html").read_text(encoding="utf8")
    payload = json.dumps(data).replace("<", r"\u003c")
    (ROOT / "CareerLens.html").write_text(template.replace("__MODEL__", payload), encoding="utf8")
    print(model.predict_proba(["Python;SQL;Statistics;Pandas;A/B Testing"]))


if __name__ == "__main__":
    export(*main())
