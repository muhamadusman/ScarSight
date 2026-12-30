"""Region classifiers and the decision for the whole photo."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TOP = 10       # regions that vote in the image score
ACCEPT = 0.5   # region probability above which a region is drawn as a laser mark


class RegionClassifier:
    """svm: support vector machine with an RBF kernel, as in the paper. forest: random forest.

    Regions inherit the label of their photo, and every photo has the same total weight.
    """

    def __init__(self, kind="svm", jobs=-1):
        self.kind, self.jobs = kind, jobs

    def fit(self, feats, y):
        n = np.array([len(f) for f in feats])
        X, target = np.vstack(feats), np.repeat(y, n)
        weight = np.repeat(1 / np.maximum(n, 1), n)
        weight = weight / weight.mean()
        if self.kind == "svm":
            self.model = make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", class_weight="balanced"))
            self.model.fit(X, target, svc__sample_weight=weight)
        else:
            self.model = RandomForestClassifier(300, min_samples_leaf=10, class_weight="balanced",
                                                n_jobs=self.jobs, random_state=0)
            self.model.fit(X, target, sample_weight=weight)
        return self

    def proba(self, X):
        """Value in [0, 1] per region. For the SVM, 0.5 is its decision boundary."""
        if len(X) == 0:
            return np.zeros(0)
        if self.kind == "svm":
            return 1 / (1 + np.exp(-2 * self.model.decision_function(X)))
        return self.model.predict_proba(X)[:, 1]

    def score(self, feats):
        """Photo score: the ten highest region values, summed and divided by ten."""
        n = np.array([len(f) for f in feats])
        p = self.proba(np.vstack(feats))
        return np.array([np.sort(q)[::-1][:TOP].sum() / TOP for q in np.split(p, np.cumsum(n)[:-1])])
