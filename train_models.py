"""
Train and test the two text models used by WEgotyourBack.

1. Scam Shield  - is a job posting fraudulent? (labeled data: 17,880 ads, 866 fake)
2. Job type     - which job function is this posting (Marketing, IT, Health Care...)?

Both models only use the TEXT of the posting, because that is all a student has
when they paste a job ad into the app.

Run:  python train_models.py
Outputs: models/scam_model.joblib, models/function_model.joblib, reports/metrics.json
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "fake_job_postings.csv.gz"  # compressed so it fits GitHub uploads; pandas reads it directly
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
SEED = 42


def clean(text: str) -> str:
    text = str(text) if isinstance(text, str) else ""
    text = re.sub(r"#(URL|EMAIL|PHONE)_[0-9a-f]+#", r" \1 ", text)  # dataset hides links/emails like #URL_abc#
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def posting_text(df: pd.DataFrame) -> pd.Series:
    cols = ["title", "company_profile", "description", "requirements", "benefits"]
    return df[cols].fillna("").agg(" ".join, axis=1).map(clean)


def main():
    df = pd.read_csv(DATA)
    df["text"] = posting_text(df)

    # --- Correction 1: remove duplicate postings -------------------------------
    # Scammers post the same ad many times. If a copy lands in training and another
    # copy in testing, the test score is inflated. Keep one copy of each ad.
    before = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    dupes_removed = before - len(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["fraudulent"], test_size=0.2, stratify=df["fraudulent"], random_state=SEED
    )

    # --- Baseline: a simple keyword rule, so we know the model adds value ---------
    rule_words = re.compile(r"\b(work from home|data entry|no experience|earn \$|weekly pay|cash|apply now)\b")
    rule_pred = X_test.str.contains(rule_words).astype(int)

    # --- Scam model ------------------------------------------------------------
    scam = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=8, class_weight="balanced", max_iter=3000)),
    ])
    scam.fit(X_train, y_train)
    proba = scam.predict_proba(X_test)[:, 1]

    # Choose the flag threshold on TRAINING data (cross-validated) so the test set stays untouched.
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(scam, X_train, y_train, cv=4, method="predict_proba")[:, 1]
    grid = np.linspace(0.1, 0.9, 81)
    f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in grid]
    threshold = float(grid[int(np.argmax(f1s))])
    pred = (proba >= threshold).astype(int)

    cm = confusion_matrix(y_test, pred)
    scam_metrics = {
        "rows_after_dedup": int(len(df)),
        "duplicates_removed": int(dupes_removed),
        "test_rows": int(len(y_test)),
        "test_fake": int(y_test.sum()),
        "threshold": round(threshold, 2),
        "precision": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
        "pr_auc": round(average_precision_score(y_test, proba), 3),
        "pr_auc_random_guess": round(float(y_test.mean()), 3),
        "confusion_matrix": {"real_ok": int(cm[0, 0]), "real_flagged": int(cm[0, 1]),
                             "fake_missed": int(cm[1, 0]), "fake_caught": int(cm[1, 1])},
        "baseline_keyword_rule": {
            "precision": round(precision_score(y_test, rule_pred, zero_division=0), 3),
            "recall": round(recall_score(y_test, rule_pred), 3),
            "f1": round(f1_score(y_test, rule_pred), 3),
        },
    }
    # words the model links most to fake / real postings (for explanations)
    vocab = np.array(scam.named_steps["tfidf"].get_feature_names_out())
    coefs = scam.named_steps["clf"].coef_[0]
    order = np.argsort(coefs)
    scam_metrics["top_fake_words"] = vocab[order[-25:]][::-1].tolist()
    scam_metrics["top_real_words"] = vocab[order[:25]].tolist()

    # refit on all data for the app, keep the tuned threshold
    scam.fit(df["text"], df["fraudulent"])
    joblib.dump({"pipeline": scam, "threshold": threshold}, MODELS / "scam_model.joblib")

    # --- Job type model ----------------------------------------------------------
    keep = ["Information Technology", "Sales", "Engineering", "Customer Service", "Marketing",
            "Administrative", "Design", "Health Care Provider", "Education", "Management",
            "Business Development", "Accounting/Auditing", "Human Resources", "Project Management",
            "Finance", "Data Analyst", "Consulting", "Operations", "Supply Chain", "Research", "Production"]
    f = df[df["function"].isin(keep)].copy()
    counts = f["function"].value_counts()
    f = f[f["function"].isin(counts[counts >= 40].index)]
    Xf_tr, Xf_te, yf_tr, yf_te = train_test_split(f["text"], f["function"], test_size=0.2,
                                                  stratify=f["function"], random_state=SEED)
    func = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=10, max_iter=3000)),
    ])
    func.fit(Xf_tr, yf_tr)
    fpred = func.predict(Xf_te)
    rep = classification_report(yf_te, fpred, output_dict=True, zero_division=0)
    func_metrics = {
        "classes": sorted(f["function"].unique().tolist()),
        "train_rows": int(len(Xf_tr)), "test_rows": int(len(Xf_te)),
        "accuracy": round(accuracy_score(yf_te, fpred), 3),
        "majority_class_baseline": round(float((yf_te == yf_tr.value_counts().idxmax()).mean()), 3),
        "per_class_f1": {k: round(v["f1-score"], 3) for k, v in rep.items() if k in f["function"].unique()},
    }
    func.fit(f["text"], f["function"])
    joblib.dump(func, MODELS / "function_model.joblib")

    metrics = {"scam_model": scam_metrics, "job_type_model": func_metrics}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
