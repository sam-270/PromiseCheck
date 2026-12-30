"""Score all 6,773 claim-review pairs for Phase 5 Streamlit demo (fast CPU pipeline).

Why this script uses Rating + DistilBERT Sentiment LogisticRegression instead of BART-large-MNLI:
- On CPU, facebook/bart-large-mnli takes ~60-170 minutes to score 6,773 pairs.
- On the exact same Phase 4B 75-row held-out test set, Rating + Sentiment achieved:
  accuracy 0.6133 (supports F1 0.7188, contradicts F1 0.7018, unrelated F1 0.2069)
  vs NLI + Rating + Sentiment accuracy 0.5867 (supports F1 0.7097, contradicts F1 0.6909, unrelated F1 0.1818).
- Deduplicating unique review sentences makes scoring all 149 products fast (~1-2 minutes on CPU).

Outputs:
- data/sample/claim_review_scored.csv  (all matched pairs with sentiment_pos, pred_label, prob_*)
- models/stance_fast_logreg.pkl        (trained Rating + Sentiment pipeline)
"""

import os
import pickle
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
LABELED_PATH = ROOT_DIR / "labels" / "labeled_with_features.csv"
MATCHES_PATH = ROOT_DIR / "data" / "sample" / "claim_review_matches.csv"
OUT_SCORED_PATH = ROOT_DIR / "data" / "sample" / "claim_review_scored.csv"
OUT_MODEL_PATH = ROOT_DIR / "models" / "stance_fast_logreg.pkl"

LABELS_ORDER = ["supports", "contradicts", "unrelated"]
FEATURE_COLS = ["rating", "sentiment_pos"]
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def compute_sentiment_map(unique_sentences, batch_size=64, max_length=160):
    """Score each unique sentence once and return {sentence: positive_probability}."""
    tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL)
    model.eval()

    id2label = {int(k): v.upper() for k, v in model.config.id2label.items()}
    pos_idx = [idx for idx, name in id2label.items() if "POS" in name][0]

    # Sort by length to cut wasted padding inside each batch
    sorted_sents = sorted(unique_sentences, key=len)
    sent_to_pos = {}

    t0 = time.time()
    total = len(sorted_sents)
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = sorted_sents[start : start + batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[:, pos_idx]
            for s, p in zip(batch, probs):
                sent_to_pos[s] = float(p)
            if (start // batch_size) % 20 == 0 or start + batch_size >= total:
                done = min(start + batch_size, total)
                print(f"  Scored {done}/{total} unique sentences ({time.time() - t0:.1f}s)")

    return sent_to_pos


def train_and_report_fast_model(labeled_df):
    """Train Rating + Sentiment LogReg using the exact Phase 4B split and print metrics."""
    train_df, test_df = train_test_split(
        labeled_df,
        test_size=0.25,
        random_state=42,
        stratify=labeled_df["my_label"],
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(train_df[FEATURE_COLS], train_df["my_label"])

    y_pred = pipe.predict(test_df[FEATURE_COLS])
    acc = accuracy_score(test_df["my_label"], y_pred)
    print(f"\n=== Fast Deployment Model: Rating + Sentiment LogReg (Test Acc: {acc:.4f}) ===")
    print(classification_report(test_df["my_label"], y_pred, labels=LABELS_ORDER, digits=4))

    # Cross-category check for honesty
    print("=== Cross-Category Accuracy (Train 2 -> Test 1) ===")
    accs = []
    for cat in sorted(labeled_df["category"].unique()):
        tr = labeled_df[labeled_df["category"] != cat]
        te = labeled_df[labeled_df["category"] == cat]
        m = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
        m.fit(tr[FEATURE_COLS], tr["my_label"])
        c_acc = accuracy_score(te["my_label"], m.predict(te[FEATURE_COLS]))
        accs.append(c_acc)
        print(f"  Holdout={cat:20s} | Acc={c_acc:.4f}")
    print(f"  Mean Cross-Category Acc={np.mean(accs):.4f}\n")

    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_MODEL_PATH, "wb") as f:
        pickle.dump({"pipeline": pipe, "features": FEATURE_COLS, "labels": LABELS_ORDER}, f)
    print(f"Saved model artifact: {OUT_MODEL_PATH} ({OUT_MODEL_PATH.stat().st_size / 1024:.2f} KB)")

    return pipe


def main():
    labeled_df = pd.read_csv(LABELED_PATH)
    model = train_and_report_fast_model(labeled_df)

    matches_df = pd.read_csv(MATCHES_PATH)
    matches_df["review_sentence"] = matches_df["review_sentence"].astype(str)
    unique_sents = matches_df["review_sentence"].unique().tolist()
    print(f"Loaded {len(matches_df)} matched pairs ({len(unique_sents)} unique review sentences).")

    sent_map = compute_sentiment_map(unique_sents)
    matches_df["sentiment_pos"] = matches_df["review_sentence"].map(sent_map).round(4)

    # Predict stance label and class probabilities
    X = matches_df[FEATURE_COLS]
    classes = list(model.named_steps["clf"].classes_)
    probs = model.predict_proba(X)
    preds = model.predict(X)

    matches_df["pred_label"] = preds
    for idx, label in enumerate(classes):
        matches_df[f"prob_{label}"] = np.round(probs[:, idx], 4)

    matches_df.to_csv(OUT_SCORED_PATH, index=False)
    size_mb = OUT_SCORED_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved scored dataset: {OUT_SCORED_PATH} ({size_mb:.2f} MB)")
    print("\nPredicted label counts across all 6,773 pairs:")
    print(matches_df["pred_label"].value_counts())

    # Quick preview of claim statuses and product verdicts
    from verdict_engine import compute_claim_table, compute_product_verdict

    claim_df = compute_claim_table(matches_df)
    print("\nClaim status distribution (all 725 matched claims):")
    print(claim_df["status"].value_counts())

    verdicts = []
    for asin, grp in claim_df.groupby("parent_asin"):
        v = compute_product_verdict(grp)
        verdicts.append(v["verdict"])
    print("\nProduct verdict distribution (all 149 products with matched claims):")
    print(pd.Series(verdicts).value_counts())


if __name__ == "__main__":
    main()
