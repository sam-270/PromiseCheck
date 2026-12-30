"""Live checker helper for PromiseCheck.

Lets users paste their own product promises (claims) and customer reviews,
matches each promise to the closest review sentences, predicts whether each
sentence agrees / disagrees / is unrelated, and returns the exact same table
format used by the pre-scored dataset.
"""

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "stance_fast_logreg.pkl"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
SENTIMENT_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


def split_into_sentences(text):
    """Break a review paragraph into clean sentences (simple rule-based splitter)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", str(text).strip())
    sentences = []
    for p in parts:
        cleaned = re.sub(r"\s+", " ", p).strip()
        if len(cleaned.split()) >= 4:
            sentences.append(cleaned)
    return sentences


def parse_reviews_text(raw_text):
    """Parse pasted reviews.

    Supports two easy formats (one review per line):
      - With star rating:   "1 | The battery dies in 5 minutes."
      - Without rating:     "The battery dies in 5 minutes."  (rating estimated from mood)
    """
    records = []
    for idx, line in enumerate(str(raw_text).splitlines(), start=1):
        line = line.strip()
        if not line:
            continue

        rating = None
        body = line

        # Check optional "rating | review" format (e.g. "2 | Broke after a week")
        match = re.match(r"^([1-5](?:\.\d+)?)\s*\|\s*(.+)$", line)
        if match:
            rating = float(match.group(1))
            body = match.group(2).strip()

        for sent in split_into_sentences(body):
            records.append({
                "review_idx": idx,
                "review_sentence": sent,
                "rating": rating,
                "verified_purchase": True,
            })
    return records


def parse_claims_text(raw_text):
    """Parse pasted product promises (one per line)."""
    claims = []
    for line in str(raw_text).splitlines():
        cleaned = line.strip().lstrip("-•*✔✓ ").strip()
        if len(cleaned.split()) >= 3:
            claims.append(cleaned)
    return claims


def load_live_models():
    """Load the sentence matcher, mood model, and saved classifier once."""
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    tok = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_NAME)
    sent_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_NAME)
    sent_model.eval()
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    return embedder, tok, sent_model, bundle


def score_sentiment_batch(sentences, tokenizer, model):
    """Return positive mood probability (0 to 1) for each sentence."""
    id2label = {int(k): v.upper() for k, v in model.config.id2label.items()}
    pos_idx = [idx for idx, name in id2label.items() if "POS" in name][0]

    with torch.no_grad():
        inputs = tokenizer(
            list(sentences),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=160,
        )
        probs = torch.softmax(model(**inputs).logits, dim=-1).cpu().numpy()[:, pos_idx]
    return probs


def run_live_check(claims_text, reviews_text, models, sim_threshold=0.30, product_title="Custom Product"):
    """Match pasted claims to pasted review sentences and score them live."""
    claims = parse_claims_text(claims_text)
    review_records = parse_reviews_text(reviews_text)

    if not claims or not review_records:
        return pd.DataFrame(), "Please enter at least one promise (3+ words) and one review sentence (4+ words)."

    embedder, tok, sent_model, bundle = models
    clf_pipe = bundle["pipeline"]
    classes = list(clf_pipe.named_steps["clf"].classes_)

    sentences = [r["review_sentence"] for r in review_records]

    # Step 1: Embed claims and review sentences, then compute cosine similarity
    claim_embs = embedder.encode(claims, normalize_embeddings=True, show_progress_bar=False)
    sent_embs = embedder.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
    sim_matrix = np.matmul(claim_embs, sent_embs.T)

    # Step 2: Score sentiment mood (0 to 1) once per sentence
    sent_probs = score_sentiment_batch(sentences, tok, sent_model)

    # Step 3: Match each claim to review sentences above sim_threshold (top 10 max)
    rows = []
    for c_idx, claim in enumerate(claims):
        sims = sim_matrix[c_idx]
        top_indices = np.argsort(-sims)[:10]
        for s_idx in top_indices:
            sim_val = float(sims[s_idx])
            if sim_val < sim_threshold:
                continue
            rec = review_records[s_idx]
            mood = float(sent_probs[s_idx])

            # If the user skipped the star rating, estimate a 1-5 rating from the review mood
            rating_val = rec["rating"]
            rating_estimated = False
            if rating_val is None:
                rating_val = round(1.0 + 4.0 * mood, 1)
                rating_estimated = True

            rows.append({
                "claim_id": f"LIVE_{c_idx + 1}",
                "parent_asin": "LIVE",
                "category": "Live Check",
                "product_title": product_title,
                "claim": claim,
                "review_sentence": rec["review_sentence"],
                "rating": rating_val,
                "rating_estimated": rating_estimated,
                "verified_purchase": rec["verified_purchase"],
                "cosine_sim": round(sim_val, 3),
                "sentiment_pos": round(mood, 4),
            })

    if not rows:
        return (
            pd.DataFrame(),
            "None of the review sentences were similar enough to the promises. "
            "Try lowering the similarity slider or pasting reviews that mention those features.",
        )

    scored_df = pd.DataFrame(rows)
    X = scored_df[["rating", "sentiment_pos"]]
    preds = clf_pipe.predict(X)
    probs = clf_pipe.predict_proba(X)

    scored_df["pred_label"] = preds
    for idx, label in enumerate(classes):
        scored_df[f"prob_{label}"] = np.round(probs[:, idx], 4)

    return scored_df, None
