"""Verdict rules for PromiseCheck: turns sentence-level predictions into claim statuses and product verdicts.

All wording describes what customer reviews say ("supported by reviews", "disputed by reviews"),
never claiming objective truth about a product.
"""

import pandas as pd


# Simple, transparent thresholds for claim-level status
MIN_RELEVANT_SENTENCES = 5   # Fewer than 5 matched sentences -> "Not enough evidence"
MIN_DECIDED_SENTENCES = 3    # Fewer than 3 supports/contradicts sentences -> "Not enough evidence"
SUPPORTED_THRESHOLD = 0.65   # >= 65% of decided sentences support the claim -> "Supported by reviews"
DISPUTED_THRESHOLD = 0.40    # >= 40% of decided sentences dispute the claim -> "Disputed by reviews"
                             # (Lower than 0.65 because Amazon reviews skew heavily positive: 65.6% 5-star vs 15.4% 1-2 star)


def classify_claim_status(
    total_matches,
    supports_count,
    contradicts_count,
    min_relevant=MIN_RELEVANT_SENTENCES,
    min_decided=MIN_DECIDED_SENTENCES,
):
    """Assign a plain-English claim status using documented thresholds."""
    decided = supports_count + contradicts_count

    if total_matches < min_relevant or decided < min_decided:
        return "Not enough evidence"

    support_share = supports_count / decided
    contradict_share = contradicts_count / decided

    if support_share >= SUPPORTED_THRESHOLD:
        return "Supported by reviews"
    if contradict_share >= DISPUTED_THRESHOLD:
        return "Disputed by reviews"
    return "Mixed"


def pick_example_sentences(group_df, target_label, max_examples=2):
    """Return up to max_examples unique review sentences for a given predicted label."""
    sub = group_df[group_df["pred_label"] == target_label].copy()
    if sub.empty:
        return []

    prob_col = f"prob_{target_label}"
    if prob_col in sub.columns:
        sub = sub.sort_values([prob_col, "cosine_sim"], ascending=[False, False])
    elif target_label == "contradicts":
        sub = sub.sort_values(["rating", "cosine_sim"], ascending=[True, False])
    else:
        sub = sub.sort_values(["rating", "cosine_sim"], ascending=[False, False])

    seen = set()
    examples = []
    for _, row in sub.iterrows():
        text = str(row["review_sentence"]).strip()
        if text not in seen:
            seen.add(text)
            examples.append({
                "sentence": text,
                "rating": int(round(float(row["rating"]))),
                "verified_purchase": bool(row["verified_purchase"]),
                "cosine_sim": round(float(row["cosine_sim"]), 2),
            })
        if len(examples) >= max_examples:
            break
    return examples


def compute_claim_table(
    scored_df,
    min_relevant=MIN_RELEVANT_SENTENCES,
    min_decided=MIN_DECIDED_SENTENCES,
):
    """Aggregate sentence-level stance predictions into one row per claim."""
    rows = []
    group_cols = ["claim_id", "parent_asin", "category", "product_title", "claim"]

    for keys, group in scored_df.groupby(group_cols, sort=False):
        claim_id, parent_asin, category, product_title, claim = keys
        total_matches = len(group)
        supports_count = int((group["pred_label"] == "supports").sum())
        contradicts_count = int((group["pred_label"] == "contradicts").sum())
        unrelated_count = int((group["pred_label"] == "unrelated").sum())
        decided = supports_count + contradicts_count

        support_share = (supports_count / decided) if decided > 0 else 0.0
        contradict_share = (contradicts_count / decided) if decided > 0 else 0.0
        status = classify_claim_status(
            total_matches,
            supports_count,
            contradicts_count,
            min_relevant=min_relevant,
            min_decided=min_decided,
        )

        rows.append({
            "claim_id": claim_id,
            "parent_asin": parent_asin,
            "category": category,
            "product_title": product_title,
            "claim": claim,
            "status": status,
            "total_matches": total_matches,
            "supports_count": supports_count,
            "contradicts_count": contradicts_count,
            "unrelated_count": unrelated_count,
            "decided_count": decided,
            "support_share": round(support_share, 3),
            "contradict_share": round(contradict_share, 3),
            "avg_rating": round(float(group["rating"].mean()), 2),
            "dispute_examples": pick_example_sentences(group, "contradicts", max_examples=2),
            "support_examples": pick_example_sentences(group, "supports", max_examples=2),
        })

    return pd.DataFrame(rows)


def compute_product_verdict(product_claims_df):
    """Compute a product-level verdict and plain-English reasons from its claim statuses.

    Rules:
    - Not enough evidence: 0 evaluable claims (all claims lack enough relevant sentences).
    - Look elsewhere: >= 50% of evaluable claims are disputed by reviews, OR >= 3 disputed claims.
    - Buy with caution: at least 1 disputed claim, OR mixed claims outnumber supported claims.
    - Buy: otherwise (majority of evaluable claims supported by reviews with zero disputed claims).
    """
    n_total = len(product_claims_df)
    n_supported = int((product_claims_df["status"] == "Supported by reviews").sum())
    n_disputed = int((product_claims_df["status"] == "Disputed by reviews").sum())
    n_mixed = int((product_claims_df["status"] == "Mixed").sum())
    n_insufficient = int((product_claims_df["status"] == "Not enough evidence").sum())
    n_evaluable = n_supported + n_disputed + n_mixed

    disputed_share = (n_disputed / n_evaluable) if n_evaluable > 0 else 0.0

    if n_evaluable == 0:
        verdict = "Not enough evidence"
        reasons = [
            f"None of the {n_total} checked claims had enough matching review sentences "
            f"(minimum {MIN_RELEVANT_SENTENCES} relevant and {MIN_DECIDED_SENTENCES} supporting/contradicting)."
        ]
    elif disputed_share >= 0.50 or n_disputed >= 3:
        verdict = "Look elsewhere"
        reasons = [
            f"{n_disputed} of {n_evaluable} evaluable claims ({disputed_share:.0%}) are disputed by reviews.",
            f"Only {n_supported} claim(s) are clearly supported by reviews ({n_mixed} mixed, {n_insufficient} not enough evidence).",
        ]
    elif n_disputed >= 1 or (n_mixed >= 2 and n_supported < n_mixed):
        verdict = "Buy with caution"
        reasons = [
            f"{n_disputed} of {n_evaluable} evaluable claims ({disputed_share:.0%}) are disputed by reviews.",
            f"Overall breakdown: {n_supported} supported by reviews, {n_mixed} mixed, {n_disputed} disputed, {n_insufficient} not enough evidence.",
        ]
    else:
        verdict = "Buy"
        reasons = [
            f"0 of {n_evaluable} evaluable claims are disputed by reviews.",
            f"{n_supported} claim(s) are supported by reviews ({n_mixed} mixed, {n_insufficient} not enough evidence).",
        ]

    # Add up to 2 short plain-English highlights for disputed claims
    disputed_rows = product_claims_df[product_claims_df["status"] == "Disputed by reviews"]
    disputed_rows = disputed_rows.sort_values(["contradicts_count", "contradict_share"], ascending=[False, False])
    for _, row in disputed_rows.iterrows():
        short_claim = row["claim"][:95] + ("..." if len(row["claim"]) > 95 else "")
        reasons.append(
            f"Disputed claim ({row['contradicts_count']} contradicting vs {row['supports_count']} supporting): \"{short_claim}\""
        )

    return {
        "verdict": verdict,
        "n_total": n_total,
        "n_evaluable": n_evaluable,
        "n_supported": n_supported,
        "n_disputed": n_disputed,
        "n_mixed": n_mixed,
        "n_insufficient": n_insufficient,
        "disputed_share": round(disputed_share, 3),
        "reasons": reasons,
    }


def build_seller_disputes(claim_table_df, category=None):
    """Rank disputed claims across products by how many review sentences dispute them."""
    df = claim_table_df[claim_table_df["status"] == "Disputed by reviews"].copy()
    if category and category != "All Categories":
        df = df[df["category"] == category].copy()

    df = df.sort_values(["contradicts_count", "contradict_share"], ascending=[False, False])
    return df.reset_index(drop=True)
