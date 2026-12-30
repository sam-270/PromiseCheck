"""
Phase 1: Build a small, balanced sample from Amazon Reviews 2023.

This script downloads the raw metadata and review files for three categories
(All_Beauty, Appliances, Musical_Instruments), filters for products that have
useful product claims and enough reviews, and saves two small CSV files:
  - data/sample/products.csv
  - data/sample/reviews.csv

Fixed random seed: 42
"""

import gzip
import json
import os
import random

import pandas as pd
import requests
from tqdm import tqdm


# Categories requested in the project plan
CATEGORIES = ["All_Beauty", "Appliances", "Musical_Instruments"]

# Sampling settings
RANDOM_SEED = 42
TARGET_PRODUCTS_PER_CATEGORY = 50
MIN_REVIEWS_STRICT = 100
MIN_REVIEWS_RELAXED = 50
MAX_REVIEWS_PER_PRODUCT = 300

# URL templates from Amazon Reviews 2023 (McAuley Lab)
REVIEW_URL_TEMPLATE = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
    "review_categories/{category}.jsonl.gz"
)
META_URL_TEMPLATE = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
    "meta_categories/meta_{category}.jsonl.gz"
)

# Folder paths relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw_downloads")
SAMPLE_DIR = os.path.join(BASE_DIR, "data", "sample")


def download_file(url, local_path):
    """Download a .jsonl.gz file in chunks if it is not already saved locally."""
    # Skip downloading if the file already exists and is not empty
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        size_mb = os.path.getsize(local_path) / (1024 * 1024)
        print(f"  [Skip] Already downloaded: {os.path.basename(local_path)} ({size_mb:.1f} MB)")
        return

    print(f"  [Download] {url}")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total_bytes = int(response.headers.get("content-length", 0))
    temp_path = local_path + ".part"

    # Write in 1 MB chunks so memory usage stays very small
    with open(temp_path, "wb") as f_out:
        with tqdm(total=total_bytes, unit="B", unit_scale=True, desc=os.path.basename(local_path)) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f_out.write(chunk)
                    bar.update(len(chunk))

    os.replace(temp_path, local_path)


def clean_text_list(value):
    """Convert a metadata list field into a clean list of non-empty strings."""
    if not isinstance(value, list):
        return []
    cleaned = []
    for item in value:
        if isinstance(item, str):
            text = item.strip()
            if text:
                cleaned.append(text)
    return cleaned


def is_usable_product(record):
    """
    Check if a product has a title and enough claim text:
    at least 3 feature bullets OR a usable description (40+ characters).
    """
    title = str(record.get("title") or "").strip()
    if not title:
        return False

    features = clean_text_list(record.get("features"))
    description = clean_text_list(record.get("description"))
    joined_desc = " ".join(description)

    has_enough_features = len(features) >= 3
    has_usable_description = len(joined_desc) >= 40
    return has_enough_features or has_usable_description


def load_candidate_products(meta_path, category):
    """Read the metadata file line by line and keep usable products by parent_asin."""
    candidates = {}

    with gzip.open(meta_path, "rt", encoding="utf-8") as f_in:
        for line in f_in:
            if not line.strip():
                continue
            record = json.loads(line)
            asin = str(record.get("parent_asin") or "").strip()
            if not asin:
                continue

            if not is_usable_product(record):
                continue

            features = clean_text_list(record.get("features"))
            description = clean_text_list(record.get("description"))

            candidates[asin] = {
                "parent_asin": asin,
                "category": category,
                "title": str(record.get("title") or "").strip(),
                "features": json.dumps(features, ensure_ascii=False),
                "description": json.dumps(description, ensure_ascii=False),
                "feature_count": len(features),
                "average_rating": record.get("average_rating"),
            }

    print(f"  [Meta] {len(candidates):,} usable candidate products found in {category}")
    return candidates


def count_reviews_for_candidates(review_path, candidate_asins):
    """Stream the review file line by line and count non-empty reviews per candidate product."""
    counts = {}

    with gzip.open(review_path, "rt", encoding="utf-8") as f_in:
        for line in f_in:
            if not line.strip():
                continue
            record = json.loads(line)
            asin = str(record.get("parent_asin") or "").strip()

            # Ignore reviews for products that failed metadata filtering
            if asin not in candidate_asins:
                continue

            text = str(record.get("text") or "").strip()
            if not text:
                continue

            counts[asin] = counts.get(asin, 0) + 1

    return counts


def choose_products(candidates, review_counts, category):
    """
    Pick up to 50 products with >= 100 reviews.
    If fewer than 50 products qualify, lower the cutoff to 50 reviews.
    """
    eligible_100 = sorted([asin for asin in candidates if review_counts.get(asin, 0) >= MIN_REVIEWS_STRICT])
    used_threshold = MIN_REVIEWS_STRICT

    if len(eligible_100) >= TARGET_PRODUCTS_PER_CATEGORY:
        pool = eligible_100
    else:
        eligible_50 = sorted([asin for asin in candidates if review_counts.get(asin, 0) >= MIN_REVIEWS_RELAXED])
        pool = eligible_50
        used_threshold = MIN_REVIEWS_RELAXED
        print(
            f"  [Notice] Only {len(eligible_100)} products had >= {MIN_REVIEWS_STRICT} reviews "
            f"in {category}. Lowered threshold to {MIN_REVIEWS_RELAXED} ({len(pool)} eligible)."
        )

    rng = random.Random(RANDOM_SEED)
    if len(pool) > TARGET_PRODUCTS_PER_CATEGORY:
        chosen_asins = sorted(rng.sample(pool, TARGET_PRODUCTS_PER_CATEGORY))
    else:
        chosen_asins = pool

    if len(chosen_asins) < TARGET_PRODUCTS_PER_CATEGORY:
        print(
            f"  [Warning] {category} only has {len(chosen_asins)} usable products "
            f"(target: {TARGET_PRODUCTS_PER_CATEGORY})."
        )

    print(f"  [Selected] {len(chosen_asins)} products from {category} (min reviews cutoff: {used_threshold})")
    return set(chosen_asins)


def collect_top_reviews(review_path, chosen_asins, category):
    """
    Stream reviews once more for chosen products only and keep up to 300 longest
    non-empty reviews per product.
    """
    reviews_by_asin = {asin: [] for asin in chosen_asins}

    with gzip.open(review_path, "rt", encoding="utf-8") as f_in:
        for line in f_in:
            if not line.strip():
                continue
            record = json.loads(line)
            asin = str(record.get("parent_asin") or "").strip()

            if asin not in reviews_by_asin:
                continue

            text = str(record.get("text") or "").strip()
            if not text:
                continue

            votes = record.get("helpful_vote")
            if votes is None:
                votes = record.get("helpful_votes")

            reviews_by_asin[asin].append({
                "parent_asin": asin,
                "category": category,
                "rating": record.get("rating"),
                "title": str(record.get("title") or "").strip(),
                "text": text,
                "verified_purchase": bool(record.get("verified_purchase", False)),
                "helpful_vote": int(votes or 0),
                "_text_len": len(text),
            })

            # Periodically trim very large buffers so memory stays low
            if len(reviews_by_asin[asin]) > MAX_REVIEWS_PER_PRODUCT * 4:
                reviews_by_asin[asin].sort(key=lambda r: r["_text_len"], reverse=True)
                reviews_by_asin[asin] = reviews_by_asin[asin][:MAX_REVIEWS_PER_PRODUCT]

    kept_reviews = []
    for asin in sorted(reviews_by_asin.keys()):
        items = reviews_by_asin[asin]
        items.sort(key=lambda r: r["_text_len"], reverse=True)
        for row in items[:MAX_REVIEWS_PER_PRODUCT]:
            row.pop("_text_len", None)
            kept_reviews.append(row)

    print(f"  [Reviews] Collected {len(kept_reviews):,} reviews across {len(chosen_asins)} products in {category}")
    return kept_reviews


def main():
    """Run the full Phase 1 download and sampling pipeline."""
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    all_products = []
    all_reviews = []
    shortfall_categories = []

    for category in CATEGORIES:
        print(f"\n=== Processing category: {category} ===")
        meta_url = META_URL_TEMPLATE.format(category=category)
        review_url = REVIEW_URL_TEMPLATE.format(category=category)

        meta_path = os.path.join(RAW_DIR, f"meta_{category}.jsonl.gz")
        review_path = os.path.join(RAW_DIR, f"{category}.jsonl.gz")

        # Step 1: Download metadata and reviews if missing
        download_file(meta_url, meta_path)
        download_file(review_url, review_path)

        # Step 2: Filter candidate products from metadata
        candidates = load_candidate_products(meta_path, category)

        # Step 3: Count reviews per candidate product
        review_counts = count_reviews_for_candidates(review_path, set(candidates.keys()))

        # Step 4: Choose up to 50 products (seed 42)
        chosen_asins = choose_products(candidates, review_counts, category)
        if len(chosen_asins) < TARGET_PRODUCTS_PER_CATEGORY:
            shortfall_categories.append((category, len(chosen_asins)))

        for asin in sorted(chosen_asins):
            prod = candidates[asin].copy()
            prod["total_reviews_available"] = review_counts.get(asin, 0)
            all_products.append(prod)

        # Step 5: Keep up to 300 longest non-empty reviews per product
        cat_reviews = collect_top_reviews(review_path, chosen_asins, category)
        all_reviews.extend(cat_reviews)

    # Step 6: Save final sampled CSV files
    products_df = pd.DataFrame(all_products)
    reviews_df = pd.DataFrame(all_reviews)

    products_csv = os.path.join(SAMPLE_DIR, "products.csv")
    reviews_csv = os.path.join(SAMPLE_DIR, "reviews.csv")

    products_df.to_csv(products_csv, index=False)
    reviews_df.to_csv(reviews_csv, index=False)

    # Step 7: Print clean summary report
    print("\n" + "=" * 50)
    print("PHASE 1 SUMMARY REPORT")
    print("=" * 50)
    for category in CATEGORIES:
        p_cnt = len(products_df[products_df["category"] == category]) if not products_df.empty else 0
        r_cnt = len(reviews_df[reviews_df["category"] == category]) if not reviews_df.empty else 0
        print(f"  {category:22s} -> {p_cnt:3d} products | {r_cnt:6,d} reviews")

    prod_mb = os.path.getsize(products_csv) / (1024 * 1024)
    rev_mb = os.path.getsize(reviews_csv) / (1024 * 1024)
    print(f"\nTotal sampled products: {len(products_df):,}")
    print(f"Total sampled reviews : {len(reviews_df):,}")
    print(f"products.csv size     : {prod_mb:.2f} MB")
    print(f"reviews.csv size      : {rev_mb:.2f} MB")
    print(f"Total sample size     : {prod_mb + rev_mb:.2f} MB")

    if shortfall_categories:
        print("\nCategories with fewer than 50 usable products:")
        for cat, cnt in shortfall_categories:
            print(f"  - {cat}: {cnt} products")
    else:
        print("\nAll 3 categories met the 50-product target cleanly.")


if __name__ == "__main__":
    main()
