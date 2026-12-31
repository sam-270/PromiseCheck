# PromiseCheck — Do Reviews Back Up Product Promises?

**Live App:** https://promisecheck.streamlit.app/

PromiseCheck compares the promises written on Amazon product pages (the bullet points) against what real customer reviews actually say.

Instead of only reading a single star rating, PromiseCheck checks **each promise one by one** and labels it as:
- **Supported by reviews** (customers mostly agree)
- **Disputed by reviews** (many customers disagree)
- **Mixed** (reviews go both ways)
- **Not enough evidence** (too few reviews mention that promise)

> **Important note:** PromiseCheck only summarizes what customer reviews say. It never claims to know the absolute truth about a product.

---

## The Problem

Online shoppers often trust bullet-point promises like *"8 hour charge"* or *"reduces noise and interference"*, even when many reviews complain about those exact things. Sellers also have a hard time seeing which specific promises cause the most complaints across dozens of reviews.

- **Buyers** get a simple breakdown before buying (`Good to Buy`, `Buy with Caution`, or `Look Elsewhere`) with real customer quotes.
- **Sellers** get a ranked list of the most-complained-about promises so they can fix misleading wording or product issues.

---

## Data Source and Sampling

- **Dataset:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UCSD: `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/`)
- **Categories (3):** `All_Beauty`, `Appliances`, `Musical_Instruments`
- **Sampling (`src/make_sample.py`, fixed random seed `42`):**
  - Picked **50 products per category** that had at least 100 reviews and usable bullet points/descriptions (**150 products total**).
  - Kept up to **300 longest non-empty reviews per product** (**29,757 reviews total**: `8,969` Beauty, `10,563` Appliances, `10,225` Musical Instruments).
  - Notable pattern from EDA: **65.61%** of reviews are 5-star vs **15.38%** 1–2 star, and **93.23%** are verified purchases.
- **Storage:** Raw `.jsonl.gz` downloads stay in `data/raw_downloads/` and are excluded by `.gitignore`. All processed files in `data/sample/` total **14.59 MB** (entire repo payload is **15.52 MB**).

---

## Project Structure

```text
Project5 - PromiseCheck/
├── app/
│   └── app.py                        # Clean 3-tab Streamlit app (Buyer, Seller, Live Check)
├── data/sample/                      # Small processed CSVs (14.59 MB total)
│   ├── products.csv                  # 150 sampled products
│   ├── reviews.csv                   # 29,757 sampled reviews
│   ├── claims.csv                    # 755 cleaned claims across 149 products
│   ├── claim_review_matches.csv      # 6,773 matched claim-review pairs (cosine_sim >= 0.35)
│   └── claim_review_scored.csv       # All 6,773 pairs scored for the app
├── labels/
│   ├── labeling_sheet.csv            # 300 hand-labeled claim-review pairs
│   ├── labeling_metadata.csv         # Ratings & similarity bands for evaluation
│   └── labeled_with_features.csv     # Labeled pairs with NLI & sentiment scores
├── models/
│   ├── stance_logreg.pkl             # Phase 4B model (BART NLI + Rating + Sentiment)
│   └── stance_fast_logreg.pkl        # Fast CPU app model (Rating + DistilBERT Sentiment)
├── notebooks/
│   ├── 01_eda.ipynb                  # Data exploration & quality checks
│   ├── 02_claims_and_matching.ipynb  # Claim extraction & sentence matching
│   └── 03_stance_model.ipynb         # Labeling, BART-MNLI baseline, LogReg & error analysis
├── reports/
│   └── slides_outline.md             # 6-slide presentation outline
├── src/
│   ├── make_sample.py                # Downloads & builds the 150-product sample
│   ├── score_all_matches.py          # Scores all 6,773 pairs fast on CPU
│   ├── verdict_engine.py             # Simple claim & product verdict rules
│   └── live_checker.py               # Live checker for user-pasted claims & reviews
├── requirements.txt
└── README.md
```

---

## How to Run From a Clean Setup

### 1. Install dependencies
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the data & notebook pipeline (in order)
*(Note: The small sample CSVs and scored file are already included, so you can skip straight to Step 3 if you only want to launch the app.)*

```powershell
# Phase 1: Download & build the 150-product sample (seed=42)
python src/make_sample.py

# Phase 2–4: Run the notebooks in order
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_claims_and_matching.ipynb
jupyter notebook notebooks/03_stance_model.ipynb

# Phase 5: Score all 6,773 pairs for the Streamlit app
python src/score_all_matches.py
```

### 3. Launch the Streamlit demo
```powershell
streamlit run app/app.py
```

The app has **3 tabs**:
1. **🔍 Check a Product** — Pick a category, optional verdict filter, and product to see the big verdict card, green/red/gray agreement bars for each promise, and real customer quotes.
2. **🚩 Top Complaints (Sellers)** — Disputed promises ranked from most to fewest disagreeing review sentences, with sample customer quotes.
3. **⚡ Check Your Own (Live)** — Paste any product promises and reviews (optional `rating | review` format, or plain text), or pick one of **4 ready-made examples** to test live with the local AI models.

---

## Key Results

### Claim & Sentence Matching (`02_claims_and_matching.ipynb`)
- **755 cleaned claims** extracted from **149 / 150 products** (`1` product had only 2-word tags and was skipped).
- **84,582 clean review sentences** embedded with `all-MiniLM-L6-v2`.
- **6,773 matched claim–review pairs** kept with `cosine_sim >= 0.35`, covering **725 claims** (`677` with at least 5 matched sentences).

### Stance Model Comparison (`300` Hand-Labeled Pairs: `113` supports, `100` contradicts, `87` unrelated)

Evaluated on the exact same stratified **225 train / 75 test** split (`seed=42`):

| Model | Test Accuracy | `supports` F1 | `contradicts` F1 | `unrelated` F1 | Mean Cross-Category Acc |
|---|---:|---:|---:|---:|---:|
| Zero-Shot `facebook/bart-large-mnli` | **40.00%** | `0.1290` | `0.4737` | `0.4691` | **42.33%** |
| LogReg: BART NLI + Rating + Sentiment | **58.67%** | `0.7097` | `0.6909` | `0.1818` | **61.33%** |
| LogReg: Rating + DistilBERT Sentiment *(App model)* | **61.33%** | `0.7188` | `0.7018` | `0.2069` | **62.00%** |

**Cross-category accuracy (Train on 2 categories, Test on the 3rd, `100` rows each):**

| Held-Out Category | Zero-Shot BART | NLI + Rating + Sentiment | Rating + Sentiment *(App)* |
|---|---:|---:|---:|
| `All_Beauty` | `43.00%` | `60.00%` | `65.00%` |
| `Appliances` | `37.00%` | `53.00%` | `56.00%` |
| `Musical_Instruments` | `47.00%` | `71.00%` | `65.00%` |
| **Mean** | **`42.33%`** | **`61.33%`** | **`62.00%`** |

**Why the Streamlit app uses `Rating + DistilBERT Sentiment`:**
On a laptop CPU (no GPU), `facebook/bart-large-mnli` took `145.59s` for just `96` rows (projected `~171 min` for all `6,773` pairs). Running an ablation showed `Rating + DistilBERT Sentiment` matched/beat `NLI + Rating + Sentiment` (`61.33%` vs `58.67%` test accuracy; `62.00%` vs `61.33%` cross-category mean) while scoring all `5,405` unique review sentences in about 3 minutes (`195.2s`).

### Why 3-Class Accuracy Plateaus at ~62% (Diagnostic Check)
- **Swapping models does not break the ceiling on 300 rows:** Tested `RandomForest` (`62.33%`), `GradientBoosting` (`63.00%`), `SVM` (`61.67%–62.00%`), `TF-IDF + numeric` (`61.67%`), and word-overlap features (`61.00%`) using 5-fold cross-validation across all `300` rows — all plateaued around `60%–63%` (current app model: **`62.33%`**).
- **Binary agree-vs-disagree is already strong:** Removing `unrelated` (`213` rows), the exact same `Rating + DistilBERT Sentiment` model reaches **`85.19%` test accuracy (`86.39%` 5-fold CV)**.
- **Even high cosine similarity does not filter `unrelated` sentences:** Mean `cosine_sim` is virtually identical across all three classes (`contradicts: 0.535`, `unrelated: 0.537`, `supports: 0.539`), and even above `0.65` similarity, `31.2%` of pairs are still `unrelated` — because sharing product words (*"hair cutting cape"*) does not confirm a specific claim (*"water-repellent"*).

### Verdict Breakdown Across All `149` Products (`725` Matched Claims)
- **Claim status rules:**
  - Fewer than `5` matched sentences or fewer than `3` agreeing/disagreeing → **Not enough evidence** (`48` claims)
  - `>= 65%` agree → **Supported by reviews** (`557` claims)
  - `>= 40%` disagree → **Disputed by reviews** (`108` claims) *(set lower than 65% because Amazon reviews skew heavily 5-star)*
  - Otherwise → **Mixed** (`12` claims)
- **Product verdicts:**
  - **Buy:** `90` (`All_Beauty: 31`, `Appliances: 26`, `Musical_Instruments: 33`)
  - **Buy with caution:** `35` (`All_Beauty: 11`, `Appliances: 12`, `Musical_Instruments: 12`)
  - **Look elsewhere:** `21` (`All_Beauty: 4`, `Appliances: 12`, `Musical_Instruments: 5`)
  - **Not enough evidence:** `3` (`All_Beauty: 3`, `Appliances: 0`, `Musical_Instruments: 0`)

### Real Examples Found by PromiseCheck
- **Top Seller Complaint #1 — `9VAC AC-AC Adapter Charger for Digitech RP100...` (`Musical_Instruments`):**
  - Claim: *"Brand-new Input Volt Range: 110V-240V; Output: 9V, 1A"* (`9` disagree vs `0` agree)
  - `1★` review: *"The output is supposed to be 9VAC per the description and pictures."*
- **Example `Look elsewhere` product — `Philips Norelco 7110 Cordless Rechargeable Shaver` (`B000FEGUIM`, `All_Beauty`):**
  - `3 of 6` claims disputed by reviews (`50%`), including *"8 hour charge/25 minute shave time"* (`7` disagree vs `1` agree).

---

## Limitations

1. **Reviews are opinions, not objective truth.** Customer reviews reflect personal expectations and experiences, so PromiseCheck only reports whether reviews support or dispute a claim.
2. **Fake or biased reviews are possible.** Even though `93.23%` of sampled reviews are verified purchases, incentivized, fake, or unusually angry/happy reviews can still skew results.
3. **Small hand-labeled set.** The stance models were trained and tested on `300` hand-labeled claim–review pairs (`225` train / `75` test). A larger labeled dataset would improve accuracy, especially on `unrelated` sentences.
4. **Sample is limited to 3 categories.** Results cover `150` products across `All_Beauty`, `Appliances`, and `Musical_Instruments`, not all Amazon categories.
5. **Simple claim extraction.** Claims come directly from listing bullet points and short description sentences, so vague marketing wording or multi-part bullets are not split into separate atomic facts.
6. **Practical demo trade-offs.** The `unrelated` class is still weak (`0.21` F1) because extreme star ratings pull off-topic sentences into `supports` or `contradicts`. The live tab uses copy-paste input rather than live Amazon URL scraping because e-commerce sites block automated bots.
