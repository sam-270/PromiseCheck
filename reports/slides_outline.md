# PromiseCheck — 6-Slide Presentation Outline

*(Content only — written in plain, everyday English so each slide is easy to present.)*

---

## Slide 1: Problem Statement and Who Benefits

**Title:** PromiseCheck — Do Customer Reviews Back Up Product Promises?

- **The Problem:**
  - Product pages make bold promises in bullet points (*"8 hour charge"*, *"reduces noise and interference"*, *"leak-proof lid"*).
  - A single overall star rating hides which specific promises fail in real use.
  - Reading hundreds of reviews manually takes too much time.
- **Who Benefits:**
  - **Online shoppers (Buyers):** Quickly see which promises customers agree or disagree with before spending money — backed by real review quotes.
  - **Sellers & Brands:** Spot the exact claims causing the most customer pushback so they can fix misleading descriptions or product defects.
- **Important Framing:**
  - PromiseCheck shows *"supported by reviews"* or *"disputed by reviews"* — it never claims to prove absolute truth.

---

## Slide 2: Overall Solution Approach and Data

**Title:** Our Approach & Dataset

- **Idea in One Line:** Match each listing promise to the most relevant review sentences, check if those sentences agree or disagree, and summarize into one clear product verdict.
- **Data Source:** Amazon Reviews 2023 (UCSD McAuley Lab)
- **Focused Sample (`seed = 42`, small & reproducible):**
  - **3 categories:** `All_Beauty`, `Appliances`, `Musical_Instruments`
  - **150 products** (50 per category, each with at least 100 reviews and usable bullet points)
  - **29,757 customer reviews** (up to 300 longest non-empty reviews per product)
  - **Total data size:** `14.59 MB` in `data/sample/`
- **What EDA Showed:**
  - Reviews skew strongly positive (**65.61%** are 5★ vs **15.38%** 1–2★).
  - **93.23%** are verified purchases.
  - Because of the 5★ skew, our dispute rule uses a lower cutoff (`40%` disagree) so real problems are not drowned out.

---

## Slide 3: Method (Simple Flow Diagram Description)

**Title:** How PromiseCheck Works (5 Simple Steps)

*Draw this as 5 boxes connected left-to-right with arrows:*

```text
[1. Product Bullets] --> [2. Sentence Matching] --> [3. Agreement Check] --> [4. Simple Rules] --> [5. Streamlit App]
  755 claims from         all-MiniLM-L6-v2          Star rating +          Count agree vs       Buyer View,
  149 products            finds closest review      DistilBERT mood        disagree votes       Seller View &
                          sentences (6,773 pairs)   (+ BART benchmark)     per promise          Live Checker
```

- **Step 1 — Pull out promises:** Clean bullet points and short descriptions (`755` claims across `149` products).
- **Step 2 — Match reviews to promises:** Split reviews into `84,582` sentences; keep top matching sentences on the same product (`cosine similarity >= 0.35` → `6,773` pairs).
- **Step 3 — Check agree / disagree / unrelated:**
  - Hand-labeled **300 pairs** (`100` per category: `113` supports, `100` contradicts, `87` unrelated).
  - Benchmarked zero-shot `facebook/bart-large-mnli`, combined `BART NLI + Rating + Sentiment`, and fast `Rating + DistilBERT Sentiment`.
- **Step 4 — Roll up into plain verdicts:**
  - Claim rules: `<5` matches → *Not enough evidence*; `>=65%` agree → *Supported by reviews*; `>=40%` disagree → *Disputed by reviews*; else *Mixed*.
  - Product verdict: `Buy`, `Buy with caution`, `Look elsewhere`, or `Not enough evidence`.
- **Step 5 — Interactive App:** Instant cards for `149` Amazon products + Seller complaint ranking + Live copy-paste tester (`4` ready-made examples).

---

## Slide 4: Key Findings

**Title:** Results, Cross-Category Test & Real Examples

- **Model Accuracy (75 held-out test pairs, stratified):**
  - Zero-shot `facebook/bart-large-mnli` alone: **40.00%** (`supports` F1: `0.13`, `contradicts` F1: `0.47`)
  - LogReg (`BART NLI + Rating + Sentiment`): **58.67%** (`supports` F1: `0.71`, `contradicts` F1: `0.69`)
  - LogReg (`Rating + DistilBERT Sentiment`, used in app): **61.33%** (`supports` F1: `0.72`, `contradicts` F1: `0.70`)
- **Cross-Category Test (Train on 2 categories, Test on the unseen 3rd):**
  - `All_Beauty`: **65.00%** | `Appliances`: **56.00%** | `Musical_Instruments`: **65.00%** (**mean 62.00%** vs `42.33%` for zero-shot BART)
  - Shows the approach works across very different product types without memorizing category words.
- **Verdicts Across All 149 Products (`725` matched claims):**
  - **90 Buy** · **35 Buy with caution** · **21 Look elsewhere** · **3 Not enough evidence**
  - *(108 disputed claims, 557 supported claims, 12 mixed, 48 not enough evidence)*
- **Real Example Caught:**
  - **`9VAC AC-AC Adapter Charger` (`Musical_Instruments`):** Claim says *"Output: 9V, 1A"* → **9 disagree vs 0 agree**. A `1★` review says: *"The output is supposed to be 9VAC per the description and pictures."*
  - **`Philips Norelco 7110 Shaver` (`All_Beauty`):** Verdict **`Look elsewhere`** — `3 of 6` claims disputed (e.g., *"8 hour charge/25 minute shave time"*: `7` disagree vs `1` agree).

---

## Slide 5: Further Improvements and Next Steps

**Title:** Limitations & What We Would Improve Next

- **Current Honest Limitations:**
  - Reviews are opinions, not objective proof.
  - Fake or biased reviews are possible.
  - Trained on a small hand-labeled set (`300` pairs) — so `unrelated` sentences with 1★ or 5★ ratings still cause noise (`0.21` F1).
  - Limited to 3 Amazon categories (`150` products).
  - Simple bullet-point claim extraction does not split multi-part claims into separate facts.
- **Practical Next Steps:**
  1. **Label more `unrelated` examples** (target `1,000+` pairs with 2 human labelers) to reduce false positives from off-topic 1★/5★ reviews.
  2. **Split multi-part claims** (e.g., separate *"8 hour charge"* from *"25 minute shave time"*) using a small LLM or rule splitter.
  3. **Run NLI on GPU** and test newer compact NLI models to catch subtle disagreements that star rating alone misses (like 3★ complaints).
  4. **Weight reviews better:** give more weight to verified purchases, helpful votes, and recent reviews, and flag possible duplicate/bot text.
  5. **Expand beyond 3 categories** (e.g., Electronics, Home & Kitchen).

---

## Slide 6: Justification of the Overall Project

**Title:** Why PromiseCheck Matters

- **Solves a real everyday problem:** Nearly everyone checks reviews before buying online — PromiseCheck cuts straight to *whether specific promises hold up*.
- **Honest, disciplined ML workflow:**
  - Started with a clear baseline (`40.00%` zero-shot BART) instead of jumping to a complex model blindly.
  - Hand-labeled real data, checked cross-category generalization, and inspected real errors openly.
  - Benchmarked CPU speed and picked the fast model (`Rating + DistilBERT Sentiment`) because it was **both ~50x faster and slightly more accurate (`61.33%` vs `58.67%`)**.
- **Works right now as a real tool:**
  - Clean 3-tab Streamlit app covering **Buyers**, **Sellers**, and **Live Testing** on any pasted product.
  - Small, reproducible, transparent codebase (`15.52 MB` total, fixed seed `42`, documented thresholds, zero scraped bots).
