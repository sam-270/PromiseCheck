"""PromiseCheck — Clean, friendly Streamlit app to check product promises against reviews.

Run from the project root:
    streamlit run app/app.py
"""

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow importing helper modules from src/
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from live_checker import load_live_models, run_live_check
from verdict_engine import (
    DISPUTED_THRESHOLD,
    MIN_DECIDED_SENTENCES,
    MIN_RELEVANT_SENTENCES,
    SUPPORTED_THRESHOLD,
    build_seller_disputes,
    compute_claim_table,
    compute_product_verdict,
)

SCORED_PATH = ROOT_DIR / "data" / "sample" / "claim_review_scored.csv"

LIVE_EXAMPLES = {
    "Wireless Earbuds (Look Elsewhere)": {
        "claims": """Battery lasts up to 10 hours on a single charge
Water-resistant design safe for light rain and sweat
Clear microphone voice quality with noise reduction
Fast Bluetooth pairing within seconds""",
        "reviews": """5 | Bluetooth paired with my phone in like two seconds every single time!
1 | The battery barely lasts 3 hours before dying, nowhere near 10 hours.
2 | Battery life is way shorter than advertised, I have to charge it twice a day.
1 | People constantly tell me my voice sounds muffled and picks up wind noise.
2 | Noise reduction does not work at all outdoors, background traffic is loud.
5 | Wore it during a sweaty run and a light drizzle and it kept working great.
4 | Light rain was totally fine, no water damage at all.
1 | Stopped charging after one week and the battery won't hold juice for even an hour.""",
    },
    "Insulated Travel Mug (Good to Buy)": {
        "claims": """Keeps coffee hot for up to 6 hours
Leak-proof flip lid for safe bag carry
Fits standard car cup holders easily
Easy to clean and dishwasher safe""",
        "reviews": """5 | Made coffee at 7 AM and it was still piping hot past lunchtime!
5 | Tossed it sideways inside my backpack all week and zero leaks from the lid.
4 | Lid seals really tightly and never drips in my work bag.
5 | Slides right into my car cup holder with no wobble at all.
5 | Top rack dishwasher safe and super easy to wash after work.
4 | Keeps tea hot for hours and fits my Honda cup holder perfectly.""",
    },
    "Compact Hair Dryer (Buy with Caution)": {
        "claims": """Dries thick hair quickly with 1800W airflow
Ultra-quiet motor for early morning use
Lightweight foldable handle great for travel
Cool shot button locks in smooth styles""",
        "reviews": """5 | Dries my thick hair in under 10 minutes, airflow is seriously strong.
5 | Love how light it is and it folds up easily inside my carry-on suitcase.
1 | Nowhere near quiet — sounds like a tiny jet engine in the bathroom.
2 | Definitely not quiet enough for early mornings, woke up my roommate.
4 | Cool shot button actually blows cool air and helps calm frizz.
4 | Folds nicely for travel and dries hair much faster than my old dryer.""",
    },
    "Mini Desk Fan (Plain Text, No Ratings)": {
        "claims": """Whisper quiet operation ideal for office desks
Strong cooling breeze across three speed settings
Adjustable tilt head directs airflow upward or downward
Powered easily via any USB laptop port""",
        "reviews": """Plugged it into my laptop USB port and it started spinning right away.
The tilt head stays in place and points straight at my face without slipping.
Even on the highest setting it barely pushes any air unless it is inches away.
It makes a loud rattling buzz that is distracting during quiet office calls.
USB power works reliably off my power bank and laptop alike.
Really disappointed with the weak airflow on speed three, feels like a tiny breeze.""",
    },
}


CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .pc-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        padding: 1.5rem 1.75rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
    }
    .pc-hero h1 {
        margin: 0 0 0.3rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
    }
    .pc-hero p {
        margin: 0;
        font-size: 0.98rem;
        color: #dbeafe;
        line-height: 1.45;
    }
    .pc-verdict {
        padding: 1.15rem 1.35rem;
        border-radius: 14px;
        margin: 0.85rem 0 1.0rem 0;
        border-left: 6px solid #64748b;
        background: rgba(100, 116, 139, 0.10);
    }
    .pc-verdict.buy {
        border-left-color: #16a34a;
        background: rgba(22, 163, 74, 0.12);
    }
    .pc-verdict.caution {
        border-left-color: #d97706;
        background: rgba(217, 119, 6, 0.13);
    }
    .pc-verdict.avoid {
        border-left-color: #dc2626;
        background: rgba(220, 38, 38, 0.12);
    }
    .pc-verdict-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .pc-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 0.5rem 0 1.15rem 0;
    }
    .pc-kpi {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.30);
        background: rgba(148, 163, 184, 0.06);
    }
    .pc-kpi-label {
        font-size: 0.78rem;
        opacity: 0.78;
        margin-bottom: 0.2rem;
    }
    .pc-kpi-val {
        font-size: 1.45rem;
        font-weight: 700;
    }
    .pc-card {
        padding: 1rem 1.15rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.30);
        background: rgba(148, 163, 184, 0.04);
        margin-bottom: 0.75rem;
    }
    .pc-card-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.8rem;
        margin-bottom: 0.5rem;
    }
    .pc-claim-text {
        font-size: 0.98rem;
        font-weight: 600;
        line-height: 1.4;
    }
    .pc-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .pc-badge-green { background: rgba(22, 163, 74, 0.16); color: #15803d; }
    .pc-badge-red { background: rgba(220, 38, 38, 0.16); color: #b91c1c; }
    .pc-badge-amber { background: rgba(217, 119, 6, 0.18); color: #b45309; }
    .pc-badge-gray { background: rgba(100, 116, 139, 0.18); color: #475569; }
    .pc-bar {
        display: flex;
        height: 9px;
        width: 100%;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(148, 163, 184, 0.22);
        margin: 0.45rem 0 0.35rem 0;
    }
    .pc-bar-agree { background: #16a34a; }
    .pc-bar-disagree { background: #dc2626; }
    .pc-bar-other { background: #94a3b8; }
    .pc-meta {
        font-size: 0.82rem;
        opacity: 0.82;
    }
    .pc-quote {
        padding: 0.6rem 0.85rem;
        border-radius: 8px;
        border-left: 3px solid #94a3b8;
        background: rgba(148, 163, 184, 0.08);
        margin: 0.4rem 0;
        font-size: 0.90rem;
        line-height: 1.4;
    }
    .pc-quote.bad { border-left-color: #dc2626; }
    .pc-quote.good { border-left-color: #16a34a; }
    @media (max-width: 720px) {
        .pc-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
</style>
"""


def friendly_category(cat):
    return str(cat).replace("_", " ")


def status_style(status):
    """Map internal verdict status to plain wording and pill CSS class."""
    if status == "Supported by reviews":
        return "Customers agree", "pc-badge-green"
    if status == "Disputed by reviews":
        return "Customers disagree", "pc-badge-red"
    if status == "Mixed":
        return "Mixed reviews", "pc-badge-amber"
    return "Not enough reviews", "pc-badge-gray"


def verdict_meta(verdict):
    """Return CSS class, icon, title, and plain-English subtitle."""
    if verdict == "Buy":
        return "buy", "✅", "Good to Buy", "Most promises checked here are backed up by customer reviews."
    if verdict == "Buy with caution":
        return "caution", "⚠️", "Buy with Caution", "Some promises got pushback or mixed reviews — read the quotes below first."
    if verdict == "Look elsewhere":
        return "avoid", "🚫", "Look Elsewhere", "Customers strongly disagree with several promises on this product."
    return "none", "ℹ️", "Not Enough Reviews", "Too few review sentences talked directly about these promises."


@st.cache_data
def load_prescored_data():
    """Load pre-scored dataset once so switching products feels instant."""
    scored_df = pd.read_csv(SCORED_PATH)
    claims_df = compute_claim_table(scored_df)
    return scored_df, claims_df


@st.cache_resource
def get_live_models():
    """Load AI models lazily only when the user clicks 'Check Now' on Tab 3."""
    return load_live_models()


def render_verdict_card(verdict_info):
    css_cls, icon, title, subtitle = verdict_meta(verdict_info["verdict"])
    st.markdown(
        f"""
        <div class="pc-verdict {css_cls}">
            <div class="pc-verdict-title">{icon} {title}</div>
            <div>{subtitle}</div>
        </div>
        <div class="pc-kpi-grid">
            <div class="pc-kpi">
                <div class="pc-kpi-label">Promises checked</div>
                <div class="pc-kpi-val">{verdict_info['n_total']}</div>
            </div>
            <div class="pc-kpi">
                <div class="pc-kpi-label">Customers agree</div>
                <div class="pc-kpi-val" style="color:#16a34a;">{verdict_info['n_supported']}</div>
            </div>
            <div class="pc-kpi">
                <div class="pc-kpi-label">Customers disagree</div>
                <div class="pc-kpi-val" style="color:#dc2626;">{verdict_info['n_disputed']}</div>
            </div>
            <div class="pc-kpi">
                <div class="pc-kpi-label">Mixed / unclear</div>
                <div class="pc-kpi-val">{verdict_info['n_mixed'] + verdict_info['n_insufficient']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quote_html(example, kind="bad"):
    stars = "★" * max(1, min(5, int(example["rating"])))
    text = html.escape(example["sentence"])
    return f'<div class="pc-quote {kind}"><strong>{stars} ({example["rating"]}/5)</strong> &nbsp; "{text}"</div>'


def render_claim_cards(prod_claims, show_examples_open=False):
    """Display each product promise as a clean visual card with a thin bar chart."""
    order_map = {
        "Disputed by reviews": 0,
        "Mixed": 1,
        "Supported by reviews": 2,
        "Not enough evidence": 3,
    }
    sorted_claims = prod_claims.copy()
    sorted_claims["_ord"] = sorted_claims["status"].map(order_map).fillna(4)
    sorted_claims = sorted_claims.sort_values(["_ord", "contradicts_count"], ascending=[True, False])

    for _, row in sorted_claims.iterrows():
        label, badge_cls = status_style(row["status"])
        agree = int(row["supports_count"])
        disagree = int(row["contradicts_count"])
        other = int(row["unrelated_count"])
        total = max(1, agree + disagree + other)

        agree_pct = agree / total * 100
        disagree_pct = disagree / total * 100
        other_pct = other / total * 100
        claim_html = html.escape(row["claim"])

        st.markdown(
            f"""
            <div class="pc-card">
                <div class="pc-card-top">
                    <div class="pc-claim-text">{claim_html}</div>
                    <span class="pc-badge {badge_cls}">{label}</span>
                </div>
                <div class="pc-bar">
                    <div class="pc-bar-agree" style="width:{agree_pct:.1f}%"></div>
                    <div class="pc-bar-disagree" style="width:{disagree_pct:.1f}%"></div>
                    <div class="pc-bar-other" style="width:{other_pct:.1f}%"></div>
                </div>
                <div class="pc-meta">
                    <span style="color:#16a34a;font-weight:600;">{agree} agree</span> &nbsp;·&nbsp;
                    <span style="color:#dc2626;font-weight:600;">{disagree} disagree</span> &nbsp;·&nbsp;
                    <span>{other} off-topic</span> &nbsp;·&nbsp;
                    <span>Avg rating: {row['avg_rating']}★</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Show real customer quotes neatly inside an expander
        has_bad = bool(row["dispute_examples"])
        has_good = bool(row["support_examples"])
        if has_bad or has_good:
            open_now = show_examples_open and row["status"] == "Disputed by reviews"
            with st.expander("Read customer quotes for this promise", expanded=open_now):
                if has_bad:
                    st.caption("Reviews that disagree:")
                    for ex in row["dispute_examples"]:
                        st.markdown(render_quote_html(ex, kind="bad"), unsafe_allow_html=True)
                if has_good:
                    st.caption("Reviews that agree:")
                    for ex in row["support_examples"]:
                        st.markdown(render_quote_html(ex, kind="good"), unsafe_allow_html=True)


def render_buyer_tab(claims_df):
    """Tab 1: Pick any product from our 149 Amazon products and inspect its promises."""
    # Pre-compute product verdict once for easy filtering
    verdict_lookup = {}
    for asin, grp in claims_df.groupby("parent_asin"):
        verdict_lookup[asin] = compute_product_verdict(grp)["verdict"]

    c1, c2, c3 = st.columns([1.2, 1.2, 2.6])
    categories = sorted(claims_df["category"].unique().tolist())
    chosen_cat = c1.selectbox("Category", categories, format_func=friendly_category)

    verdict_filter = c2.selectbox(
        "Show products",
        ["All verdicts", "Look elsewhere", "Buy with caution", "Buy"],
    )

    cat_df = claims_df[claims_df["category"] == chosen_cat].copy()
    cat_df["verdict"] = cat_df["parent_asin"].map(verdict_lookup)
    if verdict_filter != "All verdicts":
        cat_df = cat_df[cat_df["verdict"] == verdict_filter]

    if cat_df.empty:
        st.info("No products match that filter in this category. Try choosing 'All verdicts'.")
        return

    products = cat_df[["parent_asin", "product_title", "verdict"]].drop_duplicates().sort_values("product_title")
    asin_labels = {
        r["parent_asin"]: f"{r['product_title'][:65]}"
        for _, r in products.iterrows()
    }
    chosen_asin = c3.selectbox(
        "Product",
        options=list(asin_labels.keys()),
        format_func=lambda a: asin_labels[a],
    )

    prod_claims = cat_df[cat_df["parent_asin"] == chosen_asin].copy()
    product_title = prod_claims["product_title"].iloc[0]
    verdict_info = compute_product_verdict(prod_claims)

    st.markdown(f"### {product_title}")
    st.caption(f"Category: {friendly_category(chosen_cat)}  ·  Amazon ID: `{chosen_asin}`")

    render_verdict_card(verdict_info)

    st.markdown("#### Promise-by-Promise Breakdown")
    render_claim_cards(prod_claims, show_examples_open=True)


def render_seller_tab(claims_df):
    """Tab 2: Ranked list of promises customers disagree with the most."""
    st.markdown("#### Promises customers disagree with the most")
    st.caption("Helps sellers quickly spot misleading wording or product quality problems.")

    c1, c2 = st.columns([1.4, 1.6])
    filter_options = ["All Categories"] + sorted(claims_df["category"].unique().tolist())
    chosen_filter = c1.selectbox(
        "Filter by category",
        filter_options,
        format_func=lambda x: x if x == "All Categories" else friendly_category(x),
        key="seller_cat",
    )
    max_show = c2.slider("How many to show", min_value=5, max_value=30, value=10, step=5)

    disputes_df = build_seller_disputes(claims_df, category=chosen_filter)

    k1, k2, k3 = st.columns(3)
    k1.metric("Disputed promises", len(disputes_df))
    k2.metric("Products affected", disputes_df["parent_asin"].nunique() if not disputes_df.empty else 0)
    k3.metric("Total disagreeing sentences", int(disputes_df["contradicts_count"].sum()) if not disputes_df.empty else 0)

    if disputes_df.empty:
        st.info("No disputed promises found for this category.")
        return

    st.markdown("")
    for rank, (_, row) in enumerate(disputes_df.head(max_show).iterrows(), start=1):
        claim_html = html.escape(row["claim"])
        prod_html = html.escape(row["product_title"][:85])
        cat_label = friendly_category(row["category"])
        agree = int(row["supports_count"])
        disagree = int(row["contradicts_count"])
        total = max(1, agree + disagree)
        dis_pct = disagree / total * 100
        ag_pct = agree / total * 100

        st.markdown(
            f"""
            <div class="pc-card">
                <div class="pc-card-top">
                    <div>
                        <div class="pc-meta" style="margin-bottom:0.2rem;"><strong>#{rank}</strong> &nbsp;·&nbsp; {cat_label} &nbsp;·&nbsp; {prod_html}</div>
                        <div class="pc-claim-text">"{claim_html}"</div>
                    </div>
                    <span class="pc-badge pc-badge-red">{disagree} disagree · {agree} agree</span>
                </div>
                <div class="pc-bar">
                    <div class="pc-bar-disagree" style="width:{dis_pct:.1f}%"></div>
                    <div class="pc-bar-agree" style="width:{ag_pct:.1f}%"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if row["dispute_examples"]:
            with st.expander(f"See customer quotes (#{rank})"):
                for ex in row["dispute_examples"]:
                    st.markdown(render_quote_html(ex, kind="bad"), unsafe_allow_html=True)


def render_live_tab():
    """Tab 3: Paste any product's promises and customer reviews to check them live."""
    st.markdown("#### Check your own product in real time")
    st.caption(
        "Paste promises and reviews from any shopping site (Amazon blocks automatic scraping, "
        "so copy-paste keeps this fast and reliable). Add an optional star rating like `1 | It broke fast`."
    )

    # Keep sample inputs in session state so one click fills both boxes
    if "live_claims" not in st.session_state:
        st.session_state["live_claims"] = ""
    if "live_reviews" not in st.session_state:
        st.session_state["live_reviews"] = ""

    btn_col1, btn_col2 = st.columns([2.6, 1.2])
    chosen_example = btn_col1.selectbox(
        "Pick a ready-made example to try",
        options=list(LIVE_EXAMPLES.keys()),
        label_visibility="collapsed",
    )
    if btn_col2.button("Load example", width="stretch"):
        st.session_state["live_claims"] = LIVE_EXAMPLES[chosen_example]["claims"]
        st.session_state["live_reviews"] = LIVE_EXAMPLES[chosen_example]["reviews"]

    left, right = st.columns(2)
    claims_text = left.text_area(
        "Product promises (one per line)",
        height=210,
        placeholder="Example:\nBattery lasts 10 hours on one charge\nWater-resistant for rain and workouts",
        key="live_claims",
    )
    reviews_text = right.text_area(
        "Customer reviews (one per line, optional: rating | review)",
        height=210,
        placeholder="Example:\n1 | Battery died after 3 hours.\n5 | Handled light rain with no problem!",
        key="live_reviews",
    )

    col_go, col_sim = st.columns([1.3, 2.7])
    check_clicked = col_go.button("Check Now", type="primary", width="stretch")
    sim_threshold = col_sim.slider(
        "How closely must a review match a promise?",
        min_value=0.15,
        max_value=0.60,
        value=0.30,
        step=0.05,
        help="Lower values match more sentences; higher values only keep very close matches.",
    )

    if check_clicked:
        with st.spinner("Matching promises to reviews and checking agreement..."):
            models = get_live_models()
            scored_df, err = run_live_check(
                claims_text,
                reviews_text,
                models,
                sim_threshold=sim_threshold,
            )

        if err:
            st.warning(err)
            return

        # Use a 1-sentence minimum in quick live tests so small pasted samples give immediate feedback
        live_claims_df = compute_claim_table(scored_df, min_relevant=1, min_decided=1)
        live_verdict = compute_product_verdict(live_claims_df)

        st.markdown("---")
        st.markdown("#### Live Result")
        render_verdict_card(live_verdict)
        st.caption(
            f"Matched **{len(scored_df)}** review sentence(s) across **{len(live_claims_df)}** promise(s). "
            "Quick-test mode uses 1+ matching sentence (full Amazon dataset tabs require 5+ matching sentences)."
        )
        render_claim_cards(live_claims_df, show_examples_open=True)


def main():
    st.set_page_config(page_title="PromiseCheck", page_icon="✅", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="pc-hero">
            <h1>✅ PromiseCheck</h1>
            <p>Check whether real customer reviews agree or disagree with the promises on a product page.<br>
            Results only summarize what reviewers wrote — they never claim to be absolute truth.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not SCORED_PATH.exists():
        st.error(f"Missing scored data file: `{SCORED_PATH}`. Run `python src/score_all_matches.py` first.")
        return

    _, claims_df = load_prescored_data()

    tab_buy, tab_sell, tab_live = st.tabs([
        "🔍 Check a Product",
        "🚩 Top Complaints (Sellers)",
        "⚡ Check Your Own (Live)",
    ])

    with tab_buy:
        render_buyer_tab(claims_df)
    with tab_sell:
        render_seller_tab(claims_df)
    with tab_live:
        render_live_tab()

    st.markdown("---")
    with st.expander("How does PromiseCheck work? (Simple explanation)"):
        st.markdown(
            f"""
1. **Pulls out promises** from a product's bullet points (for example: *"8 hour charge"*).
2. **Finds related review sentences** using sentence matching (`all-MiniLM-L6-v2`).
3. **Checks if each sentence agrees or disagrees** using star rating + review mood (`DistilBERT` positive/negative score, **`61.3%`** accuracy on our 75-pair test set; **`40.0%`** for zero-shot BART alone, **`58.7%`** for BART + rating + mood).
4. **Counts the votes** for each promise:
   - Fewer than `{MIN_RELEVANT_SENTENCES}` matched sentences (or fewer than `{MIN_DECIDED_SENTENCES}` clearly agreeing/disagreeing) → **Not enough reviews**
   - At least `{SUPPORTED_THRESHOLD:.0%}` agree → **Customers agree**
   - At least `{DISPUTED_THRESHOLD:.0%}` disagree → **Customers disagree** *(set to 40% because Amazon has way more 5-star reviews than 1-star reviews)*
   - Anything in between → **Mixed reviews**
            """
        )


if __name__ == "__main__":
    main()
