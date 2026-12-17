import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from oa_harvest.landscape import MIN_CLAIMS_FOR_LANDSCAPE, compute_landscape
from oa_harvest.synthesis.config import CLAIMS_PATH, PAPERS, REJECTED_PATH
from oa_harvest.synthesis.pipeline import run as run_pipeline

st.set_page_config(page_title="Synthesis Agent", layout="wide")


def load_titles() -> dict:
    titles = {}
    meta_path = "data/metadata.jsonl"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                titles[f"arxiv:{d['paper_id']}"] = d.get("title", "")
    return titles


def label_for(paper_id: str, titles: dict) -> str:
    title = titles.get(paper_id, "")
    short = (title[:70] + "…") if len(title) > 70 else title
    return f"{paper_id} — {short}" if short else paper_id


def load_jsonl(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _cached_landscape_xy(claim_ids: tuple, claim_texts: tuple, n_clusters: int) -> pd.DataFrame:
    return compute_landscape(list(claim_ids), list(claim_texts), n_clusters=n_clusters)


titles = load_titles()

st.title("Synthesis Agent")
st.caption(
    "Extractive claim mining trial over the acquired papers. Model calls run "
    "through the local authenticated `claude` CLI — no ANTHROPIC_API_KEY "
    "needed — so this is real Claude reasoning, billed in small real-dollar "
    "increments per call. Keep Max chunks / Cost cap low for a cheap trial."
)

with st.sidebar:
    st.header("Run settings")
    paper_options = [p["paper_id"] for p in PAPERS]
    selected_papers = st.multiselect(
        "Papers",
        options=paper_options,
        default=paper_options[:1],
        format_func=lambda pid: label_for(pid, titles),
    )
    max_chunks = st.number_input("Max chunks per paper", min_value=1, max_value=50, value=3)
    synth_model = st.selectbox("Extract model", ["sonnet", "opus", "haiku"], index=0)
    judge_model = st.selectbox("Judge model", ["sonnet", "opus", "haiku"], index=0)
    cost_cap = st.number_input(
        "Cost cap, whole run (USD)", min_value=0.1, max_value=50.0, value=2.0, step=0.5
    )
    token_cap = st.number_input(
        "Token cap, whole run", min_value=1_000, max_value=2_000_000, value=500_000, step=1_000
    )
    run_clicked = st.button(
        "Run pipeline", type="primary", disabled=(len(selected_papers) == 0)
    )
    st.caption("Running overwrites data/synthesis/claims.jsonl and rejected.jsonl.")

progress_bar_slot = st.empty()
log_slot = st.empty()
summary_slot = st.container()

if run_clicked:
    log_lines: list[str] = []
    progress_bar = progress_bar_slot.progress(0.0)
    total_papers = max(len(selected_papers), 1)
    progress_state = {"papers_done": 0}

    def on_event(event: dict) -> None:
        etype = event["type"]
        if etype == "paper_start":
            log_lines.append(f"▶ {event['paper_id']}: {event['num_chunks']} chunk(s) queued")
        elif etype == "chunk_done":
            n = max(event["num_chunks"], 1)
            frac = (progress_state["papers_done"] + (event["chunk_index"] + 1) / n) / total_papers
            progress_bar.progress(min(frac, 1.0))
            log_lines.append(
                f"   chunk {event['chunk_index'] + 1}/{n} done "
                f"(${event['cost_usd']:.4f}, {event['tokens_used']} tok so far)"
            )
        elif etype == "claim_accepted":
            log_lines.append(f"   accepted {event['claim_id']}")
        elif etype == "claim_rejected":
            log_lines.append(f"   rejected ({event['reason']})")
        elif etype == "paper_missing":
            log_lines.append(f"skipped {event['paper_id']}: text file missing at {event['path']}")
        elif etype == "paper_done":
            progress_state["papers_done"] += 1
            log_lines.append(
                f"{event['paper_id']} done — extracted {event['extracted']}, "
                f"accepted {event['accepted']}, rejected {event['rejected']}"
            )
        log_slot.code("\n".join(log_lines[-50:]) or "…", language=None)

    with st.spinner("Running pipeline — each chunk/claim is a real `claude` call…"):
        result = run_pipeline(
            paper_ids=selected_papers,
            max_chunks=int(max_chunks),
            synth_model=synth_model,
            judge_model=judge_model,
            token_cap=int(token_cap),
            cost_cap_usd=float(cost_cap),
            progress_cb=on_event,
        )

    progress_bar_slot.empty()

    with summary_slot:
        st.subheader("Run summary")
        cols = st.columns(3)
        cols[0].metric("Tokens used", f"{result['tokens_used']:,}")
        cols[1].metric("Cost (USD)", f"${result['cost_usd']:.4f}")
        cols[2].metric("Stopped early", "yes" if result["stopped_early"] else "no")

        rows = [
            {
                "paper_id": pid,
                "extracted": s.extracted,
                "accepted": s.accepted,
                "rejected": s.rejected,
            }
            for pid, s in result["stats"].items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Latest results on disk")

claims_df = load_jsonl(CLAIMS_PATH)
rejected_df = load_jsonl(REJECTED_PATH)

tab_landscape, tab_claims, tab_rejected = st.tabs(
    [
        "Claim landscape",
        f"Accepted claims ({len(claims_df)})",
        f"Rejected claims ({len(rejected_df)})",
    ]
)

with tab_landscape:
    if len(claims_df) < MIN_CLAIMS_FOR_LANDSCAPE:
        st.info(
            f"Need at least {MIN_CLAIMS_FOR_LANDSCAPE} accepted claims to plot a landscape — "
            f"only {len(claims_df)} on disk right now."
        )
    else:
        st.caption(
            "Every accepted claim, projected by topic (TF-IDF + SVD, clustered with "
            "KMeans) — not real sentence embeddings, but enough to reveal where papers "
            "cluster around the same idea vs. where one paper stands alone. Click a "
            "point for its quote and source page."
        )
        controls = st.columns([1, 1, 2])
        n_clusters = controls[0].slider(
            "Clusters", min_value=2, max_value=min(15, max(2, len(claims_df) // 2)), value=min(6, max(2, len(claims_df) // 4))
        )
        color_by = controls[1].selectbox(
            "Color by", ["cluster", "claim_type", "strength_as_stated", "paper_id"]
        )

        xy = _cached_landscape_xy(
            tuple(claims_df["claim_id"]), tuple(claims_df["claim_text"]), int(n_clusters)
        )
        plot_df = claims_df.merge(xy, on="claim_id", how="inner")

        fig = px.scatter(
            plot_df,
            x="x",
            y="y",
            color=color_by,
            custom_data=["claim_id"],
            hover_data={"paper_id": True, "claim_type": True, "page": True, "x": False, "y": False},
            height=550,
        )
        fig.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=0.5, color="white")))
        fig.update_layout(legend_title_text=color_by, xaxis_title=None, yaxis_title=None)
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)

        event = st.plotly_chart(
            fig, use_container_width=True, on_select="rerun", key="landscape_chart"
        )

        selected_ids = []
        if event and event.get("selection") and event["selection"].get("points"):
            selected_ids = [pt["customdata"][0] for pt in event["selection"]["points"]]

        if selected_ids:
            st.markdown(f"**{len(selected_ids)} claim(s) selected:**")
            for cid in selected_ids:
                row = plot_df.loc[plot_df["claim_id"] == cid].iloc[0]
                with st.container(border=True):
                    st.markdown(
                        f"`{row['claim_id']}` · {row['claim_type']} · "
                        f"{row['strength_as_stated']} · page {row['page']}"
                    )
                    st.write(row["claim_text"])
                    st.caption(f"“{row['quote']}”")
        else:
            st.caption("Click or box-select points above to inspect their quotes.")

with tab_claims:
    if claims_df.empty:
        st.info("No accepted claims yet — run the pipeline above.")
    else:
        paper_filter = st.multiselect(
            "Filter by paper", sorted(claims_df["paper_id"].unique()), key="claims_paper_filter"
        )
        type_filter = st.multiselect(
            "Filter by claim type", sorted(claims_df["claim_type"].unique()), key="claims_type_filter"
        )
        view = claims_df
        if paper_filter:
            view = view[view["paper_id"].isin(paper_filter)]
        if type_filter:
            view = view[view["claim_type"].isin(type_filter)]
        st.dataframe(
            view[
                [
                    "claim_id",
                    "claim_type",
                    "strength_as_stated",
                    "claim_text",
                    "quote",
                    "page",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

with tab_rejected:
    if rejected_df.empty:
        st.info("No rejected claims yet.")
    else:
        reason_filter = st.multiselect(
            "Filter by reason", sorted(rejected_df["reason"].unique()), key="rejected_reason_filter"
        )
        view = rejected_df
        if reason_filter:
            view = view[view["reason"].isin(reason_filter)]
        st.dataframe(
            view[["paper_id", "reason", "claim_type", "claim_text", "quote"]],
            use_container_width=True,
            hide_index=True,
        )
