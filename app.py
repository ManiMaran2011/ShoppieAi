# app.py
import os
os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "false"

import re
import json
import time
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st
import chromadb

# --- OpenAI + LangChain ---
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma as LCChroma
from langchain_core.messages import HumanMessage, SystemMessage


# ----------------- Models -----------------
EMBED_MODEL = "text-embedding-3-small"  # 1536-dim
CHAT_MODEL = "gpt-4.1-mini"

# ----------------- Helpers -----------------
def clean_text(x):
    if pd.isna(x):
        return ""
    import re as _re
    return _re.sub(r"\s+", " ", str(x)).strip()

def ensure_numeric(df: pd.DataFrame, cols: list[str]):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

def build_doc_text(row: pd.Series) -> str:
    return (
        f"Product Name: {row.get('product_name','')}\n"
        f"Category: {row.get('category_joined','')}\n"
        f"About: {row.get('about_product','')}\n"
        f"Price: {row.get('discounted_price_num', np.nan)}\n"
        f"Rating: {row.get('rating_num', np.nan)}"
    )

def parse_query_constraints(q: str) -> Dict[str, Any]:
    import re as _re
    q_lower = q.lower()
    price_cap = None
    m = _re.search(r"(?:under|below|less than|<=)\s*(?:rs\.?|₹)?\s*([\d,\.]+)", q_lower)
    if not m:
        m = _re.search(r"(?:₹|rs\.?)\s*([\d,\.]+)\s*(?:or less|and below)?", q_lower)
    if m:
        try:
            price_cap = float(_re.sub(r"[^\d.]", "", m.group(1)))
        except Exception:
            price_cap = None

    min_rating = None
    m = _re.search(r"(?:rating|ratings?).{0,10}?(\d(\.\d+)?)\s*\+?", q_lower)
    if not m:
        m = _re.search(r"(?:at least|min)\s*(\d(\.\d+)?)", q_lower)
    if m:
        try:
            min_rating = float(m.group(1))
        except Exception:
            min_rating = None
    return {"price_cap": price_cap, "min_rating": min_rating}

# ----------------- Chroma setup -----------------
CHROMA_DIR = "chroma_amazon_products"
COLLECTION_NAME = "amazon_products_semantic"

def delete_collection_hard():
    """Drop the Chroma collection using native client (for reset)."""
    try:
        cl = chromadb.PersistentClient(path=CHROMA_DIR)
        cl.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

def get_vectorstore(embeddings: OpenAIEmbeddings) -> LCChroma:
    """LangChain VectorStore wrapper over persistent Chroma."""
    vs = LCChroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vs

# ----------------- Streamlit UI -----------------
st.set_page_config(page_title="AI Data Analytics Assistant", page_icon="🛒", layout="wide")
st.title("🛒 AI Data Analytics Assistant (Amazon Products) — LangChain")

with st.sidebar:
    st.header("Setup")
    st.caption("Make sure your OpenAI key is set in this shell:")
    st.code(
        "Windows (this session):  set OPENAI_API_KEY=sk-...\n"
        "Windows (persist):       setx OPENAI_API_KEY sk-...\n"
        "macOS/Linux:             export OPENAI_API_KEY=sk-...",
        language="bash",
    )

    # File + controls
    st.subheader("Indexing")
    st.caption("Place your CSV in this folder.")
    # Default to the exact filename you showed earlier; change if you rename the file.
    csv_path = st.text_input("CSV path", value="amazon_clean.csv.csv")

    # Safety knobs so long runs don't crash
    max_rows = st.number_input("Max rows to index (0 = all)", min_value=0, value=200, step=100)
    batch_size = st.number_input("Batch size (smaller = safer)", min_value=4, max_value=128, value=16, step=4)
    pause_ms = st.number_input("Pause between batches (ms)", min_value=0, max_value=1000, value=150, step=50)

    do_reset = st.checkbox("Reset collection before build (fresh rebuild)", value=False)
    build_btn = st.button("Build / Update Index", type="primary")
    st.caption("Uses LangChain: OpenAIEmbeddings + Chroma VectorStore + ChatOpenAI.")

    df_state_key = "dataframe_cache"
    if df_state_key not in st.session_state:
        st.session_state[df_state_key] = None

# ----------------- Build / Update Index -----------------
if build_btn:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY is not set.")
        st.stop()

    if not os.path.exists(csv_path):
        st.error(f"CSV not found at: {csv_path}")
        st.stop()

    # Read & clean
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    for c in ["product_name", "about_product", "category", "category_main", "category_sub", "category_leaf"]:
        if c in df.columns:
            df[c] = df[c].apply(clean_text)

    ensure_numeric(
        df,
        [
            "discounted_price_num",
            "actual_price_num",
            "discount_pct_num",
            "rating_num",
            "rating_count_num",
            "price_diff",
        ],
    )

    # category_joined
    df["category_joined"] = (
        df[["category_main", "category_sub", "category_leaf"]]
        .astype(str)
        .apply(lambda r: " / ".join([x for x in r if x and x.lower() != "nan"]), axis=1)
    )

    # product_id
    if "product_id" not in df.columns:
        df["product_id"] = np.arange(1, len(df) + 1).astype(str)
    else:
        df["product_id"] = df["product_id"].astype(str)

    # doc text
    df["doc_text"] = df.apply(build_doc_text, axis=1)

    # Optional row cap
    if max_rows and int(max_rows) > 0:
        df = df.head(int(max_rows))

    # Reset collection if asked
    if do_reset:
        delete_collection_hard()

    # LangChain embeddings + persistent vector store
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vs = get_vectorstore(embeddings)

    # Add in batches
    docs_texts = df["doc_text"].astype(str).tolist()
    metas = df[["product_id", "product_name", "discounted_price_num", "rating_num", "category_joined"]].to_dict("records")

    st.write("Adding embeddings to Chroma (LangChain)…")
    BATCH = int(batch_size)
    progress = st.progress(0)
    total = len(docs_texts)
    added = 0

    try:
        for i in range(0, total, BATCH):
            chunk_texts = docs_texts[i:i+BATCH]
            chunk_metas = metas[i:i+BATCH]
            # LangChain handles embedding + add
            vs.add_texts(texts=chunk_texts, metadatas=chunk_metas)
            added += len(chunk_texts)
            progress.progress(min(added / max(total, 1), 1.0))
            if pause_ms > 0:
                time.sleep(pause_ms / 1000.0)
        vs.persist()
        # Quick count (via underlying collection)
        try:
            st.success(f"Done. Total vectors: {vs._collection.count()}")
        except Exception:
            st.success("Done. (Count available after reload.)")
        st.session_state[df_state_key] = df
    except Exception as e:
        st.error(f"Embedding/indexing failed: {e}")

# ----------------- Search -----------------
st.subheader("🔎 Semantic Search")
colq, colopts = st.columns([2, 1])
with colq:
    user_query = st.text_input("Enter your query", value="Find me fast-charging iPhone cables under ₹300")
with colopts:
    top_k = st.number_input("Top K", min_value=1, max_value=50, value=10, step=1)
    sort_by = st.selectbox("Sort by", ["relevance", "price", "rating"])
    ascending = st.checkbox("Ascending (for price/rating)", value=False)

do_search = st.button("Search", type="primary")

def run_search_lc(query: str, top_k: int, sort_by: str, ascending: bool):
    # Reopen vectorstore with same settings
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vs = get_vectorstore(embeddings)
    retriever = vs.as_retriever(search_kwargs={"k": max(int(top_k) * 3, int(top_k))})
    docs = retriever.invoke(query)  # returns List[Document]


    rows = []
    for d in docs:
        m = d.metadata or {}
        rows.append({
            "product_id": m.get("product_id",""),
            "product_name": m.get("product_name",""),
            "discounted_price_num": m.get("discounted_price_num", np.nan),
            "rating_num": m.get("rating_num", np.nan),
            "category_joined": m.get("category_joined",""),
        })
    out = pd.DataFrame(rows)

    # Apply natural-language constraints
    cons = parse_query_constraints(query)
    if cons["price_cap"] is not None:
        out = out[out["discounted_price_num"].fillna(1e18) <= cons["price_cap"]]
    if cons["min_rating"] is not None:
        out = out[out["rating_num"].fillna(-1) >= cons["min_rating"]]

    # Sort
    if sort_by == "price":
        out = out.sort_values("discounted_price_num", ascending=ascending, na_position="last")
    elif sort_by == "rating":
        out = out.sort_values("rating_num", ascending=not ascending, na_position="last")
    else:
        # relevance order already
        pass

    return out.head(int(top_k)).reset_index(drop=True)

if do_search:
    try:
        df_hits = run_search_lc(user_query, top_k, sort_by, ascending)
        if df_hits is not None and not df_hits.empty:
            st.dataframe(df_hits, use_container_width=True)
            csv = df_hits.to_csv(index=False).encode("utf-8")
            st.download_button("Download results CSV", csv, file_name="search_results.csv")
        else:
            st.info("No results.")
    except Exception as e:
        st.error(f"Search failed: {e}")

# ----------------- Analytics -----------------
st.divider()
st.subheader("📊 Analytics (optional)")
st.caption("Build the index first so analytics has the cleaned data.")

analytics_q = st.text_input("Ask an analytics question", value="Which category has the highest average rating?")
ask_btn = st.button("Analyze")

if ask_btn:
    df_cached = st.session_state.get("dataframe_cache")
    if df_cached is None or df_cached.empty:
        st.error("Analytics needs the CSV loaded this session. Use the sidebar to build the index first.")
    else:
        summary = {
            "n_rows": int(len(df_cached)),
            "price_mean": float(np.nanmean(df_cached["discounted_price_num"])),
            "price_median": float(np.nanmedian(df_cached["discounted_price_num"])),
            "rating_mean": float(np.nanmean(df_cached["rating_num"])),
            "rating_median": float(np.nanmedian(df_cached["rating_num"])),
        }
        cat = (
            df_cached.groupby("category_joined", dropna=False)
            .agg(
                avg_price=("discounted_price_num", "mean"),
                avg_rating=("rating_num", "mean"),
                n=("product_id", "count"),
            )
            .sort_values("n", ascending=False)
            .head(30)
            .reset_index()
        )
        cat["category_joined"] = cat["category_joined"].fillna("(unknown)")
        summary["category_top"] = cat.to_dict(orient="records")

        # small retrieval to give the LLM product context
        hits = run_search_lc(analytics_q, top_k=8, sort_by="relevance", ascending=False)
        retrieved = hits.to_dict(orient="records") if hits is not None else []

        llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.2)
        system = SystemMessage(content="You are an AI retail data analyst. Use only provided numbers. If insufficient data, say so briefly.")
        user = HumanMessage(content=json.dumps({
            "question": analytics_q,
            "summary": summary,
            "retrieved": retrieved
        })[:6000])

        try:
            ans = llm.invoke([system, user]).content
            st.write(ans)
        except Exception as e:
            st.error(f"Analytics failed: {e}")
