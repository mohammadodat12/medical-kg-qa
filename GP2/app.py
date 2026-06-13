"""
Knowledge-Graph-Backed Medical QA
==================================

A retrieval-augmented question-answering app over a medical knowledge graph
(built from the UMLS MED-RT source) combining:

    1. Dense retrieval  -> FAISS over concept embeddings
    2. Graph lookup     -> Neo4j for TBox/ABox structure (semantic types,
                           domain/range, and actual concept-to-concept edges)
    3. Generation       -> an LLM that answers using the retrieved KG context

Run with:
    streamlit run app.py

Configuration is read from environment variables (see .env.example).
"""

import os

import faiss
import numpy as np
import openai
import pandas as pd
import pickle
import streamlit as st
from dotenv import load_dotenv
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

# ─── CONFIG (from environment, never hard-coded) ──────────────────────────────
load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
CONCEPTS_INDEX = os.getenv("CONCEPTS_INDEX", "concepts_index.faiss")
CONCEPTS_META = os.getenv("CONCEPTS_META", "concepts_meta.pkl")
RELATIONS_CSV = os.getenv("RELATIONS_CSV", "kg_relations.csv")

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    st.stop()
if not NEO4J_PASSWORD:
    st.error("NEO4J_PASSWORD is not set. Copy .env.example to .env and fill it in.")
    st.stop()

openai.api_key = OPENAI_API_KEY


# ─── CACHED RESOURCES ─────────────────────────────────────────────────────────
@st.cache_resource
def load_resources():
    """Load the FAISS index, concept metadata, relations, model, and Neo4j driver once."""
    concept_index = faiss.read_index(CONCEPTS_INDEX)

    with open(CONCEPTS_META, "rb") as f:
        meta = pickle.load(f)

    df_rels = pd.read_csv(RELATIONS_CSV)
    model = SentenceTransformer(EMBED_MODEL_NAME)
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    return {
        "concept_index": concept_index,
        "c_uris": meta["uris"],
        "c_texts": meta["texts"],
        "r_uris": df_rels["uri"].tolist(),
        "r_texts": df_rels["text"].tolist(),
        "model": model,
        "driver": driver,
    }


# ─── RETRIEVAL ────────────────────────────────────────────────────────────────
def answer_query(res, user_q, top_concepts=10, top_final=5):
    """Two-stage retrieval.

    Stage 1: find the best-matching concepts for the question.
    Stage 2: pair each candidate concept with every relation, re-embed, and
             rerank to surface the most relevant (concept, relation) combos.
    """
    model = res["model"]
    concept_index = res["concept_index"]
    c_texts, c_uris = res["c_texts"], res["c_uris"]
    r_texts, r_uris = res["r_texts"], res["r_uris"]

    # 1) embed the question
    q_emb = model.encode([user_q], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)

    # 2) retrieve top concepts
    _, top_idxs = concept_index.search(q_emb, top_concepts)
    top_idxs = top_idxs[0]

    # 3) build (concept x relation) combo strings
    combo_txts, combo_meta = [], []
    for ci in top_idxs:
        ct, cu = c_texts[ci], c_uris[ci]
        for rt, ru in zip(r_texts, r_uris):
            combo_txts.append(f"{ct} {rt}")
            combo_meta.append((cu, ru, ct, rt))

    # 4) embed and rerank the combos against the question
    emb2 = model.encode(combo_txts, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(emb2)
    idx2 = faiss.IndexFlatIP(emb2.shape[1])
    idx2.add(emb2)
    scores, combo_idxs = idx2.search(q_emb, top_final)

    # 5) collect the top hits
    hits = []
    for score, combo_i in zip(scores[0], combo_idxs[0]):
        cu, ru, ct, rt = combo_meta[combo_i]
        hits.append(
            {
                "concept_uri": cu,
                "concept_text": ct,
                "relation_uri": ru,
                "relation_text": rt,
                "score": float(score),
            }
        )
    return hits


# ─── GRAPH LOOKUP ─────────────────────────────────────────────────────────────
def fetch_kg_details(driver, hit):
    """Enrich a hit in place with graph structure pulled from Neo4j.

    Populates:
      - subject_semantic_types : list[str]
      - relation_TBox          : str | None
      - relation_domain        : str | None
      - relation_range         : str | None
      - objects                : list[{uri, label, types}]
    """
    with driver.session() as sess:
        # 1) Subject's semantic types (its TBox classes)
        rec = sess.run(
            """
            MATCH (s:Concept {uri:$u})-[:type]->(sty:Class)
            RETURN collect(sty.label) AS semTypes
            """,
            u=hit["concept_uri"],
        ).single()
        hit["subject_semantic_types"] = rec["semTypes"] or []

        # 2) Predicate's TBox / domain / range
        rec = sess.run(
            """
            MATCH (p:ObjectProperty {uri:$r})
            OPTIONAL MATCH (p)-[:subPropertyOf]->(pc:Class)
            OPTIONAL MATCH (p)-[:domain]->(d:Class)
            OPTIONAL MATCH (p)-[:range]->(e:Class)
            RETURN pc.label AS relation_TBox,
                   d.label  AS relation_domain,
                   e.label  AS relation_range
            """,
            r=hit["relation_uri"],
        ).single()
        hit["relation_TBox"] = rec["relation_TBox"]
        hit["relation_domain"] = rec["relation_domain"]
        hit["relation_range"] = rec["relation_range"]

        # 3) Outgoing ABox edges + each object's semantic types
        objs = sess.run(
            """
            MATCH (s:Concept {uri:$u})-[r]->(o:Concept)
            WHERE type(r) = $pred
            RETURN o.uri AS uri, o.label AS label
            """,
            u=hit["concept_uri"],
            pred=hit["relation_text"],
        )

        enriched = []
        for o in objs:
            orec = sess.run(
                """
                MATCH (x:Concept {uri:$u})-[:type]->(sty:Class)
                RETURN collect(sty.label) AS types
                """,
                u=o["uri"],
            ).single()
            enriched.append(
                {"uri": o["uri"], "label": o["label"], "types": orec["types"] or []}
            )

        hit["objects"] = enriched


# ─── GENERATION ───────────────────────────────────────────────────────────────
def call_llm(system_prompt, user_prompt):
    """Send a system+user prompt to the LLM and return the reply text."""
    resp = openai.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=600,
    )
    return resp.choices[0].message.content.strip()


def build_user_prompt(hit, question):
    objects_section = "\n".join(
        f"- {o['label']} [{', '.join(o.get('types', []))}] ({o['uri']})"
        for o in hit["objects"]
    )
    return f"""
Concept: {hit['concept_text']} ({hit['concept_uri']})
Subject TBox: {', '.join(hit['subject_semantic_types'])}

Relation: {hit['relation_text']} ({hit['relation_uri']})
Relation TBox: {hit['relation_TBox']}
Domain/Range: {hit['relation_domain']} / {hit['relation_range']}

Objects:
{objects_section}

Question: {question}
"""


# ─── STREAMLIT UI ─────────────────────────────────────────────────────────────
def main():
    st.set_page_config(page_title="KG-Backed Medical QA", layout="wide")
    st.title("📚 Knowledge-Graph-Backed Medical QA")
    st.caption(
        "Ask about drug treatments and contraindications. Answers are grounded "
        "in a medical knowledge graph (UMLS MED-RT) via FAISS retrieval + Neo4j."
    )

    res = load_resources()

    question = st.text_input("❓ Enter your question")
    if not (st.button("Ask") and question):
        return

    hits = answer_query(res, question, top_concepts=10, top_final=5)
    if not hits:
        st.warning("❌ No concept candidates found in the KG.")
        return

    top = hits[0]
    fetch_kg_details(res["driver"], top)

    if not top["objects"]:
        st.info("ℹ️ Your requested data does not exist in the KG.")
        return

    # Raw KG retrieval
    st.subheader("🔍 KG Retrieval")
    st.write("**Concept:**", top["concept_text"], f"({top['concept_uri']})")
    st.write("**Semantic Types:**", top["subject_semantic_types"])
    st.write("**Relation:**", top["relation_text"], f"({top['relation_uri']})")
    st.write("**Relation TBox:**", top["relation_TBox"])
    st.write("**Domain / Range:**", top["relation_domain"], "/", top["relation_range"])

    df_objs = pd.DataFrame(
        [
            {
                "Label": o["label"],
                "URI": o["uri"],
                "TBox": ", ".join(o.get("types", [])) or "—",
            }
            for o in top["objects"]
        ]
    )
    st.subheader("🔗 Objects (with TBox / semantic types)")
    st.table(df_objs)

    # LLM answer
    system_prompt = (
        "You are a knowledgeable medical assistant. Use the knowledge-graph "
        "context below to answer the question, explaining each item in detail. "
        "Only use the provided context; do not invent facts."
    )
    answer = call_llm(system_prompt, build_user_prompt(top, question))

    st.subheader("🤖 LLM Answer")
    st.write(answer)


if __name__ == "__main__":
    main()
