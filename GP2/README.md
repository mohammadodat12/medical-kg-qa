# 🧬 Knowledge-Graph-Backed Medical QA

A retrieval-augmented question-answering system over a **medical knowledge graph** built from the UMLS **MED-RT** ontology. It answers questions about drug treatments and contraindications by grounding a large language model in structured graph facts rather than letting it answer from memory alone.

The pipeline combines three layers:

1. **Dense retrieval** — a FAISS index over concept embeddings finds the concepts most relevant to the question.
2. **Graph lookup** — Neo4j supplies the structure around each concept: its semantic types, the domain/range of each relation, and the actual concept-to-concept edges (the grounded facts).
3. **Generation** — an LLM produces the final answer using only the retrieved graph context.

## 🧠 Why a knowledge graph?

General LLMs hallucinate medical relationships. By retrieving real edges from a curated ontology (e.g. *which drugs may treat a condition*, *which drugs are contraindicated*), the model answers from verifiable structure instead of guessing. The graph separates:

- **TBox** (the schema): semantic-type classes, relation categories (`TreatmentRelation`, `ContraindicationRelation`), and each relation's domain/range.
- **ABox** (the instances): individual medical concepts and the typed edges between them.

## 🏗️ Architecture

```
Question
   │
   ▼
[ Embed question ] ──► FAISS concept index ──► top-k concepts
   │                                                │
   │                          rerank (concept × relation) combos
   ▼                                                │
[ Best (concept, relation) hit ]                    │
   │                                                ▼
   └──────────────► Neo4j ──► semantic types, domain/range, object edges
                       │
                       ▼
              [ LLM answer grounded in graph context ]
```

## 📂 Project structure

```
.
├── app.py             # Streamlit QA app (retrieval + graph lookup + LLM)
├── build_kg.py        # Builds the RDF/OWL knowledge graph from UMLS RRF files
├── requirements.txt
├── .env.example       # Configuration template (copy to .env)
└── README.md
```

## 🚀 Setup

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# then edit .env with your OpenAI key and Neo4j credentials
```

All secrets are read from environment variables — nothing is hard-coded.

### 3. Build the knowledge graph

The UMLS source files (`MRCONSO.RRF`, `MRREL.RRF`, `MRSTY.RRF`) require a free [UMLS license](https://www.nlm.nih.gov/research/umls/) and are **not** included in this repo.

```bash
python build_kg.py --data-dir ./umls --out medrt_kg.ttl
```

Load the resulting graph into Neo4j, and prepare the retrieval artifacts referenced in `.env` (`concepts_index.faiss`, `concepts_meta.pkl`, `kg_relations.csv`).

### 4. Run the app

```bash
streamlit run app.py
```

## 🛠️ Tech stack

Python · Streamlit · Neo4j · FAISS · Sentence-Transformers · RDFLib · OpenAI API

## 🔎 Example

Ask *"What drugs may treat hypertension?"* and the app:

1. Retrieves the closest matching concept (hypertension) and relation (`may_be_treated_by`).
2. Pulls the actual treating-drug edges and their semantic types from Neo4j.
3. Returns both the raw graph evidence (in a table) and a natural-language explanation grounded in that evidence.

## ⚠️ Disclaimer

This is a technical demonstration of graph-grounded retrieval, not a medical device. It is **not** intended for clinical use or medical advice.
