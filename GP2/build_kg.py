"""
Build the medical knowledge graph from UMLS MED-RT source files.
================================================================

Reads the raw UMLS RRF files, filters to MED-RT treatment and
contraindication relations, and serializes an RDF/OWL knowledge graph
(TBox + ABox) to Turtle.

Inputs (place in the same directory or pass --data-dir):
    MRCONSO.RRF   concept names
    MRREL.RRF     relations between concepts
    MRSTY.RRF     semantic types

Output:
    medrt_kg.ttl  the serialized knowledge graph

Usage:
    python build_kg.py --data-dir ./umls --out medrt_kg.ttl

NOTE: UMLS source files require a (free) UMLS license and are not
redistributed in this repo.
"""

import argparse
import re

import pandas as pd
from rdflib import Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef
from tqdm import tqdm

EX = Namespace("http://example.org/medrt/")

TREATMENT_RELS = [
    "may_be_treated_by", "may_treat", "has_therapeutic_class",
    "therapeutic_class_of", "may_prevent", "may_be_prevented_by",
    "effect_may_be_inhibited_by", "may_inhibit_effect_of",
]

CONTRA_RELS = [
    "has_contraindicated_drug", "has_contraindicated_class",
    "has_contraindicated_mechanism_of_action",
    "has_contraindicated_physiologic_effect", "contraindicated_class_of",
    "contraindicated_mechanism_of_action_of",
    "contraindicated_physiologic_effect_of", "contraindicated_with_disease",
]


def clean_uri(name: str) -> str:
    """Strip characters that are invalid inside a URI."""
    name = str(name)
    name = re.sub(r'[<>"{}|\\^`]', "", name)
    return name.replace("(", "_").replace(")", "_").replace(" ", "_")


def uri_for(label: str) -> URIRef:
    return EX[clean_uri(label)]


def load_sources(data_dir: str):
    """Load and filter the UMLS RRF files down to the MED-RT subset."""
    concepts = pd.read_csv(
        f"{data_dir}/MRCONSO.RRF", sep="|", header=None,
        usecols=[0, 1, 14], names=["CUI", "LAT", "STR"],
    )
    concepts = (
        concepts[concepts["LAT"] == "ENG"]
        .drop_duplicates(subset=["CUI"])
        .reset_index(drop=True)
    )

    relations = pd.read_csv(
        f"{data_dir}/MRREL.RRF", sep="|", header=None,
        usecols=[0, 4, 7, 10], names=["CUI1", "CUI2", "RELA", "SAB"],
    )
    edges = relations[relations["SAB"] == "MED-RT"].dropna(subset=["RELA"])
    edges = edges[edges["RELA"].isin(TREATMENT_RELS + CONTRA_RELS)].reset_index(drop=True)

    sty = pd.read_csv(
        f"{data_dir}/MRSTY.RRF", sep="|", header=None,
        usecols=[0, 1, 3], names=["CUI", "TUI", "STY"],
    )

    cui_to_str = dict(zip(concepts["CUI"], concepts["STR"]))
    return cui_to_str, edges, sty


def build_graph(cui_to_str, edges, sty) -> Graph:
    g = Graph()
    g.bind("ex", EX)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("rdf", RDF)

    concept_class = EX["Concept"]
    g.add((concept_class, RDF.type, OWL.Class))
    g.add((concept_class, RDFS.label, Literal("Concept")))

    # TBox: semantic types as OWL classes
    for sty_name in tqdm(sty["STY"].unique(), desc="TBox: semantic types"):
        class_uri = uri_for(sty_name)
        g.add((class_uri, RDF.type, OWL.Class))
        g.add((class_uri, RDFS.label, Literal(sty_name)))
        g.add((class_uri, RDFS.subClassOf, concept_class))

    # TBox: relation category classes
    treatment_class = uri_for("TreatmentRelation")
    g.add((treatment_class, RDF.type, OWL.Class))
    g.add((treatment_class, RDFS.label, Literal("TreatmentRelation")))

    contra_class = uri_for("ContraindicationRelation")
    g.add((contra_class, RDF.type, OWL.Class))
    g.add((contra_class, RDFS.label, Literal("ContraindicationRelation")))

    # TBox: relation properties
    for rels, parent in [(TREATMENT_RELS, treatment_class), (CONTRA_RELS, contra_class)]:
        for r in tqdm(rels, desc=f"TBox: {parent}"):
            p_uri = uri_for(r)
            g.add((p_uri, RDF.type, OWL.ObjectProperty))
            g.add((p_uri, RDFS.label, Literal(r)))
            g.add((p_uri, RDFS.domain, concept_class))
            g.add((p_uri, RDFS.range, concept_class))
            g.add((p_uri, RDFS.subPropertyOf, parent))

    # ABox: concept instances + their semantic types
    for _, row in tqdm(sty.iterrows(), total=sty.shape[0], desc="ABox: instances"):
        label = cui_to_str.get(row["CUI"])
        if not label:
            continue
        concept_uri = uri_for(row["CUI"])
        g.add((concept_uri, RDF.type, concept_class))
        g.add((concept_uri, RDF.type, uri_for(row["STY"])))
        g.add((concept_uri, RDFS.label, Literal(label)))

    # ABox: relations between concepts
    for _, row in tqdm(edges.iterrows(), total=edges.shape[0], desc="ABox: relations"):
        c1, c2 = row["CUI1"], row["CUI2"]
        if c1 not in cui_to_str or c2 not in cui_to_str:
            continue
        g.add((uri_for(c1), uri_for(row["RELA"]), uri_for(c2)))

    return g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=".", help="Directory with the .RRF files")
    parser.add_argument("--out", default="medrt_kg.ttl", help="Output Turtle file")
    args = parser.parse_args()

    cui_to_str, edges, sty = load_sources(args.data_dir)
    g = build_graph(cui_to_str, edges, sty)
    g.serialize(destination=args.out, format="turtle")
    print(f"✅ Wrote {len(g)} triples to {args.out}")


if __name__ == "__main__":
    main()
