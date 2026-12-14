"""Genereaza date SINTETICE minuscule pentru teste locale (fara Azure, fara descarcari).

ATENTIE: abstractele sunt generate din sabloane; nu sunt articole reale si nu au voie sa
apara ca rezultate in paper. Taxonomia e un fragment inventat, in formatul CSO.

Rulare:  python sample_data/make_sample.py
"""
import csv
import json
import random
from pathlib import Path

OUT = Path(__file__).parent
T = "https://cso.kmi.open.ac.uk/topics/"
SUPER = "http://cso.kmi.open.ac.uk/schema/cso#superTopicOf"
REL_EQ = "http://cso.kmi.open.ac.uk/schema/cso#relatedEquivalent"
PREF_EQ = "http://cso.kmi.open.ac.uk/schema/cso#preferentialEquivalent"
LABEL = "http://www.w3.org/2000/01/rdf-schema#label"

TREE = {
    "computer_science": ["artificial_intelligence", "information_retrieval", "databases", "distributed_systems"],
    "artificial_intelligence": ["machine_learning", "natural_language_processing", "computer_vision",
                                "knowledge_representation"],
    "machine_learning": ["deep_learning", "reinforcement_learning", "supervised_learning",
                         "unsupervised_learning", "federated_learning"],
    "deep_learning": ["convolutional_neural_networks", "recurrent_neural_networks",
                      "generative_adversarial_networks", "graph_neural_networks"],
    "reinforcement_learning": ["deep_reinforcement_learning", "multi-agent_reinforcement_learning"],
    "unsupervised_learning": ["clustering"],
    "natural_language_processing": ["machine_translation", "sentiment_analysis", "question_answering",
                                    "named_entity_recognition", "language_model"],
    "computer_vision": ["object_detection", "image_segmentation", "image_classification"],
    "knowledge_representation": ["ontology", "knowledge_graph"],
    "information_retrieval": ["recommender_systems", "search_engines"],
    "databases": ["query_processing", "data_integration"],
    "distributed_systems": ["cloud_computing", "peer-to-peer_systems"],
}
EQUIV = [("recommendation_systems", "recommender_systems"), ("ontologies", "ontology")]

KNOWN_TERMS = [t.replace("_", " ") for kids in TREE.values() for t in kids]
NEW_TERMS = ["retrieval-augmented generation", "large language model", "vision transformer",
             "prompt engineering", "diffusion model", "contrastive learning"]
TEMPLATES = [
    "We propose a {a} approach for {b}. Our {a} method improves {b} on standard benchmarks.",
    "This paper studies {a} in the context of {b}. Experiments show that {a} outperforms baselines.",
    "Recent advances in {a} enable new applications of {b}. We combine {a} with {b} for robust results.",
    "We present a survey of {a}. We discuss how {a} relates to {b} and outline open challenges.",
]


def main(seed: int = 7, n: int = 120) -> None:
    rng = random.Random(seed)
    with open(OUT / "cso_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        for parent, kids in TREE.items():
            for k in kids:
                w.writerow([f"<{T}{parent}>", f"<{SUPER}>", f"<{T}{k}>"])
        for a, b in EQUIV:
            w.writerow([f"<{T}{a}>", f"<{REL_EQ}>", f"<{T}{b}>"])
            w.writerow([f"<{T}{a}>", f"<{PREF_EQ}>", f"<{T}{b}>"])
        w.writerow([f"<{T}language_model>", f"<{LABEL}>", "language models"])

    terms = KNOWN_TERMS + NEW_TERMS * 3
    with open(OUT / "arxiv_sample.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            a, b = rng.sample(terms, 2)
            abstract = " ".join(rng.choice(TEMPLATES).format(a=a, b=b) for _ in range(2))
            year = rng.randint(2016, 2025)
            rec = {"id": f"sample.{i:05d}", "title": f"Synthetic paper {i}", "categories": "cs.LG cs.AI",
                   "abstract": abstract, "update_date": f"{year}-06-01",
                   "versions": [{"version": "v1", "created": f"Mon, 1 Jun {year} 10:00:00 GMT"}]}
            f.write(json.dumps(rec) + "\n")
    print("scris:", OUT / "cso_sample.csv", OUT / "arxiv_sample.jsonl")


if __name__ == "__main__":
    main()
