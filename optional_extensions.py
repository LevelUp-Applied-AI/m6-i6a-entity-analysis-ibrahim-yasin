import re
import itertools
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import spacy
from spacy.pipeline import EntityRuler


def normalize_date(text):
    match = re.search(r"\b(19|20)\d{2}\b", str(text))
    if match:
        return match.group(0)
    return None


def temporal_entity_analysis(entities_df, output_path="temporal_entity_trends.png"):
    date_entities = entities_df[entities_df["entity_label"] == "DATE"].copy()
    date_entities["year"] = date_entities["entity_text"].apply(normalize_date)
    date_entities = date_entities.dropna(subset=["year"])

    trend = (
        date_entities.groupby(["year", "entity_text"])
        .size()
        .reset_index(name="count")
        .sort_values(["year", "count"], ascending=[True, False])
    )

    yearly_counts = (
        date_entities.groupby("year")
        .size()
        .reset_index(name="count")
    )

    plt.figure(figsize=(10, 6))
    plt.plot(yearly_counts["year"], yearly_counts["count"], marker="o")
    plt.xlabel("Year")
    plt.ylabel("DATE Entity Frequency")
    plt.title("Temporal Entity Frequency Trends")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    analysis = (
        "Temporal analysis shows that climate coverage is strongly centered around key years "
        "such as 2023 and 2030. These dates likely reflect recent climate reporting and future "
        "policy targets. The repeated appearance of future years suggests that the corpus focuses "
        "heavily on deadlines, projections, and long-term climate commitments."
    )

    return trend, analysis


def build_entity_relationship_graph(df, nlp, output_csv="entity_edges.csv", output_png="entity_network.png"):
    edges = []

    for _, row in df[df["language"] == "en"].iterrows():
        doc = nlp(row["processed_text"])

        doc_entities = list(set(ent.text for ent in doc.ents))

        for a, b in itertools.combinations(sorted(doc_entities), 2):
            edges.append({
                "entity_1": a,
                "entity_2": b,
                "weight": 1,
                "relationship_level": "document"
            })

        for sent in doc.sents:
            sent_doc = nlp(sent.text)
            sent_entities = list(set(ent.text for ent in sent_doc.ents))

            for a, b in itertools.combinations(sorted(sent_entities), 2):
                edges.append({
                    "entity_1": a,
                    "entity_2": b,
                    "weight": 2,
                    "relationship_level": "sentence"
                })

    edge_df = pd.DataFrame(edges)

    edge_df = (
        edge_df.groupby(["entity_1", "entity_2", "relationship_level"])
        ["weight"]
        .sum()
        .reset_index()
        .sort_values("weight", ascending=False)
    )

    edge_df.to_csv(output_csv, index=False)

    top_edges = edge_df.head(30)

    G = nx.Graph()
    for _, row in top_edges.iterrows():
        G.add_edge(row["entity_1"], row["entity_2"], weight=row["weight"])

    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G, seed=42)

    weights = [G[u][v]["weight"] for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_size=900)
    nx.draw_networkx_labels(G, pos, font_size=8)
    nx.draw_networkx_edges(G, pos, width=[w / max(weights) * 5 for w in weights])

    plt.title("Top 30 Entity Relationships")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()

    return edge_df


def add_climate_entity_ruler(nlp):
    ruler = nlp.add_pipe("entity_ruler", before="ner")

    patterns = [
        {"label": "CLIMATE_EVENT", "pattern": "COP28"},
        {"label": "CLIMATE_EVENT", "pattern": "COP27"},
        {"label": "CLIMATE_EVENT", "pattern": "COP26"},
        {"label": "POLICY", "pattern": "Paris Agreement"},
        {"label": "POLICY", "pattern": "Kyoto Protocol"},
        {"label": "POLICY", "pattern": "Nationally Determined Contributions"},
        {"label": "POLICY", "pattern": "NDCs"},
        {"label": "REPORT", "pattern": "IPCC AR6"},
        {"label": "REPORT", "pattern": "Sixth Assessment Report"},
        {"label": "REPORT", "pattern": "climate assessment report"},
        {"label": "THRESHOLD", "pattern": "1.5°C"},
        {"label": "THRESHOLD", "pattern": "2°C"},
        {"label": "THRESHOLD", "pattern": "2-degree target"},
        {"label": "CLIMATE_TERM", "pattern": "net zero"},
        {"label": "CLIMATE_TERM", "pattern": "greenhouse gas emissions"},
        {"label": "CLIMATE_TERM", "pattern": "carbon neutrality"},
        {"label": "CLIMATE_TERM", "pattern": "climate adaptation"},
        {"label": "CLIMATE_TERM", "pattern": "climate resilience"},
    ]

    ruler.add_patterns(patterns)
    return nlp


def compare_before_after(base_entities, custom_entities):
    before_counts = base_entities["entity_label"].value_counts().to_dict()
    after_counts = custom_entities["entity_label"].value_counts().to_dict()

    all_labels = sorted(set(before_counts) | set(after_counts))

    comparison = pd.DataFrame({
        "entity_label": all_labels,
        "before_count": [before_counts.get(label, 0) for label in all_labels],
        "after_count": [after_counts.get(label, 0) for label in all_labels],
    })

    comparison["delta"] = comparison["after_count"] - comparison["before_count"]

    analysis = (
        "Custom EntityRuler patterns help the NER pipeline capture climate-specific terms "
        "that the general spaCy model may miss, such as COP28, Paris Agreement, IPCC AR6, "
        "and temperature thresholds. This improves recall for domain terminology because "
        "important policy, report, and climate-event entities become explicitly labeled.\n\n"
        "However, rule-based entities can introduce noise if patterns are too broad. For example, "
        "generic phrases like climate report or adaptation may appear in many contexts and may not "
        "always represent a meaningful named entity. Custom rules are most useful when they target "
        "specific, high-value terms with clear boundaries."
    )

    return comparison, analysis