import unicodedata
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import spacy

from optional_extensions import (
    temporal_entity_analysis,
    build_entity_relationship_graph,
    add_climate_entity_ruler,
    compare_before_after
)


def load_corpus(filepath="data/climate_articles.csv"):
    return pd.read_csv(filepath)


def preprocess_corpus(df):
    df_copy = df.copy()

    def process_row(row):
        text = row["text"]

        if not isinstance(text, str):
            return ""

        return unicodedata.normalize("NFC", text)

    df_copy["processed_text"] = df_copy.apply(process_row, axis=1)
    return df_copy


def run_ner_pipeline(df, nlp):
    entities = []

    for _, row in df[df["language"] == "en"].iterrows():
        doc = nlp(row["processed_text"])

        for ent in doc.ents:
            entities.append({
                "text_id": row["id"],
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(entities)


def aggregate_entity_stats(entity_df, articles_df):
    top_entities = (
        entity_df.groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
    )

    label_counts = entity_df["entity_label"].value_counts().to_dict()

    co_occurrence = (
        entity_df.merge(entity_df, on="text_id")
        .query("entity_text_x < entity_text_y")
        .groupby(["entity_text_x", "entity_text_y"])
        .size()
        .reset_index(name="co_count")
        .rename(columns={
            "entity_text_x": "entity_a",
            "entity_text_y": "entity_b"
        })
        .sort_values("co_count", ascending=False)
        .query("co_count >= 2")
        .head(50)
    )

    per_category = (
        entity_df.merge(
            articles_df[["id", "category"]],
            left_on="text_id",
            right_on="id"
        )
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
    )

    return {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    top_entities = stats["top_entities"].copy()
    top_entities = top_entities.sort_values("count", ascending=True)

    labels = top_entities["entity_label"].unique()
    cmap = plt.get_cmap("tab10")

    color_map = {label: cmap(i % 10) for i, label in enumerate(labels)}
    colors = top_entities["entity_label"].map(color_map)

    plt.figure(figsize=(12, 8))

    plt.barh(
        top_entities["entity_text"],
        top_entities["count"],
        color=colors
    )

    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.title("Top 20 Entities by Frequency")

    legend_items = [
        Patch(facecolor=color_map[label], label=label)
        for label in labels
    ]

    plt.legend(handles=legend_items, title="Entity Type")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def generate_report(stats, co_occurrence):
    report = "Entity Analysis Report\n"
    report += "=" * 50 + "\n\n"

    report += "Entity Counts by Type:\n"
    for label, count in stats["label_counts"].items():
        report += f"- {label}: {count}\n"

    report += "\nTop 5 Most Frequent Entities:\n"
    for _, row in stats["top_entities"].head(5).iterrows():
        report += f"- {row['entity_text']} ({row['entity_label']}): {row['count']}\n"

    report += "\nTop 3 Co-occurring Entity Pairs:\n"
    if not co_occurrence.empty:
        for _, row in co_occurrence.head(3).iterrows():
            report += f"- {row['entity_a']} & {row['entity_b']}: {row['co_count']} co-occurrences\n"

    total = sum(stats["label_counts"].values())
    top_label = max(stats["label_counts"], key=stats["label_counts"].get)
    top_entity = stats["top_entities"].iloc[0]

    report += "\nSummary:\n"
    report += (
        f"The analysis extracted {total} entities. "
        f"The most common entity type was {top_label}. "
        f"The most frequent entity was {top_entity['entity_text']} "
        f"({top_entity['entity_label']}) appearing {top_entity['count']} times."
    )

    return report


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    raw = load_corpus()
    corpus = preprocess_corpus(raw)

    print(f"Corpus: {len(corpus)} articles")

    entities = run_ner_pipeline(corpus, nlp)
    print(f"Extracted {len(entities)} entities")

    stats = aggregate_entity_stats(entities, corpus)

    visualize_entity_distribution(stats)
    print("Visualization saved")

    report = generate_report(stats, stats["co_occurrence"])
    print("\n" + "=" * 50)
    print(report)

    print("\n--- Optional Extensions ---")

    trend, temporal_analysis = temporal_entity_analysis(entities)
    print("\nTemporal Analysis:")
    print(temporal_analysis)

    edge_df = build_entity_relationship_graph(corpus, nlp)
    print("\nTop Relationships:")
    print(edge_df.head())

    custom_nlp = spacy.load("en_core_web_sm")
    custom_nlp = add_climate_entity_ruler(custom_nlp)

    custom_entities = run_ner_pipeline(corpus, custom_nlp)

    comparison, ruler_analysis = compare_before_after(
        entities,
        custom_entities
    )

    print("\nEntityRuler Comparison:")
    print(comparison)

    print("\nEntityRuler Analysis:")
    print(ruler_analysis)