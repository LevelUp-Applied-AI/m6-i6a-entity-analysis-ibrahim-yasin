"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import spacy


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    # TODO: Load the CSV and return the DataFrame unchanged
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    # TODO: Copy df, apply unicodedata.normalize('NFC', t) to each
    #       text, branch on language for English vs. Arabic handling,
    #       write results into a new `processed_text` column
    
    df_copy = df.copy()

    def process_row(row):
        text = row["text"]

        if not isinstance(text, str):
            return ""

        normalized_text = unicodedata.normalize("NFC", text)

        if row["language"] == "en":
            return normalized_text

        if row["language"] == "ar":
            return normalized_text

        return normalized_text

    df_copy["processed_text"] = df_copy.apply(process_row, axis=1)

    return df_copy

def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to language == 'en', process each text with nlp,
    #       collect entities into rows, return as a DataFrame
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
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    # TODO: Count entity frequencies (top 20), compute label totals,
    #       build co-occurrence pairs, and join on articles_df.id to
    #       compute per-category entity-label counts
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
        .sort_values("co_count", ascending=False)
        .query("co_count >= 2")
        .head(50)
    )
    per_category = (
        entity_df.merge(articles_df[["id", "category"]], left_on="text_id", right_on="id")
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
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        output_path: File path to save the chart.
    """
    top_entities = stats["top_entities"].copy()

    # Sort so the highest appears at the top
    top_entities = top_entities.sort_values("count", ascending=True)

    # Create color mapping by entity label
    labels = top_entities["entity_label"].unique()
    cmap = plt.get_cmap("tab10")
    color_map = {
        label: cmap(i % 10)
        for i, label in enumerate(labels)
    }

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

    # Legend for entity types
    legend_items = [
        Patch(facecolor=color_map[label], label=label)
        for label in labels
    ]
    plt.legend(
        handles=legend_items,
        title="Entity Type",
        loc="lower right"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()



def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings."""
    report = "Entity Analysis Report\n"
    report += "=" * 50 + "\n\n"

    # Entity counts per type
    report += "Entity Counts by Type:\n"
    for label, count in stats["label_counts"].items():
        report += f"- {label}: {count}\n"

    # Top 5 most frequent entities
    report += "\nTop 5 Most Frequent Entities:\n"
    for _, row in stats["top_entities"].head(5).iterrows():
        report += (
            f"- {row['entity_text']} "
            f"({row['entity_label']}): {row['count']}\n"
        )

    # Top 3 co-occurring pairs
    report += "\nTop 3 Co-occurring Entity Pairs:\n"
    if co_occurrence is not None and not co_occurrence.empty:
        for _, row in co_occurrence.head(3).iterrows():
            if "entity_a" in row.index and "entity_b" in row.index:
                entity_a = row["entity_a"]
                entity_b = row["entity_b"]
            else:
                entity_a = row["entity_text_x"]
                entity_b = row["entity_text_y"]

            report += (
                f"- {entity_a} & {entity_b}: "
                f"{row['co_count']} co-occurrences\n"
            )
    else:
        report += "- No repeated co-occurring pairs found.\n"

    # Summary paragraph
    total_entities = sum(stats["label_counts"].values())
    most_common_label = max(
        stats["label_counts"],
        key=stats["label_counts"].get
    )

    top_entity = stats["top_entities"].iloc[0]

    report += "\nSummary:\n"
    report += (
        f"The analysis extracted {total_entities} entities from the corpus. "
        f"The most common entity type was {most_common_label}. "
        f"The most frequent entity was {top_entity['entity_text']} "
        f"({top_entity['entity_label']}), appearing {top_entity['count']} times. "
    )

    if co_occurrence is not None and not co_occurrence.empty:
        first_pair = co_occurrence.iloc[0]

        if "entity_a" in first_pair.index and "entity_b" in first_pair.index:
            entity_a = first_pair["entity_a"]
            entity_b = first_pair["entity_b"]
        else:
            entity_a = first_pair["entity_text_x"]
            entity_b = first_pair["entity_text_y"]

        report += (
            f"The strongest co-occurrence pattern was between {entity_a} "
            f"and {entity_b}, suggesting a repeated relationship in the "
            f"climate articles."
        )
    else:
        report += "No strong repeated co-occurrence patterns were found."

    return report

if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)
