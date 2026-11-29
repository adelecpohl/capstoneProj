from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
import argparse
import config

@dataclass
class Config:
    table_path: Path
    embeddings_npz: Path
    chroma_dir: Path
    collection_name: str


# Columns copied into Chroma metadata. has_* and age_* columns are added
# automatically. Anything else (prob_* columns, occasion_true) stays in the CSV.
METADATA_COLUMNS = [
    "tape_id", "segment_path", "start_s", "end_s",
    "date_int", "year", "month",
    "occasion_pred", "pred_confidence", "pred_source",
    "found_birthday", "people",
]


# Load the table
def load_table(path):
    # WHY dtype=str for segment_id: IDs like "2446683-05-Scene-001" must stay
    # exact strings, since they are both the Chroma id and the .npy file name.

    col_data_types = {"segment_id": str,
                      "tape_id": str,
                      "year": "Int64",
                      "month": "Int64",
                      "date_int": "Int64"}
    
    table = pd.read_csv(path, dtype=col_data_types)
    if table["segment_id"].duplicated().any():
        raise ValueError("segment_id is not unique in the merged table")

    return table

# Load embeddings, row-aligned with the table
def load_embeddings(table, embs_npz_path):
    """Return (embeddings, kept_table). Rows without a cached embedding are
    dropped from BOTH, so row i of the matrix always belongs to row i of the table."""
    
    with np.load(embs_npz_path) as embs:
        X, seg_ids = embs["X"], embs["segment_id"]
        X = X.astype(np.float32)
        seg_ids = seg_ids.astype(str)

    row_of = {seg_id: i for i, seg_id in enumerate(seg_ids)}
    rows = table["segment_id"].map(row_of)            # NaN where the id isn't in the npz

    # Segments that did not have embeddings
    not_cached = table.loc[rows.isna(), "segment_id"].tolist()
    # Segments that did have embeddings
    found = rows.notna().to_numpy()
    vectors = X[rows[found].astype(int).to_numpy()]

    # eventClassification writes a row of NaN for segments where no frames decoded
    usable = np.isfinite(vectors).all(axis=1)
    # Segments that had embeddings, but no frames decoded
    no_frames = table.loc[found, "segment_id"][~usable].tolist()

    if not_cached:
        print(f"Skipping {len(not_cached)} segments not in {embs_npz_path.name}: {not_cached}")
    if no_frames:
        print(f"Skipping {len(no_frames)} segments with NaN embeddings (no frames): {no_frames}")

    keep = found.copy()
    keep[found] = usable
    vectors = vectors[usable]
    # Already unit length from eventClassification; re-normalizing is a cheap safeguard
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors, table[keep].reset_index(drop=True)

# Convert each row into a Chroma metadata dict
def to_metadata(row, columns):
    """Chroma accepts plain str/int/float/bool. It rejects numpy types
    (np.int64, np.bool_) and None, so convert, and leave missing values out."""
    meta = {}
    for col in columns:
        value = row[col]
        if pd.isna(value):
            # WHY omit instead of a sentinel like -1: a missing key never
            # matches a filter, while -1 would wrongly match "age < 3".
            continue
        if isinstance(value, np.generic):
            # Get the equivalent Python object from the numpy object
            value = value.item()             
        meta[col] = value
    return meta


def metadata_columns(table):
    flags = [c for c in table.columns if c.startswith(("has_", "age_", "stage_"))]
    return [c for c in METADATA_COLUMNS if c in table.columns] + flags


# Create the collection and add everything
def build_collection(cfg, table, embeddings):
    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))

    # WHY rebuild from scratch: the CSV is the source of truth. Deleting and
    # recreating means a rerun never leaves stale segments behind.
    if cfg.collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(cfg.collection_name)

    # Use Hierarchical Navigable Smalle World (HNSW) index.
    # space defined the distance function of the embeddings space.
    # Use cosine similarity with text embeddings.
    collection = client.create_collection(
        name=cfg.collection_name,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )                           

    cols = metadata_columns(table)
    collection_metadatas = [to_metadata(row, cols) for _, row in table.iterrows()]
    collection_documents = table["text"].fillna("").astype(str).tolist()

    collection.add(
        ids=table["segment_id"].tolist(),
        embeddings=embeddings,
        metadatas=collection_metadatas,
        documents=collection_documents,
    )
    return collection


# Check the result
def verify(collection, table, embeddings):
    assert collection.count() == len(table), "Row count mismatch after add"

    # A segment's own embedding should come back as its nearest neighbour.
    first = table["segment_id"].iloc[0]
    hit = collection.query(query_embeddings=embeddings[:1], n_results=1)
    assert hit["ids"][0][0] == first, "Self-query did not return the same segment"

    sample = collection.get(ids=[first], include=["metadatas", "documents"])
    print(f"Added {collection.count()} segments. Example metadata for {first}:")
    print(sample["metadatas"][0])

def setup_chroma(args):

    cfg = Config(table_path=args.table,
                 embeddings_npz=args.clip_embeddings,
                 chroma_dir=args.chroma,
                 collection_name=args.collection)

    table = load_table(cfg.table_path)
    embeddings, table = load_embeddings(table, cfg.embeddings_npz)
    collection = build_collection(cfg, table, embeddings)
    verify(collection, table, embeddings)


def main(argv=None):

    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument("--table", default=config.SEGMENT_TABLE, help="path to segment table")
    parser.add_argument("--clip-embeddings", default=f"{config.CLIP_EMBS_DIR}/embeddings.npz",
                        help="path to CLIP embeddings")
    parser.add_argument("--chroma", default=config.CHROMA_DIR, help="directory for ChromaDB")
    parser.add_argument("--collection", default=config.COLLECTION_NAME,
                        help="name of ChromaDB collection")
    args = parser.parse_args(argv)

    setup_chroma(args)

if __name__ == "__main__":
    main()