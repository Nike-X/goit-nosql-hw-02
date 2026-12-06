from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

def main():
    # Read data from parquet
    parent_dir = Path(__file__).resolve().parents[1]

    print("Reading and preprocessing data...")

    data = pd.read_parquet(parent_dir / "data" / "arxiv_subset.parquet")

    # Prepare list of sentences for embedding
    data["sentences"] = data["title"] + " [SEP] " + data["abstract"]

    sentences = data["sentences"].to_list()

    # Prepare a model and perform embedding. Make take a few minutes
    print("Preparing embedding model, it may take some time...")

    model = SentenceTransformer("allenai/specter2_base")

    print("Embedding sentences...")

    embeddings = model.encode(sentences, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    print(f"Total number of embedded sentences: {len(embeddings)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Euclidean (L2) norm of the first embedding: {np.linalg.norm(embeddings[0])}")

    # Save embeddings as .npy file
    emb_file_path = Path(parent_dir / "embeddings/embeddings.npy")

    emb_file_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(emb_file_path, embeddings)

    print(f"Embeddings successfully saved as {emb_file_path}")

if __name__ == "__main__":
    main()