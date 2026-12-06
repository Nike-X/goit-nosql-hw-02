import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
EMBEDDINGS_FILE = os.path.join(parent_dir, "embeddings/embeddings.npy")
SUBSET_FILE = os.path.join(parent_dir, "data/arxiv_subset.parquet")
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
METRIC = "euclidean"
BATCH_SIZE = 200
INDEX_UPDATE_TIMEOUT = 300  # seconds
INDEX_CHECK_INTERVAL = 5   # seconds

def check_create_index(pc, index_name, dimension, metric):
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    index = pc.Index(index_name)

    return index

def prepare_metadata(data):
    data = data.rename(columns={"id": "arxiv_id"})
    data["abstract"] = data["abstract"].astype("string").str[:500]
    data["authors"] = data["authors"].astype("string").str[:200]

    # Convert DataFrame to the list of dictionaries
    metadata = data.to_dict(orient="records")

    return metadata


def main():
    # Check if index exists, if not - create it
    print(f"Connect to Pinecone and create {INDEX_NAME} index, if not exists.")

    pc = Pinecone(api_key=PINECONE_API_KEY)

    index = check_create_index(pc, INDEX_NAME, VECTOR_DIM, METRIC)

    print("Done!\n")

    # Load data from files and prepare list of vectors to upsert into DB
    # Each vector should contain:
    # - unique ID (we will use custom strings)
    # - embedding value (as a Python list, not a Numpy array)
    # - metadata (dictionary with slightly modified paper data)
    print("Prepare vectors for upsert...")

    # First adjust data from Parquet to obtain correct metedata as a single DataFrame
    data = pd.read_parquet(SUBSET_FILE)

    metadata = prepare_metadata(data)

    embeddings = np.load(EMBEDDINGS_FILE)

    # Construct vectors
    vectors_to_upsert = [{
            "id": f"paper_{i + 1}",
            "values": embeddings[i].tolist(),
            "metadata": metadata[i]
        }
        for i in range(len(metadata))
    ]

    print("Done!\n")

    # Upsert vectors into DB in batches. 
    # Note. upsert method provide built-in capabilities for batching and progress bar, no additions required
    print(f"Upserting vectors by {BATCH_SIZE} in each batch...")

    index.upsert(vectors=vectors_to_upsert, batch_size=BATCH_SIZE, show_progress=True)

    print("Done!\n")

    # Wait for the index statistics to be updated
    expected_count = len(vectors_to_upsert)
    deadline = time.monotonic() + INDEX_UPDATE_TIMEOUT

    while True:
        total_vector_count = index.describe_index_stats()["total_vector_count"]

        if total_vector_count == expected_count:
            print(f"Now index {INDEX_NAME} contains {total_vector_count} vectors.")
            break

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Index {INDEX_NAME}: expected {expected_count} vectors, "
                f"found {total_vector_count}. Timeout exceeded."
            )

        print(
            f"Waiting for index update: "
            f"{total_vector_count}/{expected_count} vectors..."
        )

        time.sleep(INDEX_CHECK_INTERVAL)

if __name__ == "__main__":
    main()