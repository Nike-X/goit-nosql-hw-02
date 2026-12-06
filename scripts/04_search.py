# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
SUBSET_FILE = os.path.join(parent_dir, "data/arxiv_subset.parquet")
EMBEDDINGS_FILE = os.path.join(parent_dir, "embeddings/embeddings.npy")

def query_encoding(query, model):
    return model.encode(query, normalize_embeddings=True)

def search(query, index, model, top_k, query_filter):
    query_vector = query_encoding(query, model)

    results = index.query(
        vector=query_vector.tolist(),
        top_k=top_k, 
        include_metadata=True,
        filter=query_filter
        )

    return results

def main():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME)
    data = pd.read_parquet(SUBSET_FILE)  # to get the full abstract

    # Semantic search without filtering
    semantic_query = "teaching machines to recognize objects in pictures"

    semantic_results = search(semantic_query, index, model, TOP_K, {})

#semantic_query_vector = query_encoding(semantic_query, model) #model.encode(semantic_query, normalize_embeddings=True)

#semantic_results = index.query(vector=semantic_query_vector.tolist(), top_k=TOP_K, include_metadata=True)

    print("===================================================")
    print(f"Results for query '{semantic_query}':\n")
    for match in semantic_results.matches:
        print(f"ID: {match.id} | Score: {match.score:.4f}")
        print(f"    Title: {match.metadata['title']} | Year: {match.metadata['year']} | Category: {match.metadata['category']}")
        print()
        print(f"    Abstract (cropped): {match.metadata['abstract']}")
        print()

    # Combined search
    combined_query = "reinforcement learning"

    combined_result_A = search(
        query=combined_query,
        index=index,
        model=model,
        top_k=TOP_K,
        query_filter={
            "$and": [
                {"year": {"$gte": 2022}},
                {"category": {"$eq": "cs.LG"}}
            ]
        })

    combined_result_B = search(
            query=combined_query,
            index=index,
            model=model,
            top_k=TOP_K,
            query_filter={"year": {"$lt": 2015}
            })

    print("===================================================")
    print(f"Results for query '{combined_query}' (year>=2022, category='cs.LG'):\n")
    for match in combined_result_A.matches:
        print(f"ID: {match.id} | Score: {match.score:.4f}")
        print(f"    Title: {match.metadata['title']} | Year: {match.metadata['year']} | Category: {match.metadata['category']}")
        print()
        print(f"    Abstract (cropped): {match.metadata['abstract']}")
        print()

    print("===================================================")
    print(f"Results for query '{combined_query}' (year<2015):\n")
    for match in combined_result_B.matches:
        print(f"ID: {match.id} | Score: {match.score:.4f}")
        print(f"    Title: {match.metadata['title']} | Year: {match.metadata['year']} | Category: {match.metadata['category']}")
        print()
        print(f"    Abstract (cropped): {match.metadata['abstract']}")
        print()

    embeddings = np.load(EMBEDDINGS_FILE)

    semantic_query_vector = query_encoding(semantic_query, model)

    print("Execute local search for given query, using different proximity metrics (L2, cosine similarity, dot product)\n")

    l2_distances = np.linalg.norm(embeddings - semantic_query_vector, axis=1)

    top_k_idx = np.argpartition(l2_distances, TOP_K)[:TOP_K]

    top_k_idx = top_k_idx[np.argsort(l2_distances[top_k_idx])]

    print("===================================================")
    print(f"TOP 5 papers for '{semantic_query}' query (local search - L2 Euclidean distance):\n")
    [print(f"ID: paper_{i + 1} | Title: {data.iloc[i]['title']} | Euclidean distance: {l2_distances[i]}") for i in top_k_idx]

    cos_sims = (embeddings @ semantic_query_vector) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(semantic_query_vector))

    top_k_idx = np.argpartition(cos_sims, -TOP_K)[-TOP_K:]

    top_k_idx = top_k_idx[np.argsort(-cos_sims[top_k_idx])]

    print("===================================================")
    print(f"TOP 5 papers for '{semantic_query}' query (local search - Cosine similarity):\n")
    [print(f"ID: paper_{i + 1} | Title: {data.iloc[i]['title']} | Cosine similarity: {cos_sims[i]}") for i in top_k_idx]

    dot_prods = embeddings @ semantic_query_vector

    top_k_idx = np.argpartition(dot_prods, -TOP_K)[-TOP_K:]

    top_k_idx = top_k_idx[np.argsort(-dot_prods[top_k_idx])]

    print("===================================================")
    print(f"TOP 5 papers for '{semantic_query}' query (local search - Dot product):\n")
    [print(f"ID: paper_{i + 1} | Title: {data.iloc[i]['title']} | Dot product: {dot_prods[i]}") for i in top_k_idx]

if __name__ == "__main__":
    main()