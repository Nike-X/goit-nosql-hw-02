# scripts/05_chunking.py
import os
import re
import time
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
METRIC = "euclidean"
TOP_K = 5
LONGEST_ABSTRACT_NUM = 30
CHUNK_SIZE = 100
SUBSET_FILE = os.path.join(parent_dir, "data/arxiv_subset.parquet")
EMBEDDINGS_FILE = os.path.join(parent_dir, "embeddings/embeddings.npy")
EMBED_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 200
INDEX_UPDATE_TIMEOUT = 300  # seconds
INDEX_CHECK_INTERVAL = 5   # seconds

def query_encoding(query, model):
    return model.encode(query, normalize_embeddings=True)

def fixed_size_chunking(text, chunk_size, overlap):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Expected chunk_size > 0 and 0 <= overlap < chunk_size")

    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break  # Do not create a redundant final overlap-only chunk.

    return chunks

def semantic_chunking(text, chunk_size):
    if chunk_size <= 0:
        raise ValueError("Expected chunk_size > 0")

    # Simple sentence boundary heuristic; no extra NLP dependencies.
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current_words = []

    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue

        if len(current_words) + len(words) > chunk_size and current_words:
            chunks.append(" ".join(current_words))
            current_words = []

        # A single oversized sentence cannot fit as a whole
        # Split it into non-overlapping word windows as a fallback
        if len(words) > chunk_size:
            chunks.extend(fixed_size_chunking(sentence, chunk_size, 0))
        else:
            current_words.extend(words)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks

def prepare_chunks(papers, strategy):
    records = []

    for paper in papers.to_dict(orient="records"):
        if strategy == "fixed":
            chunks = fixed_size_chunking(paper["abstract"], CHUNK_SIZE, 20)
        elif strategy == "semantic":
            chunks = semantic_chunking(paper["abstract"], CHUNK_SIZE)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")

        for chunk_index, chunk_text in enumerate(chunks):
            records.append({
                "id": f"{paper['id']}_{strategy}_{chunk_index}",
                "metadata": {
                    "arxiv_id": str(paper["id"]),
                    "title": str(paper["title"]),
                    "chunk_text": chunk_text,
                    "chunk_index": chunk_index,
                    "year": int(paper["year"]),
                    "category": str(paper["category"]),
                },
            })

    if not records:
        raise ValueError(f"No chunks generated for {strategy}")
    if len({record["id"] for record in records}) != len(records):
        raise ValueError(f"Duplicate chunk IDs in {strategy}")

    lengths = [len(record["metadata"]["chunk_text"].split()) for record in records]
    print(f"{strategy}: {len(records)} chunks | Words per chunk: "
          f"min={min(lengths)}, max={max(lengths)}, avg={sum(lengths) / len(lengths):.1f}")
    return records

def load_chunks(pc, model, index_name, records):
    print(f"\nPreparing embeddings for {index_name}...")
    # Keep the title + [SEP] + text format used in 02_embed.py.
    texts = [record["metadata"]["title"] + " [SEP] " +
             record["metadata"]["chunk_text"] for record in records]

    embeddings = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    if embeddings.shape != (len(records), VECTOR_DIM):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    vectors = [
        {"id": record["id"], "values": embedding.tolist(), "metadata": record["metadata"]}
        for record, embedding in zip(records, embeddings)
    ]

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    index = pc.Index(index_name)
    print(f"Uploading {len(vectors)} vectors to {index_name}...")
    index.upsert(vectors=vectors, batch_size=UPSERT_BATCH_SIZE, show_progress=True)
    print("Done!")

    expected_count = len(vectors)
    deadline = time.monotonic() + INDEX_UPDATE_TIMEOUT

    while True:
        count = index.describe_index_stats()["total_vector_count"]

        if count == expected_count:
            print(f"Index {index_name} contains {count} vectors.")
            break

        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Index {index_name}: expected {expected_count} vectors, "
                f"found {count}. Timeout exceeded."
            )

        print(f"Waiting for index update: {count}/{expected_count} vectors...")
        time.sleep(INDEX_CHECK_INTERVAL)

    return index

def search_chunks(index, query_vector):
    results = index.query(vector=query_vector.tolist(), top_k=TOP_K, include_metadata=True)
    for match in results.matches:
        metadata = match.metadata
        print(f"ID: {match.id} | Score: {match.score:.4f}")
        print(f"    Title: {metadata['title']} | Year: {int(metadata['year'])} | "
              f"Category: {metadata['category']}")
        print(f"    arXiv ID: {metadata['arxiv_id']} | Chunk: {int(metadata['chunk_index'])}")
        print(f"    Chunk text (preview): {metadata['chunk_text'][:400]}\n")
    if not results.matches:
        print("No matching chunks.\n")

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
data = pd.read_parquet(SUBSET_FILE)

top_indices = data["abstract"].str.len().nlargest(LONGEST_ABSTRACT_NUM).index
top_papers = data.loc[top_indices]

chunks_fixed = prepare_chunks(top_papers, "fixed")
chunks_semantic = prepare_chunks(top_papers, "semantic")

# Print the first two chunks of the longest abstract for direct comparison.
for strategy, records in [("fixed", chunks_fixed), ("semantic", chunks_semantic)]:
    print(f"\nExample chunks ({strategy}):")
    for record in records[:2]:
        print(f"{record['id']} | {record['metadata']['chunk_text']}")

fixed_index = load_chunks(pc, model, "arxiv-chunks-fixed", chunks_fixed)
semantic_index = load_chunks(pc, model, "arxiv-chunks-semantic", chunks_semantic)

queries = [
        "quantum mechanics and particle interactions",
        "the evolution of galaxies and stars",
        "mathematical models of complex systems",
]

for query in queries:
    query_vector = model.encode(query, normalize_embeddings=True)
    print("\n===================================================")
    print(f"Query: {query}\n")
    print("Fixed-size chunking:\n")
    search_chunks(fixed_index, query_vector)
    print("Semantic chunking:\n")
    search_chunks(semantic_index, query_vector)
