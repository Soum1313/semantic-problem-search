import json
import chromadb
from sentence_transformers import SentenceTransformer

PROBLEMS_FILE = "problems_clean.json"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "problems"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


TAG_EXPANSIONS = {
    "dp": "dynamic programming",
    "sql": "SQL structured query language",
    "plsql": "PL/SQL procedural language",
    "binary-search": "binary search",
    "bit-manipulation": "bit manipulation bitwise operations",
    "divide-and-conquer": "divide and conquer",
    "heap-priority-queue": "heap priority queue",
    "two-pointers": "two pointers",
    "sliding-window": "sliding window",
    "prefix-sum": "prefix sum",
    "linked-list": "linked list",
    "hash-table": "hash table hash map",
}


def build_embedding_text(problem: dict) -> str:
    raw_tags = problem.get("tags", [])
    expanded_tags = [TAG_EXPANSIONS.get(t, t) for t in raw_tags]
    tags = ", ".join(expanded_tags)
    companies = ", ".join(problem.get("companyTags", [])) or "none"
    return (
        f"Title: {problem['title']}\n"
        f"Difficulty: {problem['difficulty']}\n"
        f"Domain: {problem['domain']}\n"
        f"Tags: {tags}\n"
        f"Companies: {companies}\n"
        f"Description: {problem['description']}"
    )


def ingest():
    with open(PROBLEMS_FILE) as f:
        problems = json.load(f)

    print(f"Loaded {len(problems)} problems")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    documents = [build_embedding_text(p) for p in problems]
    print("Generating embeddings...")
    embeddings = model.encode(documents, show_progress_bar=True)
    print(f"Embeddings shape: {embeddings.shape}")

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except ValueError:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[p["slug"] for p in problems],
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=[
            {
                "slug": p["slug"],
                "title": p["title"],
                "difficulty": p["difficulty"],
                "domain": p["domain"],
                "tags": ", ".join(p.get("tags", [])),
                "companyTags": ", ".join(p.get("companyTags", [])),
            }
            for p in problems
        ],
    )

    print(f"\nStored {collection.count()} problems in ChromaDB at {CHROMA_DIR}")
    print("Ingest complete.")


if __name__ == "__main__":
    ingest()
