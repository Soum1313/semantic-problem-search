import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import chromadb
import google.generativeai as genai
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "problems"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_POOL = 20

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = SentenceTransformer(EMBEDDING_MODEL)
    state["reranker"] = CrossEncoder(RERANKER_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    state["collection"] = client.get_collection(COLLECTION_NAME)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in .env")
    genai.configure(api_key=api_key)
    state["gemini"] = genai.GenerativeModel("gemini-flash-lite-latest")

    print(f"Loaded bi-encoder, cross-encoder, ChromaDB ({state['collection'].count()} problems)")
    yield
    state.clear()


app = FastAPI(title="Semantic Problem Search", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


class RecommendRequest(BaseModel):
    query: str
    top_k: int = 5


def embed_and_retrieve(query: str, top_k: int) -> list[dict]:
    # Stage 1: bi-encoder — fast, fetches a wider candidate pool
    candidate_count = min(CANDIDATE_POOL, state["collection"].count())
    query_embedding = state["model"].encode(query).tolist()
    results = state["collection"].query(
        query_embeddings=[query_embedding],
        n_results=candidate_count,
        include=["metadatas", "distances", "documents"],
    )

    candidates = []
    for metadata, distance, document in zip(
        results["metadatas"][0],
        results["distances"][0],
        results["documents"][0],
    ):
        candidates.append({
            "title": metadata["title"],
            "slug": metadata["slug"],
            "difficulty": metadata["difficulty"],
            "domain": metadata["domain"],
            "tags": metadata["tags"],
            "companyTags": metadata["companyTags"],
            "bi_encoder_score": round(1 - distance, 4),
            "document": document,
        })

    # Stage 2: cross-encoder — reads (query, document) together, more accurate
    pairs = [(query, c["document"]) for c in candidates]
    rerank_scores = state["reranker"].predict(pairs)
    for candidate, score in zip(candidates, rerank_scores):
        candidate["rerank_score"] = round(float(score), 4)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k]


@app.post("/search")
def search(req: SearchRequest):
    hits = embed_and_retrieve(req.query, req.top_k)
    for h in hits:
        h.pop("document")
    return {"query": req.query, "results": hits}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    hits = embed_and_retrieve(req.query, req.top_k)

    context_blocks = []
    for i, h in enumerate(hits, 1):
        context_blocks.append(
            f"{i}. Title: {h['title']}\n"
            f"   Difficulty: {h['difficulty']} | Domain: {h['domain']}\n"
            f"   Tags: {h['tags']} | Companies: {h['companyTags'] or 'none'}\n"
            f"   {h['document']}"
        )
    context = "\n\n".join(context_blocks)

    prompt = f"""You are a coding interview preparation assistant.

A user asked: "{req.query}"

Here are the most relevant problems we found in our database:

{context}

Based only on the problems listed above, recommend the best ones for the user's request.
For each recommended problem, explain in 1-2 sentences what concept it tests and why it fits their goal.
If the retrieved problems are not a good match, say so honestly instead of forcing a recommendation.
Keep your response concise and practical."""

    try:
        response = state["gemini"].generate_content(prompt)
        answer = response.text
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini error: {str(e)}")

    retrieved = []
    for h in hits:
        h.pop("document")
        retrieved.append(h)

    return {
        "query": req.query,
        "retrieved_problems": retrieved,
        "recommendation": answer,
    }
