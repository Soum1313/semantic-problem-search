"""
RAG evaluation — implements the same 3 metrics RAGAS measures:
  1. Faithfulness       — did the LLM answer from context only, or hallucinate?
  2. Answer Relevancy   — is the answer relevant to the question?
  3. Context Precision  — were the retrieved chunks actually useful?

Each metric is scored 0.0 to 1.0 using Gemini as the judge.
This is exactly what RAGAS does under the hood.
"""

import os
import json
import requests
import time
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
judge = genai.GenerativeModel("gemini-flash-lite-latest")

API_BASE = "http://localhost:8000"

TEST_QUESTIONS = [
    "dynamic programming problems asked at amazon",
    "SQL queries involving salary comparisons",
    "binary search on a sorted or rotated array",
    "easy array problems for beginners",
]

SLEEP_BETWEEN_CALLS = 13  # free tier = 5 RPM → 12s gap minimum


def run_pipeline(question: str) -> dict:
    resp = requests.post(f"{API_BASE}/recommend", json={"query": question, "top_k": 4})
    data = resp.json()
    return {
        "question": question,
        "answer": data.get("recommendation", ""),
        "contexts": [
            f"{p['title']} ({p['difficulty']}, tags: {p['tags']})"
            for p in data.get("retrieved_problems", [])
        ],
    }


def score_faithfulness(question: str, answer: str, contexts: list[str]) -> float:
    """Does the answer contain only information supported by the retrieved contexts?"""
    context_text = "\n".join(f"- {c}" for c in contexts)
    prompt = f"""You are evaluating a RAG system. Judge whether the answer is faithful to the retrieved context.

Question: {question}

Retrieved context:
{context_text}

Answer: {answer}

Score the faithfulness from 0.0 to 1.0:
- 1.0 = every claim in the answer is supported by the context
- 0.5 = some claims are supported, some are not
- 0.0 = answer ignores the context and makes up information

Reply with ONLY a number between 0.0 and 1.0."""
    resp = judge.generate_content(prompt)
    return float(resp.text.strip())


def score_answer_relevancy(question: str, answer: str) -> float:
    """Is the answer actually relevant to what the user asked?"""
    prompt = f"""You are evaluating a RAG system. Judge whether the answer is relevant to the question.

Question: {question}

Answer: {answer}

Score the answer relevancy from 0.0 to 1.0:
- 1.0 = answer directly and completely addresses the question
- 0.5 = answer is partially relevant or misses part of the question
- 0.0 = answer is off-topic or completely unhelpful

Reply with ONLY a number between 0.0 and 1.0."""
    resp = judge.generate_content(prompt)
    return float(resp.text.strip())


def score_context_precision(question: str, contexts: list[str]) -> float:
    """Were the retrieved chunks actually relevant to the question?"""
    context_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(contexts))
    prompt = f"""You are evaluating a RAG system. Judge whether the retrieved context is relevant to the question.

Question: {question}

Retrieved context:
{context_text}

Score the context precision from 0.0 to 1.0:
- 1.0 = all retrieved items are highly relevant to the question
- 0.5 = some items are relevant, some are noise
- 0.0 = retrieved items are completely unrelated to the question

Reply with ONLY a number between 0.0 and 1.0."""
    resp = judge.generate_content(prompt)
    return float(resp.text.strip())


def evaluate():
    print("Running RAG evaluation...\n")
    results = []

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"[{i}/{len(TEST_QUESTIONS)}] {question}")
        sample = run_pipeline(question)
        time.sleep(SLEEP_BETWEEN_CALLS)

        faithfulness = score_faithfulness(sample["question"], sample["answer"], sample["contexts"])
        time.sleep(SLEEP_BETWEEN_CALLS)
        relevancy = score_answer_relevancy(sample["question"], sample["answer"])
        time.sleep(SLEEP_BETWEEN_CALLS)
        precision = score_context_precision(sample["question"], sample["contexts"])
        time.sleep(SLEEP_BETWEEN_CALLS)

        results.append({
            "question": question,
            "faithfulness": faithfulness,
            "answer_relevancy": relevancy,
            "context_precision": precision,
        })
        print(f"  faithfulness={faithfulness:.2f}  answer_relevancy={relevancy:.2f}  context_precision={precision:.2f}")

    avg_faithfulness = sum(r["faithfulness"] for r in results) / len(results)
    avg_relevancy = sum(r["answer_relevancy"] for r in results) / len(results)
    avg_precision = sum(r["context_precision"] for r in results) / len(results)

    print("\n" + "="*55)
    print("EVALUATION SUMMARY")
    print("="*55)
    print(f"  Faithfulness       : {avg_faithfulness:.3f}")
    print(f"  Answer Relevancy   : {avg_relevancy:.3f}")
    print(f"  Context Precision  : {avg_precision:.3f}")
    print(f"  Overall            : {(avg_faithfulness + avg_relevancy + avg_precision) / 3:.3f}")
    print("="*55)

    with open("eval_results.json", "w") as f:
        json.dump({
            "summary": {
                "faithfulness": avg_faithfulness,
                "answer_relevancy": avg_relevancy,
                "context_precision": avg_precision,
            },
            "per_question": results,
        }, f, indent=2)
    print("\nFull results saved to eval_results.json")


if __name__ == "__main__":
    evaluate()
