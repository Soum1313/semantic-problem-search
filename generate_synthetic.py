import json
import os
import re
import time
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

PROBLEMS_FILE = "problems_clean.json"

BATCHES = [
    {
        "tag": "dp",
        "domain": "dsa",
        "count": 10,
        "companies": ["amazon", "google", "microsoft", "meta", "apple"],
        "note": "classic dynamic programming problems — fibonacci variants, knapsack, LCS, LIS, coin change, matrix path, edit distance, house robber, partition problems",
    },
    {
        "tag": "graph",
        "domain": "dsa",
        "count": 6,
        "companies": ["amazon", "google", "microsoft", "uber", "linkedin"],
        "note": "graph traversal and shortest path — BFS, DFS, cycle detection, topological sort, number of islands, flood fill",
    },
    {
        "tag": "binary-search",
        "domain": "dsa",
        "count": 5,
        "companies": ["amazon", "google", "microsoft", "flipkart"],
        "note": "binary search on arrays and on answer — search rotated array, find peak, kth smallest, minimum in rotated array",
    },
    {
        "tag": "array",
        "domain": "dsa",
        "count": 6,
        "companies": ["amazon", "google", "microsoft", "adobe", "apple"],
        "note": "array manipulation — two sum, three sum, sliding window maximum, product except self, trapping rain water, kadane's algorithm",
    },
    {
        "tag": "sql",
        "domain": "db",
        "count": 6,
        "companies": ["amazon", "google", "microsoft", "oracle"],
        "note": "SQL queries — joins, subqueries, window functions, aggregations, group by having, rank and dense_rank",
    },
]

PROMPT_TEMPLATE = """Generate {count} realistic coding problems for the topic: {tag} ({note}).

Return ONLY a JSON array. Each object must have exactly these fields:
- slug: string, kebab-case, unique (e.g. "two-sum", "longest-common-subsequence")
- title: string, proper title case, real problem name
- description: string, plain text only (NO HTML), minimum 100 characters, clear problem statement with input/output description
- tags: array of strings, 1-3 tags from this allowlist only: [array, math, binary-search, binary, sql, bit-manipulation, divide-and-conquer, heap-priority-queue, graph, dp, matrix, sorting, two-pointers, sliding-window, prefix-sum, linked-list, hash-table, database, plsql, triggers]
- difficulty: one of: easy, medium, hard
- domain: "{domain}"
- companyTags: array of strings, pick 1-3 from: {companies}

Rules:
- Problems must be real, well-known interview problems
- Descriptions must be self-contained and clear
- No HTML, no markdown, plain text only in description
- Slugs must be unique kebab-case strings
- Return valid JSON array only, no explanation, no markdown fences
"""


def extract_json(text: str) -> list:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).rstrip("`").strip()
    return json.loads(text)


def generate_batch(batch: dict) -> list:
    prompt = PROMPT_TEMPLATE.format(
        count=batch["count"],
        tag=batch["tag"],
        note=batch["note"],
        domain=batch["domain"],
        companies=batch["companies"],
    )
    response = model.generate_content(prompt)
    problems = extract_json(response.text)
    print(f"  Generated {len(problems)} {batch['tag']} problems")
    return problems


def main():
    with open(PROBLEMS_FILE) as f:
        existing = json.load(f)

    existing_slugs = {p["slug"] for p in existing}
    print(f"Existing problems: {len(existing)}")

    synthetic = []
    for batch in BATCHES:
        print(f"\nGenerating {batch['count']} {batch['tag']} problems...")
        try:
            problems = generate_batch(batch)
            for p in problems:
                if p["slug"] in existing_slugs:
                    p["slug"] = "syn-" + p["slug"]
                existing_slugs.add(p["slug"])
                synthetic.append(p)
            time.sleep(2)
        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\nSynthetic problems generated: {len(synthetic)}")

    merged = existing + synthetic
    with open(PROBLEMS_FILE, "w") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"Total problems in {PROBLEMS_FILE}: {len(merged)}")
    print("Done. Run ingest.py to re-embed.")


if __name__ == "__main__":
    main()
