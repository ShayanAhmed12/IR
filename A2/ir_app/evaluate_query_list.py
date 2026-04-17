import ast
import re
from pathlib import Path

try:
    from .cli_runner import run_build
    from .query_search_engine import QuerySearchEngine
except ImportError:
    from cli_runner import run_build
    from query_search_engine import QuerySearchEngine


def parse_gold_query_file(query_file):
    lines = Path(query_file).read_text(encoding="utf-8", errors="ignore").splitlines()

    rows = []
    i = 0
    query_re = re.compile(r"^\s*query\s*[:=]\s*(.+)$", re.IGNORECASE)

    while i < len(lines):
        line = lines[i].strip()
        i += 1

        if not line:
            continue

        match = query_re.match(line)
        if not match:
            continue

        raw_query = match.group(1).split("//")[0].strip()
        raw_query = raw_query.strip("\"'").strip()

        expected = set()

        while i < len(lines):
            next_line = lines[i].strip()
            i += 1

            if not next_line:
                continue
            if next_line.lower().startswith("length"):
                continue

            if next_line.startswith("{") and next_line.endswith("}"):
                try:
                    parsed = ast.literal_eval(next_line)
                    expected = {int(x) for x in parsed}
                except Exception:
                    expected = set()
                break

            # fallback parser for malformed lines
            nums = re.findall(r"\d+", next_line)
            if nums:
                expected = {int(x) for x in nums}
                break

        rows.append((raw_query, expected))

    return rows


# query is properly working if predicted set equals expected set exactly

def evaluate_exact(root_dir=".", query_file="Query List VSM.txt", alpha=0.005):
    run_build(root_dir, "Trump Speechs", "Stopword-List.txt", 1, 1)

    engine = QuerySearchEngine(root_dir=root_dir)
    engine.load_index()

    gold_rows = parse_gold_query_file(query_file)

    report = []
    correct = 0

    for query_text, expected_docs in gold_rows:
        response = engine.run_query(query_text, alpha=alpha, top_k=0)
        predicted_docs = set(response["ranked_docs"])

        ok = predicted_docs == expected_docs
        if ok:
            correct += 1

        intersection = len(predicted_docs & expected_docs)
        union = len(predicted_docs | expected_docs)
        jaccard = (intersection / union) if union else 1.0

        report.append(
            {
                "query": query_text,
                "expected_count": len(expected_docs),
                "predicted_count": len(predicted_docs),
                "exact_match": ok,
                "jaccard": round(jaccard, 4),
            }
        )

    total = len(gold_rows)
    ratio = (correct / total) if total else 0.0

    return {
        "total_queries": total,
        "exact_match_count": correct,
        "exact_match_ratio": ratio,
        "details": report,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    query_path = root / "Query List VSM.txt"
    result = evaluate_exact(root, query_path, alpha=0.005)

    print(f"Total queries: {result['total_queries']}")
    print(f"Exact matches: {result['exact_match_count']}")
    print(f"Exact match ratio: {result['exact_match_ratio']:.4f}")
    print("---")
    for item in result["details"]:
        status = "OK" if item["exact_match"] else "NO"
        print(
            f"[{status}] {item['query']} | "
            f"expected={item['expected_count']} predicted={item['predicted_count']} "
            f"jaccard={item['jaccard']}"
        )
