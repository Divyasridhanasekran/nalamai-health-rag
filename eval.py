"""Measure how well retrieval works on YOUR test questions (no API calls, so it is free).

test_questions.csv columns:
  question, in_scope (yes/no), expected_source (part of the file name that should be retrieved)
Run:  python eval.py
Report the numbers you actually get. Do not round them up.
"""
import csv

from rag import MIN_SCORE, Retriever

K = 4


def main():
    retriever = Retriever()
    with open("test_questions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    in_total = in_ok = out_total = out_ok = 0
    results = []
    for row in rows:
        hits = retriever.search(row["question"], K)
        top = hits[0]["score"] if hits else 0.0
        answered = top >= MIN_SCORE
        if row["in_scope"].strip().lower() == "yes":
            in_total += 1
            ok = answered and any(row["expected_source"].lower() in h["source"].lower() for h in hits)
            in_ok += ok
        else:
            out_total += 1
            ok = not answered          # out-of-scope questions should be refused
            out_ok += ok
        results.append({**row, "top_score": round(top, 3), "passed": ok})
        print(("PASS" if ok else "FAIL"), f"{top:.2f}", row["question"])

    print("\n--- SUMMARY ---")
    if in_total:
        print(f"In-scope questions: right source retrieved for {in_ok}/{in_total} ({100 * in_ok / in_total:.0f}%)")
    if out_total:
        print(f"Out-of-scope questions: correctly refused {out_ok}/{out_total} ({100 * out_ok / out_total:.0f}%)")

    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("Saved details to eval_results.csv")


if __name__ == "__main__":
    main()
