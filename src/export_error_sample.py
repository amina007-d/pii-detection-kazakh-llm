"""Exports a stratified random sample of detection errors for independent human coding,
so that the AI-assisted content analysis can be checked with Cohen's kappa (see kappa.py).

Each row shows the error with its context; coders fill in `coder_A` and `coder_B`
(independently, without looking at each other's column). Put the AI tool's code in `ai_code`
if you want to report human-AI agreement as well.

Codebook (Table II of the paper):
  misses : not_in_dictionary | lowercase | single_name | kazakh_letters | after_salutation | other
  false positives : field_label | sentence_start | language_name | common_word | document_number | other

Usage: python src/export_error_sample.py --pipeline hybrid --n 100 --out results/error_sample.csv
"""
import argparse, json, os
import pandas as pd

def context(text, start, end, width=45):
    s, e = max(0, start - width), min(len(text), end + width)
    return ("…" if s else "") + text[s:start] + "[[" + text[start:end] + "]]" + text[end:e] + ("…" if e < len(text) else "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/prompts.jsonl")
    ap.add_argument("--pipeline", default="hybrid", help="detector whose errors are sampled; 'all' for every detector")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/error_sample.csv")
    a = ap.parse_args()
    text = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(a.data, encoding="utf-8")}

    E = pd.read_csv(f"{a.results}/entity_level.csv")
    M = E[(E.group == "unstructured") & (~E.hit)].copy()
    M["error_type"] = "miss"
    M["context"] = [context(text[i], s, s + len(t)) for i, s, t in zip(M.id, M.start, M.text)]
    F = pd.read_csv(f"{a.results}/false_positives.csv").copy()
    F["error_type"] = "false_positive"
    F["context"] = [context(text[i], text[i].find(t), text[i].find(t) + len(t)) for i, t in zip(F.id, F.text)]
    cols = ["error_type", "pipeline", "id", "lang", "label", "text", "context"]
    A = pd.concat([M[cols], F[cols]], ignore_index=True)
    if a.pipeline != "all":
        A = A[A.pipeline == a.pipeline]

    # stratify by error type x language, proportional to size (at least 1 per non-empty stratum)
    groups = A.groupby(["error_type", "lang"])
    share = groups.size() / len(A)
    parts = []
    for key, g in groups:
        k = min(len(g), max(1, round(share[key] * a.n)))
        parts.append(g.sample(k, random_state=a.seed))
    S = pd.concat(parts).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    S.insert(0, "error_id", [f"E{i + 1:03d}" for i in range(len(S))])
    for c in ["coder_A", "coder_B", "ai_code"]:
        S[c] = ""
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    S.to_csv(a.out, index=False, encoding="utf-8-sig")       # utf-8-sig: opens correctly in Excel
    print(f"{len(S)} errors written to {a.out} (from {len(A)} in total)")
    print(S.groupby(["error_type", "lang"]).size().to_string())

if __name__ == "__main__":
    main()
