"""Usage: python src/seed_robustness.py [rule,ner,hybrid,...] [cpu|cuda]
Re-generates the prompt set with 5 different seeds and re-runs detection (1 latency run)
to show how much the pilot metrics vary with the random draw. Output: results/seed_robustness.csv"""
import subprocess, json, os, sys, pandas as pd
DETS = sys.argv[1] if len(sys.argv) > 1 else "rule,ner,hybrid"     # same list as evaluate.py --detectors
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cpu"                # cpu or cuda
rows = []
for seed in [1, 2, 3, 4, 5]:
    d = f"results/seeds/s{seed}"; os.makedirs(d, exist_ok=True)
    subprocess.run([sys.executable, "src/generate_prompts.py", "--seed", str(seed), "--out", f"{d}/prompts.jsonl"], check=True, capture_output=True)
    subprocess.run([sys.executable, "src/evaluate.py", "--data", f"{d}/prompts.jsonl", "--out", d, "--runs", "1", "--detectors", DETS, "--device", DEVICE], check=True, capture_output=True)
    S = pd.read_csv(f"{d}/summary_by_language.csv"); S["seed"] = seed
    T = json.load(open(f"{d}/hypothesis_tests.json"))
    for pair, v in T["mcnemar_hybrid_vs_ner_unstructured"].items():
        S[f"mcnemar_{pair}_p"] = v["pooled"]["p_one_sided"]
    for det, v in T["H1_fisher_en_vs_kk"].items():
        S[f"H1_fisher_{det}_p"] = v["all"]["p_one_sided"]
    rows.append(S)
A = pd.concat(rows)
A.to_csv("results/seed_robustness.csv", index=False)
agg = A.groupby(["pipeline", "lang"]).agg(recall_min=("recall", "min"), recall_max=("recall", "max"),
      unstr_min=("recall_unstructured", "min"), unstr_max=("recall_unstructured", "max"),
      prec_min=("precision", "min"), prec_max=("precision", "max")).round(3)
agg.to_csv("results/seed_robustness_ranges.csv")
print(agg.to_string())
pcols = [c for c in A.columns if c.endswith("_p")]
print(A.groupby("seed")[pcols].first().to_string())
