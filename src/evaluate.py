"""Runs the three detectors on the annotated prompt set and writes metrics.

Primary metric (privacy view): an entity counts as DETECTED if any predicted span
overlaps it, whatever label was predicted (a masked identifier is protected even if
mislabelled, cf. TAB recall). A predicted span is a false positive if it overlaps
no gold entity. Secondary metric: STRICT = exact boundaries and the same label.

Usage: python src/evaluate.py --data data/prompts.jsonl --out results --runs 5
       python src/evaluate.py --detectors rule,ner,hybrid,ner_kaznerd,hybrid_kaznerd,presidio

Available detectors (see build_detectors): rule, ner, hybrid (spaCy xx_ent_wiki_sm),
ner_wikineural, hybrid_wikineural (Babelscape mBERT), ner_kaznerd, hybrid_kaznerd
(XLM-R large fine-tuned on KazNERD), presidio (Presidio default English config).
"""
import argparse, json, os, sys, time, platform, random, statistics
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy import stats
from detectors import RuleDetector, NERDetector, HybridDetector, HFNERDetector, PresidioDetector
from resources import STRUCTURED, UNSTRUCTURED, LANGS, LABELS

HF_MODELS = {"wikineural": "Babelscape/wikineural-multilingual-ner",
             "kaznerd": "yeshpanovrustem/xlm-roberta-large-ner-kazakh"}

def build_detectors(names, presidio_threshold=0.4, presidio_model="en_core_web_lg", device=-1):
    """Builds detectors in the requested order; NER models are loaded once and shared with hybrids."""
    rule, cache, dets = RuleDetector(), {}, {}
    def ner_for(suffix):
        if suffix not in cache:
            cache[suffix] = NERDetector() if suffix == "" else \
                HFNERDetector(HF_MODELS[suffix], name=f"ner_{suffix}", device=device)
        return cache[suffix]
    for n in names:
        if n == "rule":
            dets[n] = rule
        elif n == "presidio":
            dets[n] = PresidioDetector(presidio_threshold, presidio_model)
        elif n in ("ner", "hybrid") or n.split("_", 1)[0] in ("ner", "hybrid"):
            kind, _, suffix = n.partition("_")
            if suffix and suffix not in HF_MODELS:
                raise SystemExit(f"unknown model suffix '{suffix}'; known: {list(HF_MODELS)}")
            ner = ner_for(suffix)
            dets[n] = ner if kind == "ner" else HybridDetector(rule, ner, name=n)
        else:
            raise SystemExit(f"unknown detector '{n}'")
    return dets

def model_id(d):
    return getattr(d, "model", None) or type(d).__name__

def hybrid_partner(name):
    """hybrid -> ner, hybrid_kaznerd -> ner_kaznerd"""
    return "ner" + name[len("hybrid"):]

def overlap(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]

def score_prompt(gold, pred):
    g_hit = [any(overlap(g, p) for p in pred) for g in gold]
    g_strict = [any(g["start"] == p["start"] and g["end"] == p["end"] and g["label"] == p["label"]
                    for p in pred) for g in gold]
    p_tp = [any(overlap(p, g) for g in gold) for p in pred]
    p_strict = [any(g["start"] == p["start"] and g["end"] == p["end"] and g["label"] == p["label"]
                    for g in gold) for p in pred]
    return g_hit, g_strict, p_tp, p_strict

def prf(tp_g, n_g, tp_p, n_p):
    r = tp_g / n_g if n_g else float("nan")
    p = tp_p / n_p if n_p else float("nan")
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f

def bootstrap_recall(per_prompt, iters=2000, seed=0):
    """per_prompt: list of (hits, total) for each prompt -> 95% percentile CI."""
    rng = np.random.default_rng(seed)
    arr = np.array(per_prompt, dtype=float)
    if arr.sum(axis=0)[1] == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(arr), size=(iters, len(arr)))
    s = arr[idx].sum(axis=1)
    vals = s[:, 0] / np.where(s[:, 1] == 0, np.nan, s[:, 1])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return f"{lo:.3f}-{hi:.3f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/prompts.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--detectors", default="rule,ner,hybrid",
                    help="comma-separated, e.g. rule,ner,hybrid,ner_kaznerd,hybrid_kaznerd,presidio")
    ap.add_argument("--presidio-threshold", type=float, default=0.4)
    ap.add_argument("--presidio-model", default="en_core_web_lg")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="run the Hugging Face models on the GPU (spaCy, rules and Presidio stay on CPU)")
    a = ap.parse_args()
    device = -1
    if a.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda: torch does not see a GPU (install the CUDA build of torch, see README)")
        device = 0
    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]

    dets = build_detectors([d.strip() for d in a.detectors.split(",") if d.strip()],
                           a.presidio_threshold, a.presidio_model, device)

    for d in dets.values():
        for r in rows[:20]:
            d.detect(r["text"])
    preds = {k: {} for k in dets}
    lat = {k: defaultdict(list) for k in dets}
    order = list(dets)
    for run in range(a.runs):
        random.Random(run).shuffle(order)
        for k in order:
            for r in rows:
                t0 = time.perf_counter()
                out = dets[k].detect(r["text"])
                lat[k][r["id"]].append((time.perf_counter() - t0) * 1000)
                preds[k][r["id"]] = out
    lat_med = {k: {pid: statistics.median(v) for pid, v in lat[k].items()} for k in dets}
    lang_of = {r["id"]: r["lang"] for r in rows}
    with open(f"{a.out}/latency_per_prompt.csv", "w") as f:
        f.write("pipeline,id,lang,latency_ms\n")
        for k in dets:
            for pid, v in lat_med[k].items():
                f.write(f"{k},{pid},{lang_of[pid]},{v:.4f}\n")

    with open(f"{a.out}/predictions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], **{k: preds[k][r["id"]] for k in dets}}, ensure_ascii=False) + "\n")

    ent_rows, fp_rows = [], []
    for r in rows:
        for k in dets:
            p = preds[k][r["id"]]
            gh, gs, pt, ps = score_prompt(r["entities"], p)
            for g, h, s in zip(r["entities"], gh, gs):
                ent_rows.append({"id": r["id"], "lang": r["lang"], "pipeline": k, "start": g["start"],
                                 "label": g["label"], "perturbation": g.get("meta_perturbation"),
                                 "group": "structured" if g["label"] in STRUCTURED else "unstructured",
                                 "text": g["text"], "form": g.get("meta_form"),
                                 "in_gaz": g.get("meta_in_gazetteer"), "hit": h, "strict": s})
            for sp, t in zip(p, pt):
                if not t:
                    fp_rows.append({"id": r["id"], "lang": r["lang"], "pipeline": k,
                                    "text": r["text"][sp["start"]:sp["end"]], "label": sp["label"]})
    import pandas as pd
    E = pd.DataFrame(ent_rows); FP = pd.DataFrame(fp_rows)
    E.to_csv(f"{a.out}/entity_level.csv", index=False)
    FP.to_csv(f"{a.out}/false_positives.csv", index=False)

    npred = {k: {lang: sum(len(preds[k][r["id"]]) for r in rows if r["lang"] == lang) for lang in LANGS} for k in dets}
    nfp = FP.groupby(["pipeline", "lang"]).size().to_dict() if len(FP) else {}
    strict_tp_pred = defaultdict(int)
    for r in rows:
        for k in dets:
            _, _, _, ps = score_prompt(r["entities"], preds[k][r["id"]])
            strict_tp_pred[(k, r["lang"])] += sum(ps)

    summary = []
    for k in dets:
        for lang in LANGS:
            sub = E[(E.pipeline == k) & (E.lang == lang)]
            n_p = npred[k][lang]; fp = nfp.get((k, lang), 0)
            p, rcl, f1 = prf(sub.hit.sum(), len(sub), n_p - fp, n_p)
            sp, sr, sf = prf(sub.strict.sum(), len(sub), strict_tp_pred[(k, lang)], n_p)
            row = {"pipeline": k, "lang": lang, "n_gold": len(sub), "n_pred": n_p, "fp": fp,
                   "precision": round(p, 3), "recall": round(rcl, 3), "f1": round(f1, 3),
                   "strict_precision": round(sp, 3), "strict_recall": round(sr, 3), "strict_f1": round(sf, 3)}
            for grp in ["structured", "unstructured"]:
                g = sub[sub.group == grp]
                row[f"recall_{grp}"] = round(g.hit.mean(), 3)
                per_prompt = g.groupby("id").hit.agg(["sum", "count"]).values.tolist()
                row[f"recall_{grp}_ci"] = bootstrap_recall(per_prompt)
            lats = [lat_med[k][r["id"]] for r in rows if r["lang"] == lang]
            row["latency_median_ms"] = round(statistics.median(lats), 3)
            row["latency_p95_ms"] = round(float(np.percentile(lats, 95)), 3)
            summary.append(row)
    S = pd.DataFrame(summary)
    S.to_csv(f"{a.out}/summary_by_language.csv", index=False)

    T = E.groupby(["pipeline", "lang", "label"]).agg(n=("hit", "size"), recall=("hit", "mean"),
                                                    strict_recall=("strict", "mean")).round(3).reset_index()
    T.to_csv(f"{a.out}/recall_by_type.csv", index=False)
    P = E[E.label == "PERSON"].groupby(["pipeline", "form"]).hit.agg(["size", "mean"]).round(3).reset_index()
    P.to_csv(f"{a.out}/person_recall_by_form.csv", index=False)
    G = E[E.label.isin(["PERSON", "LOC", "ORG"]) & E.in_gaz.notna()].groupby(["pipeline", "label", "in_gaz"]).hit.agg(["size", "mean"]).round(3).reset_index()
    G.to_csv(f"{a.out}/recall_by_gazetteer_coverage.csv", index=False)

    import re as _re
    hn = []
    for r in rows:
        gold_spans = [(g["start"], g["end"]) for g in r["entities"]]
        for m in _re.finditer(r"(?<!\d)\d{12}(?!\d)", r["text"]):
            if not any(m.start() < e and s_ < m.end() for s_, e in gold_spans):
                for k in dets:
                    hn.append({"pipeline": k, "flagged": any(m.start() < p["end"] and p["start"] < m.end() for p in preds[k][r["id"]])})
    HN = (pd.DataFrame(hn).groupby("pipeline").flagged.agg(["size", "sum"]).reset_index() if hn
          else pd.DataFrame(columns=["pipeline", "size", "sum"]))     # data sets without look-alike numbers
    HN.to_csv(f"{a.out}/hard_negatives_12digit.csv", index=False)

    tests = {}
    # H1: NER recall on Kazakh lower than on English (one-sided Fisher exact test, entity level).
    # Run for every non-rule, non-hybrid detector, on all entities and on names/places/orgs.
    h1 = {}
    for k in dets:
        if k == "rule" or k.startswith("hybrid"):
            continue
        h1[k] = {}
        for grp in ["all", "unstructured"]:
            s = E[E.pipeline == k] if grp == "all" else E[(E.pipeline == k) & (E.group == grp)]
            en, kk = s[s.lang == "en"].hit, s[s.lang == "kk"].hit
            tab = [[int(en.sum()), int(len(en) - en.sum())], [int(kk.sum()), int(len(kk) - kk.sum())]]
            h1[k][grp] = {"recall_en": round(float(en.mean()), 3), "recall_kk": round(float(kk.mean()), 3),
                          "table_en_kk_hit_miss": tab,
                          "p_one_sided": float(stats.fisher_exact(tab, alternative="greater").pvalue)}
    tests["H1_fisher_en_vs_kk"] = h1

    # Hybrid vs its own NER on names/places/orgs: one-sided exact McNemar, pooled and per language.
    # Entities are aligned by (prompt id, character offset).
    def mcnemar(sub_h, sub_n):
        a_ = sub_h.sort_values(["id", "start"]).hit.values
        b_ = sub_n.sort_values(["id", "start"]).hit.values
        b01 = int(((a_ == True) & (b_ == False)).sum()); b10 = int(((a_ == False) & (b_ == True)).sum())
        pv = stats.binomtest(b01, b01 + b10, 0.5, alternative="greater").pvalue if b01 + b10 else 1.0
        return {"n_entities": int(len(a_)), "hybrid_recall": round(float(a_.mean()), 3),
                "ner_recall": round(float(b_.mean()), 3), "hybrid_only": b01, "ner_only": b10,
                "p_one_sided": float(pv)}
    mc = {}
    for k in dets:
        partner = hybrid_partner(k) if k.startswith("hybrid") else None
        if partner not in dets:
            continue
        U = E[E.group == "unstructured"]
        mc[f"{k}_vs_{partner}"] = {
            "pooled": mcnemar(U[U.pipeline == k], U[U.pipeline == partner]),
            "by_condition": {lang: mcnemar(U[(U.pipeline == k) & (U.lang == lang)],
                                           U[(U.pipeline == partner) & (U.lang == lang)]) for lang in LANGS}}
    tests["mcnemar_hybrid_vs_ner_unstructured"] = mc

    # H2: rules faster than every other detector (one-sided Wilcoxon signed-rank, per prompt).
    ids = [r["id"] for r in rows]
    h2 = {}
    if "rule" in dets:
        for other in dets:
            if other == "rule":
                continue
            x = np.array([lat_med["rule"][i] for i in ids]); y = np.array([lat_med[other][i] for i in ids])
            w = stats.wilcoxon(x, y, alternative="less")
            h2[f"rule_vs_{other}"] = {"rule_median_ms": round(float(np.median(x)), 3),
                                      f"{other}_median_ms": round(float(np.median(y)), 3),
                                      f"{other}_p95_ms": round(float(np.percentile(y, 95)), 3),
                                      "p_one_sided": float(w.pvalue)}
    tests["H2_wilcoxon_latency"] = h2
    json.dump(tests, open(f"{a.out}/hypothesis_tests.json", "w"), indent=2, default=float)

    import spacy, scipy, pandas
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
           "spacy": spacy.__version__, "detectors": {k: model_id(d) for k, d in dets.items()},
           "spacy_ner_model_version": dets["ner"].nlp.meta.get("version") if "ner" in dets else None,
           "hf_labels_dropped": {k: d.dropped for k, d in dets.items() if hasattr(d, "dropped")},
           "presidio_threshold": a.presidio_threshold if "presidio" in dets else None,
           "numpy": np.__version__,
           "scipy": scipy.__version__, "pandas": pandas.__version__, "runs": a.runs,
           "n_prompts": len(rows), "n_gold": int(len(E) / len(dets))}
    env["device"] = a.device
    if a.device == "cuda":
        import torch
        env["gpu"] = torch.cuda.get_device_name(0)
    for mod in ["transformers", "torch", "presidio_analyzer"]:
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    if E["perturbation"].notna().any():
        (E.groupby(["pipeline", "perturbation", "group"]).hit.agg(recall="mean", n="size").round(3).reset_index()
          .to_csv(f"{a.out}/recall_by_perturbation.csv", index=False))
    json.dump(env, open(f"{a.out}/environment.json", "w"), indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S[["pipeline", "lang", "n_gold", "n_pred", "fp", "precision", "recall", "f1", "strict_f1",
             "recall_structured", "recall_unstructured", "latency_median_ms", "latency_p95_ms"]].to_string(index=False))
    print(json.dumps(tests, indent=1, default=float))

if __name__ == "__main__":
    main()
