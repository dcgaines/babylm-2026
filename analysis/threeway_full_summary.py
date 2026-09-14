#!/usr/bin/env python3
"""Three-way rating summary over all 90,000 student sentences, both teachers."""

import json
import pandas as pd
from scipy.stats import linregress

ORDER = ["grammatically_correct", "coherent_with_errors", "incoherent", "unparsed"]
NICE = {"grammatically_correct": "Grammatically correct",
        "coherent_with_errors": "Coherent but with errors",
        "incoherent": "Incoherent", "unparsed": "Unparsed"}

frames = {}
for t in ["qwen", "llama"]:
    df = pd.DataFrame([json.loads(l) for l in
                       open(f"analysis/threeway_full_{t}.jsonl", encoding="utf-8")])
    df["iteration"] = df["iteration"].astype(int)
    frames[t] = df

overall = pd.DataFrame({
    NICE[k]: {t: round((frames[t]["label"] == k).mean() * 100, 2) for t in ["qwen", "llama"]}
    for k in ORDER})
overall.index.name = "Teacher"
print("=== Overall (% of 90,000) ===")
print(overall.to_string())
overall.to_csv("analysis/threeway_overall.csv")

for t in ["qwen", "llama"]:
    df = frames[t]
    tab = (pd.crosstab(df["phase"], df["label"], normalize="index") * 100).round(2)
    tab = tab.reindex(index=["infant", "toddler", "child"],
                      columns=[c for c in ORDER if c in tab.columns])
    tab.columns = [NICE[c] for c in tab.columns]
    print(f"\n=== {t}: by phase (% within phase) ===")
    print(tab.to_string())
    tab.to_csv(f"analysis/threeway_by_phase_{t}.csv")

for t in ["qwen", "llama"]:
    df = frames[t]
    gc = df.groupby(["phase", "iteration"])["label"].apply(
        lambda s: (s == "grammatically_correct").mean() * 100).round(2).reset_index()
    piv = gc.pivot(index="iteration", columns="phase", values="label")[
        ["infant", "toddler", "child"]]
    piv.columns = [c.capitalize() for c in piv.columns]
    piv["All"] = df.groupby("iteration")["label"].apply(
        lambda s: (s == "grammatically_correct").mean() * 100).round(2)
    print(f"\n=== {t}: % grammatically correct, by iteration ===")
    print(piv.to_string())
    piv.to_csv(f"analysis/threeway_by_iteration_{t}.csv")
    print("  trend:")
    for ph in ["infant", "toddler", "child"]:
        s = df[df.phase == ph].groupby("iteration")["label"].apply(
            lambda x: (x == "grammatically_correct").mean() * 100)
        r = linregress(s.index, s.values)
        print(f"    {ph:8} slope {r.slope:+.3f} pts/iter  r={r.rvalue:+.3f}  p={r.pvalue:.4f}"
              f"   iter1 {s.iloc[0]:.2f} -> iter10 {s.iloc[-1]:.2f}")
    s = df.groupby("iteration")["label"].apply(
        lambda x: (x == "grammatically_correct").mean() * 100)
    r = linregress(s.index, s.values)
    print(f"    {'all':8} slope {r.slope:+.3f} pts/iter  r={r.rvalue:+.3f}  p={r.pvalue:.4f}"
          f"   iter1 {s.iloc[0]:.2f} -> iter10 {s.iloc[-1]:.2f}")

q, l = frames["qwen"].set_index("id")["label"], frames["llama"].set_index("id")["label"]
both = pd.DataFrame({"qwen": q, "llama": l}).dropna()
print(f"\n=== Qwen vs Llama agreement on all {len(both):,} sentences ===")
print(f"  exact agreement: {(both.qwen == both.llama).mean()*100:.2f}%")
print(pd.crosstab(both.qwen, both.llama).to_string())
