"""D86 bookkeeping: one table of every validation run on the rolling folds, for choosing the most-accurate-model recipe.

Reads results/eval/ladder_v2_s*_cv{2020..2023}.json. A run's configuration is its tag without the seed and the fold
(fold-specific submodel tags are normalised). For each configuration and architecture it reports, per fold and on
average: the validation log loss of the selected checkpoint, the same with the two orientations averaged (TTA), the
next-season log loss (D91; free of early-stopping optimism) and the flip gap; and the paired difference to that
architecture's reference configuration on the folds they share (mean, SD, folds won).

Selection rule (D86, D91, D92): an ingredient joins a track only if it improves the mean over the folds, wins most
folds, and does not lose on the next-season score where one exists.

    python scripts/d86_select.py [out.json]
"""
import glob
import json
import re
import statistics as st
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/eval/d86_table.json"
ARCH = {"_gru": "GRU", "_win0": "per-play", "": "transformer"}


def parse(path):
    m = re.match(r".*ladder_v2_s\d+_(.*)_cv(\d{4})\.json$", path.replace("\\", "/"))
    if not m:
        return None
    key, fold = m.group(1), int(m.group(2))
    key = re.sub(r"(_qbg(?:pl)?sub)\d{4}", r"\1", key)
    a = re.search(r"_state(_qbg[a-z]*|_[a-z0-9]+)?(_gru|_win\d+|_w\d+l\d+)?_cos", key)
    arch = (a.group(2) or "") if a else "?"
    if arch not in ARCH:
        return None
    cfg = key.replace(arch + "_cos", "_cos", 1) if arch else key
    return cfg, ARCH[arch], fold


def reference(cfg):
    if "_cos_r2" in cfg:
        return "mt_flip_novegas_state_qbg_cos_r2"
    return "mt_flip_novegas_state_qbg_cos_d80" if "_cos_d80" in cfg else "mt_flip_novegas_state_qbg_cos"


def main():
    runs = {}
    for f in glob.glob("results/eval/ladder_v2_s*_cv20*.json"):
        p = parse(f)
        if not p:
            continue
        r = json.load(open(f))
        runs.setdefault((p[0], p[1]), {})[p[2]] = {k: r.get(k) for k in ("best_val_ll", "val_ll_tta", "val_ll_flipview", "next_ll", "next_ll_tta", "flip_gap_mean_abs")}
    table = []
    for (cfg, arch), folds in sorted(runs.items()):
        ref = runs.get((reference(cfg), arch), {})
        row = {"config": cfg, "arch": arch, "folds": sorted(folds), "val": {y: folds[y]["best_val_ll"] for y in folds}}
        for name, k in (("val", "best_val_ll"), ("tta", "val_ll_tta"), ("next", "next_ll"), ("next_tta", "next_ll_tta"), ("gap", "flip_gap_mean_abs")):
            v = [folds[y][k] for y in folds if folds[y].get(k) is not None]
            row[f"{name}_mean"] = st.mean(v) if v else None
            row[f"{name}_n"] = len(v)
        for name, k in (("val", "best_val_ll"), ("tta", "val_ll_tta"), ("next", "next_ll")):
            d = [folds[y][k] - ref[y][k] for y in folds if y in ref and folds[y].get(k) is not None and ref[y].get(k) is not None]
            if d and cfg != reference(cfg):
                row[f"d_{name}"] = {"mean": st.mean(d), "sd": st.pstdev(d) if len(d) > 1 else 0.0, "won": sum(x < 0 for x in d), "n": len(d)}
        table.append(row)
    json.dump(table, open(OUT, "w"), indent=1)
    f4 = lambda x: "  –   " if x is None else f"{x:.4f}"
    dd = lambda d: "      –        " if not d else f"{d['mean']:+.4f}±{d['sd']:.4f} {d['won']}/{d['n']}"
    for arch in ("per-play", "GRU", "transformer"):
        print(f"\n== {arch}   (Δ vs the reference recipe on shared folds: mean±SD, folds won)")
        print(f"{'configuration':52s} folds  val     TTA     next    gap    | Δ val              Δ TTA              Δ next")
        for r in sorted((r for r in table if r["arch"] == arch), key=lambda r: (("_d80" not in r["config"]), r["val_mean"] or 9)):
            print(f"{r['config'][:52]:52s} {len(r['folds'])}    {f4(r['val_mean'])}  {f4(r['tta_mean'])}  {f4(r['next_mean'])}  {f4(r['gap_mean'])[:5]} | {dd(r.get('d_val'))}   {dd(r.get('d_tta'))}   {dd(r.get('d_next'))}")


if __name__ == "__main__":
    main()
