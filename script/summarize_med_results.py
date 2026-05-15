import argparse
import csv
import glob
import os
from collections import defaultdict


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def read_rows(csv_path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        for row in reader:
            row["_file"] = os.path.basename(csv_path)
            rows.append(row)
    return rows


def mean(values):
    return sum(values) / len(values) if values else None


def std(values):
    if not values:
        return None
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def run_tag_from_file(name):
    # ultra_results_med_{tag}.csv -> {tag}
    if name.startswith("ultra_results_med_") and name.endswith(".csv"):
        return name[len("ultra_results_med_"):-4]
    return name.replace(".csv", "")


def summarize(rows):
    # keep test split only
    rows = [r for r in rows if r.get("evaltype") == "test"]

    # group by ablation + kshot + prompt setting (+ dataset version) and average over v1,v2,v3
    grouped = defaultdict(lambda: {"mrr": [], "hits@10": [], "versions": set()})
    for r in rows:
        run_tag = run_tag_from_file(r["_file"])
        key = (
            run_tag,
            r.get("dataset", ""),
            r.get("k_shot", ""),
            r.get("llm_model", ""),
            r.get("prompt", ""),
            r.get("enttype", ""),
            r.get("mode", ""),
        )
        mrr = safe_float(r.get("mrr"))
        h10 = safe_float(r.get("hits@10"))
        if mrr is not None:
            grouped[key]["mrr"].append(mrr)
        if h10 is not None:
            grouped[key]["hits@10"].append(h10)
        if r.get("version"):
            grouped[key]["versions"].add(r["version"])

    records = []
    for key, vals in grouped.items():
        run_tag, dataset, k_shot, llm_model, prompt, enttype, mode = key
        rec = {
            "run_tag": run_tag,
            "dataset": dataset,
            "k_shot": k_shot,
            "llm_model": llm_model,
            "prompt": prompt,
            "enttype": enttype,
            "mode": mode,
            "num_rows": len(vals["mrr"]) if vals["mrr"] else len(vals["hits@10"]),
            "versions": ",".join(sorted(vals["versions"])),
            "mrr_mean": mean(vals["mrr"]),
            "mrr_std": std(vals["mrr"]),
            "hits10_mean": mean(vals["hits@10"]),
            "hits10_std": std(vals["hits@10"]),
        }
        records.append(rec)

    # sort for readability
    records.sort(key=lambda x: (x["run_tag"], x["k_shot"], x["mode"], x["prompt"], x["enttype"]))
    return records


def write_csv(records, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fields = [
        "run_tag", "dataset", "k_shot", "llm_model", "prompt", "enttype", "mode",
        "versions", "num_rows", "mrr_mean", "mrr_std", "hits10_mean", "hits10_std"
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def write_markdown(records, out_md):
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as fout:
        fout.write("# LiteLink Medical Experiment Results\n\n")
        fout.write("This file is auto-generated from `ultra_results_med_*.csv`.\n\n")
        fout.write("| Ablation | K-shot | Dataset | Calib | Prompt | EntType | MRR(mean±std) | Hits@10(mean±std) | Versions |\n")
        fout.write("|---|---|---|---|---|---|---:|---:|---|\n")
        for r in records:
            mrr = "NA" if r["mrr_mean"] is None else f"{r['mrr_mean']:.4f} ± {r['mrr_std']:.4f}"
            h10 = "NA" if r["hits10_mean"] is None else f"{r['hits10_mean']:.4f} ± {r['hits10_std']:.4f}"
            fout.write(
                f"| {r['run_tag']} | {r['k_shot']} | {r['dataset']} | {r['mode']} | "
                f"{r['prompt']} | {r['enttype']} | {mrr} | {h10} | {r['versions']} |\n"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", default="script/ultra_results_med_*.csv", type=str,
                        help="Glob pattern of result CSV files.")
    parser.add_argument("--out_csv", default="results/med_litelink_summary.csv", type=str)
    parser.add_argument("--out_md", default="results/med_litelink_summary.md", type=str)
    args = parser.parse_args()

    files = sorted(glob.glob(args.inputs))
    if not files:
        raise FileNotFoundError(f"No result files found: {args.inputs}")

    rows = []
    for f in files:
        rows.extend(read_rows(f))
    records = summarize(rows)
    write_csv(records, args.out_csv)
    write_markdown(records, args.out_md)
    print(f"Saved: {args.out_csv}")
    print(f"Saved: {args.out_md}")


if __name__ == "__main__":
    main()
