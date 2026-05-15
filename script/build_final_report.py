import argparse
import csv
import os


def load_csv(path):
    with open(path, "r", encoding="utf-8") as fin:
        return list(csv.DictReader(fin))


def to_float(x):
    try:
        return float(x)
    except Exception:
        return None


def build_reference_summary(rows):
    # average over all versions for each shot/model
    agg = {}
    for r in rows:
        key = (r["shot"], r["model"])
        agg.setdefault(key, []).append(to_float(r["hits10"]))

    out = []
    for (shot, model), vals in agg.items():
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        out.append((shot, model, sum(vals) / len(vals)))
    out.sort(key=lambda x: ({"3shot": 0, "1shot": 1, "0shot": 2}.get(x[0], 9), x[1]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference_csv", default="results/reference_prolink_ingram_hits10_extracted.csv")
    parser.add_argument("--med_md", default="results/med_litelink_summary.md")
    parser.add_argument("--out", default="results/final_litelink_report.md")
    args = parser.parse_args()

    ref_rows = load_csv(args.reference_csv)
    ref_summary = build_reference_summary(ref_rows)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fout:
        fout.write("# Final LiteLink Experiment Report\n\n")
        fout.write("## Part A. Extracted Existing Results (from ACL Findings 2024)\n\n")
        fout.write("| Shot | Model | Hits@10 (avg over 12 InGram splits) |\n")
        fout.write("|---|---|---:|\n")
        for shot, model, score in ref_summary:
            fout.write(f"| {shot} | {model} | {score:.1f} |\n")
        fout.write("\n")
        fout.write("Detailed extracted rows:\n")
        fout.write(f"- `{args.reference_csv}`\n\n")

        fout.write("## Part B. Medical Dataset Results (MedIngram/DRKG)\n\n")
        if os.path.exists(args.med_md):
            with open(args.med_md, "r", encoding="utf-8") as fin:
                content = fin.read()
            # skip title line from med summary to avoid duplicate H1
            lines = content.splitlines()
            if lines and lines[0].startswith("#"):
                lines = lines[1:]
            fout.write("\n".join(lines).strip())
            fout.write("\n")
        else:
            fout.write(f"Medical summary file not found: `{args.med_md}`\n")

    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
