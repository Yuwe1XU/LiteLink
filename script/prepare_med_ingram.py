import argparse
import json
import os
import random
import tarfile
import urllib.request
from collections import defaultdict


def parse_triple_line(line):
    line = line.strip()
    if not line:
        return None
    for delimiter in ("\t", ","):
        parts = line.split(delimiter)
        if len(parts) == 3:
            return tuple(p.strip() for p in parts)
    parts = line.split()
    if len(parts) == 3:
        return tuple(parts)
    return None


def load_triples(path):
    triples = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            triple = parse_triple_line(line)
            if triple is None:
                continue
            h, r, t = triple
            triples.append((h, r, t))
    # keep input order, remove exact duplicates
    seen = set()
    dedup = []
    for item in triples:
        if item in seen:
            continue
        dedup.append(item)
        seen.add(item)
    return dedup


def maybe_download_drkg(auto_download, download_url, output_root):
    if not auto_download:
        return None
    cache_dir = os.path.join(output_root, "data", "drkg_raw")
    os.makedirs(cache_dir, exist_ok=True)
    tar_path = os.path.join(cache_dir, "drkg.tar.gz")
    tsv_path = os.path.join(cache_dir, "drkg.tsv")
    if not os.path.exists(tsv_path):
        if not os.path.exists(tar_path):
            print(f"Downloading DRKG from: {download_url}")
            urllib.request.urlretrieve(download_url, tar_path)
        print(f"Extracting: {tar_path}")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(cache_dir)
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"drkg.tsv not found after extraction: {tsv_path}")
    return tsv_path


def split_inference_targets(inference_pool, seed, valid_ratio=0.1, test_ratio=0.1):
    rel_groups = defaultdict(list)
    for triple in inference_pool:
        rel_groups[triple[1]].append(triple)

    rng = random.Random(seed)
    inference_graph = []
    inf_valid = []
    inf_test = []

    for rel, group in rel_groups.items():
        local = list(group)
        rng.shuffle(local)
        n = len(local)
        if n < 3:
            inference_graph.extend(local)
            continue

        n_valid = max(1, int(round(n * valid_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        if n_valid + n_test >= n:
            n_valid = 1
            n_test = 1

        inf_valid.extend(local[:n_valid])
        inf_test.extend(local[n_valid:n_valid + n_test])
        inference_graph.extend(local[n_valid + n_test:])

    if not inf_valid or not inf_test:
        # fallback: simple global split if relation-wise split is too sparse
        all_edges = list(inference_pool)
        rng.shuffle(all_edges)
        n_valid = max(1, int(len(all_edges) * valid_ratio))
        n_test = max(1, int(len(all_edges) * test_ratio))
        if n_valid + n_test >= len(all_edges):
            n_valid = 1
            n_test = 1
        inf_valid = all_edges[:n_valid]
        inf_test = all_edges[n_valid:n_valid + n_test]
        inference_graph = all_edges[n_valid + n_test:]

    return inference_graph, inf_valid, inf_test


def write_triples(path, triples):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fout:
        for h, r, t in triples:
            fout.write(f"{h}\t{r}\t{t}\n")


def build_vocab_from_inference(inference_graph, inf_valid, inf_test):
    ent2id = {}
    rel2id = {}

    def add(h, r, t):
        if h not in ent2id:
            ent2id[h] = len(ent2id)
        if t not in ent2id:
            ent2id[t] = len(ent2id)
        if r not in rel2id:
            rel2id[r] = len(rel2id)

    for h, r, t in inference_graph:
        add(h, r, t)
    for h, r, t in inf_valid:
        add(h, r, t)
    for h, r, t in inf_test:
        add(h, r, t)

    return ent2id, rel2id


def build_fewshot_support(inference_graph, ent2id, rel2id, shot, sample_seed):
    by_rel = defaultdict(list)
    for h, r, t in inference_graph:
        by_rel[rel2id[r]].append((ent2id[h], ent2id[t]))

    rng = random.Random(sample_seed)
    output = {}
    for rel_id, pairs in by_rel.items():
        if len(pairs) < shot:
            continue
        picked = pairs if len(pairs) == shot else rng.sample(pairs, shot)
        output[str(rel_id)] = {
            "h": [int(x[0]) for x in picked],
            "t": [int(x[1]) for x in picked],
        }
    return output


def build_r2_files(all_triples, r2t_path, r2example_path, example_per_rel=5):
    rel_examples = defaultdict(list)
    for h, r, t in all_triples:
        if len(rel_examples[r]) < example_per_rel:
            rel_examples[r].append((h, t))

    with open(r2t_path, "w", encoding="utf-8") as fout:
        for rel in sorted(rel_examples.keys()):
            # Use relation token as fallback description.
            fout.write(f"{rel}\t{rel}\n")

    obj = {}
    for rel, pairs in rel_examples.items():
        obj[rel] = [{"head_name": [h], "tail_name": [t]} for h, t in pairs]

    with open(r2example_path, "w", encoding="utf-8") as fout:
        json.dump(obj, fout, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_triples", default=None, type=str,
                        help="Raw DRKG triples file (h<tab>r<tab>t or whitespace-separated)")
    parser.add_argument("--output_root", default=".", type=str,
                        help="Repository root. Outputs are written under this root.")
    parser.add_argument("--auto_download_drkg", action="store_true",
                        help="Download and extract DRKG automatically when --input_triples is not provided.")
    parser.add_argument("--drkg_url", default="https://dgl-data.s3-us-west-2.amazonaws.com/dataset/DRKG/drkg.tar.gz", type=str,
                        help="Official DRKG tar.gz URL.")
    parser.add_argument("--dataset_name", default="MedIngram", type=str,
                        help="Few-shot prefix used by run_fewshot, keep default unless script is customized.")
    parser.add_argument("--versions", default="25,50,75,100", type=str)
    parser.add_argument("--seed", default=1024, type=int)
    parser.add_argument("--train_ratio", default=0.6, type=float,
                        help="Fraction of all triples used in transductive_train for every version.")
    parser.add_argument("--inference_ratio_base", default=1.0, type=float,
                        help="Base ratio for inference pool scaling before version percentage.")
    args = parser.parse_args()

    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    output_root = os.path.abspath(os.path.expanduser(args.output_root))
    input_triples = args.input_triples
    if input_triples is None:
        input_triples = maybe_download_drkg(args.auto_download_drkg, args.drkg_url, output_root)
    if input_triples is None:
        raise ValueError("Provide --input_triples, or use --auto_download_drkg.")
    input_triples = os.path.abspath(os.path.expanduser(input_triples))
    triples = load_triples(input_triples)
    if len(triples) < 100:
        raise ValueError("Too few triples loaded. Please check input format and path.")

    rng = random.Random(args.seed)
    shuffled = list(triples)
    rng.shuffle(shuffled)

    n_train = int(len(shuffled) * args.train_ratio)
    n_train = max(1, min(n_train, len(shuffled) - 2))
    train_pool = shuffled[:n_train]
    remain_pool = shuffled[n_train:]

    llmoutput_dir = os.path.join(output_root, "llmoutput")
    os.makedirs(llmoutput_dir, exist_ok=True)
    build_r2_files(
        all_triples=triples,
        r2t_path=os.path.join(llmoutput_dir, "DRKG-r2t.txt"),
        r2example_path=os.path.join(llmoutput_dir, "DRKG-r2example.json"),
    )

    fewshot_root = os.path.join(output_root, "ingram_fewshot_ds")
    os.makedirs(fewshot_root, exist_ok=True)

    for idx, version in enumerate(versions):
        ver_num = int(version)
        local_seed = args.seed + idx * 1000
        local_rng = random.Random(local_seed)
        remain_local = list(remain_pool)
        local_rng.shuffle(remain_local)

        inf_scale = min(1.0, max(0.01, args.inference_ratio_base * ver_num / 100.0))
        n_inf = int(len(remain_local) * inf_scale)
        n_inf = max(3, min(n_inf, len(remain_local)))
        inference_pool = remain_local[:n_inf]

        inference_graph, inf_valid, inf_test = split_inference_targets(
            inference_pool=inference_pool,
            seed=local_seed + 7,
        )
        if len(inference_graph) == 0:
            raise ValueError(f"Version {version} produced empty inference_graph.")

        raw_dir = os.path.join(output_root, "ingram", "med", version, "raw")
        write_triples(os.path.join(raw_dir, "transductive_train.txt"), train_pool)
        write_triples(os.path.join(raw_dir, "inference_graph.txt"), inference_graph)
        write_triples(os.path.join(raw_dir, "inf_valid.txt"), inf_valid)
        write_triples(os.path.join(raw_dir, "inf_test.txt"), inf_test)

        ent2id, rel2id = build_vocab_from_inference(inference_graph, inf_valid, inf_test)
        for split_id, offset in enumerate((11, 29, 47), start=1):
            for shot in (1, 3):
                fewshot = build_fewshot_support(
                    inference_graph=inference_graph,
                    ent2id=ent2id,
                    rel2id=rel2id,
                    shot=shot,
                    sample_seed=local_seed + offset + shot,
                )
                out_name = f"{args.dataset_name}_{version}-{shot}shot-v{split_id}.json"
                out_path = os.path.join(fewshot_root, out_name)
                with open(out_path, "w", encoding="utf-8") as fout:
                    json.dump(fewshot, fout)

        print(
            f"[{version}] train={len(train_pool)} inference={len(inference_graph)} "
            f"valid={len(inf_valid)} test={len(inf_test)} rel={len(rel2id)} ent={len(ent2id)}"
        )


if __name__ == "__main__":
    main()
