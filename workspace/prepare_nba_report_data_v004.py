import csv
import json
import random
from collections import Counter
from pathlib import Path


RANDOM_SEED = 13
random.seed(RANDOM_SEED)

BASE = Path(r"C:/Users/Doohee Cho/Desktop/github/DPR")
SRC = BASE / "nba_dpr_output_only_relational"
OUT = BASE / "workspace" / "experiments" / "nba_paperflow_v004_rel" / "data"
OUT.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def stable_sample(rows, size):
    if size >= len(rows):
        return list(rows)
    rng = random.Random(RANDOM_SEED + size)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    idx = sorted(idx[:size])
    return [rows[i] for i in idx]


def relation_to_profile(relation_type: str):
    bm25_like = {"winner_opponent_relation", "player_result_relation"}
    if relation_type in bm25_like:
        return "bm25_hard"
    return "dpr_semantic"


def attach_profile(rows):
    out = []
    for row in rows:
        row = json.loads(json.dumps(row, ensure_ascii=False))
        meta = row.get("meta", {}) or {}
        relation_type = meta.get("relation_type", "unknown")
        meta["retrieval_profile"] = relation_to_profile(relation_type)
        row["meta"] = meta
        out.append(row)
    return out


def extract_eval_rows(split_rows):
    eval_rows = []
    for i, ex in enumerate(split_rows):
        pos_ids = [c["passage_id"] for c in ex.get("positive_ctxs", []) if c.get("passage_id")]
        if not pos_ids:
            continue
        meta = ex.get("meta", {}) or {}
        eval_rows.append(
            {
                "qid": f"q_{i}",
                "question": ex["question"],
                "answers": ex.get("answers", []),
                "answer_type": meta.get("relation_type", "unknown"),
                "retrieval_profile": meta.get("retrieval_profile", "unknown"),
                "game_id": meta.get("game_id"),
                "positive_passage_ids": pos_ids,
            }
        )
    return eval_rows


def write_eval_tsv(path: Path, eval_rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        for row in eval_rows:
            answers = row.get("answers") or []
            if not answers:
                answers = [row.get("game_id", "game")]
            w.writerow([row["question"], repr(answers), row["qid"]])


def count_profiles(rows):
    return Counter(r.get("meta", {}).get("retrieval_profile", "unknown") for r in rows)


def main():
    train = read_json(SRC / "dpr_nba_rel_output_only_train.json")
    dev = read_json(SRC / "dpr_nba_rel_output_only_validation.json")
    test = read_json(SRC / "dpr_nba_rel_output_only_test.json")

    train = attach_profile(train)
    dev = attach_profile(dev)
    test = attach_profile(test)

    train_bm25 = [r for r in train if r.get("meta", {}).get("retrieval_profile") == "bm25_hard"]
    train_sem = [r for r in train if r.get("meta", {}).get("retrieval_profile") == "dpr_semantic"]

    write_json(OUT / "train_full.json", train)
    write_json(OUT / "dev_full.json", dev)
    write_json(OUT / "test_full.json", test)
    write_json(OUT / "train_single_bm25_profile.json", train_bm25)
    write_json(OUT / "train_single_semantic_profile.json", train_sem)

    fracs = [0.25, 0.50, 0.75, 1.0]
    sample_files = {}
    for frac in fracs:
        n = max(1, int(round(len(train) * frac)))
        subset = stable_sample(train, n)
        name = f"train_full_{int(frac*100):02d}pct.json"
        write_json(OUT / name, subset)
        sample_files[f"{int(frac*100)}%"] = {"file": str(OUT / name), "size": len(subset)}

    val_eval = extract_eval_rows(dev)
    test_eval = extract_eval_rows(test)
    write_json(OUT / "eval_val_manifest.json", val_eval)
    write_json(OUT / "eval_test_manifest.json", test_eval)
    write_eval_tsv(OUT / "eval_val.tsv", val_eval)
    write_eval_tsv(OUT / "eval_test.tsv", test_eval)

    summary = {
        "dataset_name": "nba_output_only_relational",
        "train_size": len(train),
        "dev_size": len(dev),
        "test_size": len(test),
        "train_profile_counts": dict(count_profiles(train)),
        "dev_profile_counts": dict(count_profiles(dev)),
        "test_profile_counts": dict(count_profiles(test)),
        "single_bm25_size": len(train_bm25),
        "single_semantic_size": len(train_sem),
        "sample_efficiency_sets": sample_files,
        "val_eval_queries": len(val_eval),
        "test_eval_queries": len(test_eval),
        "ctx_tsv": str(SRC / "retrieval_assets" / "nba_rel_output_only_ctx.tsv"),
    }
    write_json(OUT / "data_prep_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
