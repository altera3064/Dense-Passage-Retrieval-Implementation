import json
import os
from pathlib import Path

import run_nba_report_experiments_v004 as r


def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    train_full = r.DATA_DIR / "train_full.json"
    dev_full = r.DATA_DIR / "dev_full.json"

    exp_name = "dpr_single_table2"
    tried = []
    state = None
    candidate_overrides = [
        {
            "train.num_train_epochs": r.DEFAULT_EPOCHS,
            "train.batch_size": r.DEFAULT_BATCH_SIZE,
            "train.dev_batch_size": r.DEFAULT_DEV_BATCH_SIZE,
            "train.gradient_accumulation_steps": 1,
            "train.hard_negatives": 1,
            "train.other_negatives": 8,
        },
        {
            "train.num_train_epochs": r.DEFAULT_EPOCHS,
            "train.batch_size": 4,
            "train.dev_batch_size": 8,
            "train.gradient_accumulation_steps": 4,
            "train.hard_negatives": 1,
            "train.other_negatives": 8,
        },
        {
            "train.num_train_epochs": r.DEFAULT_EPOCHS,
            "train.batch_size": 4,
            "train.dev_batch_size": 8,
            "train.gradient_accumulation_steps": 4,
            "train.hard_negatives": 1,
            "train.other_negatives": 4,
        },
    ]
    last_err = None
    for ov in candidate_overrides:
        try:
            state = r.train_and_index(exp_name, train_full, dev_full, ov)
            selected_overrides = ov
            break
        except Exception as e:
            tried.append(ov)
            last_err = str(e)
    if state is None:
        raise RuntimeError(f"All training configs failed. Last error: {last_err}")

    dpr_val = r.run_dense_retrieval(exp_name, state["best_checkpoint"], state["embedding_file"], split="val")
    dpr_test = r.run_dense_retrieval(exp_name, state["best_checkpoint"], state["embedding_file"], split="test")

    bm25_val, bm25_val_file = r.run_bm25_eval(split="val", topk=100)
    bm25_test, bm25_test_file = r.run_bm25_eval(split="test", topk=100)

    dpr_val_rows = r.read_json(Path(dpr_val["artifacts"]["retrieval_file"]))
    dpr_test_rows = r.read_json(Path(dpr_test["artifacts"]["retrieval_file"]))
    bm_val_rows = r.read_json(bm25_val_file)
    bm_test_rows = r.read_json(bm25_test_file)

    fused_val_rows = r.fuse_bm25_dpr(bm_val_rows, dpr_val_rows, alpha=0.5, topk=100)
    fused_test_rows = r.fuse_bm25_dpr(bm_test_rows, dpr_test_rows, alpha=0.5, topk=100)
    fused_val = r.eval_hits(fused_val_rows, r.read_eval_manifest("val"), topks=(1, 5, 20, 100))
    fused_test = r.eval_hits(fused_test_rows, r.read_eval_manifest("test"), topks=(1, 5, 20, 100))

    out = {
        "selected_train_overrides": selected_overrides,
        "failed_attempts": tried,
        "table2": {
            "val": {
                "BM25": {"top20": bm25_val["all"]["hit@20"], "top100": bm25_val["all"]["hit@100"]},
                "Single DPR": {"top20": dpr_val["all"]["hit@20"], "top100": dpr_val["all"]["hit@100"]},
                "BM25 + DPR": {"top20": fused_val["all"]["hit@20"], "top100": fused_val["all"]["hit@100"]},
            },
            "test": {
                "BM25": {"top20": bm25_test["all"]["hit@20"], "top100": bm25_test["all"]["hit@100"]},
                "Single DPR": {"top20": dpr_test["all"]["hit@20"], "top100": dpr_test["all"]["hit@100"]},
                "BM25 + DPR": {"top20": fused_test["all"]["hit@20"], "top100": fused_test["all"]["hit@100"]},
            },
        },
        "artifacts": {
            "dpr_checkpoint": state["best_checkpoint"].as_posix(),
            "dpr_embedding": state["embedding_file"].as_posix(),
            "dpr_val": dpr_val["artifacts"]["retrieval_file"],
            "dpr_test": dpr_test["artifacts"]["retrieval_file"],
            "bm25_val": bm25_val_file.as_posix(),
            "bm25_test": bm25_test_file.as_posix(),
        },
    }

    out_path = r.MET_DIR / "results_table2_only_v004.json"
    r.write_json(out_path, out)
    print(json.dumps(out["table2"], indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
