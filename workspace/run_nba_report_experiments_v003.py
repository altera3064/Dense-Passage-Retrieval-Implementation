import json
import re
import time
import math
import shlex
import random
import subprocess
from pathlib import Path
from collections import defaultdict, Counter


SEED = 13
random.seed(SEED)

BASE = Path(r"C:/Users/Doohee Cho/Desktop/github/DPR")
GRAPH_BASE = BASE.parent / "graphrag"
DPR_MAIN = BASE / "DPR-main"
PYTHON = DPR_MAIN / ".venv312" / "Scripts" / "python.exe"

EXP_ROOT = BASE / "workspace" / "experiments" / "nba_paperflow_v003"
DATA_DIR = EXP_ROOT / "data"
RUNS_DIR = EXP_ROOT / "runs"
EMB_DIR = EXP_ROOT / "embeddings"
RET_DIR = EXP_ROOT / "retrieval"
MET_DIR = EXP_ROOT / "metrics"
LOG_DIR = EXP_ROOT / "logs"

for d in [RUNS_DIR, EMB_DIR, RET_DIR, MET_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_cmd(name: str, argv, cwd=DPR_MAIN):
    t0 = time.time()
    proc = subprocess.run(
        argv,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    dt = time.time() - t0
    log_path = LOG_DIR / f"{name}.log"
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed with code={proc.returncode}. See {log_path}")
    return {"seconds": dt, "log_path": str(log_path), "stdout_tail": proc.stdout[-2000:]}


def pick_best_checkpoint(run_dir: Path, train_log_text: str):
    m = re.findall(r"Best validation checkpoint\s+([^\s]+)", train_log_text)
    if m:
        cand = Path(m[-1])
        if cand.exists():
            return cand
    cps = sorted(run_dir.glob("dpr_biencoder.*"), key=lambda p: p.stat().st_mtime)
    if not cps:
        raise RuntimeError(f"No checkpoint found in {run_dir}")
    return cps[-1]


def read_eval_manifest(split: str):
    data = read_json(DATA_DIR / f"eval_{split}_manifest.json")
    return data


def read_retrieval_output(path: Path):
    return read_json(path)


def eval_hits(retrieval_rows, eval_rows, topks=(1, 5, 20, 100)):
    # map question -> first match row index
    q_to_rows = defaultdict(list)
    for r in retrieval_rows:
        q_to_rows[r["question"]].append(r)

    rows = []
    for e in eval_rows:
        q = e["question"]
        rr = q_to_rows.get(q, [])
        if not rr:
            continue
        r = rr[0]
        retrieved_ids = [c["id"] for c in r.get("ctxs", [])]
        gold = set(e["positive_passage_ids"])
        # first rank
        first_rank = None
        for i, pid in enumerate(retrieved_ids, start=1):
            if pid in gold:
                first_rank = i
                break
        item = {
            "qid": e["qid"],
            "question": q,
            "answer_type": e["answer_type"],
            "retrieval_profile": e["retrieval_profile"],
            "first_hit_rank": first_rank if first_rank is not None else 10**9,
        }
        for k in topks:
            hit = any(pid in gold for pid in retrieved_ids[:k])
            item[f"hit@{k}"] = 1 if hit else 0
        rows.append(item)

    def agg(sub_rows):
        if not sub_rows:
            return {f"hit@{k}": 0.0 for k in topks} | {"mrr@100": 0.0, "count": 0}
        out = {}
        for k in topks:
            out[f"hit@{k}"] = sum(r[f"hit@{k}"] for r in sub_rows) / len(sub_rows)
        mrr = 0.0
        for r in sub_rows:
            rank = r["first_hit_rank"]
            if rank <= 100:
                mrr += 1.0 / rank
        out["mrr@100"] = mrr / len(sub_rows)
        out["count"] = len(sub_rows)
        return out

    single_like = {"player_points", "winner_team", "high_points_player", "top_mentioned_player"}
    multi_like = {"rival_team", "run_team", "streak_snap_team", "quarter_swing_team"}
    by_profile = defaultdict(list)
    by_group = defaultdict(list)
    for r in rows:
        by_profile[r["retrieval_profile"]].append(r)
        if r["answer_type"] in single_like:
            by_group["single_like"].append(r)
        if r["answer_type"] in multi_like:
            by_group["multi_like"].append(r)
        by_group["all"].append(r)

    summary = {
        "all": agg(by_group["all"]),
        "single_like": agg(by_group["single_like"]),
        "multi_like": agg(by_group["multi_like"]),
        "by_profile": {k: agg(v) for k, v in by_profile.items()},
        "per_query": rows,
    }
    return summary


def bm25_tokenize(text: str):
    return re.findall(r"[A-Za-z0-9]+", text.lower())


class SimpleBM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs_tokens
        self.N = len(docs_tokens)
        self.doc_lens = [len(d) for d in docs_tokens]
        self.avgdl = sum(self.doc_lens) / max(self.N, 1)
        self.df = Counter()
        self.tfs = []
        for d in docs_tokens:
            tf = Counter(d)
            self.tfs.append(tf)
            for t in tf:
                self.df[t] += 1

    def score(self, q_tokens, idx):
        tf = self.tfs[idx]
        dl = self.doc_lens[idx]
        s = 0.0
        seen = set()
        for t in q_tokens:
            if t in seen:
                continue
            seen.add(t)
            f = tf.get(t, 0)
            if f == 0:
                continue
            n = self.df.get(t, 0)
            idf = math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s += idf * (f * (self.k1 + 1) / denom)
        return s

    def rank(self, q, topk=100):
        q_tokens = bm25_tokenize(q)
        scored = [(self.score(q_tokens, i), i) for i in range(self.N)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:topk]


def load_ctx_tsv(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if not parts or parts[0] == "id":
                continue
            pid, text, title = parts[0], parts[1], parts[2] if len(parts) > 2 else ""
            rows.append({"id": pid, "text": text, "title": title})
    return rows


def run_bm25_eval(split="val", topk=100):
    eval_rows = read_eval_manifest(split)
    ctx_rows = load_ctx_tsv(BASE / "nba_dpr_baseline" / "retrieval_assets" / "nba_ctx.tsv")
    docs_tokens = [bm25_tokenize(r["text"]) for r in ctx_rows]

    t0 = time.time()
    bm25 = SimpleBM25(docs_tokens, k1=0.9, b=0.4)
    index_time = time.time() - t0

    retrieval_rows = []
    t1 = time.time()
    for e in eval_rows:
        ranked = bm25.rank(e["question"], topk=topk)
        ctxs = []
        for s, i in ranked:
            c = ctx_rows[i]
            ctxs.append(
                {
                    "id": c["id"],
                    "title": c["title"],
                    "text": c["text"],
                    "score": str(s),
                }
            )
        retrieval_rows.append({"question": e["question"], "answers": e["answers"], "ctxs": ctxs})
    search_time = time.time() - t1

    out_file = RET_DIR / f"bm25_{split}.json"
    write_json(out_file, retrieval_rows)
    summ = eval_hits(retrieval_rows, eval_rows, topks=(1, 5, 20, 100))
    summ["runtime"] = {
        "index_seconds": index_time,
        "search_seconds": search_time,
        "total_seconds": index_time + search_time,
        "queries": len(eval_rows),
        "passages": len(ctx_rows),
        "ms_per_query_search_only": (search_time / max(1, len(eval_rows))) * 1000.0,
    }
    return summ, out_file


def run_dpr_pipeline(exp_name, train_file: Path, dev_file: Path, train_overrides: dict, split="val"):
    run_dir = RUNS_DIR / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_args = [
        str(PYTHON),
        "train_dense_encoder.py",
        f'train_datasets=["{train_file.as_posix()}"]',
        f'dev_datasets=["{dev_file.as_posix()}"]',
        "train=biencoder_local",
        f'output_dir="{run_dir.as_posix()}"',
        "train.eval_per_epoch=1",
        "train.log_batch_step=20",
        "train.train_rolling_loss_step=20",
        "train.warmup_steps=0",
        "val_av_rank_start_epoch=1000",
        f"seed={SEED}",
        "hydra.run.dir=.",
    ]
    for k, v in train_overrides.items():
        train_args.append(f"{k}={v}")

    train_info = run_cmd(f"{exp_name}_train", train_args)
    train_log_text = (LOG_DIR / f"{exp_name}_train.log").read_text(encoding="utf-8", errors="replace")
    best_ckpt = pick_best_checkpoint(run_dir, train_log_text)

    emb_prefix = EMB_DIR / exp_name / "nba_ctx"
    emb_prefix.parent.mkdir(parents=True, exist_ok=True)
    emb_args = [
        str(PYTHON),
        "generate_dense_embeddings.py",
        f'model_file="{best_ckpt.as_posix()}"',
        "ctx_sources=nba_sources_v003",
        "ctx_src=nba_ctx",
        "shard_id=0",
        "num_shards=1",
        "batch_size=64",
        f'out_file="{emb_prefix.as_posix()}"',
        "hydra.run.dir=.",
    ]
    emb_info = run_cmd(f"{exp_name}_embed", emb_args)

    qa_name = "nba_val" if split == "val" else "nba_test"
    ret_file = RET_DIR / f"{exp_name}_{split}.json"
    ret_args = [
        str(PYTHON),
        "dense_retriever.py",
        f'model_file="{best_ckpt.as_posix()}"',
        "datasets=retriever_nba_v003",
        "ctx_sources=nba_sources_v003",
        f"qa_dataset={qa_name}",
        "ctx_datatsets=[nba_ctx]",
        f'encoded_ctx_files=["{(str(emb_prefix) + "_0").replace("\\\\", "/")}"]',
        "n_docs=100",
        "batch_size=64",
        "validation_workers=1",
        f'out_file="{ret_file.as_posix()}"',
        "hydra.run.dir=.",
    ]
    ret_info = run_cmd(f"{exp_name}_retrieve_{split}", ret_args)

    eval_rows = read_eval_manifest(split)
    retrieval_rows = read_retrieval_output(ret_file)
    metrics = eval_hits(retrieval_rows, eval_rows, topks=(1, 5, 20, 100))
    metrics["runtime"] = {
        "train_seconds": train_info["seconds"],
        "embed_seconds": emb_info["seconds"],
        "retrieve_seconds": ret_info["seconds"],
        "total_seconds": train_info["seconds"] + emb_info["seconds"] + ret_info["seconds"],
    }
    metrics["artifacts"] = {
        "best_checkpoint": best_ckpt.as_posix(),
        "embedding_file": (str(emb_prefix) + "_0").replace("\\", "/"),
        "retrieval_file": ret_file.as_posix(),
    }
    return metrics


def fuse_bm25_dpr(bm25_rows, dpr_rows, alpha=0.5, topk=100):
    fused = []
    dpr_by_q = {r["question"]: r for r in dpr_rows}
    for br in bm25_rows:
        q = br["question"]
        dr = dpr_by_q.get(q, {"ctxs": []})
        b_rank = {c["id"]: i + 1 for i, c in enumerate(br.get("ctxs", []))}
        d_rank = {c["id"]: i + 1 for i, c in enumerate(dr.get("ctxs", []))}
        all_ids = set(b_rank) | set(d_rank)
        scored = []
        for pid in all_ids:
            sb = 1.0 / (60.0 + b_rank.get(pid, 10**6))
            sd = 1.0 / (60.0 + d_rank.get(pid, 10**6))
            s = alpha * sd + (1 - alpha) * sb
            scored.append((s, pid))
        scored.sort(reverse=True)
        id_to_ctx = {}
        for c in br.get("ctxs", []):
            id_to_ctx[c["id"]] = c
        for c in dr.get("ctxs", []):
            id_to_ctx[c["id"]] = c
        ctxs = []
        for s, pid in scored[:topk]:
            c = id_to_ctx.get(pid, {"id": pid, "title": "", "text": ""})
            ctxs.append(
                {
                    "id": pid,
                    "title": c.get("title", ""),
                    "text": c.get("text", ""),
                    "score": f"{s:.8f}",
                }
            )
        fused.append({"question": q, "answers": br.get("answers", []), "ctxs": ctxs})
    return fused


def compute_filtering_stats():
    # Compare source GraphRAG rows to final DPR QA rows.
    src_labels = {}
    for split in ["train", "validation", "test"]:
        p = GRAPH_BASE / "preprocessed_qfs" / "labels" / f"{split}.jsonl"
        n_rows = 0
        total_words = 0
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                n_rows += 1
                obj = json.loads(line)
                total_words += len((obj.get("output") or "").split())
        src_labels[split] = {"rows": n_rows, "words": total_words}

    prep = read_json(DATA_DIR / "data_prep_summary.json")
    dpr_sum = read_json(BASE / "nba_dpr_baseline" / "summary.json")
    dpr_by_split = {x["split"]: x for x in dpr_sum}

    out = {}
    for split in ["train", "validation", "test"]:
        src = src_labels[split]
        dst = dpr_by_split[split]
        out[split] = {
            "source_games": src["rows"],
            "source_words": src["words"],
            "kept_games": dst["input_games"],
            "kept_passages": dst["passages"],
            "kept_qa_samples": dst["qa_samples"],
            "estimated_wordpiece_tokens": dst["estimated_wordpiece_tokens"],
            "kept_game_ratio": dst["input_games"] / max(1, src["rows"]),
            "word_ratio_vs_source": (dst["estimated_wordpiece_tokens"] / 1.28) / max(1, src["words"]),
        }
    return {"source": src_labels, "dpr_summary": dpr_by_split, "computed": out, "prep_summary": prep}


def topk_qa_accuracy_from_retrieval(eval_rows, retrieval_rows, k):
    # simple end-to-end proxy: if any retrieved passage in top-k is a known positive, reader can answer.
    # This isolates retriever effect on final QA in our synthetic setup.
    q_to_rr = {r["question"]: r for r in retrieval_rows}
    ok = 0
    total = 0
    for e in eval_rows:
        rr = q_to_rr.get(e["question"])
        if not rr:
            continue
        total += 1
        pset = set(e["positive_passage_ids"])
        ids = [c["id"] for c in rr.get("ctxs", [])[:k]]
        if any(i in pset for i in ids):
            ok += 1
    return ok / max(1, total), total


def run_all():
    results = {"seed": SEED, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    filtering = compute_filtering_stats()
    results["filtering"] = filtering

    train_full = DATA_DIR / "train_full.json"
    dev_full = DATA_DIR / "dev_full.json"
    train_single = DATA_DIR / "train_single_bm25_profile.json"

    # Main DPR models (single vs multi).
    main_models = {
        "dpr_single": {
            "train_file": train_single,
            "overrides": {
                "train.num_train_epochs": 2,
                "train.batch_size": 8,
                "train.dev_batch_size": 16,
                "train.hard_negatives": 1,
                "train.other_negatives": 0,
            },
        },
        "dpr_multi": {
            "train_file": train_full,
            "overrides": {
                "train.num_train_epochs": 2,
                "train.batch_size": 8,
                "train.dev_batch_size": 16,
                "train.hard_negatives": 1,
                "train.other_negatives": 0,
            },
        },
    }

    main_metrics = {}
    for name, spec in main_models.items():
        main_metrics[name] = run_dpr_pipeline(name, spec["train_file"], dev_full, spec["overrides"], split="val")
    results["main_models"] = main_metrics

    # BM25 baseline.
    bm25_metrics, bm25_file = run_bm25_eval(split="val", topk=100)
    results["bm25"] = bm25_metrics
    results["bm25"]["artifacts"] = {"retrieval_file": bm25_file.as_posix()}

    # Hybrid BM25 + DPR (use best DPR = dpr_multi).
    dpr_rows = read_retrieval_output(Path(main_metrics["dpr_multi"]["artifacts"]["retrieval_file"]))
    bm_rows = read_retrieval_output(bm25_file)
    fused_rows = fuse_bm25_dpr(bm_rows, dpr_rows, alpha=0.5, topk=100)
    fused_file = RET_DIR / "bm25_plus_dpr_val.json"
    write_json(fused_file, fused_rows)
    val_eval_rows = read_eval_manifest("val")
    fused_metrics = eval_hits(fused_rows, val_eval_rows, topks=(1, 5, 20, 100))
    results["bm25_plus_dpr"] = fused_metrics
    results["bm25_plus_dpr"]["artifacts"] = {"retrieval_file": fused_file.as_posix()}

    # Sample-efficiency (multi setting).
    sample_sets = [
        ("25", DATA_DIR / "train_full_25pct.json"),
        ("50", DATA_DIR / "train_full_50pct.json"),
        ("75", DATA_DIR / "train_full_75pct.json"),
        ("100", DATA_DIR / "train_full_100pct.json"),
    ]
    sample_metrics = {}
    for tag, train_file in sample_sets:
        exp = f"dpr_multi_sample_{tag}"
        sample_metrics[tag] = run_dpr_pipeline(
            exp,
            train_file,
            dev_full,
            {
                "train.num_train_epochs": 2,
                "train.batch_size": 8,
                "train.dev_batch_size": 16,
                "train.hard_negatives": 1,
                "train.other_negatives": 0,
            },
            split="val",
        )
    results["sample_efficiency"] = sample_metrics

    # Table-3-like ablation on training negatives and in-batch behavior.
    ablations = {
        "std_1ofN_random": {
            "train.batch_size": 1,
            "train.num_train_epochs": 1,
            "train.hard_negatives": 0,
            "train.other_negatives": 1,
            "note": "No in-batch negatives; one random negative.",
        },
        "std_1ofN_bm25": {
            "train.batch_size": 1,
            "train.num_train_epochs": 1,
            "train.hard_negatives": 1,
            "train.other_negatives": 0,
            "note": "No in-batch negatives; one BM25 hard negative.",
        },
        "inbatch_gold7": {
            "train.batch_size": 8,
            "train.num_train_epochs": 1,
            "train.hard_negatives": 0,
            "train.other_negatives": 0,
            "note": "In-batch negatives only (approx 7 gold negatives/query).",
        },
        "inbatch_gold7_bm25_1": {
            "train.batch_size": 8,
            "train.num_train_epochs": 1,
            "train.hard_negatives": 1,
            "train.other_negatives": 0,
            "note": "In-batch + one BM25 hard negative/query.",
        },
        "inbatch_gold7_bm25_2": {
            "train.batch_size": 8,
            "train.num_train_epochs": 1,
            "train.hard_negatives": 2,
            "train.other_negatives": 0,
            "note": "In-batch + two BM25 hard negatives/query.",
        },
    }
    ablation_metrics = {}
    for name, ov in ablations.items():
        overrides = {k: v for k, v in ov.items() if k.startswith("train.")}
        overrides["train.dev_batch_size"] = 16
        m = run_dpr_pipeline(f"abl_{name}", train_full, dev_full, overrides, split="val")
        m["note"] = ov["note"]
        # effective negatives estimate for visualization
        bsz = int(overrides["train.batch_size"])
        hn = int(overrides["train.hard_negatives"])
        on = int(overrides["train.other_negatives"])
        m["effective_negatives_per_query_est"] = max(0, bsz - 1) + hn + on
        ablation_metrics[name] = m
    results["ablation"] = ablation_metrics

    # Question answering proxy (retriever + oracle-positive-reader).
    # We report Top-20 QA accuracy as in the paper flow.
    val_eval = read_eval_manifest("val")
    qa_variants = {}
    qa_inputs = {
        "single": read_retrieval_output(Path(main_metrics["dpr_single"]["artifacts"]["retrieval_file"])),
        "multi": read_retrieval_output(Path(main_metrics["dpr_multi"]["artifacts"]["retrieval_file"])),
        "bm25": read_retrieval_output(bm25_file),
        "dpr": read_retrieval_output(Path(main_metrics["dpr_multi"]["artifacts"]["retrieval_file"])),
        "bm25+dpr": fused_rows,
    }
    for name, rows in qa_inputs.items():
        acc20, n = topk_qa_accuracy_from_retrieval(val_eval, rows, k=20)
        acc100, _ = topk_qa_accuracy_from_retrieval(val_eval, rows, k=100)
        qa_variants[name] = {"qa_top20_accuracy": acc20, "qa_top100_accuracy": acc100, "queries": n}
    results["qa_proxy"] = qa_variants

    # Qualitative examples: choose one BM25 win and one DPR win at top-1.
    perq_bm = {r["qid"]: r for r in bm25_metrics["per_query"]}
    perq_dm = {r["qid"]: r for r in main_metrics["dpr_multi"]["per_query"]}
    by_q = {e["qid"]: e for e in val_eval}
    bm_win = None
    dpr_win = None
    for qid, e in by_q.items():
        b = perq_bm.get(qid)
        d = perq_dm.get(qid)
        if not b or not d:
            continue
        if b["hit@1"] == 1 and d["hit@1"] == 0 and bm_win is None:
            bm_win = qid
        if d["hit@1"] == 1 and b["hit@1"] == 0 and dpr_win is None:
            dpr_win = qid
    results["qualitative_ids"] = {"bm25_win_qid": bm_win, "dpr_win_qid": dpr_win}

    out_path = MET_DIR / "results_v003.json"
    write_json(out_path, results)
    print(f"Saved: {out_path}")
    print(json.dumps({
        "main_models": {k: {"hit@20": v["all"]["hit@20"], "hit@100": v["all"]["hit@100"]} for k, v in main_metrics.items()},
        "bm25": {"hit@20": bm25_metrics["all"]["hit@20"], "hit@100": bm25_metrics["all"]["hit@100"]},
        "hybrid": {"hit@20": fused_metrics["all"]["hit@20"], "hit@100": fused_metrics["all"]["hit@100"]},
    }, indent=2))


if __name__ == "__main__":
    run_all()
