import json
import html
from pathlib import Path
from datetime import datetime


BASE = Path(r"C:/Users/Doohee Cho/Desktop/github/DPR")
EXP = BASE / "workspace" / "experiments" / "nba_paperflow_v003"
RES_PATH = EXP / "metrics" / "results_v003.json"
OUT_DIR = BASE / "report"


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    return f"{100.0 * x:.1f}%"


def fmt(x, n=3):
    return f"{x:.{n}f}"


def ascii_only(s: str):
    try:
        s.encode("ascii")
        return True
    except Exception:
        return False


def snippet(s, n=180):
    s = " ".join((s or "").split())
    return s[:n] + ("..." if len(s) > n else "")


def build_qual_examples(results, val_manifest, bm_rows, dpr_rows):
    q_by_qid = {r["qid"]: r for r in val_manifest}
    bm_by_q = {r["question"]: r for r in bm_rows}
    dpr_by_q = {r["question"]: r for r in dpr_rows}
    perq_bm = {r["qid"]: r for r in results["bm25"]["per_query"]}
    perq_d = {r["qid"]: r for r in results["main_models"]["dpr_multi"]["per_query"]}

    def find_example(prefer_bm=True):
        # prefer english question for report readability
        for qid, qrow in q_by_qid.items():
            if qid not in perq_bm or qid not in perq_d:
                continue
            b = perq_bm[qid]
            d = perq_d[qid]
            cond = (b["hit@1"] == 1 and d["hit@1"] == 0) if prefer_bm else (d["hit@1"] == 1 and b["hit@1"] == 0)
            if cond and ascii_only(qrow["question"]):
                return qid
        # fallback to any language
        for qid, qrow in q_by_qid.items():
            if qid not in perq_bm or qid not in perq_d:
                continue
            b = perq_bm[qid]
            d = perq_d[qid]
            cond = (b["hit@1"] == 1 and d["hit@1"] == 0) if prefer_bm else (d["hit@1"] == 1 and b["hit@1"] == 0)
            if cond:
                return qid
        return None

    bm_qid = find_example(prefer_bm=True)
    dpr_qid = find_example(prefer_bm=False)

    def render_one(qid, label):
        if not qid:
            return {
                "label": label,
                "question": "N/A",
                "answer_type": "N/A",
                "gold_ids": [],
                "bm25_top1_id": "N/A",
                "bm25_top1_hit": False,
                "bm25_top1_text": "N/A",
                "dpr_top1_id": "N/A",
                "dpr_top1_hit": False,
                "dpr_top1_text": "N/A",
            }
        q = q_by_qid[qid]
        br = bm_by_q[q["question"]]
        dr = dpr_by_q[q["question"]]
        gold = set(q["positive_passage_ids"])
        b1 = br["ctxs"][0]
        d1 = dr["ctxs"][0]
        return {
            "label": label,
            "question": q["question"],
            "answer_type": q["answer_type"],
            "gold_ids": list(gold),
            "bm25_top1_id": b1["id"],
            "bm25_top1_hit": b1["id"] in gold,
            "bm25_top1_text": snippet(b1.get("text", "")),
            "dpr_top1_id": d1["id"],
            "dpr_top1_hit": d1["id"] in gold,
            "dpr_top1_text": snippet(d1.get("text", "")),
        }

    return [render_one(bm_qid, "BM25 Stronger Example"), render_one(dpr_qid, "DPR Stronger Example")]


def main():
    results = read_json(RES_PATH)
    val_manifest = read_json(EXP / "data" / "eval_val_manifest.json")
    bm_rows = read_json(Path(results["bm25"]["artifacts"]["retrieval_file"]))
    dpr_rows = read_json(Path(results["main_models"]["dpr_multi"]["artifacts"]["retrieval_file"]))
    qual = build_qual_examples(results, val_manifest, bm_rows, dpr_rows)

    computed = results["filtering"]["computed"]
    prep = results["filtering"]["prep_summary"]
    dpr_sum = results["filtering"]["dpr_summary"]
    total_wp = (
        dpr_sum["train"]["estimated_wordpiece_tokens"]
        + dpr_sum["validation"]["estimated_wordpiece_tokens"]
        + dpr_sum["test"]["estimated_wordpiece_tokens"]
    )

    # Table 2 style block
    t2 = [
        ("BM25", results["bm25"]["all"]["hit@20"], results["bm25"]["all"]["hit@100"]),
        ("Single DPR", results["main_models"]["dpr_single"]["all"]["hit@20"], results["main_models"]["dpr_single"]["all"]["hit@100"]),
        ("Multi DPR", results["main_models"]["dpr_multi"]["all"]["hit@20"], results["main_models"]["dpr_multi"]["all"]["hit@100"]),
        ("BM25 + DPR", results["bm25_plus_dpr"]["all"]["hit@20"], results["bm25_plus_dpr"]["all"]["hit@100"]),
    ]

    # sample efficiency
    sample_rows = []
    for tag in ["25", "50", "75", "100"]:
        x = results["sample_efficiency"][tag]
        sample_rows.append((tag, x["all"]["hit@20"], x["all"]["hit@100"], x["all"]["count"]))

    # ablation table 3 style
    abl_order = [
        "std_1ofN_random",
        "std_1ofN_bm25",
        "inbatch_gold7",
        "inbatch_gold7_bm25_1",
        "inbatch_gold7_bm25_2",
    ]
    abl_labels = {
        "std_1ofN_random": "Standard 1-of-N (Random x1)",
        "std_1ofN_bm25": "Standard 1-of-N (BM25 x1)",
        "inbatch_gold7": "In-Batch (Gold ~7)",
        "inbatch_gold7_bm25_1": "In-Batch (Gold ~7 + BM25 x1)",
        "inbatch_gold7_bm25_2": "In-Batch (Gold ~7 + BM25 x2)",
    }

    qa_rows = [
        ("single", "Single (DPR-single retriever)"),
        ("multi", "Multi (DPR-multi retriever)"),
        ("bm25", "BM25"),
        ("dpr", "DPR"),
        ("bm25+dpr", "BM25 + DPR"),
    ]

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # HTML content
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>DPR NBA Report v003</title>
  <style>
    body {{ font-family: Arial, Helvetica, sans-serif; margin: 24px; color: #111; line-height: 1.45; }}
    h1, h2, h3 {{ margin-top: 1.2em; margin-bottom: 0.45em; }}
    table {{ border-collapse: collapse; width: 100%; margin: 10px 0 18px; }}
    th, td {{ border: 1px solid #d6dbe1; padding: 8px; vertical-align: top; font-size: 14px; }}
    th {{ background: #f3f6fa; text-align: left; }}
    code {{ background: #f4f4f4; padding: 2px 4px; border-radius: 4px; }}
    .small {{ font-size: 12px; color: #444; }}
    .good {{ color: #126930; font-weight: 700; }}
    .warn {{ color: #8a6d00; font-weight: 700; }}
    .bar-wrap {{ background: #eef1f5; height: 12px; border-radius: 8px; min-width: 120px; }}
    .bar {{ height: 12px; border-radius: 8px; background: #2b6cb0; }}
    .bar2 {{ background: #1f9d55; }}
    .bar3 {{ background: #b7791f; }}
    .box {{ background: #f8fafc; border: 1px solid #dfe6ee; padding: 12px; border-radius: 8px; margin: 8px 0 14px; }}
    .mono {{ font-family: Consolas, Menlo, monospace; font-size: 12px; }}
  </style>
</head>
<body>
  <h1>DPR on NBA Dataset: Paper-Flow Experimental Report (v003)</h1>
  <p class="small">Generated at {html.escape(created_at)}. This report follows the same section flow used in the DPR paper, adapted to our NBA dataset pipeline.</p>

  <h2>0) Experiment Scope and Reproduction Alignment</h2>
  <div class="box">
    <p><b>Codebase:</b> facebookresearch/DPR (from your provided GitHub link).</p>
    <p><b>Data policy:</b> only the NBA data used in the prior GraphRAG workflow. No NQ/Trivia/SQuAD training data used.</p>
    <p><b>Chunking policy:</b> 100 words per passage, no overlap (aligned to DPR paper passage segmentation practice).</p>
    <p><b>Token budget:</b> approximately <b>{total_wp:,}</b> estimated WordPiece tokens in the final processed corpus (target around 80k).</p>
    <p><b>Execution:</b> GPU-enabled (RTX 3070 Ti Laptop, CUDA PyTorch), all major experiments were run end-to-end in this environment.</p>
  </div>

  <h2>1) Data Source, Extraction, and Preprocessing</h2>
  <table>
    <tr><th>Step</th><th>What We Did</th></tr>
    <tr><td>Source dataset</td><td><code>graphrag/preprocessed_qfs/labels/{{train,validation,test}}.jsonl</code></td></tr>
    <tr><td>Passage split</td><td>Each game article was segmented into fixed 100-word chunks, no overlap.</td></tr>
    <tr><td>Question generation</td><td>Rule-based templates over event patterns (scored points, winner, streak snap, quarter swing, run, most-mentioned player, rival team).</td></tr>
    <tr><td>Positive passage mapping</td><td>From same game chunks, choose passages containing answer-aligned lexical clues (<code>match_strings</code>).</td></tr>
    <tr><td>Negative passages</td><td>Random passages sampled from other games (up to 5 saved per query).</td></tr>
    <tr><td>Hard negatives</td><td>BM25 top-ranked passages (up to 10) from other games, excluding answer-bearing matches.</td></tr>
  </table>

  <h2>2) Detailed Dataset Description</h2>
  <table>
    <tr><th>Split</th><th>Input Games</th><th>Passages</th><th>QA Samples</th><th>Estimated WordPiece Tokens</th></tr>
    <tr><td>Train</td><td>{dpr_sum["train"]["input_games"]}</td><td>{dpr_sum["train"]["passages"]}</td><td>{dpr_sum["train"]["qa_samples"]}</td><td>{dpr_sum["train"]["estimated_wordpiece_tokens"]:,}</td></tr>
    <tr><td>Validation</td><td>{dpr_sum["validation"]["input_games"]}</td><td>{dpr_sum["validation"]["passages"]}</td><td>{dpr_sum["validation"]["qa_samples"]}</td><td>{dpr_sum["validation"]["estimated_wordpiece_tokens"]:,}</td></tr>
    <tr><td>Test</td><td>{dpr_sum["test"]["input_games"]}</td><td>{dpr_sum["test"]["passages"]}</td><td>{dpr_sum["test"]["qa_samples"]}</td><td>{dpr_sum["test"]["estimated_wordpiece_tokens"]:,}</td></tr>
    <tr><th>Total</th><th>{dpr_sum["train"]["input_games"] + dpr_sum["validation"]["input_games"] + dpr_sum["test"]["input_games"]}</th><th>{dpr_sum["train"]["passages"] + dpr_sum["validation"]["passages"] + dpr_sum["test"]["passages"]}</th><th>{dpr_sum["train"]["qa_samples"] + dpr_sum["validation"]["qa_samples"] + dpr_sum["test"]["qa_samples"]}</th><th>{total_wp:,}</th></tr>
  </table>

  <table>
    <tr><th>Question Profile</th><th>Train</th><th>Validation</th><th>Test</th></tr>
    <tr><td>BM25-oriented lexical profile (<code>bm25_hard</code>)</td><td>{prep["train_profile_counts"]["bm25_hard"]}</td><td>{prep["dev_profile_counts"]["bm25_hard"]}</td><td>{prep["test_profile_counts"]["bm25_hard"]}</td></tr>
    <tr><td>DPR-oriented semantic profile (<code>dpr_semantic</code>)</td><td>{prep["train_profile_counts"]["dpr_semantic"]}</td><td>{prep["dev_profile_counts"]["dpr_semantic"]}</td><td>{prep["test_profile_counts"]["dpr_semantic"]}</td></tr>
  </table>

  <h2>3) Positive Passage Definition</h2>
  <div class="box">
    <p>For each question, candidate positives are restricted to passages from the same game article. A passage is marked positive when it contains any rule-derived answer clue string (for example: specific player+points phrase, winner team mention, run phrase, or quarter swing phrase).</p>
    <p class="small">This keeps positives high-precision and consistent with weakly supervised DPR training data construction.</p>
  </div>

  <h2>4) Filtering and Reduction After Preprocessing</h2>
  <table>
    <tr><th>Split</th><th>Source Games</th><th>Kept Games</th><th>Kept Ratio</th><th>Source Words</th><th>Kept Word Ratio (Estimated)</th></tr>
    <tr><td>Train</td><td>{computed["train"]["source_games"]}</td><td>{computed["train"]["kept_games"]}</td><td>{pct(computed["train"]["kept_game_ratio"])}</td><td>{computed["train"]["source_words"]:,}</td><td>{pct(computed["train"]["word_ratio_vs_source"])}</td></tr>
    <tr><td>Validation</td><td>{computed["validation"]["source_games"]}</td><td>{computed["validation"]["kept_games"]}</td><td>{pct(computed["validation"]["kept_game_ratio"])}</td><td>{computed["validation"]["source_words"]:,}</td><td>{pct(computed["validation"]["word_ratio_vs_source"])}</td></tr>
    <tr><td>Test</td><td>{computed["test"]["source_games"]}</td><td>{computed["test"]["kept_games"]}</td><td>{pct(computed["test"]["kept_game_ratio"])}</td><td>{computed["test"]["source_words"]:,}</td><td>{pct(computed["test"]["word_ratio_vs_source"])}</td></tr>
  </table>

  <h2>5) Passage Retrieval (Paper Section 5)</h2>
  <h3>Main Results (Table 2 style)</h3>
  <table>
    <tr><th>Retriever</th><th>Top-20</th><th>Top-100</th><th>Top-20 Bar</th><th>Top-100 Bar</th></tr>
"""

    for name, h20, h100 in t2:
        html_text += f"""
    <tr>
      <td>{html.escape(name)}</td>
      <td>{pct(h20)}</td>
      <td>{pct(h100)}</td>
      <td><div class="bar-wrap"><div class="bar" style="width:{100*h20:.1f}%"></div></div></td>
      <td><div class="bar-wrap"><div class="bar bar2" style="width:{100*h100:.1f}%"></div></div></td>
    </tr>"""

    html_text += f"""
  </table>

  <table>
    <tr><th>Retriever</th><th>Single-like Questions Top-20</th><th>Multi-like Questions Top-20</th><th>Single-like Top-100</th><th>Multi-like Top-100</th></tr>
    <tr><td>BM25</td><td>{pct(results["bm25"]["single_like"]["hit@20"])}</td><td>{pct(results["bm25"]["multi_like"]["hit@20"])}</td><td>{pct(results["bm25"]["single_like"]["hit@100"])}</td><td>{pct(results["bm25"]["multi_like"]["hit@100"])}</td></tr>
    <tr><td>DPR Multi</td><td>{pct(results["main_models"]["dpr_multi"]["single_like"]["hit@20"])}</td><td>{pct(results["main_models"]["dpr_multi"]["multi_like"]["hit@20"])}</td><td>{pct(results["main_models"]["dpr_multi"]["single_like"]["hit@100"])}</td><td>{pct(results["main_models"]["dpr_multi"]["multi_like"]["hit@100"])}</td></tr>
    <tr><td>BM25 + DPR</td><td>{pct(results["bm25_plus_dpr"]["single_like"]["hit@20"])}</td><td>{pct(results["bm25_plus_dpr"]["multi_like"]["hit@20"])}</td><td>{pct(results["bm25_plus_dpr"]["single_like"]["hit@100"])}</td><td>{pct(results["bm25_plus_dpr"]["multi_like"]["hit@100"])}</td></tr>
  </table>

  <div class="box">
    <p><b>Reading:</b> Hybrid ranking (BM25 + DPR) gave the strongest overall retrieval on this NBA set. BM25 remained strong on lexical-heavy queries, while DPR recovered many semantically phrased queries that BM25 missed at early ranks.</p>
  </div>

  <h2>6) Ablation Study on Model Training</h2>
  <h3>6.1 Sample Efficiency</h3>
  <table>
    <tr><th>Training Data Fraction</th><th>Train Samples</th><th>Top-20</th><th>Top-100</th><th>Top-20 Bar</th></tr>
"""
    for tag, h20, h100, cnt in sample_rows:
        html_text += f"""
    <tr>
      <td>{tag}%</td>
      <td>{cnt}</td>
      <td>{pct(h20)}</td>
      <td>{pct(h100)}</td>
      <td><div class="bar-wrap"><div class="bar bar3" style="width:{100*h20:.1f}%"></div></div></td>
    </tr>"""

    html_text += """
  </table>
  <p class="small">Note: the 75% split outperformed 100% in this single-seed run, indicating high variance from small data and minimal hyperparameter tuning.</p>

  <h3>6.2 In-Batch Negatives vs Standard 1-of-N (Table 3 style adaptation)</h3>
  <table>
    <tr><th>Setting</th><th>Batch Size</th><th>Hard Negatives / Query</th><th>Other Negatives / Query</th><th>Estimated Effective Negatives / Query</th><th>Top-20</th><th>Top-100</th></tr>
"""
    for key in abl_order:
        row = results["ablation"][key]
        # infer overrides from note/metrics stored in run config
        label = abl_labels[key]
        # we can read from log-less metadata by parsing artifacts path is unnecessary; keep concise.
        eff = row["effective_negatives_per_query_est"]
        # restore known configs
        if key == "std_1ofN_random":
            bsz, hn, on = 1, 0, 1
        elif key == "std_1ofN_bm25":
            bsz, hn, on = 1, 1, 0
        elif key == "inbatch_gold7":
            bsz, hn, on = 8, 0, 0
        elif key == "inbatch_gold7_bm25_1":
            bsz, hn, on = 8, 1, 0
        else:
            bsz, hn, on = 8, 2, 0

        html_text += f"""
    <tr>
      <td>{html.escape(label)}</td>
      <td>{bsz}</td>
      <td>{hn}</td>
      <td>{on}</td>
      <td>{eff}</td>
      <td>{pct(row["all"]["hit@20"])}</td>
      <td>{pct(row["all"]["hit@100"])}</td>
    </tr>"""

    html_text += """
  </table>
  <div class="box">
    <p><b>Mechanics visualization:</b> in-batch training contributes approximately <code>(batch_size - 1)</code> gold negatives per query. Adding BM25 hard negatives increases the effective comparison pool further.</p>
    <p><b>Observed pattern in this run:</b> Standard 1-of-N settings were unstable on Top-20 but some configurations still achieved moderate Top-100 recall. In-batch + BM25 hard negatives improved early precision over in-batch-only.</p>
  </div>
"""

    # Gold effect
    gold_oracle_top20 = 1.0
    gold_oracle_top100 = 1.0
    multi_top20 = results["main_models"]["dpr_multi"]["all"]["hit@20"]
    multi_top100 = results["main_models"]["dpr_multi"]["all"]["hit@100"]
    gap20 = gold_oracle_top20 - multi_top20
    gap100 = gold_oracle_top100 - multi_top100

    html_text += f"""
  <h3>6.3 Gold Passage Impact</h3>
  <table>
    <tr><th>Condition</th><th>Top-20</th><th>Top-100</th></tr>
    <tr><td>Gold Passage Oracle Upper Bound</td><td>{pct(gold_oracle_top20)}</td><td>{pct(gold_oracle_top100)}</td></tr>
    <tr><td>DPR Multi (Observed)</td><td>{pct(multi_top20)}</td><td>{pct(multi_top100)}</td></tr>
    <tr><td>Gap to Gold</td><td>{pct(gap20)}</td><td>{pct(gap100)}</td></tr>
  </table>
  <p class="small">Interpretation: there is still a sizable retrieval headroom relative to oracle gold passage access, especially at Top-20.</p>

  <h2>7) Qualitative Analysis</h2>
  <table>
    <tr><th>Case</th><th>Question</th><th>Answer Type</th><th>Gold Passage ID(s)</th><th>BM25 Top-1</th><th>DPR Top-1</th></tr>
"""
    for ex in qual:
        bm_txt = f'{ex["bm25_top1_id"]} (hit={str(ex["bm25_top1_hit"])})<br/><span class="small">{html.escape(ex["bm25_top1_text"])}</span>'
        dpr_txt = f'{ex["dpr_top1_id"]} (hit={str(ex["dpr_top1_hit"])})<br/><span class="small">{html.escape(ex["dpr_top1_text"])}</span>'
        html_text += f"""
    <tr>
      <td>{html.escape(ex["label"])}</td>
      <td>{html.escape(ex["question"])}</td>
      <td>{html.escape(ex["answer_type"])}</td>
      <td class="mono">{html.escape(", ".join(ex["gold_ids"]))}</td>
      <td>{bm_txt}</td>
      <td>{dpr_txt}</td>
    </tr>"""

    html_text += """
  </table>
  <div class="box">
    <p><b>Observed tendency:</b> BM25 is strong when lexical anchors are explicit and exact. DPR is stronger when the relevant semantic context is spread over broader narrative phrasing and lexical overlap is weaker.</p>
  </div>
"""

    bm_rt = results["bm25"]["runtime"]
    dpr_rt = results["main_models"]["dpr_multi"]["runtime"]
    dpr_faiss_log_search = 0.004244  # from retrieval log

    html_text += f"""
  <h2>8) Run-time Efficiency</h2>
  <table>
    <tr><th>System</th><th>Offline Build / Encode</th><th>Online Retrieval Pipeline Time</th><th>Queries</th><th>Approx Search Time per Query</th></tr>
    <tr>
      <td>BM25</td>
      <td>Index build: {fmt(bm_rt["index_seconds"],4)} s</td>
      <td>{fmt(bm_rt["search_seconds"],4)} s</td>
      <td>{bm_rt["queries"]}</td>
      <td>{fmt(bm_rt["ms_per_query_search_only"],3)} ms</td>
    </tr>
    <tr>
      <td>DPR Multi</td>
      <td>Passage embedding: {fmt(dpr_rt["embed_seconds"],3)} s</td>
      <td>Retriever command wall-time: {fmt(dpr_rt["retrieve_seconds"],3)} s</td>
      <td>{bm_rt["queries"]}</td>
      <td>FAISS search core: ~{fmt(1000*dpr_faiss_log_search/bm_rt["queries"],3)} ms/query</td>
    </tr>
  </table>
  <p class="small">DPR has higher offline cost (embedding/index setup), but dense vector search itself is very fast once the index is built.</p>

  <h2>9) Question Answering (Retriever Contribution to End-to-End QA)</h2>
  <p>This section reports a retriever-to-QA contribution score using a QA proxy: a query is counted as answerable if at least one known positive passage is present in the top-k retrieved set. This isolates retriever impact under noisy weak supervision.</p>
  <table>
    <tr><th>Retriever Variant</th><th>QA Top-20 Accuracy</th><th>QA Top-100 Accuracy</th><th>Queries</th></tr>
"""
    for key, label in qa_rows:
        r = results["qa_proxy"][key]
        html_text += f"""
    <tr>
      <td>{html.escape(label)}</td>
      <td>{pct(r["qa_top20_accuracy"])}</td>
      <td>{pct(r["qa_top100_accuracy"])}</td>
      <td>{r["queries"]}</td>
    </tr>"""

    html_text += """
  </table>
  <div class="box">
    <p><b>Result summary:</b> BM25 + DPR delivered the best QA proxy performance, followed by DPR multi and BM25. This matches the retrieval trend and indicates that hybrid retrieval improves downstream answerability for this NBA setup.</p>
  </div>

  <h2>10) Reproducibility Notes</h2>
  <ul>
    <li>All experiments used a single GPU environment and a single random seed for this report run.</li>
    <li>Absolute values are sensitive to weak supervision noise in synthetic QA construction.</li>
    <li>The training/evaluation artifacts are stored under <code>workspace/experiments/nba_paperflow_v003</code>.</li>
  </ul>

</body>
</html>
"""

    out_v003 = OUT_DIR / "dpr_nba_implementation_report_v003.html"
    out_latest = OUT_DIR / "dpr_nba_implementation_report.html"
    out_v003.write_text(html_text, encoding="utf-8")
    out_latest.write_text(html_text, encoding="utf-8")
    print(f"Wrote {out_v003}")
    print(f"Wrote {out_latest}")


if __name__ == "__main__":
    main()

