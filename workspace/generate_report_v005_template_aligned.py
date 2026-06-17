import html
import json
from pathlib import Path


BASE = Path(r"C:/Users/Doohee Cho/Desktop/github/DPR")
EXP = BASE / "workspace" / "experiments" / "nba_paperflow_v004_rel"
RES_PATH = EXP / "metrics" / "results_v004.json"
OUT_DIR = BASE / "report"


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    return f"{100.0 * x:.1f}%"


def fmt(x, n=3):
    return f"{x:.{n}f}"


def s(text):
    return html.escape(str(text))


def one_runtime_line(results):
    bm = results["bm25"]["val"]["runtime"]
    dpr = results["main_models"]["dpr_multi"]["runtime"]
    return {
        "bm25_off": f"Index build {fmt(bm['index_seconds'],4)} s",
        "bm25_on": f"Search {fmt(bm['search_seconds'],4)} s",
        "bm25_lat": f"{fmt(bm['ms_per_query_search_only'],3)} ms/query",
        "dpr_off": f"Train+Embed {fmt(dpr['train_seconds'] + dpr['embed_seconds'],3)} s",
        "dpr_on": f"Retrieve(val) {fmt(dpr['retrieve_val_seconds'],3)} s",
        "dpr_lat": "See retrieve wall-time",
    }


def main():
    r = read_json(RES_PATH)
    prep = r["filtering"]["prep_summary"]
    dsum = r["filtering"]["dpr_summary"]
    run = one_runtime_line(r)

    # qualitative rows
    val_manifest = read_json(EXP / "data" / "eval_val_manifest.json")
    bm_per = {x["qid"]: x for x in r["bm25"]["val"]["per_query"]}
    dp_per = {x["qid"]: x for x in r["main_models"]["dpr_multi"]["val"]["per_query"]}
    bm_case = None
    dpr_case = None
    for q in val_manifest:
        qid = q["qid"]
        if qid in bm_per and qid in dp_per:
            b, d = bm_per[qid], dp_per[qid]
            if bm_case is None and b["hit@20"] == 1 and d["hit@20"] == 0:
                bm_case = (q, b, d)
            if dpr_case is None and d["hit@20"] == 1 and b["hit@20"] == 0:
                dpr_case = (q, b, d)
    if bm_case is None and val_manifest:
        q = val_manifest[0]
        bm_case = (q, bm_per.get(q["qid"], {}), dp_per.get(q["qid"], {}))
    if dpr_case is None and val_manifest:
        q = val_manifest[min(1, len(val_manifest)-1)]
        dpr_case = (q, bm_per.get(q["qid"], {}), dp_per.get(q["qid"], {}))

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>DPR NBA Report Template (Paper-Aligned)</title>
  <style>
    body {{ font-family: Arial, Helvetica, sans-serif; margin: 28px; color: #111; line-height: 1.55; }}
    h1, h2, h3 {{ margin: 1.1em 0 0.45em; }}
    h2 {{ border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 10px 0 18px; }}
    th, td {{ border: 1px solid #d7dde5; padding: 8px; vertical-align: top; font-size: 14px; }}
    th {{ background: #f3f6fa; text-align: left; }}
    .todo {{ color: #111; font-style: normal; }}
    .note {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; }}
    code {{ background: #f3f4f6; padding: 2px 4px; border-radius: 4px; }}
    ul {{ margin-top: 6px; }}
  </style>
</head>
<body>
  <h1>DPR on NBA Dataset</h1>
  <p class="todo">Template filled with results from the output-only relational NBA experiment.</p>

  <div class="note">
    <b>Paper-aligned section order used:</b>
    <ul>
      <li><code>4 Experimental Setup</code></li>
      <li><code>5 Experiments: Passage Retrieval</code></li>
      <li><code>6 Experiments: Question Answering</code></li>
      <li><code>8 Conclusion</code></li>
    </ul>
    <p class="todo">Section <code>7 Related Work</code> intentionally omitted per your instruction.</p>
  </div>

  <h2>4 Experimental Setup</h2>

  <h3>4.1 Wikipedia Data Pre-processing</h3>
  <table>
    <tr><th>Item</th><th>Content</th></tr>
    <tr><td>Source Corpus</td><td class="todo">GraphRAG NBA labels (<code>labels/train|validation|test.jsonl</code>), output field only</td></tr>
    <tr><td>Passage Segmentation Rule</td><td class="todo">100 words per passage, no overlap</td></tr>
    <tr><td>Question/Answer Construction Rule</td><td class="todo">Rule-based relational QA templates (winner-opponent, player-result, quarter/run momentum, streak reversal)</td></tr>
    <tr><td>Positive / Negative / Hard Negative Definition</td><td class="todo">Positive: same-game matching passages; Negative: random other-game passages; Hard negative: BM25-similar but relation-mismatched passages</td></tr>
    <tr><td>Filtering and Data Reduction</td><td class="todo">Source games reduced to kept splits by token budget and relational QA eligibility</td></tr>
  </table>

  <h3>4.2 Question Answering Datasets</h3>
  <table>
    <tr><th>Split</th><th>Unit</th><th>Count</th><th>Notes</th></tr>
    <tr><td>Train</td><td>QA samples</td><td>{dsum["train"]["qa_samples"]}</td><td>Games={dsum["train"]["input_games"]}, Passages={dsum["train"]["passages"]}</td></tr>
    <tr><td>Validation</td><td>QA samples</td><td>{dsum["validation"]["qa_samples"]}</td><td>Games={dsum["validation"]["input_games"]}, Passages={dsum["validation"]["passages"]}</td></tr>
    <tr><td>Test</td><td>QA samples</td><td>{dsum["test"]["qa_samples"]}</td><td>Games={dsum["test"]["input_games"]}, Passages={dsum["test"]["passages"]}</td></tr>
  </table>

  <h2>5 Experiments: Passage Retrieval</h2>

  <h3>5.1 Main Results</h3>
  <table>
    <tr><th>Retriever</th><th>Top-20</th><th>Top-100</th><th>Single-like</th><th>Multi-like</th></tr>
    <tr><td>BM25</td><td>{pct(r["bm25"]["val"]["all"]["hit@20"])}</td><td>{pct(r["bm25"]["val"]["all"]["hit@100"])}</td><td>{pct(r["bm25"]["val"]["single_like"]["hit@20"])}</td><td>{pct(r["bm25"]["val"]["multi_like"]["hit@20"])}</td></tr>
    <tr><td>Single DPR</td><td>{pct(r["main_models"]["dpr_single"]["val"]["all"]["hit@20"])}</td><td>{pct(r["main_models"]["dpr_single"]["val"]["all"]["hit@100"])}</td><td>{pct(r["main_models"]["dpr_single"]["val"]["single_like"]["hit@20"])}</td><td>{pct(r["main_models"]["dpr_single"]["val"]["multi_like"]["hit@20"])}</td></tr>
    <tr><td>Multi DPR</td><td>{pct(r["main_models"]["dpr_multi"]["val"]["all"]["hit@20"])}</td><td>{pct(r["main_models"]["dpr_multi"]["val"]["all"]["hit@100"])}</td><td>{pct(r["main_models"]["dpr_multi"]["val"]["single_like"]["hit@20"])}</td><td>{pct(r["main_models"]["dpr_multi"]["val"]["multi_like"]["hit@20"])}</td></tr>
    <tr><td>BM25 + DPR</td><td>{pct(r["bm25_plus_dpr"]["val"]["all"]["hit@20"])}</td><td>{pct(r["bm25_plus_dpr"]["val"]["all"]["hit@100"])}</td><td>{pct(r["bm25_plus_dpr"]["val"]["single_like"]["hit@20"])}</td><td>{pct(r["bm25_plus_dpr"]["val"]["multi_like"]["hit@20"])}</td></tr>
  </table>

  <h3>5.2 Ablation Study on Model Training</h3>
  <table>
    <tr><th>Ablation Axis</th><th>Configuration</th><th>Result</th><th>Interpretation</th></tr>
    <tr><td>Sample Efficiency</td><td>25/50/75/100% train size ({prep["sample_efficiency_sets"]["25%"]["size"]}/{prep["sample_efficiency_sets"]["50%"]["size"]}/{prep["sample_efficiency_sets"]["75%"]["size"]}/{prep["sample_efficiency_sets"]["100%"]["size"]})</td><td>Top-20: {pct(r["sample_efficiency"]["25"]["val"]["all"]["hit@20"])} / {pct(r["sample_efficiency"]["50"]["val"]["all"]["hit@20"])} / {pct(r["sample_efficiency"]["75"]["val"]["all"]["hit@20"])} / {pct(r["sample_efficiency"]["100"]["val"]["all"]["hit@20"])}</td><td>More data improved DPR recall in this setup</td></tr>
    <tr><td>Standard 1-of-N vs In-Batch Negatives</td><td>std_1ofN_random / std_1ofN_bm25 / inbatch_gold7 / inbatch_gold7_bm25_1 / inbatch_gold7_bm25_2</td><td>Top-20: {pct(r["ablation"]["std_1ofN_random"]["all"]["hit@20"])} / {pct(r["ablation"]["std_1ofN_bm25"]["all"]["hit@20"])} / {pct(r["ablation"]["inbatch_gold7"]["all"]["hit@20"])} / {pct(r["ablation"]["inbatch_gold7_bm25_1"]["all"]["hit@20"])} / {pct(r["ablation"]["inbatch_gold7_bm25_2"]["all"]["hit@20"])}</td><td>Small data leads to high variance; Top-100 shows more stable trend</td></tr>
    <tr><td>Gold Passage Impact</td><td>Compare observed DPR vs oracle-positive availability</td><td>DPR-multi Top-100={pct(r["main_models"]["dpr_multi"]["val"]["all"]["hit@100"])}, oracle upper bound=100%</td><td>Substantial headroom remains to oracle</td></tr>
  </table>

  <h3>5.3 Qualitative Analysis</h3>
  <table>
    <tr><th>Case</th><th>Question</th><th>BM25 Output</th><th>DPR Output</th><th>Why It Happens</th></tr>
    <tr><td>BM25 strength</td><td>{s((bm_case[0]["question"] if bm_case else "N/A"))}</td><td>hit@20={bm_case[1].get("hit@20","N/A") if bm_case else "N/A"}</td><td>hit@20={bm_case[2].get("hit@20","N/A") if bm_case else "N/A"}</td><td>Lexical anchor overlap favors sparse retrieval</td></tr>
    <tr><td>DPR strength</td><td>{s((dpr_case[0]["question"] if dpr_case else "N/A"))}</td><td>hit@20={dpr_case[1].get("hit@20","N/A") if dpr_case else "N/A"}</td><td>hit@20={dpr_case[2].get("hit@20","N/A") if dpr_case else "N/A"}</td><td>Semantic phrasing can favor dense retrieval</td></tr>
  </table>

  <h3>5.4 Run-time Efficiency</h3>
  <table>
    <tr><th>System</th><th>Offline Cost</th><th>Online Retrieval Time</th><th>Latency / Query</th><th>Hardware</th></tr>
    <tr><td>BM25</td><td>{run["bm25_off"]}</td><td>{run["bm25_on"]}</td><td>{run["bm25_lat"]}</td><td>Ryzen9 + RTX3070Ti Laptop</td></tr>
    <tr><td>DPR</td><td>{run["dpr_off"]}</td><td>{run["dpr_on"]}</td><td>{run["dpr_lat"]}</td><td>Ryzen9 + RTX3070Ti Laptop (GPU)</td></tr>
    <tr><td>BM25 + DPR</td><td>Uses DPR embeddings + BM25 index</td><td>Fusion on top-100 lists</td><td>Dependent on both pipelines</td><td>Same hardware</td></tr>
  </table>

  <h2>6 Experiments: Question Answering</h2>

  <h3>6.1 End-to-end QA System</h3>
  <table>
    <tr><th>Component</th><th>Design Choice</th><th>Notes</th></tr>
    <tr><td>Retriever</td><td>BM25 / DPR-single / DPR-multi / BM25+DPR</td><td>Compared under same eval manifests</td></tr>
    <tr><td>Reader</td><td>Proxy evaluation (no extractive reader fine-tuning)</td><td>Answerable if a positive passage appears in top-k</td></tr>
    <tr><td>Retriever-Reader Interface</td><td>Top-k retrieved passages feed QA proxy</td><td>Isolates retriever contribution</td></tr>
    <tr><td>Evaluation Protocol</td><td>QA@20 and QA@100 on val/test</td><td>Uses positive passage IDs as supervision</td></tr>
  </table>

  <h3>6.2 Results</h3>
  <table>
    <tr><th>Retriever Variant</th><th>QA Metric @ Top-20</th><th>QA Metric @ Top-100</th><th>Observation</th></tr>
    <tr><td>Single</td><td>{pct(r["qa_proxy"]["single"]["val"]["qa_top20_accuracy"])}</td><td>{pct(r["qa_proxy"]["single"]["val"]["qa_top100_accuracy"])}</td><td>Weak on semantic and lexical mix</td></tr>
    <tr><td>Multi</td><td>{pct(r["qa_proxy"]["multi"]["val"]["qa_top20_accuracy"])}</td><td>{pct(r["qa_proxy"]["multi"]["val"]["qa_top100_accuracy"])}</td><td>Better than single DPR</td></tr>
    <tr><td>BM25</td><td>{pct(r["qa_proxy"]["bm25"]["val"]["qa_top20_accuracy"])}</td><td>{pct(r["qa_proxy"]["bm25"]["val"]["qa_top100_accuracy"])}</td><td>Strong lexical performance in this dataset</td></tr>
    <tr><td>DPR</td><td>{pct(r["qa_proxy"]["dpr"]["val"]["qa_top20_accuracy"])}</td><td>{pct(r["qa_proxy"]["dpr"]["val"]["qa_top100_accuracy"])}</td><td>Dense retrieval recovers part of semantic set</td></tr>
    <tr><td>BM25 + DPR</td><td>{pct(r["qa_proxy"]["bm25+dpr"]["val"]["qa_top20_accuracy"])}</td><td>{pct(r["qa_proxy"]["bm25+dpr"]["val"]["qa_top100_accuracy"])}</td><td>Best overall QA proxy in validation</td></tr>
  </table>

  <h2>8 Conclusion</h2>
  <table>
    <tr><th>Subsection</th><th>Content</th></tr>
    <tr><td>Main Findings</td><td>DPR pipeline reproduced and executed on NBA relational dataset; BM25+DPR gave strongest overall retrieval/QA proxy.</td></tr>
    <tr><td>Practical Impact</td><td>Hybrid retriever is robust when lexical and semantic question styles coexist.</td></tr>
    <tr><td>Limitations</td><td>Single dataset, small val/test size, proxy QA metric instead of full EM/F1 reader evaluation.</td></tr>
    <tr><td>Future Work</td><td>Expand relational QA diversity, scale dataset, and run full reader EM/F1 evaluation under fixed seeds.</td></tr>
  </table>
</body>
</html>
"""

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_v005 = OUT_DIR / "dpr_nba_implementation_report_v005.html"
    out_latest = OUT_DIR / "dpr_nba_implementation_report.html"
    out_v005.write_text(html_text, encoding="utf-8")
    out_latest.write_text(html_text, encoding="utf-8")
    print(f"Wrote {out_v005}")
    print(f"Wrote {out_latest}")


if __name__ == "__main__":
    main()

