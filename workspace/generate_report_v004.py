import html
import json
from datetime import datetime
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


def snippet(s, n=180):
    s = " ".join((s or "").split())
    s = s.encode("ascii", "replace").decode("ascii")
    return s[:n] + ("..." if len(s) > n else "")


def get_relational_example(data_rows):
    for row in data_rows:
        pos = row.get("positive_ctxs", [])
        hneg = row.get("hard_negative_ctxs", [])
        if pos and hneg:
            return {
                "question": row.get("question", ""),
                "answer": (row.get("answers") or [""])[0],
                "positive_id": pos[0].get("passage_id", ""),
                "positive_text": pos[0].get("text", ""),
                "hardneg_id": hneg[0].get("passage_id", ""),
                "hardneg_text": hneg[0].get("text", ""),
                "relation_type": row.get("meta", {}).get("relation_type", "unknown"),
            }
    return None


def render_table2_row(name, val_obj, test_obj):
    return f"""
    <tr>
      <td>{html.escape(name)}</td>
      <td>{pct(val_obj["all"]["hit@20"])}</td>
      <td>{pct(val_obj["all"]["hit@100"])}</td>
      <td>{pct(test_obj["all"]["hit@20"])}</td>
      <td>{pct(test_obj["all"]["hit@100"])}</td>
    </tr>
    """


def main():
    results = read_json(RES_PATH)
    prep = results["filtering"]["prep_summary"]
    computed = results["filtering"]["computed"]
    dsum = results["filtering"]["dpr_summary"]
    train_rows = read_json(EXP / "data" / "train_full.json")
    val_rows = read_json(EXP / "data" / "dev_full.json")
    rel_example = get_relational_example(val_rows if val_rows else train_rows)
    total_wp = (
        dsum["train"]["estimated_wordpiece_tokens"]
        + dsum["validation"]["estimated_wordpiece_tokens"]
        + dsum["test"]["estimated_wordpiece_tokens"]
    )

    # Table 3 rows (ablation)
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
        "inbatch_gold7": "In-batch (Gold-only)",
        "inbatch_gold7_bm25_1": "In-batch + BM25 x1",
        "inbatch_gold7_bm25_2": "In-batch + BM25 x2",
    }

    # Sample efficiency subsection
    sample_rows = []
    for tag in ["25", "50", "75", "100"]:
        m = results["sample_efficiency"][tag]["val"]["all"]
        cnt = prep["sample_efficiency_sets"][f"{tag}%"]["size"]
        sample_rows.append((tag, cnt, m["hit@20"], m["hit@100"]))

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>DPR NBA Report v004</title>
  <style>
    body {{ font-family: Arial, Helvetica, sans-serif; margin: 24px; color: #111; line-height: 1.45; }}
    h1, h2, h3 {{ margin-top: 1.2em; margin-bottom: 0.4em; }}
    table {{ border-collapse: collapse; width: 100%; margin: 10px 0 18px; }}
    th, td {{ border: 1px solid #d6dbe1; padding: 8px; vertical-align: top; font-size: 14px; }}
    th {{ background: #f3f6fa; text-align: left; }}
    .small {{ font-size: 12px; color: #444; }}
    .box {{ background: #f8fafc; border: 1px solid #dfe6ee; padding: 12px; border-radius: 8px; margin: 10px 0 14px; }}
    .mono {{ font-family: Consolas, Menlo, monospace; font-size: 12px; }}
    code {{ background: #f4f4f4; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Dense Passage Retrieval on NBA (Output-Only Relational): Report v004</h1>
  <p class="small">Generated at {html.escape(created_at)}. This report follows the DPR paper flow from Experiment Setup to Conclusion (Related Work excluded), with Table 1~4 adapted for a single dataset setting.</p>

  <h2>4. Experiment Setup</h2>
  <div class="box">
    <p><b>Codebase:</b> facebookresearch/DPR (your provided repository).</p>
    <p><b>Dataset:</b> one NBA dataset only, built from GraphRAG label outputs.</p>
    <p><b>Preprocessing:</b> output-only text, 100-word passages with no overlap, rule-based relational QA construction.</p>
    <p><b>Hardware:</b> Ryzen 9 + RTX 3070 Ti Laptop GPU (CUDA).</p>
  </div>

  <h3>Table 1. Dataset Statistics (Single-Dataset Adaptation)</h3>
  <table>
    <tr><th>Split</th><th>Source Games</th><th>Kept Games</th><th>Passages</th><th>QA Samples</th><th>Estimated WordPiece Tokens</th></tr>
    <tr><td>Train</td><td>{computed["train"]["source_games"]}</td><td>{dsum["train"]["input_games"]}</td><td>{dsum["train"]["passages"]}</td><td>{dsum["train"]["qa_samples"]}</td><td>{dsum["train"]["estimated_wordpiece_tokens"]:,}</td></tr>
    <tr><td>Validation</td><td>{computed["validation"]["source_games"]}</td><td>{dsum["validation"]["input_games"]}</td><td>{dsum["validation"]["passages"]}</td><td>{dsum["validation"]["qa_samples"]}</td><td>{dsum["validation"]["estimated_wordpiece_tokens"]:,}</td></tr>
    <tr><td>Test</td><td>{computed["test"]["source_games"]}</td><td>{dsum["test"]["input_games"]}</td><td>{dsum["test"]["passages"]}</td><td>{dsum["test"]["qa_samples"]}</td><td>{dsum["test"]["estimated_wordpiece_tokens"]:,}</td></tr>
    <tr><th>Total</th><th>{computed["train"]["source_games"] + computed["validation"]["source_games"] + computed["test"]["source_games"]}</th><th>{dsum["train"]["input_games"] + dsum["validation"]["input_games"] + dsum["test"]["input_games"]}</th><th>{dsum["train"]["passages"] + dsum["validation"]["passages"] + dsum["test"]["passages"]}</th><th>{dsum["train"]["qa_samples"] + dsum["validation"]["qa_samples"] + dsum["test"]["qa_samples"]}</th><th>{total_wp:,}</th></tr>
  </table>

  <table>
    <tr><th>Question Profile</th><th>Train</th><th>Validation</th><th>Test</th></tr>
    <tr><td>BM25-like lexical profile</td><td>{prep["train_profile_counts"].get("bm25_hard", 0)}</td><td>{prep["dev_profile_counts"].get("bm25_hard", 0)}</td><td>{prep["test_profile_counts"].get("bm25_hard", 0)}</td></tr>
    <tr><td>DPR-like semantic profile</td><td>{prep["train_profile_counts"].get("dpr_semantic", 0)}</td><td>{prep["dev_profile_counts"].get("dpr_semantic", 0)}</td><td>{prep["test_profile_counts"].get("dpr_semantic", 0)}</td></tr>
  </table>
"""

    if rel_example:
        html_text += f"""
  <h3>Relational QA Construction Example</h3>
  <table>
    <tr><th>Field</th><th>Value</th></tr>
    <tr><td>Relation Type</td><td>{html.escape(rel_example["relation_type"])}</td></tr>
    <tr><td>Question</td><td>{html.escape(rel_example["question"])}</td></tr>
    <tr><td>Answer</td><td>{html.escape(rel_example["answer"])}</td></tr>
    <tr><td>Positive Passage</td><td class="mono">{html.escape(rel_example["positive_id"])}<br/>{html.escape(snippet(rel_example["positive_text"]))}</td></tr>
    <tr><td>Hard Negative Passage</td><td class="mono">{html.escape(rel_example["hardneg_id"])}<br/>{html.escape(snippet(rel_example["hardneg_text"]))}</td></tr>
  </table>
"""

    html_text += f"""
  <h2>5. Passage Retrieval</h2>
  <h3>Table 2. Top-20 / Top-100 Retrieval Accuracy</h3>
  <table>
    <tr><th>Retriever</th><th>Validation Top-20</th><th>Validation Top-100</th><th>Test Top-20</th><th>Test Top-100</th></tr>
    {render_table2_row("BM25", results["bm25"]["val"], results["bm25"]["test"])}
    {render_table2_row("DPR Single", results["main_models"]["dpr_single"]["val"], results["main_models"]["dpr_single"]["test"])}
    {render_table2_row("DPR Multi", results["main_models"]["dpr_multi"]["val"], results["main_models"]["dpr_multi"]["test"])}
    {render_table2_row("BM25 + DPR", results["bm25_plus_dpr"]["val"], results["bm25_plus_dpr"]["test"])}
  </table>

  <h3>Sample Efficiency (Validation)</h3>
  <table>
    <tr><th>Train Fraction</th><th>Train Samples</th><th>Top-20</th><th>Top-100</th></tr>
"""
    for tag, cnt, h20, h100 in sample_rows:
        html_text += f"""
    <tr><td>{tag}%</td><td>{cnt}</td><td>{pct(h20)}</td><td>{pct(h100)}</td></tr>
"""

    html_text += """
  </table>

  <h3>Table 3. Ablation on Model Training (Validation)</h3>
  <table>
    <tr><th>Setting</th><th>Effective Negatives / Query (Est.)</th><th>Top-20</th><th>Top-100</th><th>Notes</th></tr>
"""
    for key in abl_order:
        row = results["ablation"][key]
        html_text += f"""
    <tr>
      <td>{html.escape(abl_labels[key])}</td>
      <td>{row["effective_negatives_per_query_est"]}</td>
      <td>{pct(row["all"]["hit@20"])}</td>
      <td>{pct(row["all"]["hit@100"])}</td>
      <td>{html.escape(row.get("note", ""))}</td>
    </tr>
"""
    html_text += """
  </table>

  <h3>Run-time Efficiency</h3>
  <table>
    <tr><th>System</th><th>Offline Cost</th><th>Online Retrieval Cost</th><th>Queries (Val)</th></tr>
"""
    bm_rt = results["bm25"]["val"]["runtime"]
    dpr_rt = results["main_models"]["dpr_multi"]["runtime"]
    html_text += f"""
    <tr>
      <td>BM25</td>
      <td>Index build: {fmt(bm_rt["index_seconds"], 4)} s</td>
      <td>Search: {fmt(bm_rt["search_seconds"], 4)} s ({fmt(bm_rt["ms_per_query_search_only"], 3)} ms/query)</td>
      <td>{bm_rt["queries"]}</td>
    </tr>
    <tr>
      <td>DPR Multi</td>
      <td>Train + Embed: {fmt(dpr_rt["train_seconds"] + dpr_rt["embed_seconds"], 3)} s</td>
      <td>Retrieve val: {fmt(dpr_rt["retrieve_val_seconds"], 3)} s</td>
      <td>{bm_rt["queries"]}</td>
    </tr>
  </table>

  <h2>6. End-to-End QA (Retriever Contribution)</h2>
  <p>Following the paper flow, we report QA impact by retriever variant. Since this dataset is weakly supervised without extractive gold spans, we use a retriever-to-QA proxy: a query is answerable if any known positive passage appears in top-k.</p>
  <h3>Table 4. QA Accuracy Proxy by Retriever</h3>
  <table>
    <tr><th>Retriever Variant</th><th>Val QA@20</th><th>Val QA@100</th><th>Test QA@20</th><th>Test QA@100</th></tr>
"""
    for key, label in [
        ("single", "Single (DPR-single retriever)"),
        ("multi", "Multi (DPR-multi retriever)"),
        ("bm25", "BM25"),
        ("dpr", "DPR"),
        ("bm25+dpr", "BM25 + DPR"),
    ]:
        v = results["qa_proxy"][key]["val"]
        t = results["qa_proxy"][key]["test"]
        html_text += f"""
    <tr>
      <td>{html.escape(label)}</td>
      <td>{pct(v["qa_top20_accuracy"])}</td>
      <td>{pct(v["qa_top100_accuracy"])}</td>
      <td>{pct(t["qa_top20_accuracy"])}</td>
      <td>{pct(t["qa_top100_accuracy"])}</td>
    </tr>
"""

    html_text += """
  </table>

  <h2>8. Conclusion</h2>
  <div class="box">
    <p>DPR was fully implemented and executed on the NBA output-only relational dataset with GPU support. Under this single-dataset setting, hybrid retrieval (BM25 + DPR) gave the strongest overall retrieval and QA-proxy performance, while DPR improved semantic relation retrieval compared with sparse-only baselines in several settings.</p>
    <p class="small">Note: the test split is intentionally small in this constrained setup, so relative trends are more informative than absolute percentages.</p>
  </div>
</body>
</html>
"""

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_v004 = OUT_DIR / "dpr_nba_implementation_report_v004.html"
    out_latest = OUT_DIR / "dpr_nba_implementation_report.html"
    out_v004.write_text(html_text, encoding="utf-8")
    out_latest.write_text(html_text, encoding="utf-8")
    print(f"Wrote {out_v004}")
    print(f"Wrote {out_latest}")


if __name__ == "__main__":
    main()
