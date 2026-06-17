import json
import re
import math
import random
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(r"C:/Users/Doohee Cho/Desktop/github")
GRAPHRAG = BASE / "graphrag" / "preprocessed_qfs"
OUT_DIR = BASE / "DPR" / "nba_dpr_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 13
random.seed(RANDOM_SEED)
TARGET_WORDPIECE_TOKENS = 80_000
WORDPIECE_PER_WORD_EST = 1.28

WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
SCORED_RE = re.compile(r"([A-Z][A-Za-z\-'. ]{1,40}?)\s+scored\s+(\d+)\s+points", re.IGNORECASE)
BEAT_VERBS = r"(?:beat|beats|defeated|defeats|drubbed|edged|routed)"
HIGH_POINTS_RE = re.compile(
    r"([A-Z][A-Za-z\-'. ]{1,40}?)\s+(?:had|scored|finished with|added)\s+(?:a\s+)?((?:season|career)-high)\s+(\d+)\s+points",
    re.IGNORECASE,
)
SNAP_STREAK_RE = re.compile(
    r"([A-Z][A-Za-z .'-]+?)\s+snapped\s+a\s+([A-Za-z0-9-]+)\s+losing\s+streak",
    re.IGNORECASE,
)
OUTSCORED_RE = re.compile(
    r"([A-Z][A-Za-z .'-]+?)\s+outscored\s+([A-Z][A-Za-z .'-]+?)\s+(\d+)\s*-\s*(\d+)\s+in\s+the\s+([a-z]+)\s+quarter",
    re.IGNORECASE,
)
RUN_RE = re.compile(r"(\d+\s*-\s*\d+)\s+run", re.IGNORECASE)


def tokenize_bm25(text: str):
    return TOKEN_RE.findall(text.lower())


def split_100_words(text: str):
    words = text.split()
    chunks = []
    for i in range(0, len(words), 100):
        chunk = " ".join(words[i:i+100]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs_tokens
        self.N = len(docs_tokens)
        self.doc_lens = [len(d) for d in docs_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, self.N)
        self.df = defaultdict(int)
        self.tfs = []
        for d in docs_tokens:
            tf = Counter(d)
            self.tfs.append(tf)
            for t in tf:
                self.df[t] += 1

    def score(self, q_tokens, doc_idx):
        tf = self.tfs[doc_idx]
        dl = self.doc_lens[doc_idx]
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

    def topk(self, query, k=20):
        q_tokens = tokenize_bm25(query)
        scored = []
        for i in range(self.N):
            s = self.score(q_tokens, i)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [i for _, i in scored[:k]]


def load_labels(split):
    path = GRAPHRAG / "labels" / f"{split}.jsonl"
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_passages(labels_rows):
    passages = []
    for row in labels_rows:
        gid = row["game_id"]
        text = row.get("output", "") or ""
        chunks = split_100_words(text)
        for ci, chunk in enumerate(chunks):
            passages.append({
                "passage_id": f"{gid}_c{ci}",
                "title": gid,
                "text": chunk,
                "game_id": gid,
            })
    return passages


def build_qas(row):
    qas = []
    gid = row["game_id"]
    text = row.get("output", "") or ""
    meta = row.get("metadata", {}) or {}
    home = meta.get("home_team")
    away = meta.get("away_team")

    def choose(seq):
        return random.choice(seq)

    def team_aliases(team_name):
        if not team_name:
            return []
        tokens = [t for t in team_name.strip().split() if t]
        aliases = [team_name.strip().lower()]
        if tokens:
            aliases.append(tokens[-1].lower())
        if len(tokens) >= 2:
            aliases.append(" ".join(tokens[-2:]).lower())
        # preserve order and remove duplicates
        seen = set()
        uniq = []
        for a in aliases:
            if a and a not in seen:
                seen.add(a)
                uniq.append(a)
        return uniq

    def resolve_team_name(raw_team):
        raw = (raw_team or "").strip().lower()
        if not raw:
            return raw_team
        for canonical in [home, away]:
            aliases = team_aliases(canonical)
            if any(raw == a or raw in a or a in raw for a in aliases):
                return canonical
        return raw_team.strip()

    def infer_run_team(run_start_idx):
        if not home or not away:
            return None
        left = max(0, run_start_idx - 260)
        right = min(len(text), run_start_idx + 120)
        window = text[left:right].lower()

        def score(team_name):
            score_val = 0.0
            for a in team_aliases(team_name):
                if len(a) < 3:
                    continue
                matches = list(re.finditer(re.escape(a), window))
                score_val += len(matches) * 2.0
                if matches:
                    score_val += matches[-1].start() / max(1, len(window))
            return score_val

        home_score = score(home)
        away_score = score(away)
        if home_score == 0 and away_score == 0:
            return None
        return home if home_score >= away_score else away

    def top_mentioned_player(players_csv, article_text):
        if not players_csv:
            return None
        players = [p.strip() for p in players_csv.split(",") if p.strip()]
        best = None
        best_cnt = 0
        low = article_text.lower()
        for p in players:
            c = low.count(p.lower())
            if c > best_cnt:
                best = p
                best_cnt = c
        if best_cnt == 0:
            return None
        return best, best_cnt

    m = SCORED_RE.search(text)
    if m:
        player = m.group(1).strip()
        pts = m.group(2).strip()
        bm25_q_templates = [
            f"{gid} 경기에서 {player} scored how many points?",
            f"In {gid}, how many points did {player} score?",
            f"{gid} box score: {player} points?",
        ]
        dpr_q_templates = [
            f"{gid} 경기에서 {player}의 최종 득점 기록은?",
            f"{gid} 매치 기준 {player}가 남긴 득점 수치를 알려줘.",
            f"{gid} 경기 결과를 봤을 때 {player}의 득점은 몇 점으로 집계돼?",
        ]
        qas.append({
            "question": random.choice(bm25_q_templates),
            "answers": [f"{player}는 이 경기에서 {pts}점을 기록했다."],
            "answer_type": "player_points",
            "player": player,
            "retrieval_profile": "bm25_hard",
            "match_strings": [f"{player} scored {pts} points", f"{pts} points", pts, player],
        })
        qas.append({
            "question": random.choice(dpr_q_templates),
            "answers": [f"{gid} 경기 기준으로 {player}의 최종 득점은 {pts}점이다."],
            "answer_type": "player_points",
            "player": player,
            "retrieval_profile": "dpr_semantic",
            "match_strings": [f"{player} scored {pts} points", f"{pts} points", pts, player],
        })

    winner = None
    if home and away:
        home_pat = re.compile(rf"{re.escape(home)}.*?{BEAT_VERBS}.*?{re.escape(away)}", re.IGNORECASE | re.DOTALL)
        away_pat = re.compile(rf"{re.escape(away)}.*?{BEAT_VERBS}.*?{re.escape(home)}", re.IGNORECASE | re.DOTALL)
        if home_pat.search(text):
            winner = home
        elif away_pat.search(text):
            winner = away

    if winner:
        bm25_win_templates = [
            f"{gid} game winner team?",
            f"{gid}에서 {home} vs {away} 경기 승리 팀은?",
            f"Who beat whom in {gid} ({home} vs {away})?",
        ]
        dpr_win_templates = [
            f"{gid} 경기에서 누가 이겼어?",
            f"{gid} 매치의 승자는 어느 팀으로 정리돼?",
            f"{gid} 결과 기준으로 승리한 팀을 알려줘.",
        ]
        qas.append({
            "question": random.choice(bm25_win_templates),
            "answers": [f"{gid} 경기의 승리 팀은 {winner}였다."],
            "answer_type": "winner_team",
            "retrieval_profile": "bm25_hard",
            "match_strings": [winner],
        })
        qas.append({
            "question": random.choice(dpr_win_templates),
            "answers": [f"이 매치업에서 최종적으로 이긴 팀은 {winner}다."],
            "answer_type": "winner_team",
            "retrieval_profile": "dpr_semantic",
            "match_strings": [winner],
        })

    # BM25-hard + DPR-semantic pair from high-points phrase.
    hm = HIGH_POINTS_RE.search(text)
    if hm:
        h_player = hm.group(1).strip()
        h_type = hm.group(2).lower().strip()
        h_pts = hm.group(3).strip()
        qas.append({
            "question": choose([
                f"In {gid}, which player posted a {h_type} {h_pts} points?",
                f"{gid} 기사에서 '{h_type} {h_pts} points'로 명시된 선수는?",
                f"{gid}에서 {h_type} {h_pts} points를 기록한 선수는 누구야?",
            ]),
            "answers": [f"{gid}에서는 {h_player}가 {h_type} {h_pts}점을 기록했다."],
            "answer_type": "high_points_player",
            "retrieval_profile": "bm25_hard",
            "match_strings": [f"{h_type} {h_pts} points", h_player, h_pts],
        })
        qas.append({
            "question": choose([
                f"{gid} 경기에서 개인 최고치(시즌/커리어)를 새로 쓴 선수는 누구야?",
                f"{gid}에서 득점 커리어 피크를 만든 주인공은 누구로 볼 수 있어?",
                f"{gid} 맥락에서 자신의 득점 기준점을 끌어올린 선수는?",
            ]),
            "answers": [f"{gid} 경기에서 최고치 득점 기록의 주인공은 {h_player}였다."],
            "answer_type": "high_points_player",
            "retrieval_profile": "dpr_semantic",
            "match_strings": [f"{h_type} {h_pts} points", h_player, h_pts],
        })

    # BM25-hard + DPR-semantic pair from snapped losing streak phrase.
    sm = SNAP_STREAK_RE.search(text)
    if sm:
        s_team = resolve_team_name(sm.group(1).strip())
        s_len = sm.group(2).strip()
        qas.append({
            "question": choose([
                f"{gid}에서 '{s_len} losing streak'를 끊은 팀은?",
                f"In {gid}, which team snapped a {s_len} losing streak?",
                f"{gid} 기사 기준으로 {s_len}연패를 끊은 팀은 어디야?",
            ]),
            "answers": [f"{gid} 경기에서 {s_team}가 {s_len}연패를 끊었다."],
            "answer_type": "streak_snap_team",
            "retrieval_profile": "bm25_hard",
            "match_strings": [f"snapped a {s_len} losing streak", s_team, "losing streak"],
        })
        qas.append({
            "question": choose([
                f"{gid}에서 연패 흐름을 반전시킨 팀은 어디야?",
                f"{gid} 경기에서 분위기 전환에 성공한 팀은 어느 쪽이야?",
                f"{gid} 맥락에서 침체를 끊어낸 팀은?",
            ]),
            "answers": [f"{gid}에서 흐름을 반전한 팀은 {s_team}였다."],
            "answer_type": "streak_snap_team",
            "retrieval_profile": "dpr_semantic",
            "match_strings": [f"snapped a {s_len} losing streak", s_team, "losing streak"],
        })

    # BM25-hard + DPR-semantic pair from outscored-quarter phrase.
    om = OUTSCORED_RE.search(text)
    if om:
        o_team = resolve_team_name(om.group(1).strip())
        o_opp = resolve_team_name(om.group(2).strip())
        o_for = om.group(3).strip()
        o_against = om.group(4).strip()
        o_q = om.group(5).strip()
        qas.append({
            "question": choose([
                f"{gid}에서 {o_q} quarter에 {o_opp}를 {o_for}-{o_against}로 앞선 팀은?",
                f"In {gid}, who outscored {o_opp} {o_for}-{o_against} in the {o_q} quarter?",
                f"{gid} 기사에서 '{o_for}-{o_against} in the {o_q} quarter'의 주체 팀은?",
            ]),
            "answers": [f"{gid} 경기의 {o_q} 쿼터에서 {o_opp}를 {o_for}-{o_against}로 앞선 팀은 {o_team}이다."],
            "answer_type": "quarter_swing_team",
            "retrieval_profile": "bm25_hard",
            "match_strings": [f"outscored {o_opp} {o_for}-{o_against} in the {o_q} quarter", o_team, o_opp],
        })
        qas.append({
            "question": choose([
                f"{gid}에서 특정 쿼터에 흐름을 결정적으로 가져온 팀은 어디야?",
                f"{gid} 경기에서 부분 구간 우위로 모멘텀을 만든 팀은?",
                f"{gid} 맥락에서 쿼터 단위 승부처를 장악한 팀은?",
            ]),
            "answers": [f"{gid}에서 쿼터 흐름을 장악한 팀은 {o_team}이었다."],
            "answer_type": "quarter_swing_team",
            "retrieval_profile": "dpr_semantic",
            "match_strings": [f"outscored {o_opp} {o_for}-{o_against} in the {o_q} quarter", o_team, o_opp],
        })

    # BM25-hard + DPR-semantic pair from run phrase.
    rm = RUN_RE.search(text)
    if rm:
        r_run = rm.group(1).replace(" ", "")
        r_team = infer_run_team(rm.start()) or resolve_team_name(home or away or "")
        if not r_team:
            return qas
        qas.append({
            "question": choose([
                f"{gid}에서 {r_run} run을 만든 팀은?",
                f"In {gid}, which team went on a {r_run} run?",
                f"{gid} 기사에서 '{r_run} run'의 주체는 어느 팀이야?",
            ]),
            "answers": [f"{gid} 경기에서 {r_run} 런을 만든 팀은 {r_team}이었다."],
            "answer_type": "run_team",
            "retrieval_profile": "bm25_hard",
            "match_strings": [f"{r_run} run", r_team],
        })
        qas.append({
            "question": choose([
                f"{gid}에서 일방적인 런으로 승부 추를 기울인 팀은?",
                f"{gid} 경기 흐름을 한 번에 가져간 팀은 어디야?",
                f"{gid}에서 급격한 점수 흐름 변화를 만든 팀은 누구야?",
            ]),
            "answers": [f"{gid}에서 큰 런으로 흐름을 가져간 팀은 {r_team}이었다."],
            "answer_type": "run_team",
            "retrieval_profile": "dpr_semantic",
            "match_strings": [f"{r_run} run", r_team],
        })

    # BM25-friendly: lexical overlap heavy (team + "most mentioned")
    home_players = meta.get("home_team_players_names", "")
    away_players = meta.get("away_team_players_names", "")
    candidate = None
    team_for_q = None
    if home:
        candidate = top_mentioned_player(home_players, text)
        team_for_q = home
    if (not candidate or candidate[1] < 1) and away:
        candidate = top_mentioned_player(away_players, text)
        team_for_q = away
    if candidate and team_for_q:
        p_name, p_cnt = candidate
        qas.append({
            "question": choose([
                f"{gid} 기사에서 {team_for_q} 선수 중 가장 많이 언급된 선수는 누구야?",
                f"{gid} 요약 텍스트 기준 {team_for_q}에서 mention이 가장 많은 선수는?",
                f"In {gid}, which {team_for_q} player is mentioned most often?",
            ]),
            "answers": [f"{gid} 요약에서는 {team_for_q}의 {p_name}이(가) 가장 자주 언급된다."],
            "answer_type": "top_mentioned_player",
            "retrieval_profile": "bm25_hard",
            "match_strings": [p_name, team_for_q],
        })

    # DPR-friendly: semantic paraphrase (opponent/rival relation)
    if home and away:
        if "lakers" in home.lower():
            lakers_team, rival = home, away
        elif "lakers" in away.lower():
            lakers_team, rival = away, home
        else:
            lakers_team, rival = home, away
        qas.append({
            "question": choose([
                f"{gid} 맥락에서 {lakers_team}와 경쟁 관계로 맞붙은 팀은 어디야?",
                f"{gid} 경기에서 {lakers_team}의 상대 팀을 의미적으로 말해줘.",
                f"{gid}에서 {lakers_team}와 대결한 opposing side는 누구야?",
            ]),
            "answers": [f"{gid} 경기에서 {lakers_team}의 경쟁 상대 팀은 {rival}였다."],
            "answer_type": "rival_team",
            "retrieval_profile": "dpr_semantic",
            "match_strings": [lakers_team, rival],
        })

    return qas


def truncate_by_token_budget(labels_rows, token_budget=TARGET_WORDPIECE_TOKENS):
    max_words = int(token_budget / WORDPIECE_PER_WORD_EST)
    kept = []
    words_acc = 0
    for row in labels_rows:
        w = len((row.get("output") or "").split())
        if kept and words_acc + w > max_words:
            break
        kept.append(row)
        words_acc += w
    return kept


def make_dataset(split, max_samples=None, token_budget=TARGET_WORDPIECE_TOKENS):
    labels_rows = load_labels(split)
    if max_samples:
        labels_rows = labels_rows[:max_samples]
    labels_rows = truncate_by_token_budget(labels_rows, token_budget=token_budget)

    passages = build_passages(labels_rows)
    pid_to_passage = {p["passage_id"]: p for p in passages}
    docs_tokens = [tokenize_bm25(p["text"]) for p in passages]
    bm25 = BM25(docs_tokens)

    dpr_rows = []

    for row in labels_rows:
        gid = row["game_id"]
        qas = build_qas(row)
        if not qas:
            continue

        game_passages = [p for p in passages if p["game_id"] == gid]
        other_passages = [p for p in passages if p["game_id"] != gid]

        for qa in qas:
            answers = qa["answers"]
            match_strings = qa.get("match_strings", answers)
            positives = []
            for p in game_passages:
                if any(ms.lower() in p["text"].lower() for ms in match_strings):
                    positives.append({"title": p["title"], "text": p["text"], "passage_id": p["passage_id"]})

            if not positives:
                continue

            neg_pool = random.sample(other_passages, k=min(100, len(other_passages)))
            negatives = [{"title": p["title"], "text": p["text"], "passage_id": p["passage_id"]} for p in neg_pool[:5]]

            top_ids = bm25.topk(qa["question"], k=80)
            hard_negs = []
            for pi in top_ids:
                p = passages[pi]
                if p["game_id"] == gid:
                    continue
                if any(ms.lower() in p["text"].lower() for ms in match_strings):
                    continue
                hard_negs.append({"title": p["title"], "text": p["text"], "passage_id": p["passage_id"]})
                if len(hard_negs) >= 10:
                    break

            if not hard_negs:
                hard_negs = negatives[:]

            dpr_rows.append({
                "question": qa["question"],
                "answers": answers,
                "positive_ctxs": positives[:3],
                "negative_ctxs": negatives,
                "hard_negative_ctxs": hard_negs,
                "meta": {
                    "game_id": gid,
                    "answer_type": qa["answer_type"],
                    "retrieval_profile": qa.get("retrieval_profile", "default"),
                    "chunking": "100 words, no overlap",
                    "rules": "regex-based extraction + lexical BM25 hard negatives",
                },
            })

    out_json = OUT_DIR / f"dpr_nba_{split}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(dpr_rows, f, ensure_ascii=False, indent=2)

    out_passages = OUT_DIR / f"passages_{split}_w100_no_overlap.jsonl"
    with out_passages.open("w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = {
        "split": split,
        "input_games": len(labels_rows),
        "passages": len(passages),
        "qa_samples": len(dpr_rows),
        "target_wordpiece_tokens": token_budget,
        "estimated_wordpiece_tokens": int(sum(len((r.get("output") or "").split()) for r in labels_rows) * WORDPIECE_PER_WORD_EST),
        "output_json": str(out_json),
        "output_passages": str(out_passages),
    }
    return summary


def main():
    split_counts = {s: len(load_labels(s)) for s in ["train", "validation", "test"]}
    total_count = sum(split_counts.values())
    # Allocate one global 80k budget across splits by dataset size ratio.
    budgets = {
        s: max(5_000, int(TARGET_WORDPIECE_TOKENS * split_counts[s] / total_count))
        for s in split_counts
    }
    # Correct rounding drift to keep exact global total.
    drift = TARGET_WORDPIECE_TOKENS - sum(budgets.values())
    budgets["train"] += drift

    summaries = []
    for split in ["train", "validation", "test"]:
        summaries.append(make_dataset(split, token_budget=budgets[split]))

    summary_path = OUT_DIR / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    print(json.dumps({"summaries": summaries, "summary_path": str(summary_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
