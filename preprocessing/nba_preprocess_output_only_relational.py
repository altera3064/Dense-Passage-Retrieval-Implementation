import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


BASE = Path(r"C:/Users/Doohee Cho/Desktop/github")
LABELS_ROOT = BASE / "graphrag" / "preprocessed_qfs" / "labels"
OUT_DIR = BASE / "DPR" / "nba_dpr_output_only_relational"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 13
random.seed(RANDOM_SEED)

TARGET_WORDPIECE_TOKENS = 200_000
WORDPIECE_PER_WORD_EST = 1.28
CHUNK_SIZE_WORDS = 50
QUESTIONS_PER_GAME_CAP = 10
BM25_K1 = 0.9
BM25_B = 0.4
TARGET_RELATION_TYPES = [
    "winner_opponent_relation",
    "player_result_relation",
    "quarter_momentum_relation",
    "run_momentum_relation",
    "streak_reversal_relation",
    "final_score_relation",
    "narrow_margin_relation",
    "double_digit_margin_relation",
    "dual_scorer_relation",
    "points_rebounds_result_relation",
]

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
TEAM_WIN_RE = re.compile(
    r"([A-Z][A-Za-z .'-]{2,40}?)\s+(?:beat|beats|defeated|defeats|drubbed|edged|routed)\s+(?:the\s+)?([A-Z][A-Za-z .'-]{2,40}?)\b",
    re.IGNORECASE,
)
PLAYER_POINTS_RE = re.compile(
    r"\b([A-Z][A-Za-z'`-]+(?:\s[A-Z][A-Za-z'`-]+){1,2}(?:\s(?:Jr\.|Sr\.|II|III))?)\s+(?:scored|had|finished with|added)\s+(\d+)\s+points\b",
    re.IGNORECASE,
)
STREAK_RE = re.compile(
    r"([A-Z][A-Za-z .'-]+?)\s+snapped\s+a\s+([A-Za-z0-9-]+)\s+losing\s+streak",
    re.IGNORECASE,
)
OUTSCORED_RE = re.compile(
    r"([A-Z][A-Za-z .'-]+?)\s+outscored\s+([A-Z][A-Za-z .'-]+?)\s+(\d+)\s*-\s*(\d+)\s+in\s+the\s+([a-z]+)\s+quarter",
    re.IGNORECASE,
)
RUN_RE = re.compile(r"(\d+\s*-\s*\d+)\s+run", re.IGNORECASE)
FINAL_SCORE_RE = re.compile(
    r"([A-Z][A-Za-z .'-]{2,40}?)\s+(?:beat|beats|defeated|defeats|edged|routed|held off|held on to beat)\s+(?:the\s+)?([A-Z][A-Za-z .'-]{2,40}?)\s+(\d{2,3})-(\d{2,3})",
    re.IGNORECASE,
)
SECOND_VICTORY_RE = re.compile(r"second\s+victory\s+over\s+([A-Z][A-Za-z .'-]{2,40}?)", re.IGNORECASE)
DOUBLE_DIGIT_RE = re.compile(r"(\d+)\s+points\s+and\s+(\d+)\s+rebounds", re.IGNORECASE)

# Output-only team normalization (no metadata usage).
TEAM_ALIAS_GROUPS = [
    ("Atlanta Hawks", ["atlanta hawks", "hawks", "atlanta"]),
    ("Boston Celtics", ["boston celtics", "celtics", "boston"]),
    ("Brooklyn Nets", ["brooklyn nets", "nets", "brooklyn"]),
    ("Charlotte Hornets", ["charlotte hornets", "hornets", "charlotte"]),
    ("Chicago Bulls", ["chicago bulls", "bulls", "chicago"]),
    ("Cleveland Cavaliers", ["cleveland cavaliers", "cavaliers", "cavs", "cleveland"]),
    ("Dallas Mavericks", ["dallas mavericks", "mavericks", "mavs", "dallas"]),
    ("Denver Nuggets", ["denver nuggets", "nuggets", "denver"]),
    ("Detroit Pistons", ["detroit pistons", "pistons", "detroit"]),
    ("Golden State Warriors", ["golden state warriors", "warriors", "golden state"]),
    ("Houston Rockets", ["houston rockets", "rockets", "houston"]),
    ("Indiana Pacers", ["indiana pacers", "pacers", "indiana"]),
    ("LA Clippers", ["la clippers", "los angeles clippers", "clippers"]),
    ("Los Angeles Lakers", ["los angeles lakers", "lakers"]),
    ("Memphis Grizzlies", ["memphis grizzlies", "grizzlies", "memphis"]),
    ("Miami Heat", ["miami heat", "heat", "miami"]),
    ("Milwaukee Bucks", ["milwaukee bucks", "bucks", "milwaukee"]),
    ("Minnesota Timberwolves", ["minnesota timberwolves", "timberwolves", "wolves", "minnesota"]),
    ("New Orleans Pelicans", ["new orleans pelicans", "pelicans", "new orleans"]),
    ("New York Knicks", ["new york knicks", "knicks", "new york"]),
    ("Oklahoma City Thunder", ["oklahoma city thunder", "thunder", "oklahoma city"]),
    ("Orlando Magic", ["orlando magic", "magic", "orlando"]),
    ("Philadelphia 76ers", ["philadelphia 76ers", "76ers", "sixers", "philadelphia"]),
    ("Phoenix Suns", ["phoenix suns", "suns", "phoenix"]),
    ("Portland Trail Blazers", ["portland trail blazers", "trail blazers", "blazers", "portland"]),
    ("Sacramento Kings", ["sacramento kings", "kings", "sacramento"]),
    ("San Antonio Spurs", ["san antonio spurs", "spurs", "san antonio"]),
    ("Toronto Raptors", ["toronto raptors", "raptors", "toronto"]),
    ("Utah Jazz", ["utah jazz", "jazz", "utah"]),
    ("Washington Wizards", ["washington wizards", "wizards", "washington"]),
]

ALL_TEAM_ALIASES = []
for canonical, aliases in TEAM_ALIAS_GROUPS:
    for a in aliases:
        ALL_TEAM_ALIASES.append((a, canonical))
ALL_TEAM_ALIASES.sort(key=lambda x: len(x[0]), reverse=True)


def tokenize_bm25(text: str):
    return TOKEN_RE.findall(text.lower())


def split_100_words(text: str):
    words = text.split()
    out = []
    for i in range(0, len(words), CHUNK_SIZE_WORDS):
        chunk = " ".join(words[i : i + CHUNK_SIZE_WORDS]).strip()
        if chunk:
            out.append(chunk)
    return out


class BM25:
    def __init__(self, docs_tokens, k1=BM25_K1, b=BM25_B):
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

    def topk(self, query, k=80):
        q_tokens = tokenize_bm25(query)
        scored = []
        for i in range(self.N):
            s = self.score(q_tokens, i)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [i for _, i in scored[:k]]


def load_labels(split):
    path = LABELS_ROOT / f"{split}.jsonl"
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(
                {
                    "game_id": obj.get("game_id"),
                    "split": obj.get("split", split),
                    "output": obj.get("output", "") or "",
                }
            )
    return rows


def build_passages(rows):
    passages = []
    for row in rows:
        gid = row["game_id"]
        for ci, chunk in enumerate(split_100_words(row["output"])):
            passages.append(
                {
                    "passage_id": f"{gid}_c{ci}",
                    "title": gid,
                    "text": chunk,
                    "game_id": gid,
                }
            )
    return passages


def _clean_entity(s: str):
    return re.sub(r"\s+", " ", (s or "").strip(" .,'\"")).strip()


def _normalize_team_name(raw: str):
    if not raw:
        return None
    text = _clean_entity(raw).lower()
    for alias, canonical in ALL_TEAM_ALIASES:
        if alias in text:
            return canonical
    return None


def _valid_player_name(name: str):
    if not name:
        return False
    stop = {
        "and",
        "the",
        "who",
        "which",
        "that",
        "this",
        "those",
        "these",
        "points",
        "pointers",
        "lead",
        "left",
        "right",
        "with",
        "from",
        "into",
        "over",
        "under",
        "against",
    }
    tokens = [t.strip(" .,'\"").lower() for t in name.split() if t.strip(" .,'\"")]
    if len(tokens) < 2:
        return False
    if any(t in stop for t in tokens):
        return False
    # Keep names that look like person names (uppercase starts in original tokens).
    orig_tokens = [t for t in name.split() if t]
    if not all(len(t) > 0 and t[0].isupper() for t in orig_tokens):
        return False
    return True


def _infer_run_team(text: str, run_match_start: int, team_candidates):
    if not team_candidates:
        return None
    left = max(0, run_match_start - 280)
    right = min(len(text), run_match_start + 120)
    window = text[left:right].lower()
    best = None
    best_score = 0
    for t in team_candidates:
        tl = t.lower()
        c = window.count(tl)
        if c > best_score:
            best = t
            best_score = c
    return best


def _template_pick(game_id: str, relation_type: str, templates):
    seed = sum(ord(c) for c in f"{game_id}:{relation_type}")
    rng = random.Random(seed)
    return templates[rng.randrange(len(templates))]


def _team_aliases(canonical: str):
    aliases = []
    for can, arr in TEAM_ALIAS_GROUPS:
        if can == canonical:
            aliases.extend([a for a in arr if a])
            break
    out = [canonical]
    for a in aliases:
        a_norm = a.strip()
        if not a_norm:
            continue
        if a_norm.lower() not in {x.lower() for x in out}:
            out.append(a_norm)
    return out


def _dedupe_keep_order(items):
    seen = set()
    out = []
    for x in items:
        v = str(x).strip()
        if not v:
            continue
        k = v.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(v)
    return out


def _contains_any_answer(text: str, answers):
    low = (text or "").lower()
    for a in answers:
        aa = str(a).strip().lower()
        if aa and aa in low:
            return True
    return False


def build_relational_qas(game_id: str, output_text: str):
    text = output_text or ""
    qas = []

    win_m = TEAM_WIN_RE.search(text)
    winner, loser = None, None
    if win_m:
        winner = _normalize_team_name(win_m.group(1))
        loser = _normalize_team_name(win_m.group(2))
        if winner and loser and winner.lower() != loser.lower():
            q = _template_pick(
                game_id,
                "winner_opponent_relation",
                [
                    f"In the {winner} and {loser} game, which side actually converted control into a win, and who absorbed that outcome?",
                    f"Between {winner} and {loser}, identify the side that turned game flow into the final result and name the counterpart it came at.",
                    f"Which club finished on top in the {winner} vs {loser} matchup, and which opponent was on the other end of that result?",
                ],
            )
            qas.append(
                {
                    "question": q,
                    "answers": _dedupe_keep_order(
                        _team_aliases(winner) + _team_aliases(loser) + [f"{winner} defeated {loser}", f"{winner} beat {loser}"]
                    ),
                    "relation_type": "winner_opponent_relation",
                    "anchors": [winner, loser],
                    "match_strings": [winner, loser, f"{winner} beat {loser}", f"{winner} defeated {loser}"],
                    "relation_markers": [f"{winner} beat {loser}", f"{winner} defeated {loser}"],
                }
            )

    out_m = OUTSCORED_RE.search(text)
    if out_m:
        t1 = _normalize_team_name(out_m.group(1))
        t2 = _normalize_team_name(out_m.group(2))
        s1 = out_m.group(3).strip()
        s2 = out_m.group(4).strip()
        qtr = out_m.group(5).strip()
        if t1 and t2:
            q = _template_pick(
                game_id,
                "quarter_momentum_relation",
                [
                    f"During the {qtr} quarter stretch between {t1} and {t2}, which side drove the leverage swing, and how did that sequence reframe momentum?",
                    f"In the {t1}-{t2} game, the {qtr} quarter produced a major scoring gap ({s1}-{s2}); who created that gap and what directional shift did it trigger?",
                    f"When the {qtr} period split {s1}-{s2} against {t2}, which team authored that burst and what game-state consequence followed?",
                ],
            )
            qas.append(
                {
                    "question": q,
                    "answers": _dedupe_keep_order(
                        _team_aliases(t1) + _team_aliases(t2) + [f"{s1}-{s2}", f"{qtr} quarter", f"outscored {t2} {s1}-{s2} in the {qtr} quarter"]
                    ),
                    "relation_type": "quarter_momentum_relation",
                    "anchors": [t1, t2, s1, s2, qtr],
                    "match_strings": [t1, t2, f"{s1}-{s2}", f"{qtr} quarter", "outscored"],
                    "relation_markers": [f"outscored {t2} {s1}-{s2} in the {qtr} quarter"],
                }
            )

    streak_m = STREAK_RE.search(text)
    if streak_m:
        team = _normalize_team_name(streak_m.group(1))
        span = streak_m.group(2).strip()
        if not team:
            return qas
        opponent = None
        if winner and loser:
            if team == winner:
                opponent = loser
            elif team == loser:
                opponent = winner
        if opponent:
            ans = _dedupe_keep_order(
                _team_aliases(team) + _team_aliases(opponent) + [f"{span} losing streak", f"snapped a {span} losing streak"]
            )
            q = _template_pick(
                game_id,
                "streak_reversal_relation",
                [
                    f"Which side terminated a {span} skid, and which opponent was tied to that reset point?",
                    f"A {span} losing run was broken in this matchup; who broke it, and who was across from them when that reversal landed?",
                    f"Identify the team that halted the {span} slide and the counterpart linked to that momentum correction.",
                ],
            )
            anchors = [team, opponent, span]
            markers = [f"snapped a {span} losing streak", team, opponent]
        else:
            ans = _dedupe_keep_order(_team_aliases(team) + [f"{span} losing streak", f"snapped a {span} losing streak"])
            q = _template_pick(
                game_id,
                "streak_reversal_relation",
                [
                    f"Which team ended a {span} skid, and what directional change in game narrative did that imply?",
                    f"Who halted the {span} losing pattern, and what momentum interpretation follows from that break?",
                    f"Identify the side that stopped the {span} slide and the relational shift that event signals.",
                ],
            )
            anchors = [team, span]
            markers = [f"snapped a {span} losing streak", team]
        qas.append(
            {
                "question": q,
                "answers": ans,
                "relation_type": "streak_reversal_relation",
                "anchors": anchors,
                "match_strings": markers + ["losing streak"],
                "relation_markers": [f"snapped a {span} losing streak"],
            }
        )

    run_m = RUN_RE.search(text)
    if run_m:
        run_str = run_m.group(1).replace(" ", "")
        team_candidates = [x for x in [winner, loser] if x]
        run_team = _infer_run_team(text, run_m.start(), team_candidates)
        if run_team:
            q = _template_pick(
                game_id,
                "run_momentum_relation",
                [
                    f"Which side generated the {run_str} burst, and how did that sequence tilt control state in the game?",
                    f"Who produced the {run_str} run, and what balance-of-play transition came from it?",
                    f"In relation terms, which team authored the {run_str} stretch and what leverage change did it cause?",
                ],
            )
            qas.append(
                {
                    "question": q,
                    "answers": _dedupe_keep_order(_team_aliases(run_team) + [f"{run_str} run"]),
                    "relation_type": "run_momentum_relation",
                    "anchors": [run_team, run_str],
                    "match_strings": [run_team, f"{run_str} run"],
                    "relation_markers": [f"{run_str} run"],
                }
            )

    pts_m = PLAYER_POINTS_RE.search(text)
    if pts_m and winner and loser:
        player = _clean_entity(pts_m.group(1))
        pts = pts_m.group(2).strip()
        if _valid_player_name(player):
            q = _template_pick(
                game_id,
                "player_result_relation",
                [
                    f"How did {player}'s {pts}-point output functionally connect to the final outcome between {winner} and {loser}?",
                    f"Link {player}'s {pts}-point line to result causality in the {winner} vs {loser} matchup.",
                    f"In this game outcome chain, what is the relationship between {player} scoring {pts} and the {winner}-{loser} result?",
                ],
            )
            qas.append(
                {
                    "question": q,
                    "answers": _dedupe_keep_order(
                        [player, f"{pts} points"] + _team_aliases(winner) + _team_aliases(loser) + [f"{winner} defeated {loser}", f"{winner} beat {loser}"]
                    ),
                    "relation_type": "player_result_relation",
                    "anchors": [player, pts, winner, loser],
                    "match_strings": [player, f"{pts} points", winner, loser],
                    "relation_markers": [f"{winner} beat {loser}", f"{winner} defeated {loser}"],
                }
            )

    score_m = FINAL_SCORE_RE.search(text)
    if score_m:
        sw = _normalize_team_name(score_m.group(1))
        sl = _normalize_team_name(score_m.group(2))
        ws = score_m.group(3).strip()
        ls = score_m.group(4).strip()
        if sw and sl:
            margin = abs(int(ws) - int(ls))
            q = _template_pick(
                game_id,
                "final_score_relation",
                [
                    f"Which team converted its edge into the final scoreboard result against {sl}, and what was the scoreline relation?",
                    f"From the final score context, who closed ahead of {sl}, and how does the score express that relationship?",
                    f"Identify the winner-loser linkage encoded by the {ws}-{ls} final against {sl}.",
                ],
            )
            qas.append(
                {
                    "question": q,
                    "answers": _dedupe_keep_order(
                        _team_aliases(sw) + _team_aliases(sl) + [f"{ws}-{ls}", f"{margin} points", f"{sw} defeated {sl}", f"{sw} beat {sl}"]
                    ),
                    "relation_type": "final_score_relation",
                    "anchors": [sw, sl, ws, ls, str(margin)],
                    "match_strings": [sw, sl, f"{ws}-{ls}"],
                    "relation_markers": [f"{ws}-{ls}", sw, sl],
                }
            )
            if margin <= 5:
                qas.append(
                    {
                        "question": f"Which side protected a narrow finish against {sl}, and how close was that result relation?",
                        "answers": _dedupe_keep_order(_team_aliases(sw) + _team_aliases(sl) + [f"{ws}-{ls}", f"{margin}-point gap"]),
                        "relation_type": "narrow_margin_relation",
                        "anchors": [sw, sl, ws, ls, str(margin)],
                        "match_strings": [sw, sl, f"{ws}-{ls}"],
                        "relation_markers": [f"{ws}-{ls}"],
                    }
                )
            if margin >= 10:
                qas.append(
                    {
                        "question": f"Which side enforced a double-digit separation against {sl}, and how does that margin characterize the result relation?",
                        "answers": _dedupe_keep_order(_team_aliases(sw) + _team_aliases(sl) + [f"{ws}-{ls}", f"{margin}-point gap", "double-digit"]),
                        "relation_type": "double_digit_margin_relation",
                        "anchors": [sw, sl, ws, ls, str(margin)],
                        "match_strings": [sw, sl, f"{ws}-{ls}", "final"],
                        "relation_markers": [f"{ws}-{ls}"],
                    }
                )

    all_pts = PLAYER_POINTS_RE.findall(text)
    if len(all_pts) >= 2 and winner and loser:
        p1, s1 = _clean_entity(all_pts[0][0]), all_pts[0][1].strip()
        p2, s2 = _clean_entity(all_pts[1][0]), all_pts[1][1].strip()
        if _valid_player_name(p1) and _valid_player_name(p2):
            qas.append(
                {
                    "question": f"How did the combined scoring of {p1} and {p2} map onto the outcome relation between {winner} and {loser}?",
                    "answers": _dedupe_keep_order(
                        [p1, f"{s1} points", p2, f"{s2} points"] + _team_aliases(winner) + _team_aliases(loser) + [f"{winner} defeated {loser}"]
                    ),
                    "relation_type": "dual_scorer_relation",
                    "anchors": [p1, s1, p2, s2, winner, loser],
                    "match_strings": [p1, f"{s1} points", p2, f"{s2} points", winner, loser],
                    "relation_markers": [winner, loser],
                }
            )

    dd = DOUBLE_DIGIT_RE.search(text)
    if dd and winner and loser:
        pts = dd.group(1).strip()
        reb = dd.group(2).strip()
        qas.append(
            {
                "question": f"How did a points-rebounds pairing ({pts} points, {reb} rebounds) relate to the game result between {winner} and {loser}?",
                "answers": _dedupe_keep_order(
                    [f"{pts} points and {reb} rebounds", f"{pts} points", f"{reb} rebounds"] + _team_aliases(winner) + _team_aliases(loser)
                ),
                "relation_type": "points_rebounds_result_relation",
                "anchors": [pts, reb, winner, loser],
                "match_strings": [f"{pts} points and {reb} rebounds", winner, loser],
                "relation_markers": [winner, loser],
            }
        )

    return qas


def truncate_by_token_budget(rows, token_budget):
    max_words = int(token_budget / WORDPIECE_PER_WORD_EST)
    kept = []
    words_acc = 0
    for row in rows:
        wc = len((row.get("output") or "").split())
        if kept and words_acc + wc > max_words:
            break
        kept.append(row)
        words_acc += wc
    return kept


def make_dataset(split, token_budget):
    rows = load_labels(split)
    rows = truncate_by_token_budget(rows, token_budget)
    passages = build_passages(rows)
    docs_tokens = [tokenize_bm25(p["text"]) for p in passages]
    bm25 = BM25(docs_tokens)

    dpr_rows = []
    for row in rows:
        gid = row["game_id"]
        qas = build_relational_qas(gid, row["output"])
        if not qas:
            continue

        game_passages = [p for p in passages if p["game_id"] == gid]
        other_passages = [p for p in passages if p["game_id"] != gid]

        # Keep only target relation types and sample them in balanced way.
        by_rel = defaultdict(list)
        for qa in qas:
            rel = qa.get("relation_type", "unknown")
            if rel in TARGET_RELATION_TYPES:
                by_rel[rel].append(qa)

        per_rel_target = max(1, QUESTIONS_PER_GAME_CAP // len(TARGET_RELATION_TYPES))
        selected_qas = []
        for rel in TARGET_RELATION_TYPES:
            rel_items = by_rel.get(rel, [])
            if rel_items:
                selected_qas.extend(rel_items[:per_rel_target])

        # Fill remaining slots from any leftover target-type questions.
        if len(selected_qas) < QUESTIONS_PER_GAME_CAP:
            used_ids = set(id(x) for x in selected_qas)
            leftovers = []
            for rel in TARGET_RELATION_TYPES:
                for qa in by_rel.get(rel, []):
                    if id(qa) not in used_ids:
                        leftovers.append(qa)
            selected_qas.extend(leftovers[: QUESTIONS_PER_GAME_CAP - len(selected_qas)])

        for qa in selected_qas:
            match_strings = qa["match_strings"]
            anchors = qa["anchors"]
            relation_markers = qa["relation_markers"]

            # DPR paper-style distant supervision:
            # select positive from BM25 top-100 passages that contain an answer string.
            bm25_query = f"{qa['question']} " + " ".join(qa["answers"][:3])
            top_ids_for_pos = bm25.topk(bm25_query, k=100)
            positives = []
            for pi in top_ids_for_pos:
                p = passages[pi]
                if _contains_any_answer(p["text"], qa["answers"]):
                    positives.append({"title": p["title"], "text": p["text"], "passage_id": p["passage_id"]})
                    break
            if not positives:
                continue

            # Random negatives from other games.
            if other_passages:
                neg_pool = random.sample(other_passages, k=min(120, len(other_passages)))
            else:
                neg_pool = []
            negatives = [{"title": p["title"], "text": p["text"], "passage_id": p["passage_id"]} for p in neg_pool[:5]]

            # Hard negatives: lexical overlap on anchors, but different relation.
            top_ids = bm25.topk(qa["question"], k=120)
            hard_scored = []
            for pi in top_ids:
                p = passages[pi]
                if p["game_id"] == gid:
                    continue
                lp = p["text"].lower()
                if _contains_any_answer(lp, qa["answers"]):
                    continue
                relation_conflict = any(rm.lower() in lp for rm in relation_markers if rm)
                if relation_conflict:
                    continue
                shared = 0
                for a in anchors:
                    a = str(a).strip()
                    if len(a) < 2:
                        continue
                    if a.lower() in lp:
                        shared += 1
                if shared > 0:
                    hard_scored.append((shared, p))

            hard_scored.sort(key=lambda x: x[0], reverse=True)
            hard_negs = []
            used = set()
            for shared, p in hard_scored:
                pid = p["passage_id"]
                if pid in used:
                    continue
                used.add(pid)
                hard_negs.append({"title": p["title"], "text": p["text"], "passage_id": pid})
                if len(hard_negs) >= 10:
                    break

            # Fallback fill
            if len(hard_negs) < 10:
                for p in neg_pool:
                    pid = p["passage_id"]
                    if pid in used:
                        continue
                    used.add(pid)
                    hard_negs.append({"title": p["title"], "text": p["text"], "passage_id": pid})
                    if len(hard_negs) >= 10:
                        break

            if not hard_negs:
                hard_negs = negatives[:]

            dpr_rows.append(
                {
                    "question": qa["question"],
                    "answers": qa["answers"],
                    "positive_ctxs": positives[:3],
                    "negative_ctxs": negatives,
                    "hard_negative_ctxs": hard_negs,
                    "meta": {
                        "game_id": gid,
                        "relation_type": qa["relation_type"],
                        "chunking": f"{CHUNK_SIZE_WORDS} words, no overlap",
                        "data_policy": "output_only",
                    },
                }
            )

    out_json = OUT_DIR / f"dpr_nba_rel_output_only_{split}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(dpr_rows, f, ensure_ascii=False, indent=2)

    out_passages = OUT_DIR / f"passages_rel_output_only_{split}.jsonl"
    with out_passages.open("w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = {
        "split": split,
        "input_games": len(rows),
        "passages": len(passages),
        "qa_samples": len(dpr_rows),
        "target_wordpiece_tokens": token_budget,
        "estimated_wordpiece_tokens": int(sum(len((r.get("output") or "").split()) for r in rows) * WORDPIECE_PER_WORD_EST),
        "output_json": str(out_json),
        "output_passages": str(out_passages),
    }
    return summary


def write_retrieval_assets(train_rows_json):
    asset_dir = OUT_DIR / "retrieval_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)

    # Open-domain retrieval corpus should include all split passages.
    all_passages = []
    for split in ["train", "validation", "test"]:
        psg_path = OUT_DIR / f"passages_rel_output_only_{split}.jsonl"
        with psg_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    all_passages.append(json.loads(line))

    ctx_tsv = asset_dir / "nba_rel_output_only_ctx.tsv"
    with ctx_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "text", "title"])
        for p in all_passages:
            w.writerow([p["passage_id"], p["text"], p["title"]])

    def write_qas_tsv(split):
        src = OUT_DIR / f"dpr_nba_rel_output_only_{split}.json"
        dst = asset_dir / f"nba_rel_output_only_{split}_qas.tsv"
        with src.open("r", encoding="utf-8") as f:
            data = json.load(f)
        with dst.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            for i, row in enumerate(data):
                w.writerow([row["question"], repr(row["answers"]), f"{split}_qid_{i}"])
        return str(dst)

    files = {
        "ctx_tsv": str(ctx_tsv),
        "train_qas_tsv": write_qas_tsv("train"),
        "validation_qas_tsv": write_qas_tsv("validation"),
        "test_qas_tsv": write_qas_tsv("test"),
    }
    return files


def main():
    split_counts = {s: len(load_labels(s)) for s in ["train", "validation", "test"]}
    total = sum(split_counts.values())
    budgets = {s: max(5_000, int(TARGET_WORDPIECE_TOKENS * split_counts[s] / total)) for s in split_counts}
    drift = TARGET_WORDPIECE_TOKENS - sum(budgets.values())
    budgets["train"] += drift

    summaries = []
    for split in ["train", "validation", "test"]:
        summaries.append(make_dataset(split, token_budget=budgets[split]))

    retrieval_assets = write_retrieval_assets(summaries)

    summary_path = OUT_DIR / "summary_rel_output_only.json"
    result = {
        "summaries": summaries,
        "retrieval_assets": retrieval_assets,
        "summary_path": str(summary_path),
        "rules": {
            "data_policy": "output_only",
            "fact_questions": "disallowed",
            "answer_style": "extractive_spans_and_aliases_only",
            "min_relational_links": ">=2 entities/events per QA",
            "hard_negative_policy": "same entities/numbers, different relation",
            "chunk_size_words": CHUNK_SIZE_WORDS,
            "questions_per_game_cap": QUESTIONS_PER_GAME_CAP,
            "relation_type_mix": "balanced across target relation types",
            "relation_types": TARGET_RELATION_TYPES,
            "positive_selection": "BM25 top-100 passage containing answer (distant supervision style)",
            "discard_rule": "drop QA if BM25 top-100 has no answer-containing passage",
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
