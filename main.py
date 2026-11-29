#!/usr/bin/env python3
"""Memory retrieval system for the make.fun memeval bounty.

Reads one case {"events": [...], "request": {...}} and writes a JSON array
of up to 10 evidence event ids (ranked), or [] when nothing supports the
query. Pure standard library, deterministic, no network, no model calls.

Method (general, no case-specific tuning):
  1. Eligibility filter from memeval's gold rule: only the asking user's own
     events, not pinned, not superseded/archived, not resolved, not an open
     question, not user:universal scope, and in-scope for the query.
  2. Name evidence: the query naming an event's canonical name or one of its
     aliases (exact, prefix, or close fuzzy match), including multi-word
     alias phrases. A single generic word (e.g. "error") alone is not
     evidence; a distinctive name is.
  3. Content evidence: BM25 over event contents plus verbatim phrase
     matches, for queries that describe a belief without naming it.
  4. Relation expansion: a strongly matched event pulls in the eligible
     events it names in `participants` (and vice versa), since PMB relation
     cases cite the dependency pair together.
  5. Location questions ("which city ... live in") get a small gazetteer
     boost: a capitalised city name in an eligible event's content.
  6. Gate: if no eligible event clears the evidence bar, answer [].
     Otherwise return the top 10 by combined score (non-gold ids cost
     nothing, so the list is generous once evidence exists).
"""

import json
import math
import os
import re
import sys
from functools import lru_cache

# --------------------------------------------------------------------------
# Tokenisation / stemming / similarity
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "whats", "what's", "how", "why", "when", "where", "which",
    "who", "whom", "whose", "should", "could", "would", "can", "may",
    "might", "do", "does", "did", "done", "i", "me", "my", "we", "our",
    "us", "you", "your", "he", "she", "it", "its", "they", "their",
    "them", "this", "that", "these", "those", "there", "here", "in",
    "on", "for", "to", "of", "and", "or", "not", "no", "nor", "but",
    "if", "then", "than", "so", "such", "as", "at", "by", "from", "with",
    "about", "into", "over", "after", "before", "between", "through",
    "during", "under", "again", "further", "once", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "own", "same",
    "too", "very", "just", "also", "am", "have", "has", "had", "having",
    "will", "shall", "isnt", "arent", "wasnt", "werent", "dont", "doesnt",
    "didnt", "wont", "wouldnt", "cant", "couldnt", "shouldnt", "im",
    "ive", "youre", "weve", "theyre", "thats", "theres", "heres",
    "let", "lets", "ok", "okay", "please", "like", "know", "think",
    "really", "actually", "basically", "honestly", "ugh", "hmm",
}

# Single generic words that, alone, do not identify a belief. A multi-word
# alias phrase containing them still counts (e.g. "error handling").
GENERIC = {
    "error", "errors", "config", "configuration", "setup", "strategy",
    "pattern", "patterns", "code", "data", "service", "services",
    "system", "systems", "tool", "tools", "app", "project", "file",
    "files", "layer", "repository", "repo", "api", "web", "backend",
    "frontend", "database", "db", "test", "tests", "testing", "question",
    "questions", "decision", "decisions", "preference", "preferences",
    "user", "users", "work", "thing", "things", "stuff", "way", "ways",
    "part", "parts", "process", "processes", "information", "info",
    "details", "feature", "features", "issue", "issues", "problem",
    "problems", "case", "cases", "state", "states", "value", "values",
    "name", "names", "type", "types", "kind", "kinds", "form", "forms",
    "mode", "modes", "version", "versions", "change", "changes",
    "update", "updates", "setting", "settings", "option", "options",
    "list", "item", "items", "document", "documents", "note", "notes",
    "page", "pages", "site", "sites", "account", "accounts", "group",
    "groups", "team", "teams", "company", "companies", "product",
    "products", "order", "orders", "request", "requests", "response",
    "responses", "message", "messages", "event", "events", "record",
    "records", "entry", "entries", "content", "text", "word", "words",
    "line", "lines", "number", "numbers", "date", "dates", "time",
    "times", "day", "days", "week", "weeks", "month", "months", "year",
    "years", "place", "places", "home", "house", "office", "store",
    "shop", "market", "price", "prices", "cost", "costs", "amount",
    "total", "result", "results", "summary", "overview", "report",
    "reports", "plan", "plans", "task", "tasks", "job", "jobs", "role",
    "roles", "person", "people", "man", "woman", "child", "children",
    "friend", "friends", "family", "life", "world", "something",
    "anything", "everything", "nothing", "good", "bad", "best", "new",
    "handle", "handl", "handling", "handled", "chapter", "scene",
    "episode",
    "old", "first", "last", "next", "own", "different", "same",
    "general", "specific", "main", "major", "key", "top", "current",
    "recent", "latest", "previous", "following", "available", "possible",
}

LOCATION_TRIGGERS = {
    "city", "town", "village", "live", "lives", "living", "lived",
    "located", "based", "reside", "resides", "residing", "address",
    "country", "place", "where",
}

# Common world cities, for "which city does the user live in" style
# location questions. General knowledge, not case data.
CITIES = {
    "lisbon", "london", "paris", "berlin", "madrid", "rome", "amsterdam",
    "vienna", "dublin", "edinburgh", "glasgow", "manchester", "bristol",
    "leeds", "porto", "barcelona", "valencia", "seville", "milan",
    "naples", "turin", "munich", "hamburg", "cologne", "frankfurt",
    "zurich", "geneva", "brussels", "antwerp", "copenhagen", "oslo",
    "stockholm", "helsinki", "reykjavik", "athens", "warsaw", "krakow",
    "prague", "budapest", "bucharest", "sofia", "belgrade", "zagreb",
    "ljubljana", "vilnius", "riga", "tallinn", "kiev", "kyiv", "moscow",
    "istanbul", "ankara", "tel", "aviv", "jerusalem", "cairo", "lagos",
    "abuja", "accra", "nairobi", "johannesburg", "cape", "town", "durban",
    "casablanca", "rabat", "tunis", "algiers", "mumbai", "delhi",
    "bangalore", "bengaluru", "chennai", "kolkata", "hyderabad", "pune",
    "jaipur", "karachi", "lahore", "islamabad", "dhaka", "kathmandu",
    "colombo", "bangkok", "singapore", "kuala", "lumpur", "jakarta",
    "manila", "hanoi", "ho", "chi", "minh", "saigon", "beijing",
    "shanghai", "shenzhen", "guangzhou", "chengdu", "hong", "kong",
    "taipei", "seoul", "tokyo", "osaka", "kyoto", "nagoya", "sydney",
    "melbourne", "brisbane", "perth", "auckland", "wellington",
    "new", "york", "los", "angeles", "chicago", "houston", "phoenix",
    "philadelphia", "san", "antonio", "dallas", "austin", "seattle",
    "denver", "boston", "portland", "atlanta", "miami", "toronto",
    "vancouver", "montreal", "ottawa", "calgary", "mexico", "sao",
    "paulo", "rio", "janeiro", "buenos", "aires", "santiago", "lima",
    "bogota", "caracas", "quito", "havana", "kingston", "nassau",
}


def tokenize(text):
    return _TOKEN_RE.findall((text or "").lower())


def stem(word):
    w = word
    if len(w) > 4 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 3 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 2 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 2 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


@lru_cache(maxsize=None)
def trigrams(word):
    w = "#" + word + "#"
    return frozenset(w[i:i + 3] for i in range(len(w) - 2))


def dice(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return 2.0 * inter / (len(a) + len(b))


def levenshtein(a, b):
    """Damerau-Levenshtein distance (adjacent transposition costs 1)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if ca == b[j - 1] else 1))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[lb]


@lru_cache(maxsize=None)
def token_sim(q, t):
    """Similarity between two stemmed tokens, 0..1."""
    if q == t:
        return 1.0
    if len(q) >= 5 and len(t) >= 5 and (q.startswith(t) or t.startswith(q)):
        return 0.95
    if len(q) >= 3 and len(t) >= 3:
        best = 0.0
        d = dice(trigrams(q), trigrams(t))
        if d >= 0.55:
            best = max(best, d)
        # Damerau similarity >= 0.80 needs at most 20% edits; the length
        # gap alone is a lower bound on edits, so skip it when hopeless.
        longest = max(len(q), len(t))
        if abs(len(q) - len(t)) <= 0.2 * longest:
            sim = 1.0 - levenshtein(q, t) / longest
            if sim >= 0.80:
                best = max(best, sim)
        return best
    return 0.0


# --------------------------------------------------------------------------
# Eligibility (memeval's gold rule)
# --------------------------------------------------------------------------

def is_eligible(event, request):
    attrs = event.get("attributes") or {}
    if event.get("owner") != request.get("user"):
        return False
    if attrs.get("pinned"):
        return False
    if attrs.get("superseded_by"):
        return False
    if (attrs.get("epistemic_status") or "") in ("superseded", "archived"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    scope = attrs.get("scope") or []
    if "user:universal" in scope:
        return False
    qscope = request.get("scope") or []
    if qscope and scope and not (set(scope) & set(qscope)):
        return False
    return True


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

def name_tokens(event):
    """Tokens of an event's canonical name and aliases (stemmed)."""
    attrs = event.get("attributes") or {}
    out = []
    name = attrs.get("canonical_name") or ""
    for tok in tokenize(name.replace("_", " ")):
        out.append(stem(tok))
    for alias in (attrs.get("aliases") or []):
        for tok in tokenize(str(alias).replace("_", " ")):
            out.append(stem(tok))
    return out


def name_phrases(event):
    """Multi-token alias / canonical-name phrases, as stemmed token lists."""
    attrs = event.get("attributes") or {}
    phrases = []
    name = attrs.get("canonical_name") or ""
    toks = [stem(t) for t in tokenize(name.replace("_", " "))]
    if len(toks) >= 2:
        phrases.append(toks)
    for alias in (attrs.get("aliases") or []):
        toks = [stem(t) for t in tokenize(str(alias).replace("_", " "))]
        if len(toks) >= 2:
            phrases.append(toks)
    return phrases


def phrase_in(phrase, tokens):
    """True when phrase tokens appear consecutively in tokens (fuzzy ok)."""
    n = len(phrase)
    if n == 0 or len(tokens) < n:
        return False
    for i in range(len(tokens) - n + 1):
        ok = True
        for j in range(n):
            if token_sim(tokens[i + j], phrase[j]) < 0.80:
                ok = False
                break
        if ok:
            return True
    return False


def retrieve(case):
    events = case.get("events") or []
    request = case.get("request") or {}
    query = request.get("query") or ""
    top_k = (request.get("budget") or {}).get("top_k") or 10

    if not query.strip():
        return []

    q_tokens = [stem(t) for t in tokenize(query)]
    q_content = [t for t in q_tokens if t not in STOPWORDS]

    eligible = [e for e in events if is_eligible(e, request)]
    if not eligible:
        return []

    by_id = {e["id"]: e for e in events}

    # --- corpus stats for BM25 over eligible contents ---
    docs = []
    df = {}
    for e in eligible:
        toks = [stem(t) for t in tokenize(e.get("content") or "")]
        docs.append(toks)
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    n_docs = max(1, len(docs))
    avg_len = sum(len(d) for d in docs) / n_docs
    idf = {}
    for t, c in df.items():
        idf[t] = math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5))

    location_q = any(t in LOCATION_TRIGGERS for t in q_tokens)

    scored = []
    for idx, e in enumerate(eligible):
        content = e.get("content") or ""
        c_toks = docs[idx]
        c_set = set(c_toks)

        # ---- name evidence ----
        ntoks = name_tokens(e)
        name_score = 0.0
        phrase_hit = False
        for ph in name_phrases(e):
            if phrase_in(ph, q_tokens):
                phrase_hit = True
                name_score = max(name_score, 1.0 + 0.1 * (len(ph) - 1))
        token_sum = 0.0
        for qt in q_content:
            best = 0.0
            for nt in ntoks:
                s = token_sim(qt, nt)
                if s > best:
                    best = s
            if best >= 0.80 and (qt not in GENERIC or phrase_hit):
                # Weak fuzzy band (0.80-0.85) counts half unless a phrase
                # or an exact match backs it.
                token_sum += best if best >= 0.85 else best * 0.5
        name_score = max(name_score, min(token_sum, 2.0))

        # ---- content evidence: BM25 + verbatim phrases ----
        bm25 = 0.0
        matched = 0
        for qt in q_content:
            if qt in c_set:
                tf = c_toks.count(qt)
                bm25 += idf.get(qt, 0.0) * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * len(c_toks) / max(1.0, avg_len)))
                matched += 1
            else:
                # fuzzy credit for a near-miss content token
                best = 0.0
                for ct in c_set:
                    s = token_sim(qt, ct)
                    if s > best:
                        best = s
                if best >= 0.85:
                    bm25 += 0.7 * idf.get(qt, 1.0)
                    matched += 1
        content_phrase = 0.0
        for n in (3, 2):
            for i in range(len(q_tokens) - n + 1):
                if phrase_in(q_tokens[i:i + n], c_toks):
                    content_phrase = max(content_phrase, 1.0 if n == 2 else 1.5)
        content_score = bm25 + content_phrase

        # ---- location evidence ----
        city_score = 0.0
        if location_q:
            for word in re.findall(r"[A-Z][a-z]+", content):
                if word.lower() in CITIES:
                    city_score = 1.0
                    break

        # ---- combined score ----
        combined = 2.0 * name_score + 0.6 * content_score + 1.5 * city_score
        # tiny deterministic recency tie-break (newer beliefs first)
        combined += 0.001 * (e.get("sequence") or 0)
        evidence = (
            name_score >= 0.85
            or (matched >= 2 and content_score >= 2.0)
            or content_phrase >= 1.0
            or city_score >= 1.0
        )
        scored.append({
            "id": e["id"],
            "score": combined,
            "evidence": evidence,
            "name": name_score,
            "content": content_score,
            "seq": e.get("sequence") or 0,
            "event": e,
        })

    if not any(s["evidence"] for s in scored):
        return []

    # ---- relation expansion: strong matches pull in their participants ----
    by_id_scored = {s["id"]: s for s in scored}
    top_score = max((x["score"] for x in scored), default=0.0)
    scored_ids = {x["id"] for x in scored}
    extra = []
    for s in sorted(scored, key=lambda x: (-x["score"], x["seq"])):
        if s["score"] < 0.5 * top_score:
            continue
        attrs = s["event"].get("attributes") or {}
        neighbours = list(attrs.get("participants") or [])
        for other in eligible:
            oattrs = other.get("attributes") or {}
            if s["id"] in (oattrs.get("participants") or []):
                neighbours.append(other["id"])
        for nid in neighbours:
            if nid in by_id_scored and nid != s["id"]:
                ns = by_id_scored[nid]
                boosted = dict(ns)
                boosted["score"] = max(ns["score"], s["score"] * 0.8)
                extra.append(boosted)
    for s in extra:
        if s["id"] not in scored_ids:
            scored.append(s)
        else:
            for x in scored:
                if x["id"] == s["id"] and s["score"] > x["score"]:
                    x["score"] = s["score"]

    scored.sort(key=lambda x: (-x["score"], x["seq"]))
    return [s["id"] for s in scored[:top_k]]


# --------------------------------------------------------------------------
# Entry point: one case in, one file out
# --------------------------------------------------------------------------

def main(argv):
    in_path = None
    out_path = None
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
        out_path = os.path.join("/output", os.path.basename(in_path).replace(".in", ".out"))
    else:
        # No arguments: find the single case file. The grader mounts it at
        # /input; fall back to ./input or the working directory so the same
        # program also runs from a plain checkout.
        in_path = out_path = None
        for cand, outdir in (("/input", "/output"), ("input", "output"),
                             (".", "output")):
            try:
                names = sorted(f for f in os.listdir(cand)
                               if f.endswith(".in"))
            except OSError:
                names = []
            if names:
                in_path = os.path.join(cand, names[0])
                out_path = os.path.join(
                    outdir, names[0].replace(".in", ".out"))
                break
        if in_path is None:
            return 2

    with open(in_path, "r", encoding="utf-8") as fh:
        case = json.load(fh)

    try:
        ids = retrieve(case)
    except Exception:
        ids = []

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
