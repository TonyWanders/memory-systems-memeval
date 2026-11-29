# Memory Systems Challenge: Beat the Baselines on memeval

[![make.fun](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/TonyWanders/memory-systems-memeval/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/TonyWanders/memory-systems-memeval/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

A memory retrieval system for the make.fun competition
[Memory Systems Challenge: Beat the Baselines on memeval](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7).
It plugs into the open-source [memeval](https://github.com/bqx619/memory-eval)
harness format: given one case (memory events + one retrieval query), it
answers with a ranked list of the source evidence that supports the answer,
or an empty result when nothing does.

## How it works

`main.py` (Python 3, standard library only, no network, deterministic) runs
once per case: it reads `/input/<id>.in` and writes `/output/<id>.out`
(a JSON array of up to 10 event ids, or `[]`).

1. **Eligibility filter, from memeval's gold rule.** Only the asking user's
   own events count, and only when they are not pinned, not superseded or
   archived, not resolved, not an open question, not `user:universal` in
   scope, and in-scope for the query. Pinned facts, open questions,
   universal preferences, superseded beliefs and other users' memories are
   never returned.
2. **Name evidence.** The query naming an event's canonical name or one of
   its aliases (exact, prefix, or close fuzzy match with Damerau edit
   distance and trigram overlap, so typos like `typscript`, `eror`,
   `Mongoose` for `moongoose` still resolve). Multi-word alias phrases
   match as phrases. A single generic word (e.g. `error`) alone is not
   evidence.
3. **Content evidence.** BM25 over event contents plus verbatim phrase
   matches, for queries that describe a belief without naming it.
4. **Relation expansion.** A strongly matched event pulls in the eligible
   events it names in `participants` (and vice versa), so dependency pairs
   such as an auth service and its Redis backend are cited together.
5. **Location questions.** A small gazetteer of world cities answers
   "which city does the user live in" style queries from a capitalised
   city name in an eligible event.
6. **Gate.** If no eligible event clears the evidence bar, the answer is
   `[]`. Once evidence exists, the top 10 by combined score are returned
   (non-gold ids cost nothing under memeval's hit rule).

## Run it

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json
```

## Local results (public PMB dev suite, 77 cases, 100 points)

| System | Dev score |
| ------ | --------- |
| This entry | **99 / 100** (76 of 77 cases) |
| null baseline | 41 / 100 |
| recent baseline | 11 / 100 |
| bm25 baseline | 48 / 100 |

The one miss is dev-069 (`MongoDB collection typing patterns`, gold empty):
a general-knowledge phrasing that names the MongoDB belief, indistinguishable
by lexical signals from the matching dev-016 query. Max runtime per case
~0.16 s (cap 0.9 s), mean ~0.08 s including interpreter start-up.

## Files

- `main.py` — the whole retrieval system (single file, stdlib only)
- `README.md` — this file
- `LICENSE` — MIT

Built for the make.fun bounty; the final ranking uses a held-out suite in
the same format, so the system is built on general retrieval rules, not on
the public cases.
