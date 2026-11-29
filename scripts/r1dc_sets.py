"""D on R1 with context attention (user 2026-11-29): head sets at 20 and 40 heads, per task and shared. No GPU.

Two scores per head and task, both on the fold's choosing half and its identification pool (``rebuild_sets.pool``):

- **D1** (D read on R1): D's rule, with the decoding of each template's task mean (``scripts/r1dc_readings.py``)
  in place of the single prompts' decodings: the number of words of the fold's list (``word_lists.json``, the
  same TF-IDF list D uses; tokens mapped to words by ``e13_lists.token_words``) among the top 10 of the
  template's R1 decoding, averaged over the pool's templates. With one decoding per template, D's own form
  (share of decodings whose top 10 holds a list word) has six values and ties 30-57 heads per task at the top,
  so the words are counted; combined with C, the two forms share 38 of 40 heads per task on half A (scratch check).
- **C** (attention to the context): the last token's attention mass on every position but the first token and
  itself, averaged over the pool prompts: ``B - L`` of ``rebuild_sets`` (B = 1 - mass on the first token, L = mass
  on the last token, both averaged over every pool prompt).

Rules (sizes 20 and 40, per task and shared, ``rebuild_sets``'s ranking: 1 = best, ties averaged, a combination
averages its features' ranks, shared = within-task ranks averaged over the 14 tasks and ranked again, remaining
ties to the lower layer then head):

- ``r1DC`` = D1 and C, the rule asked for; three layer-matched random sets each (``rebuild_sets.random_sets``,
  key ``r1dc/<fold>/<task or shared>/<name>``);
- ``DC`` = D (single prompts, R0) and C: the same rule on the old readout;
- ``r1D`` = D1 alone (D alone is the stored ``D<N>``).

Checks before anything is written: (a) D recomputed here from the pool's stored top 10 with the fold's list equals
``features.npz`` exactly, for every task; (b) the ranking code gives the stored ``D20``/``D40``, ``shared_D20``/
``shared_D40`` and the stage-2 screen sets ``screen_DB``/``shared_screen_DB`` (40) of every task.

Writes ``results/rebuild/r1dc/fold<f>/heads.json`` (per-task sets under their task, shared sets under every task),
``results/rebuild/r1dc/fold<f>/r1dc_features.npz`` (``<task>/D1``, ``<task>/C``) and ``results/rebuild/r1dc/
r1dc_sets.json`` (heads in common with the other rules of the same scope and size, median layers, fold-to-fold
overlap of the shared sets, per task the Spearman correlation of D1 with D over all heads). Patched by
``scripts/r1dc_patch.sh``.

    .venv/bin/python scripts/r1dc_sets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lth import DATA, RESULTS, simple  # noqa: E402
from rebuild_sets import (FOLDS, JH, N_RANDOM, OUT as ADD, SCREEN_N, order_of, pool, random_sets,  # noqa: E402
                          rankdata, ranks, top)

R = RESULTS / "rebuild"
OUT = R / "r1dc"
READ = DATA / "readings" / "rebuild"
SIZES = (20, 40)
RULES = {"r1DC": ("D1", "C"), "DC": ("D", "C"), "r1D": ("D1",)}
WITH_RANDOM = ("r1DC",)
# Other rules of the same scope and size, for heads in common: label -> stored name (per task; shared adds "shared_").
OTHERS = {"Combined": "selected", "LRP-T": "lrpT", "T": "T", "D": "D", "Causal": "causal", "Causal - gen.": "causalnogen"}


def stored_sets(path: Path, task: str) -> dict[str, list[list[int]]]:
    return {nm: hs for _, nm, hs in json.loads(path.read_text())["simple"][task]["sets"]} if path.exists() else {}


def as_set(heads) -> set[tuple[int, int]]:
    return set(map(tuple, heads))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def main() -> None:
    from e13_lists import token_words

    from lth.evaluation import tokenizer

    tok = tokenizer()
    tmap, words = token_words(tok)
    widx = {w: i for i, w in enumerate(words)}
    info, shared_sets = {"folds": {}}, {}
    for fold, half in FOLDS.items():
        lists = json.loads((ADD / f"fold{fold}" / "word_lists.json").read_text())["tasks"]
        feats = np.load(ADD / f"fold{fold}" / "features.npz")
        add = {t: stored_sets(ADD / f"fold{fold}" / "heads.json", t) for t in simple.TASKS}
        size20 = stored_sets(R / "shared_n20" / f"fold{fold}" / "heads.json", simple.TASKS[0])
        score = {t: {} for t in simple.TASKS}
        for t in simple.TASKS:
            member = np.zeros(len(words) + 1, dtype=bool)  # index -1 (not a word) -> last slot, False
            member[[widx[w] for w in lists[t]["words"]]] = True
            _, tops, used = pool(half, t)
            d = member[tmap[tops[:, JH].astype(np.int64)]].any(-1).mean(0)
            assert np.array_equal(d, feats[f"{t}/D"]), f"(a) D not reproduced: fold {fold} {t}"
            r1 = np.load(READ / f"r1_{half}" / f"{t}.npz")
            assert dict(zip([simple.WORDINGS["rule"][j] for j in r1["templates"]], r1["n_prompts"].tolist())) == used, (fold, t)
            w = tmap[r1["top"].astype(np.int64)]  # [templates, 1024, 10] word index, -1 = not a word
            w = np.where(member[w], w, -1)
            w.sort(axis=-1)
            distinct = (w >= 0) & np.concatenate([np.ones_like(w[..., :1], dtype=bool), w[..., 1:] != w[..., :-1]], -1)
            score[t] = {"D": d, "D1": distinct.sum(-1).mean(0), "C": feats[f"{t}/B"] - feats[f"{t}/L"]}
        print(f"fold {fold}: (a) D of all 14 tasks reproduced exactly", flush=True)

        single = {t: {c: ranks(score[t][c]) for c in ("D", "D1", "C")} for t in simple.TASKS}
        shared_single = {c: rankdata(np.mean([single[t][c] for t in simple.TASKS], axis=0), method="average")
                         for c in ("D", "D1", "C")}
        b_rank = {t: ranks(feats[f"{t}/B"]) for t in simple.TASKS}
        b_shared = rankdata(np.mean([b_rank[t] for t in simple.TASKS], axis=0), method="average")

        def order(combo, t=None):
            if t is None:
                return order_of(shared_single[combo[0]]) if len(combo) == 1 else \
                    order_of(np.mean([shared_single[c] for c in combo], axis=0))
            return order_of(single[t][combo[0]]) if len(combo) == 1 else \
                order_of(np.mean([single[t][c] for c in combo], axis=0))

        for t in simple.TASKS:  # (b)
            for n in SIZES:
                assert top(order(("D",), t), n) == add[t][f"D{n}"], f"(b) D{n}: fold {fold} {t}"
                assert top(order(("D",)), n) == add[t][f"shared_D{n}"], f"(b) shared_D{n}: fold {fold}"
            r = np.mean([single[t]["D"], b_rank[t]], axis=0)
            assert top(order_of(r), SCREEN_N) == add[t]["screen_DB"], f"(b) screen_DB: fold {fold} {t}"
            r = np.mean([shared_single["D"], b_shared], axis=0)
            assert top(order_of(r), SCREEN_N) == add[t]["shared_screen_DB"], f"(b) shared_screen_DB: fold {fold}"
        print(f"fold {fold}: (b) D20/D40, shared_D20/40, screen_DB and shared_screen_DB of all tasks reproduced", flush=True)

        sets = {t: {f"{rule}{n}": top(order(combo, t), n) for rule, combo in RULES.items() for n in SIZES}
                for t in simple.TASKS}
        shared = {f"shared_{rule}{n}": top(order(combo), n) for rule, combo in RULES.items() for n in SIZES}
        shared_sets[fold] = shared

        def entries(named: dict, key: str) -> list:
            out = []
            for name, heads in named.items():
                out.append(["rule", name, heads])
                if any(name.removeprefix("shared_").startswith(r) and name.removeprefix("shared_")[len(r):].isdigit()
                       for r in WITH_RANDOM):
                    out += [["rule", f"random_{name}_{i}", h]
                            for i, h in enumerate(random_sets(heads, f"r1dc/{fold}/{key}/{name}"))]
            return out

        shared_entries = entries(shared, "shared")
        heads = {"simple": {t: {"sets": entries(sets[t], t) + shared_entries} for t in simple.TASKS}}
        n_expected = 2 * len(RULES) * len(SIZES) + 2 * N_RANDOM * len(WITH_RANDOM) * len(SIZES)
        assert all(len(v["sets"]) == n_expected for v in heads["simple"].values())
        d = OUT / f"fold{fold}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "heads.json").write_text(json.dumps(heads))
        np.savez_compressed(d / "r1dc_features.npz", **{f"{t}/{c}": score[t][c] for t in simple.TASKS for c in ("D1", "C")})

        # Heads in common with the other rules of the same scope and size; median layers; D1 vs D.
        common = {"per task": {}, "shared": {}}
        for n in SIZES:
            for rule in RULES:
                name = f"{rule}{n}"
                per = {}
                for label, base in list(OTHERS.items()) + [(r, r) for r in RULES if r != rule]:
                    got = [len(as_set(sets[t][name]) & as_set(sets[t][f"{base}{n}"] if base in RULES else add[t][f"{base}{n}"]))
                           for t in simple.TASKS]
                    per[label] = round(float(np.mean(got)), 1)
                per["layer_median"] = float(np.median([np.median([l for l, _ in sets[t][name]]) for t in simple.TASKS]))
                common["per task"][name] = per
                mine = as_set(shared[f"shared_{name}"])
                sh = {}
                for label, base in OTHERS.items():
                    ref = (size20 if (n == 20 and base == "selected") else add[simple.TASKS[0]]).get(f"shared_{base}{n}")
                    if ref is not None:
                        sh[label] = len(mine & as_set(ref))
                sh.update({r: len(mine & as_set(shared[f"shared_{r}{n}"])) for r in RULES if r != rule})
                sh["layer_median"] = float(np.median([l for l, _ in mine]))
                common["shared"][f"shared_{name}"] = sh
        info["folds"][f"fold{fold}"] = dict(
            common=common,
            spearman_D1_vs_D={t: round(spearman(score[t]["D1"], score[t]["D"]), 3) for t in simple.TASKS},
            heads_D1_positive={t: int((score[t]["D1"] > 0).sum()) for t in simple.TASKS},
            heads_D_positive={t: int((score[t]["D"] > 0).sum()) for t in simple.TASKS},
            C_mean={t: round(float(score[t]["C"].mean()), 3) for t in simple.TASKS})
        print(f"fold {fold}: heads in common (per task: mean over tasks)", flush=True)
        for scope, rows in common.items():
            for name, cmp in rows.items():
                print(f"  {scope:8s} {name:16s} " + ", ".join(f"{k} {v}" for k, v in cmp.items()), flush=True)
        v = list(info["folds"][f"fold{fold}"]["spearman_D1_vs_D"].values())
        print(f"  Spearman D1 vs D over 1024 heads, per task: median {np.median(v):.2f} ({min(v):.2f} to {max(v):.2f})",
              flush=True)
    info["fold_to_fold"] = {name: len(as_set(shared_sets[1][name]) & as_set(shared_sets[2][name])) for name in shared_sets[1]}
    info["sets_shared"] = {f"fold{f}": s for f, s in shared_sets.items()}
    print("shared, fold 1 vs fold 2, heads in common: " + ", ".join(f"{k} {v}" for k, v in info["fold_to_fold"].items()),
          flush=True)
    (OUT / "r1dc_sets.json").write_text(json.dumps(info, indent=1))
    print("written:", OUT, flush=True)


if __name__ == "__main__":
    main()
