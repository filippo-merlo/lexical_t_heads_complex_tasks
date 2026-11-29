"""Readout comparison (results/readout_compare), step 3 (no GPU): the tables of report.md and browser.html,
from ``tokens.parquet`` and ``heads.parquet`` (``scripts/readout_compare.py``). All comparisons use each
task's template mean (the five templates' standardized scores averaged); per-template rows stay in the
parquet files.

- Overlap: Jaccard of two readouts' top-20 sets, mean over heads, by task and by layer.
- Complete change: share of heads whose top 20 has Jaccard < 0.1 with R0's.
- Reliable: split-half cosine >= 0.5 and SNR >= 2 (``heads.parquet``), with the distributions.
- Task words: share of heads that are reliable and whose above-null top 20 (R0: top 20) holds a token
  that is a word of the task's fold-1 TF-IDF list, one of Yang et al.'s term ids, or a word of an answer
  of a half-A item. Words as in ``scripts/e13_lists.py`` (decoded, trimmed, lower-cased, ``is_word``);
  Yang terms as their code expands them to token ids (``lth.terms.expand_to_token_ids``).
- Examples, 10 heads per task: the 5 reliable under R2 with the largest R0-to-R2 change (1 - Jaccard;
  ties to the higher R2 SNR), then the 5 other heads with the highest R2 SNR.
- Browser: the heads view (every head's top 20 under each readout) and a plots view of the same measures,
  per task or pooled, by layer, with cumulative distributions (``plot_data``).

    .venv/bin/python scripts/readout_compare_report.py
"""

from __future__ import annotations

import base64
import gzip
import json
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lth import RESULTS, ROOT, simple, terms  # noqa: E402

OUT = RESULTS / "readout_compare"
RO = ("R0", "R1", "R2", "R3", "R4", "R5")
ONCE = ("A-W", "F-W")
NL, NH, K = 32, 32, 20
H = NL * NH
BINS = [(a, a + 3) for a in range(0, NL, 4)]
ABBR = dict(zip(simple.TASKS, ("ant", "syn", "sg-pl", "pr-pa", "cap", "cur", "land", "park", "prod", "next",
                               "prev", "fr", "de", "es")))
DESCRIBE = {
    "R0": "single runs: share of prompts with the token in the top 10",
    "R1": "task mean",
    "R2": "task mean − mean of the other 13 tasks",
    "R3": "task mean − related task's mean",
    "R4": "task mean − WikiText mean",
    "R5": "task mean − format-control mean",
    "A-W": "mean of the 14 task means − WikiText mean",
    "F-W": "mean of the 14 format-control means − WikiText mean",
}
SOURCES = ("tfidf", "yang", "answer")
SOURCE_NAME = {"tfidf": "TF-IDF list word", "yang": "Yang et al. term", "answer": "half-A answer word"}
FINDINGS = [  # written after reading the tables (at most 10 lines)
    "Averaging over prompts (R1) keeps about two-thirds of the old method's top 20; subtracting any baseline (R2–R5) "
    "replaces the top 20 of most heads entirely, in every task and layer.",
    "The four contrasts also disagree with one another: what a head seems to decode under a contrast depends mainly on "
    "the baseline. Subtracting WikiText changes the least, the related task and the format control the most.",
    "The old method's top tokens are crowded with punctuation, line breaks and ellipses that most heads share; averaging "
    "and the contrasts remove nearly all of them, except a line-break token under the WikiText contrast.",
    "At the given thresholds nearly every head is reliable under every readout (fewest for R0 and in layers 16–27), so "
    "they barely separate heads. The z-space signal-to-noise is highest in the first layers, where the decoded tokens "
    "are mostly symbols and word pieces: it measures how much a head's output differs between tasks, not whether its "
    "decoding is readable.",
    "The null removes few tokens: nearly all top-20 tokens are above it, slightly fewer in early layers and under R2 and R3.",
    "Heads with a TF-IDF word or a Yang term in their top 20 sit mostly in layers 12–23, and their share hardly changes "
    "with the readout. Answer words appear in more heads under the task mean than under R0 on every task, and most often "
    "under R2 (11 of 14 tasks).",
    "Subtracting the related task removes what the pair shares: next- and prev-item lose most of their answer words (both "
    "answer with the same kinds of items), and synonym loses most of its TF-IDF words, which it shares with antonym.",
    "Two caveats on the word measures: the TF-IDF lists were built from single-run readings of these same prompts, which "
    "favours R0 and R1; and on tasks with many common-word answers (word relations, translations) almost any English "
    "word is the answer of some item.",
    "Chosen by largest change, the example heads are mostly early-layer heads with symbol-like tokens under every "
    "readout; chosen by R2 signal-to-noise, they include heads whose readable tokens persist across readouts (L16H25, "
    "'cities', on country-capital) and layer-0 heads whose output is constant on the task's prompts (infinite SNR).",
]


def arrays(df: pd.DataFrame, readouts, tasks) -> dict[str, np.ndarray]:
    """Template-mean rows -> ids, scores and flags [readout, task, head, K] (-1 / NaN for empty slots)."""
    shape = (len(readouts), len(tasks), H, K)
    out = {"ids": np.full(shape, -1, np.int64), "score": np.full(shape, np.nan, np.float32),
           "above": np.zeros(shape, bool), "ubiq": np.zeros(shape, bool)}
    r = df["readout"].astype(str).map({x: i for i, x in enumerate(readouts)}).to_numpy(int)
    t = df["task"].astype(str).map({x: i for i, x in enumerate(tasks)}).to_numpy(int)
    gh = df["layer"].to_numpy().astype(int) * NH + df["head"].to_numpy().astype(int)
    k = df["rank"].to_numpy().astype(int) - 1
    out["ids"][r, t, gh, k] = df["token_id"].to_numpy()
    out["score"][r, t, gh, k] = df["score"].to_numpy()
    out["above"][r, t, gh, k] = df["above_null"].fillna(True).to_numpy(bool)  # R0: no null
    out["ubiq"][r, t, gh, k] = df["ubiquitous"].to_numpy()
    return out


def jaccard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = ((a[..., :, None] == b[..., None, :]) & (a[..., :, None] >= 0)).sum((-1, -2))
    size = (a >= 0).sum(-1) + (b >= 0).sum(-1)
    return inter / (size - inter)


def by_layer(x: np.ndarray) -> np.ndarray:
    """[..., H] -> mean per layer [..., NL]."""
    return x.reshape(*x.shape[:-1], NL, NH).mean(-1)


def by_bin(x: np.ndarray) -> np.ndarray:
    """[..., H] -> mean per bin of four layers [..., len(BINS)]."""
    return x.reshape(*x.shape[:-1], len(BINS), 4 * NH).mean(-1)


def md_table(header: list[str], rows: list[list]) -> str:
    def cell(v):
        return f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "--:" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def show(token: str) -> str:
    """A token as text in a markdown table: spaces as ␣, newlines, tabs and other whitespace escaped."""
    def ch(c):
        if c == " ":
            return "␣"
        if c in "\n\t":
            return {"\n": "\\n", "\t": "\\t"}[c]
        if c.isspace() or not c.isprintable():
            return f"\\u{ord(c):04x}"
        return {"\\": "\\\\", "|": "\\|", "`": "'"}.get(c, c)
    return "".join(ch(c) for c in token)


def match_sets(tok, tmap, words):
    """task -> {source: boolean mask over the vocabulary}."""
    index = {w: i for i, w in enumerate(words)}
    lists = json.loads((RESULTS / "rebuild" / "additions" / "fold1" / "word_lists.json").read_text())
    assert lists["fold"] == 1 and lists["choosing_half"] == "A" and "TF-IDF" in lists["rule"]
    split = json.loads((RESULTS / "heldout" / "split.json").read_text())
    yang = terms.simple_term_lists()
    out = {}
    for t in simple.TASKS:
        tf = np.isin(tmap, [index[w] for w in lists["tasks"][t]["words"]])
        ya = np.zeros(len(tmap), bool)
        ya[terms.expand_to_token_ids(tok, yang[t])] = True
        data = simple.dataset(t)
        answer_words = {p.strip(string.punctuation).lower() for i in split[t]["A"] for p in data[i]["output"].split()}
        an = np.isin(tmap, [index[w] for w in answer_words if w in index])
        out[t] = {"tfidf": tf & (tmap >= 0), "yang": ya, "answer": an & (tmap >= 0)}
    return out


def plot_data(T, A, J, st, rel, match) -> dict:
    """Summaries for the browser's plots: per task and for all tasks pooled ("all"), by layer, plus
    cumulative distributions over heads and per-task tables (template mean throughout)."""
    filled = A["ids"] >= 0
    above_share = (A["above"] & filled).sum(-1) / filled.sum(-1).clip(1)  # [RO, task, H]
    jac = st["jaccard_split"]
    shared = np.where(np.isnan(jac), np.nan, np.clip(np.rint(40 * jac / (1 + jac)), 0, K))  # tokens in both halves' top 20
    hits = {s: rel & (match[s] & A["above"]).any(-1) for s in SOURCES}
    grids = {"snr": np.geomspace(0.25, 256, 61), "cos": np.linspace(0, 1, 101), "shared": np.arange(K + 1)}

    def r3(x):
        return np.round(np.asarray(x, dtype=float), 3).tolist()

    def per_layer(x, tis, how=np.mean):  # x [task, H] -> [NL]
        return r3(how(x[tis].reshape(len(tis), NL, NH), axis=(0, 2)))

    def cdf(v, grid):  # share of heads with value <= each grid point (NaN dropped)
        v = np.sort(v[~np.isnan(v)].ravel())
        return r3(np.searchsorted(v, grid, side="right") / max(len(v), 1))

    out = {}
    for key in ["all"] + list(T):
        tis = list(range(len(T))) if key == "all" else [T.index(key)]
        matrix = np.eye(len(RO))
        for (a, b), j in J.items():
            matrix[a, b] = matrix[b, a] = j[tis].mean()
        out[key] = dict(
            matrix=r3(matrix),
            overlap_r0=[per_layer(J[0, b], tis) for b in range(1, len(RO))],
            change_r0=[per_layer((J[0, b] < 0.1).astype(float), tis) for b in range(1, len(RO))],
            reliable=[per_layer(rel[i].astype(float), tis) for i in range(len(RO))],
            snr_median=[per_layer(st["snr"][i], tis, np.nanmedian) for i in range(len(RO))],
            above_null=[per_layer(above_share[i], tis) for i in range(1, len(RO))],
            words={s: [per_layer(hits[s][i].astype(float), tis) for i in range(len(RO))] for s in SOURCES},
            cdf_snr=[cdf(st["snr"][i, tis], grids["snr"]) for i in range(len(RO))],
            cdf_cos=[cdf(st["cos_split"][i, tis], grids["cos"]) for i in range(len(RO))],
            cdf_shared=[cdf(shared[i, tis], grids["shared"]) for i in range(len(RO))])
    by_task = dict(
        overlap_r0=[[round(float(J[0, b][ti].mean()), 3) for b in range(1, len(RO))] for ti in range(len(T))],
        words={s: [[round(float(hits[s][i, ti].mean()), 3) for i in range(len(RO))] for ti in range(len(T))] for s in SOURCES})
    return dict(by_key=out, by_task=by_task, grids={k: r3(v) for k, v in grids.items()},
                sources=list(SOURCES), source_names=SOURCE_NAME, abbr=[ABBR[t] for t in T])


def main() -> None:
    from e13_lists import token_words

    from lth.evaluation import tokenizer

    tok = tokenizer()
    tmap, words = token_words(tok)
    config = json.loads((OUT / "config.json").read_text())
    tokens = pd.read_parquet(OUT / "tokens.parquet")
    tm = tokens[tokens["template"].astype(str) == "mean"]
    T = list(simple.TASKS)
    A = arrays(tm[tm["task"].astype(str) != "all"], RO, T)
    O = arrays(tm[tm["task"].astype(str) == "all"], ONCE, ["all"])
    heads = pd.read_parquet(OUT / "heads.parquet")
    hm = heads[heads["template"].astype(str) == "mean"]
    st = {c: np.zeros((len(RO), len(T), H)) for c in ("cos_split", "jaccard_split", "snr", "reliable")}
    r = hm["readout"].astype(str).map({x: i for i, x in enumerate(RO)}).to_numpy(int)
    t = hm["task"].astype(str).map({x: i for i, x in enumerate(T)}).to_numpy(int)
    gh = hm["layer"].to_numpy().astype(int) * NH + hm["head"].to_numpy().astype(int)
    for c in st:
        st[c][r, t, gh] = hm[c].to_numpy()
    rel = st["reliable"].astype(bool)
    bins = [f"L{a}–{b}" for a, b in BINS]
    sec = []

    # ---- 1. overlap between readouts ----
    pairs = [(a, b) for a in range(len(RO)) for b in range(a + 1, len(RO))]
    J = {(a, b): jaccard(A["ids"][a], A["ids"][b]) for a, b in pairs}  # [task, H]
    rows_t = [[f"{RO[a]}–{RO[b]}"] + list(J[a, b].mean(-1)) + [J[a, b].mean()] for a, b in pairs]
    rows_l = [[f"{RO[a]}–{RO[b]}"] + list(by_bin(J[a, b].mean(0))) for a, b in pairs]
    pd.DataFrame([[f"{RO[a]}-{RO[b]}", ti, l, float(by_layer(J[a, b])[ti, l])] for a, b in pairs for ti in range(len(T))
                  for l in range(NL)], columns=["pair", "task", "layer", "jaccard"]).assign(
        task=lambda d: d["task"].map(dict(enumerate(T)))).to_csv(OUT / "overlap_by_task_layer.csv", index=False)
    sec.append("## 1. Overlap between readouts\n\nJaccard overlap of the two readouts' top-20 sets, mean over the "
               "1,024 heads. By task:\n\n" + md_table(["pair"] + [ABBR[x] for x in T] + ["all"], rows_t)
               + "\n\nBy layer (mean over tasks; every layer and task in `overlap_by_task_layer.csv`):\n\n"
               + md_table(["pair"] + bins, rows_l))

    # ---- 2. complete change from R0 ----
    rows_t, rows_l = [], []
    for b in range(1, len(RO)):
        ch = J[0, b] < 0.1
        rows_t.append([RO[b]] + list(ch.mean(-1)) + [ch.mean()])
        rows_l.append([RO[b]] + list(by_bin(ch.mean(0))))
    sec.append("## 2. Heads whose top 20 changes completely from R0\n\nShare of heads with Jaccard < 0.1 between "
               "R0's top 20 and the readout's. By task:\n\n" + md_table(["readout"] + [ABBR[x] for x in T] + ["all"], rows_t)
               + "\n\nBy layer:\n\n" + md_table(["readout"] + bins, rows_l))

    # ---- 3. reliable signal ----
    rows = [[x] + list(by_bin(rel[i].mean(0))) + [rel[i].mean()] for i, x in enumerate(RO)]
    q = (0.05, 0.25, 0.5, 0.75, 0.95)
    drows = []
    for i, x in enumerate(RO):
        for c, name in (("cos_split", "cosine"), ("jaccard_split", "Jaccard"), ("snr", "SNR")):
            v = st[c][i].ravel()
            drows.append([x, name] + list(np.nanquantile(v, q)))
        drows.append([x, "share cos ≥ 0.5 / SNR ≥ 2", f"{(st['cos_split'][i] >= 0.5).mean():.2f} / {(st['snr'][i] >= 2).mean():.2f}",
                      "", "", "", ""])
    hist = []
    for i, x in enumerate(RO):
        for c, edges in (("cos_split", np.linspace(-1, 1, 41)), ("jaccard_split", np.linspace(0, 1, 21)),
                         ("snr", np.concatenate([np.linspace(0, 10, 41), [20, 50, np.inf]]))):
            v = st[c][i].ravel()
            counts, _ = np.histogram(np.clip(v[~np.isnan(v)], edges[0], None), bins=edges)
            hist += [[x, c, lo, hi, n] for lo, hi, n in zip(edges[:-1], edges[1:], counts)]
    pd.DataFrame(hist, columns=["readout", "measure", "low", "high", "heads"]).to_csv(OUT / "reliability_hist.csv", index=False)
    sec.append("## 3. Reliable signal\n\nShare of heads with split-half cosine ≥ 0.5 and signal-to-noise ≥ 2, "
               "mean over tasks:\n\n" + md_table(["readout"] + bins + ["all"], rows)
               + "\n\nDistributions over all heads and tasks (quantiles; histograms in `reliability_hist.csv`). Cosine "
               "and Jaccard: between the two halves' readouts; R0's cosine and SNR are on share vectors, the others' "
               "cosine on score vectors and SNR in z space:\n\n"
               + md_table(["readout", "measure", "5%", "25%", "50%", "75%", "95%"], drows))

    # ---- 4. task words ----
    M = match_sets(tok, tmap, words)
    match = {s: np.stack([M[x][s][np.clip(A["ids"][:, ti], 0, None)] & (A["ids"][:, ti] >= 0) for ti, x in enumerate(T)], 1)
             for s in SOURCES}  # [RO, task, H, K]
    filled = A["ids"] >= 0
    null_rows = [[x] + list(by_bin((A["above"][i] & filled[i]).sum(-1) / filled[i].sum(-1).clip(1)).mean(0))
                 + [(A["above"][i] & filled[i]).sum() / filled[i].sum()] for i, x in enumerate(RO) if x != "R0"]
    sec4 = ["## 4. Task words in the top 20\n\nShare of the top-20 tokens that are above the null, mean over "
            "tasks:\n\n" + md_table(["readout"] + bins + ["all"], null_rows),
            "Share of heads that are reliable and whose above-null top 20 (R0: top 20) holds a token of the source; "
            "mean over tasks. The last column leaves ubiquitous tokens out."]
    csv4 = []
    for s in SOURCES:
        hit = rel & (match[s] & A["above"]).any(-1)
        hit_nu = rel & (match[s] & A["above"] & ~A["ubiq"]).any(-1)
        rows = [[x] + list(by_bin(hit[i].mean(0))) + [hit[i].mean(), hit_nu[i].mean()] for i, x in enumerate(RO)]
        sec4.append(f"**{SOURCE_NAME[s]}**\n\n" + md_table(["readout"] + bins + ["all", "no ubiq."], rows))
        csv4 += [[s, x, T[ti], l, float(by_layer(hit[i])[ti, l]), float(by_layer(hit_nu[i])[ti, l])]
                 for i, x in enumerate(RO) for ti in range(len(T)) for l in range(NL)]
    pd.DataFrame(csv4, columns=["source", "readout", "task", "layer", "share", "share_no_ubiquitous"]).to_csv(
        OUT / "task_words_by_task_layer.csv", index=False)
    sec.append("\n\n".join(sec4) + "\n\nEvery task and layer: `task_words_by_task_layer.csv`.")

    # ---- ubiquitous tokens ----
    name = {}

    def nm(i):
        if i not in name:
            name[i] = tok.decode([int(i)])
        return name[i]

    lines = ["## Ubiquitous tokens\n\nTokens in the top 20 of more than 10% of the heads (template mean), "
             "with the number of tasks where they are (of 14), most tasks first. They are flagged in "
             "`tokens.parquet` (`ubiquitous`), in the examples (*) and in the browser."]
    for i, x in enumerate(RO):
        per = {}
        for ti in range(len(T)):
            for tid in np.unique(A["ids"][i, ti][A["ubiq"][i, ti]]):
                per[int(tid)] = per.get(int(tid), 0) + 1
        ranked = sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append(f"- **{x}** ({len(ranked)}): " + ", ".join(f"`{show(nm(k))}` ({n})" for k, n in ranked))
    for i, x in enumerate(ONCE):
        u = np.unique(O["ids"][i, 0][O["ubiq"][i, 0]])
        lines.append(f"- **{x}** ({len(u)}): " + ", ".join(f"`{show(nm(k))}`" for k in u))
    sec.append("\n".join(lines))

    # ---- 5. examples ----
    i2 = RO.index("R2")
    change = 1 - J[0, i2]
    examples = {}
    for ti, x in enumerate(T):
        snr2 = st["snr"][i2, ti]
        cand = np.flatnonzero(rel[i2, ti])
        first = cand[np.lexsort((-snr2[cand], -change[ti, cand]))][:5]
        rest = np.setdiff1d(np.arange(H), first)
        second = rest[np.argsort(-snr2[rest], kind="stable")][:5]
        examples[x] = [(int(g), "change") for g in first] + [(int(g), "SNR") for g in second]
    lines = ["## 5. Example heads\n\nPer task: the 5 heads reliable under R2 with the largest change from R0 to R2 "
             "(1 − Jaccard), then the 5 other heads with the highest R2 signal-to-noise. Top 6 tokens of each "
             "readout (template mean); ~ below the null, * ubiquitous, ✗ before a readout that is not reliable. "
             "Top 20 in `browser.html`."]
    for ti, x in enumerate(T):
        rows = []
        for g, why in examples[x]:
            cells = []
            for i in range(len(RO)):
                toks = []
                for k in range(6):
                    tid = A["ids"][i, ti, g, k]
                    if tid < 0:
                        break
                    toks.append(f"`{show(nm(tid))}`" + ("" if A["above"][i, ti, g, k] else "~") + ("*" if A["ubiq"][i, ti, g, k] else ""))
                cells.append(("" if rel[i, ti, g] else "✗ ") + " ".join(toks))
            rows.append([f"L{g // NH}H{g % NH}", why, f"{st['snr'][i2, ti, g]:.1f}", f"{change[ti, g]:.2f}"] + cells)
        lines.append(f"### {x}\n\n" + md_table(["head", "chosen by", "R2 SNR", "R0→R2 change"] + list(RO), rows))
    sec.append("\n\n".join(lines))

    # ---- report ----
    prompts = config["prompts"]
    n_prompts = [n for t in prompts.values() for n in t.values()]
    fc = config["format_control"]
    endings = sorted({e["cloze"] for e in (v["endings"] for v in fc.values())})
    wk = config["wikitext"]
    readouts = "\n".join(f"- **{x}**: {DESCRIBE[x]}" for x in RO + ONCE)
    head = f"""# How a head's J-head decoding changes with the readout

Descriptive comparison of six readouts of every attention head's J-head decoding, for the 14 simple tasks.
No head selection, no patching.

## Setup

- Date {config['date']}; commit `{config['commit'][:7]}` (base of the run; scripts `scripts/readout_compare_collect.py`,
  `scripts/readout_compare.py`, `scripts/readout_compare_report.py`).
- Model {config['model']}, {config['dtype']}, padding masked. Head-JLens maps as stored: `{config['lens']}`.
  Scores s(v) = q_vᵀ J_(l,h) z, q_v the unembedding row times the final-norm gain, standardized per head over the
  vocabulary.
- Half A (fold 1's identification half) only. Head outputs before W_O at the last token on the first
  correctly answered prompts of half A, at most 100 per template ({min(n_prompts)}–{max(n_prompts)}; Yang et al.'s
  five templates: cloze + four question–answer). Per-prompt outputs: `{config['inputs']['task_outputs']}`.
- Template form: templates 1–4 end in " Q: {{x}}\\nA:" for every task. Template 0 is the cloze form for every task,
  but the text after {{x}} differs: {', '.join(repr(e) for e in endings)}.
- Baselines use the task mean's template: R2 the other 13 tasks' means of the same template (each task weighted
  equally), R3 the related task's (App. B control pairs), R5 the format control of the same form.
- WikiText: the 1,000 WikiText-103 passages behind the TF-IDF lists (`{config['inputs']['wikitext_source']}`),
  each cut after the first sentence end at or after its stored cut (those passages were cut mid-sentence, at a
  token length drawn from the prompts'); {wk['replaced']} paragraphs with no sentence end were replaced by the next
  lines of the same sample. Length {wk['tokens_pctl_5_50_95'][0]:.0f}/{wk['tokens_pctl_5_50_95'][1]:.0f}/{wk['tokens_pctl_5_50_95'][2]:.0f} tokens (5/50/95%).
- Format control: per task, {min(v['n'] for v in fc.values())}–{max(v['n'] for v in fc.values())} random half-A items
  (all items of half A where it has fewer than 100), the same for both forms, as " Q: x\\nA:" and " x" + the task's cloze ending.
- Template mean: the five templates' standardized scores averaged (R0: shares). Every table below uses it;
  per-template rows are in `tokens.parquet` and `heads.parquet`. A contrast that is exactly zero for a head
  and template (a layer-0 head reading only the last token, on prompt sets that end in the same token; 17 cases)
  has no decoding, and the template mean averages the other templates.
- Split-half: each template's prompts in two random halves (seed {config['seed']}), every baseline split likewise.
  Cosine between the halves' score vectors (R0: share vectors); signal-to-noise = ‖contrast‖ / ‖task mean of
  half 1 − task mean of half 2‖ in z space (R0: share vectors), root-sum-square over templates for the template
  mean. Reliable: cosine ≥ {config['reliable']['min_cos']} and SNR ≥ {config['reliable']['min_snr']:.0f}.
- Null: per head, {config['null']['draws'] * config['null']['mean_of']} Gaussian z vectors at the norm of its R2
  contrast, decoded the same way; a token is above the null when its score exceeds the per-token 95th percentile of
  single draws (one template) or of means of n draws (template mean over n templates). R0 has no null.
- Ubiquitous: in the top 20 of more than 10% of the 1,024 heads, per readout, task and template.

Readouts:

{readouts}

A-W and F-W are computed once, not per task; their top 20 per head are in `tokens.parquet` (task `all`)
and in the browser.
"""
    findings = "## Findings\n\n" + ("\n".join(f"- {f}" for f in FINDINGS) if FINDINGS else "(to be written)")
    (OUT / "report.md").write_text(head + "\n" + "\n\n".join(sec) + "\n\n" + findings + "\n")

    # ---- browser ----
    flags = (~A["above"]).astype(np.int64) * 1 + A["ubiq"] * 2 + match["tfidf"] * 4 + match["yang"] * 8 + match["answer"] * 16
    flags[0] &= ~1  # R0 has no null
    used = np.unique(np.concatenate([A["ids"][A["ids"] >= 0], O["ids"][O["ids"] >= 0]]))
    pos = {int(i): k for k, i in enumerate(used)}
    enc = np.vectorize(lambda i: pos[int(i)] if i >= 0 else -1, otypes=[np.int64])
    scale = np.where(np.arange(len(RO)) == 0, 1000, 100)[:, None, None, None]
    data = dict(
        tasks=T, readouts=list(RO), describe=DESCRIBE, once=list(ONCE), tokens=[tok.decode([int(i)]) for i in used],
        nl=NL, nh=NH, k=K,
        ids={x: enc(A["ids"][:, ti]).ravel().tolist() for ti, x in enumerate(T)},
        score={x: np.nan_to_num(np.round(A["score"][:, ti] * scale[:, 0]), nan=0).astype(np.int64).ravel().tolist()
               for ti, x in enumerate(T)},
        flags={x: flags[:, ti].astype(np.int64).ravel().tolist() for ti, x in enumerate(T)},
        stats={x: {c: np.round(np.nan_to_num(st[c][:, ti] * (1 if c == "reliable" else 100), nan=-99999, posinf=99900)).astype(np.int64).ravel().tolist()
                   for c in st} for ti, x in enumerate(T)},
        once_ids=enc(O["ids"][:, 0]).ravel().tolist(),
        once_score=np.nan_to_num(np.round(O["score"][:, 0] * 100), nan=0).astype(np.int64).ravel().tolist(),
        once_flags=((~O["above"][:, 0]).astype(np.int64) + O["ubiq"][:, 0] * 2).ravel().tolist(),
        examples={x: [[g, why] for g, why in examples[x]] for x in T},
        reliable=config["reliable"], date=config["date"], commit=config["commit"][:7],
        plots=plot_data(T, A, J, st, rel, match))
    blob = base64.b64encode(gzip.compress(json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode(), 9)).decode()
    page = (Path(__file__).resolve().parent / "readout_compare_browser.html").read_text()
    (OUT / "browser.html").write_text(page.replace("__DATA__", blob))
    print(f"report.md and browser.html written ({len(blob) / 1e6:.1f} MB of data in the page)")


if __name__ == "__main__":
    main()
