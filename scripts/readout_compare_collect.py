"""Readout comparison (results/readout_compare), step 1 (GPU): every head's output before W_O at the last
token, per prompt, for the task prompts and the three baselines. Half A (fold 1's choosing half) only.

- **Task prompts.** Per task and Yang et al. template (inst0-inst4): the prompts of
  ``data/readings/heldout/A`` (the first <=100 items of half A answered correctly, flexible score),
  rebuilt from the saved outputs and run as ``scripts/heldout_readings.py`` runs them (batches of 20,
  left padding masked). Each prompt's J-head and Logit-head top 10 must equal the stored readings.
- **Format control.** Per task, ``min(100, |A|)`` items of half A drawn at random (seed: task), the same
  items for both forms, with no instruction: ``" Q: {x}\\nA:"`` (the ending of the four question-answer
  templates) and ``" {x}" + ending`` (the cloze template's text after ``{input}``: `` is`` for most
  tasks, `` is the`` for country-currency, `` is located is`` for landmark- and park-country).
- **WikiText.** The 1,000 WikiText-103 passages of ``data/readings/neutral/wikitext.json`` (the TF-IDF
  lists' background), each cut at a sentence end instead of mid-sentence: the source paragraph is
  found again (same seed-0 sample of lines as ``scripts/e3/neutral_readings.py``) and cut after the first
  sentence end (`` .``, `` ?``, `` !``) at or after the stored cut, else after the last one before it.
  Paragraphs with no sentence end (list items, credits) are replaced, in order, by the next lines of
  the same sample that have one, cut after their first sentence end.

Writes ``data/readings/readout_compare/``: ``task/<task>/<inst>.pt``, ``format/<task>.pt``,
``wikitext.pt`` (``z`` [n, 32, 4096] bfloat16 plus items or texts).

    .venv/bin/python scripts/readout_compare_collect.py --gpu 0
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lth import DATA, RESULTS, gpu, simple  # noqa: E402
from lth.store import load, load_outputs, outputs_path  # noqa: E402

HALF = "A"
OUT = DATA / "readings" / "readout_compare"
N_FORMAT, N_WIKI, SEED = 100, 1000, 0
QA_END = " Q: {input}\nA:"
SENTENCE_END = re.compile(r" [.?!](?= |$)")


def template_forms() -> dict[str, dict[str, str]]:
    """task -> {"cloze": ending after {input}, "qa": ending}; checks that inst0 is the cloze template and
    inst1-inst4 end in `` Q: {input}\\nA:`` for every task."""
    d = simple.instruction_dict()
    forms = {}
    for t in simple.TASKS:
        cloze = d[t]["0"]
        assert cloze.count("{input}") == 1 and "Q:" not in cloze, (t, cloze)
        for i in range(1, 5):
            assert d[t][str(i)].endswith(QA_END) and d[t][str(i)].count("{input}") == 1, (t, i)
        forms[t] = {"cloze": cloze.split("{input}")[1], "qa": QA_END.split("{input}")[1]}
    return forms


def format_prompts(task: str, ending: dict[str, str]) -> tuple[list[int], dict[str, list[str]]]:
    half = json.loads((RESULTS / "heldout" / "split.json").read_text())[task][HALF]
    rng = np.random.default_rng([SEED, simple.TASKS.index(task)])
    items = [int(i) for i in rng.choice(half, size=min(N_FORMAT, len(half)), replace=False)]
    data = simple.dataset(task)
    return items, {"cloze": [" " + data[i]["input"] + ending["cloze"] for i in items],
                   "qa": [" Q: " + data[i]["input"] + ending["qa"] for i in items]}


def wikitext_passages() -> list[dict]:
    import datasets

    stored = json.loads((DATA / "readings" / "neutral" / "wikitext.json").read_text())
    lines = [t.strip() for t in datasets.load_dataset("Salesforce/wikitext", "wikitext-103-v1", split="train")["text"]]
    lines = [t for t in lines if t and not t.startswith("=")]
    sample = random.Random(SEED).sample(lines, 5 * N_WIKI)  # the draw neutral_readings.py makes first
    out, j = [], 0
    for k, s in enumerate(stored):
        while not sample[j].startswith(s["text"]):
            j += 1
        ends = [m.end() for m in SENTENCE_END.finditer(sample[j])]
        after = [e for e in ends if e >= len(s["text"])]
        if after or ends:
            cut = after[0] if after else ends[-1]
            out.append(dict(text=sample[j][:cut], source="stored", stored_index=k, sample_index=j))
        else:
            out.append(None)
        j += 1
    spare = (i for i in range(j, len(sample)) if SENTENCE_END.search(sample[i]))
    for k, row in enumerate(out):
        if row is None:
            i = next(spare)
            out[k] = dict(text=sample[i][:SENTENCE_END.search(sample[i]).end()], source="replacement",
                          stored_index=k, sample_index=i)
    assert len(out) == N_WIKI and all(r["text"].endswith((" .", " ?", " !")) for r in out)
    return out


def run(lm, ids: list[list[int]], stored_top=None):
    """``z`` at the last token of each prompt [n, 32, 4096] (bfloat16, CPU), in batches of 20."""
    import torch

    parts = []
    for b in range(0, len(ids), simple.BATCH):
        _, z = lm.next_tokens_batch(ids[b:b + simple.BATCH])
        if stored_top is not None:
            for r, row in enumerate(z):
                assert np.array_equal(lm.top_tokens(row).numpy(), stored_top[b + r]), f"prompt {b + r}"
        parts.append(z.cpu())
    return torch.cat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    gpu.pin(args.gpu)
    import torch

    from lth.model import LM

    forms = template_forms()
    lm = LM.load()
    tok = lm.tokenizer
    for task in simple.TASKS:
        (OUT / "task" / task).mkdir(parents=True, exist_ok=True)
        for wording in simple.WORDINGS["rule"]:
            path = OUT / "task" / task / f"{wording}.pt"
            if path.exists():
                continue
            start = time.time()
            d = load(DATA / "readings" / "heldout" / HALF / "simple" / task, wording)
            items = [int(i) for i in d["id_items"]]
            prompts = {int(r["item"]): r["prompt"] for r in load_outputs(outputs_path("simple", task, wording))}
            z = run(lm, simple.token_ids(tok, [prompts[i] for i in items]), stored_top=d["top"])
            torch.save({"items": items, "z": z}, path)
            print(f"{task} {wording}: {len(items)} prompts, readings identical ({time.time() - start:.0f} s)", flush=True)
        path = OUT / "format" / f"{task}.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            items, texts = format_prompts(task, forms[task])
            torch.save({"items": items, "texts": texts, "endings": forms[task],
                        "z": {f: run(lm, simple.token_ids(tok, texts[f])) for f in texts}}, path)
            print(f"{task} format control: {len(items)} items, e.g. {texts['cloze'][0]!r} / {texts['qa'][0]!r}", flush=True)
    path = OUT / "wikitext.pt"
    if not path.exists():
        passages = wikitext_passages()
        ids = simple.token_ids(tok, [p["text"] for p in passages])
        for p, i in zip(passages, ids):
            p["n_tokens"] = len(i)
        torch.save({"passages": passages, "z": run(lm, ids)}, path)
        n = np.array([p["n_tokens"] for p in passages])
        print(f"wikitext: {len(passages)} passages ({sum(p['source'] == 'replacement' for p in passages)} replaced), "
              f"tokens 5/50/95%: {np.percentile(n, [5, 50, 95])}", flush=True)


if __name__ == "__main__":
    main()
