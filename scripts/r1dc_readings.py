"""D on R1 with context attention (results/rebuild/r1dc), step 1 (GPU): every head's J-head decoding of the
task mean (R1 of ``scripts/readout_compare.py``) on each half's identification pool.

Per half, task and Yang et al. template used by the pool (``scripts/rebuild_sets.pool``: templates with at least
10 correctly answered prompts on the half, the first ``300 // n_used`` of each in item order): ``z`` at the last
token of each pool prompt, run as ``scripts/readout_compare_collect.py`` runs them (prompts rebuilt from the saved
outputs, batches of 20 per template, left padding masked), averaged over the template's pool prompts in float64.
The mean is decoded as R1 is: s(v) = q_v^T J_{l,h} mu, q_v the unembedding row times the final-norm gain (fp32,
TF32 off), standardized per head over the vocabulary; the top 10 per head is kept.

Checks, all must pass:
(a) every pool prompt's J-head and Logit-head top 10 equals the stored readings (``data/readings/heldout/<half>``);
(b) half A: every pool prompt in a batch of 20 that ``readout_compare_collect.py`` ran alike (the same 20
    prompts) has the same ``z``, bit for bit, as the row it stored;
(c) half A: the means over all prompts of ``data/readings/readout_compare/task`` (<=100 per template), decoded
    here, give ``results/readout_compare/tokens.parquet``'s R1 top 20 for at least 99.5% of the (task, template,
    head) rows, in order (readout_compare decodes 15 vectors per matrix product, here one at a time, so fp32
    near-ties may swap); the share is printed.

Writes ``data/readings/rebuild/r1_<half>/<task>.npz``: ``templates`` (indices into Yang et al.'s five),
``n_prompts`` per template, ``top`` [templates, 1024, 10] int32 (rank order), ``mean_z`` [templates, 32, 4096]
float32.

    .venv/bin/python scripts/r1dc_readings.py --gpu 0 --half A
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lth import DATA, RESULTS, gpu, simple  # noqa: E402
from lth.store import load, load_outputs, outputs_path  # noqa: E402

OUT = DATA / "readings" / "rebuild"
RC = DATA / "readings" / "readout_compare" / "task"
K, NL, NH = 10, 32, 32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--half", choices=("A", "B"), required=True)
    args = parser.parse_args()
    gpu.pin(args.gpu)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    from readout_compare_collect import run
    from rebuild_sets import pool
    from src.readout import all_heads_transported

    from lth.model import LM

    start = time.time()
    lm = LM.load()
    spec, dev, tok = lm.spec, lm.device, lm.tokenizer
    hf = lm.model.hf_model
    Q = hf.lm_head.weight.float() * hf.model.norm.weight.float()[None, :]

    def standardize(s):
        return (s - s.mean(-1, keepdim=True)) / s.std(-1, correction=0, keepdim=True)

    def decode(mean: torch.Tensor, k: int) -> np.ndarray:
        """mean [NL, d_source] float64 on the device -> top-k ids [NL * NH, k], as readout_compare.py's R1."""
        out = []
        for l in range(NL):
            moved = all_heads_transported(lm.jz[l], mean[l], spec, arm="jhead")
            out.append(standardize(moved @ Q.T).topk(k, dim=-1).indices.cpu().numpy())
        return np.concatenate(out).astype(np.int32)

    if args.half == "A":  # (c) the decoding is R1's
        import pandas as pd

        ref = pd.read_parquet(RESULTS / "readout_compare" / "tokens.parquet",
                              columns=["task", "template", "layer", "head", "readout", "rank", "token_id"])
        ref = ref[(ref.readout == "R1") & (ref.template != "mean")]
        same = []
        for t in simple.TASKS:
            for w in simple.WORDINGS["rule"]:
                z = torch.load(RC / t / f"{w}.pt")["z"].to(dev).double().mean(0)
                mine = decode(z, 20)
                r = ref[(ref.task == t) & (ref.template == w)].sort_values(["layer", "head", "rank"])
                stored = np.full((NL * NH, 20), -1, dtype=np.int32)
                stored[r.layer.to_numpy().astype(int) * NH + r["head"].to_numpy().astype(int),
                       r["rank"].to_numpy().astype(int) - 1] = r.token_id.to_numpy()
                same.append((mine == stored).all(-1))
        same = np.concatenate(same)
        assert same.mean() >= 0.995, f"(c) R1 top 20 reproduced for only {same.mean():.4f} of the rows"
        print(f"(c) R1 top 20 of readout_compare reproduced in order for {same.mean():.4%} of {len(same):,} "
              f"(task, template, head) rows ({time.time() - start:.0f} s)", flush=True)

    out = OUT / f"r1_{args.half}"
    out.mkdir(parents=True, exist_ok=True)
    for t in simple.TASKS:
        t0 = time.time()
        keys, _, used = pool(args.half, t)
        root = DATA / "readings" / "heldout" / args.half / "simple" / t
        templates, n_prompts, tops, means = [], [], [], []
        for j, w in enumerate(simple.WORDINGS["rule"]):
            items = [i for jj, i in keys if jj == j]
            if not items:
                continue
            d = load(root, w)
            assert [int(i) for i in d["id_items"][:len(items)]] == items, (t, w)
            prompts = {int(r["item"]): r["prompt"] for r in load_outputs(outputs_path("simple", t, w))}
            z = run(lm, simple.token_ids(tok, [prompts[i] for i in items]), stored_top=d["top"][:len(items)])  # (a)
            if args.half == "A":  # (b)
                stored = torch.load(RC / t / f"{w}.pt")
                full = simple.BATCH * (len(items) // simple.BATCH)
                assert stored["items"][:len(items)] == items and torch.equal(z[:full], stored["z"][:full]), \
                    f"(b) z differs from readout_compare: {t} {w}"
            mean = z.to(dev).double().mean(0)
            templates.append(j)
            n_prompts.append(len(items))
            tops.append(decode(mean, K))
            means.append(mean.float().cpu().numpy())
        assert dict(zip([simple.WORDINGS["rule"][j] for j in templates], n_prompts)) == used, t
        np.savez_compressed(out / f"{t}.npz", templates=np.array(templates), n_prompts=np.array(n_prompts),
                            top=np.stack(tops), mean_z=np.stack(means))
        print(f"{args.half} {t}: templates {templates}, prompts {n_prompts}; (a){' (b)' if args.half == 'A' else ''} "
              f"pass ({time.time() - t0:.0f} s)", flush=True)
    print(f"done ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
