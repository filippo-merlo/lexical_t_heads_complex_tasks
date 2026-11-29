"""Readout comparison (results/readout_compare), step 2 (GPU): every head's J-head decoding under six
readouts, per task and template, with split-half reliability, a Gaussian null and ubiquitous tokens.
Descriptive only: no selection, no patching. Inputs from ``scripts/readout_compare_collect.py`` (half A).

Readouts of head (l, h), task t, template i (template 0 is the cloze form, 1-4 question-answer):
- R0: the old method, from the stored single-run top 10 (``data/readings/heldout/A``): a token's score is
  the share of the template's prompts whose top 10 holds it; ties to the lower mean rank, then token id.
- R1: the task mean mu_ti; R2: mu_ti - mean of the other 13 tasks' mu_t'i (each task weighted
  equally); R3: mu_ti - mu_ci (c: the control task of App. B, ``simple.CONTROL``); R4: mu_ti - WikiText
  mean; R5: mu_ti - format-control mean of template i's form (cloze or question-answer).
- Once, not per task: A-W = mean of the 14 task means - WikiText mean, F-W = mean of the 14 format-control
  means - WikiText mean (template i takes its form's).
Scores: s(v) = q_v^T J_{l,h} x with q_v the unembedding row times the final-norm gain (fp32; J_{l,h} x by
head_level_jlens's ``all_heads_transported``), standardized per head over the vocabulary. The template
mean ("mean") averages the five templates' standardized scores (R0: shares); every row keeps its top 20.
A contrast that is exactly zero for a head and template has no decoding (no rows); the template mean then
averages the other templates.

Noise checks, all on the same random halves of each template's prompts (each baseline split likewise):
- split-half: every readout recomputed on each half; cosine between the halves' score vectors (R0:
  share vectors) and Jaccard overlap of their top 20;
- signal-to-noise: ||contrast|| / ||mu^(1) - mu^(2)|| per head in z space (R0: share vectors); for the
  template mean, root-sum-square over templates of both; reliable = cosine >= 0.5 and SNR >= 2;
- null: per head, 500 Gaussian z vectors at the norm of its R2 contrast (mean over tasks and templates;
  standardized scores do not depend on the norm), decoded the same way; a token is above the null when
  its score exceeds the null's per-token 95th percentile: of single draws for a template, of means of n
  draws (100 such means) for a template mean over n templates. R0 has no null.
- ubiquitous: a token in the top 20 of more than 10% of the 1,024 heads in the same (readout, task,
  template).

Writes ``results/readout_compare/``: ``tokens.parquet`` (task, template, layer, head, readout, rank,
token, token_id, score, above_null, ubiquitous), ``heads.parquet`` (task, template, layer, head, readout,
cos_split, jaccard_split, snr, reliable, cos_split_z), ``config.json``.

    .venv/bin/python scripts/readout_compare.py --gpu 0
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lth import DATA, READOUTS, RESULTS, ROOT, gpu, simple  # noqa: E402
from lth.store import load  # noqa: E402

IN = DATA / "readings" / "readout_compare"
OUT = RESULTS / "readout_compare"
HALF, SEED, K = "A", 0, 20
TEMPLATES = simple.WORDINGS["rule"]  # inst0 (cloze), inst1-inst4 (question-answer)
TMPL = TEMPLATES + ("mean",)
FORM = {w: ("cloze" if w == "inst0" else "qa") for w in TEMPLATES}
RO = ("R0", "R1", "R2", "R3", "R4", "R5")
VEC = RO[1:]
ONCE = ("A-W", "F-W")
PARTS = ("full", "h1", "h2")
N_NULL, NULL_MEAN_OF, Q_NULL = 100, 5, 0.95
UBIQ_SHARE, MIN_COS, MIN_SNR, MIN_CORRECT = 0.10, 0.5, 2.0, 10
JH = READOUTS.index("jhead")
NL, NH, HD = 32, 32, 128
H = NL * NH


def halves(n: int, *key: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng([SEED, *key]).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def jaccard(a, b):
    """Rows of token ids (-1 = empty slot) -> Jaccard of the two sets, row by row (numpy or torch)."""
    inter = ((a[..., :, None] == b[..., None, :]) & (a[..., :, None] >= 0)).sum((-1, -2))
    size = (a >= 0).sum(-1) + (b >= 0).sum(-1)
    return inter / (size - inter)


# ---- R0 from the stored single-run top 10 (CPU) ---------------------------------------------------

def sparse_shares(top: np.ndarray, vocab: int):
    """top [n, H, 10] -> (keys = head * vocab + token, share, rank sum, count), keys sorted."""
    n = top.shape[0]
    keys = (np.arange(H, dtype=np.int64)[None, :, None] * vocab + top.astype(np.int64)).ravel()
    rank = np.broadcast_to(np.arange(top.shape[-1]), top.shape).ravel()
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    return uniq, cnt / n, np.bincount(inv, weights=rank), cnt


def combine(parts: list, vocab: int):
    """Template mean of sparse share vectors: mean share, pooled rank sum and count."""
    keys = np.concatenate([p[0] for p in parts])
    uniq, inv = np.unique(keys, return_inverse=True)
    share = np.bincount(inv, weights=np.concatenate([p[1] for p in parts])) / len(parts)
    return uniq, share, np.bincount(inv, weights=np.concatenate([p[2] for p in parts])), \
        np.bincount(inv, weights=np.concatenate([p[3] for p in parts]))


def sparse_top(vec, vocab: int):
    """Top K tokens per head by share, then lower mean rank, then token id -> ids [H, K] (-1 pad), shares."""
    keys, share, rsum, cnt = vec
    head, tokn = keys // vocab, keys % vocab
    order = np.lexsort((tokn, rsum / cnt, -share, head))
    head, tokn, share = head[order], tokn[order], share[order]
    start = np.searchsorted(head, np.arange(H))
    pos = np.arange(len(head)) - start[head]
    keep = pos < K
    ids = np.full((H, K), -1, dtype=np.int32)
    val = np.zeros((H, K), dtype=np.float32)
    ids[head[keep], pos[keep]] = tokn[keep]
    val[head[keep], pos[keep]] = share[keep]
    return ids, val


def sparse_dot(a, b, vocab: int) -> np.ndarray:
    _, ia, ib = np.intersect1d(a[0], b[0], assume_unique=True, return_indices=True)
    return np.bincount(a[0][ia] // vocab, weights=a[1][ia] * b[1][ib], minlength=H)


def sparse_sq(a, vocab: int) -> np.ndarray:
    return np.bincount(a[0] // vocab, weights=a[1] ** 2, minlength=H)


def r0_task(task: str, splits: dict, vocab: int) -> dict:
    """R0 of one task: top 20, split-half cosine and Jaccard, SNR, per template and for the template mean."""
    root = DATA / "readings" / "heldout" / HALF / "simple" / task
    vec = {p: [] for p in PARTS}
    for w in TEMPLATES:
        top = load(root, w)["top"][:, JH]
        h1, h2 = splits[w]
        vec["full"].append(sparse_shares(top, vocab))
        vec["h1"].append(sparse_shares(top[h1], vocab))
        vec["h2"].append(sparse_shares(top[h2], vocab))
    out = {k: np.zeros((len(TMPL), H), dtype=np.float32) for k in ("cos", "jac", "snr")}
    out["ids"] = np.full((len(TMPL), H, K), -1, dtype=np.int32)
    out["val"] = np.zeros((len(TMPL), H, K), dtype=np.float32)
    sig_sq, noise_sq = np.zeros(H), np.zeros(H)
    for j in range(len(TMPL)):
        if j < len(TEMPLATES):
            f, a, b = vec["full"][j], vec["h1"][j], vec["h2"][j]
        else:
            f, a, b = (combine(vec[p], vocab) for p in PARTS)
        out["ids"][j], out["val"][j] = sparse_top(f, vocab)
        dot, na, nb = sparse_dot(a, b, vocab), sparse_sq(a, vocab), sparse_sq(b, vocab)
        out["cos"][j] = dot / np.sqrt(na * nb)
        out["jac"][j] = jaccard(sparse_top(a, vocab)[0], sparse_top(b, vocab)[0])
        if j < len(TEMPLATES):
            s, d = sparse_sq(f, vocab), np.clip(na + nb - 2 * dot, 0, None)
            out["snr"][j] = np.sqrt(s / d)
            sig_sq += s
            noise_sq += d
        else:
            out["snr"][j] = np.sqrt(sig_sq / noise_sq)
    return out


# ---- main ---------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(NL)), help="smoke runs: decode only these")
    parser.add_argument("--out", type=Path, default=OUT, help="smoke runs: another output folder")
    args = parser.parse_args()
    gpu.pin(args.gpu)
    import pandas as pd
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    from src.config import jz_path
    from src.readout import all_heads_transported

    from lth.model import LM

    start = time.time()
    lm = LM.load()
    spec, dev, tok = lm.spec, lm.device, lm.tokenizer
    hf = lm.model.hf_model
    Q = hf.lm_head.weight.float() * hf.model.norm.weight.float()[None, :]  # q_v = g * W_U[v], [V, d]
    vocab = Q.shape[0]
    assert (spec.n_layers, spec.n_heads, spec.head_dim) == (NL, NH, HD)

    # ---- inputs, splits, means (float64) ----
    T = simple.TASKS
    zt = {t: {w: torch.load(IN / "task" / t / f"{w}.pt") for w in TEMPLATES} for t in T}
    zf = {t: torch.load(IN / "format" / f"{t}.pt") for t in T}
    wk = torch.load(IN / "wikitext.pt")
    split = {t: {w: halves(len(zt[t][w]["items"]), ti, wi) for wi, w in enumerate(TEMPLATES)} for ti, t in enumerate(T)}
    fsplit = {t: {f: halves(len(zf[t]["items"]), ti, 10 + fi) for fi, f in enumerate(("cloze", "qa"))}
              for ti, t in enumerate(T)}
    wsplit = halves(len(wk["passages"]), 99)
    for t in T:
        for w in TEMPLATES:
            assert len(zt[t][w]["items"]) >= MIN_CORRECT, (t, w)

    def means(z, sp):
        z = z.to(dev).double()
        return {"full": z.mean(0), "h1": z[torch.as_tensor(sp[0])].mean(0), "h2": z[torch.as_tensor(sp[1])].mean(0)}

    mu = {t: {w: means(zt[t][w]["z"], split[t][w]) for w in TEMPLATES} for t in T}
    fm = {t: {f: means(zf[t]["z"][f], fsplit[t][f]) for f in ("cloze", "qa")} for t in T}
    wm = means(wk["z"], wsplit)
    # contrasts D[task, readout R1-R5, part, template] -> [layers, d_source]
    D = torch.empty(len(T), len(VEC), len(PARTS), len(TEMPLATES), NL, NH * HD, dtype=torch.float64, device=dev)
    for ti, t in enumerate(T):
        for pi, p in enumerate(PARTS):
            for wi, w in enumerate(TEMPLATES):
                m = mu[t][w][p]
                others = torch.stack([mu[u][w][p] for u in T if u != t]).mean(0)
                D[ti, 0, pi, wi] = m
                D[ti, 1, pi, wi] = m - others
                D[ti, 2, pi, wi] = m - mu[simple.CONTROL[t]][w][p]
                D[ti, 3, pi, wi] = m - wm[p]
                D[ti, 4, pi, wi] = m - fm[t][FORM[w]][p]
    once = torch.stack([
        torch.stack([torch.stack([mu[t][w]["full"] for t in T]).mean(0) - wm["full"] for w in TEMPLATES]),
        torch.stack([torch.stack([fm[t][FORM[w]]["full"] for t in T]).mean(0) - wm["full"] for w in TEMPLATES])])

    # ---- z-space signal-to-noise and split-half cosine ----
    def heads(x):  # [..., NL, NH*HD] -> [..., H, HD]
        return x.reshape(*x.shape[:-2], H, HD)

    noise = torch.stack([torch.stack([heads(mu[t][w]["h1"] - mu[t][w]["h2"]) for w in TEMPLATES]) for t in T])
    noise_sq = (noise ** 2).sum(-1)  # [task, tmpl, H]
    Dh = heads(D)  # [task, ro, part, tmpl, H, HD]
    sig_sq = (Dh[:, :, 0] ** 2).sum(-1)
    snr = torch.zeros(len(T), len(VEC), len(TMPL), H, dtype=torch.float64, device=dev)
    snr[:, :, :5] = (sig_sq / noise_sq[:, None]).sqrt()
    snr[:, :, 5] = (sig_sq.sum(2) / noise_sq.sum(1)[:, None]).sqrt()
    dot = (Dh[:, :, 1] * Dh[:, :, 2]).sum(-1)
    n1, n2 = (Dh[:, :, 1] ** 2).sum(-1), (Dh[:, :, 2] ** 2).sum(-1)
    cos_z = torch.zeros_like(snr)
    cos_z[:, :, :5] = dot / (n1 * n2).sqrt()
    cos_z[:, :, 5] = dot.sum(2) / (n1.sum(2) * n2.sum(2)).sqrt()
    null_norm = sig_sq[:, 1].sqrt().mean((0, 1))  # [H], the R2 contrast's norm, mean over tasks and templates

    # ---- decoding, layer by layer ----
    shape = (len(VEC), len(T), len(TMPL), H)
    top_idx = np.full(shape + (K,), -1, dtype=np.int32)
    top_val = np.zeros(shape + (K,), dtype=np.float32)
    above = np.zeros(shape + (K,), dtype=bool)
    cos_s = np.zeros(shape, dtype=np.float32)
    jac_s = np.zeros(shape, dtype=np.float32)
    o_idx = np.full((len(ONCE), len(TMPL), H, K), -1, dtype=np.int32)
    o_val = np.zeros((len(ONCE), len(TMPL), H, K), dtype=np.float32)
    o_above = np.zeros((len(ONCE), len(TMPL), H, K), dtype=bool)

    def standardize(s):
        return (s - s.mean(-1, keepdim=True)) / s.std(-1, correction=0, keepdim=True)

    gen = torch.Generator().manual_seed(SEED)
    check_rows = zt[T[0]][TEMPLATES[1]]["z"][:simple.BATCH]
    check_top = load(DATA / "readings" / "heldout" / HALF / "simple" / T[0], TEMPLATES[1])["top"][:simple.BATCH, JH]
    agree = []
    for l in args.layers:
        t0 = time.time()
        J = lm.jz[l]
        sl = slice(l * NH, (l + 1) * NH)

        def scores(vectors):  # [n, d_source] -> standardized J-head scores [n, NH, V]
            moved = torch.stack([all_heads_transported(J, v, spec, arm="jhead") for v in vectors])
            return standardize(moved @ Q.T)

        # the readout against the repository's (bf16 unembed) top 10 of single runs
        s = scores(check_rows[:, l].to(dev))
        mine = s.topk(10, dim=-1).indices.cpu().numpy()
        ref = check_top[:, sl]
        agree.append(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(mine.reshape(-1, 10), ref.reshape(-1, 10))]))

        # null: per-token 95th percentile of standardized decodings of Gaussian vectors
        g = torch.randn(N_NULL * NULL_MEAN_OF, NH, HD, generator=gen, dtype=torch.float64)
        g = g / g.norm(dim=-1, keepdim=True) * null_norm[sl].cpu()[None, :, None]
        moved = torch.stack([all_heads_transported(J, v, spec, arm="jhead") for v in g.reshape(len(g), -1).to(dev)])
        # p95[n - 1]: of single draws (n = 1) and of means of n draws, for template means over n templates
        p95 = torch.empty(NULL_MEAN_OF, NH, vocab, device=dev)
        for h in range(NH):
            sn = standardize(moved[:, h] @ Q.T)
            for n in range(1, NULL_MEAN_OF + 1):
                p95[n - 1, h] = torch.quantile(sn[:N_NULL * n].view(N_NULL, n, vocab).mean(1), Q_NULL, dim=0)
        del moved, sn
        heads_ix = torch.arange(NH, device=dev)[:, None]

        def top_rows(sc, n):
            """sc [.., NH, V] (NaN rows: no decoding), n [.., NH] templates averaged -> ids (-1 if none),
            values, above-null flags."""
            ok = ~torch.isnan(sc[..., 0])
            v, i = torch.nan_to_num(sc, nan=0.0).topk(K, dim=-1)
            a = (v > p95[(n.clamp(min=1) - 1)[..., None], heads_ix, i]) & ok[..., None]
            return torch.where(ok[..., None], i, -1), torch.where(ok[..., None], v, float("nan")), a

        def tops(sc):
            ok = ~torch.isnan(sc[..., 0])
            return torch.where(ok[..., None], torch.nan_to_num(sc, nan=0.0).topk(K, dim=-1).indices, -1)

        def jac_rows(a, b):
            j = jaccard(a, b).float()
            return torch.where((a[..., 0] >= 0) & (b[..., 0] >= 0), j, float("nan"))

        one = torch.ones(NH, dtype=torch.long, device=dev)
        for ti in range(len(T)):
            for ri in range(len(VEC)):
                # a contrast that is exactly zero for a head (e.g. a layer-0 head that reads only the last token,
                # on two prompt sets ending in the same token) has no decoding: NaN after standardizing
                s = scores(D[ti, ri, :, :, l].reshape(len(PARTS) * len(TEMPLATES), -1)).view(len(PARTS), len(TEMPLATES), NH, vocab)
                n = (~torch.isnan(s[..., 0])).sum(1)  # [part, NH] templates with a decoding
                m = torch.nanmean(s, dim=1)  # template mean over those templates [part, NH, V]
                i, v, a = top_rows(s[0], one.expand(len(TEMPLATES), NH))
                top_idx[ri, ti, :5, sl], top_val[ri, ti, :5, sl], above[ri, ti, :5, sl] = (x.cpu().numpy() for x in (i, v, a))
                i, v, a = top_rows(m[0], n[0])
                top_idx[ri, ti, 5, sl], top_val[ri, ti, 5, sl], above[ri, ti, 5, sl] = (x.cpu().numpy() for x in (i, v, a))
                cos_s[ri, ti, :5, sl] = (s[1] * s[2]).mean(-1).cpu().numpy()
                cos_s[ri, ti, 5, sl] = ((m[1] * m[2]).sum(-1) / (m[1].norm(dim=-1) * m[2].norm(dim=-1))).cpu().numpy()
                jac_s[ri, ti, :5, sl] = jac_rows(tops(s[1]), tops(s[2])).cpu().numpy()
                jac_s[ri, ti, 5, sl] = jac_rows(tops(m[1]), tops(m[2])).cpu().numpy()
                del s, m
        for oi in range(len(ONCE)):
            s = scores(once[oi, :, l])
            i, v, a = top_rows(s, one.expand(len(TEMPLATES), NH))
            o_idx[oi, :5, sl], o_val[oi, :5, sl], o_above[oi, :5, sl] = (x.cpu().numpy() for x in (i, v, a))
            i, v, a = top_rows(torch.nanmean(s, dim=0), (~torch.isnan(s[..., 0])).sum(0))
            o_idx[oi, 5, sl], o_val[oi, 5, sl], o_above[oi, 5, sl] = (x.cpu().numpy() for x in (i, v, a))
        print(f"layer {l}: {time.time() - t0:.0f} s; top-10 overlap with the stored single-run readings {agree[-1]:.4f}", flush=True)

    # ---- R0 ----
    r0 = {t: r0_task(t, split[t], vocab) for t in T}
    print(f"R0 done ({time.time() - start:.0f} s)", flush=True)

    # ---- assemble: every readout of every task, then the once-readouts ----
    ids = np.concatenate([np.stack([r0[t]["ids"] for t in T])[None], top_idx])  # [RO, task, tmpl, H, K]
    val = np.concatenate([np.stack([r0[t]["val"] for t in T])[None], top_val])
    abv = np.concatenate([np.zeros_like(above[:1]), above])
    cos = np.concatenate([np.stack([r0[t]["cos"] for t in T])[None], cos_s])
    jac = np.concatenate([np.stack([r0[t]["jac"] for t in T])[None], jac_s])
    snr_all = np.concatenate([np.stack([r0[t]["snr"] for t in T])[None], snr.permute(1, 0, 2, 3).cpu().numpy()])
    cosz = np.concatenate([np.full((1,) + cos.shape[1:], np.nan), cos_z.permute(1, 0, 2, 3).cpu().numpy()])

    def ubiquitous(idx):  # [..., H, K] -> flags: token in the top K of more than UBIQ_SHARE of the heads
        flat = idx.reshape(-1, H * K)
        out = np.zeros(flat.shape, dtype=bool)
        for r, row in enumerate(flat):
            counts = np.bincount(row[row >= 0], minlength=vocab)
            out[r] = (counts[np.clip(row, 0, None)] > UBIQ_SHARE * H) & (row >= 0)
        return out.reshape(idx.shape)

    ubq, o_ubq = ubiquitous(ids), ubiquitous(o_idx)

    layer, head = np.divmod(np.arange(H), NH)
    frames = []
    for ri, r in enumerate(RO):
        for ti, t in enumerate(T):
            for wi, w in enumerate(TMPL):
                keep = ids[ri, ti, wi] >= 0
                rank = np.broadcast_to(np.arange(1, K + 1), (H, K))
                frames.append(pd.DataFrame(dict(
                    task=t, template=w, layer=np.repeat(layer, K)[keep.ravel()], head=np.repeat(head, K)[keep.ravel()],
                    readout=r, rank=rank[keep], token_id=ids[ri, ti, wi][keep], score=val[ri, ti, wi][keep],
                    above_null=pd.array(abv[ri, ti, wi][keep], dtype="boolean") if r != "R0" else pd.NA,
                    ubiquitous=ubq[ri, ti, wi][keep])))
    for oi, r in enumerate(ONCE):
        for wi, w in enumerate(TMPL):
            keep = o_idx[oi, wi].ravel() >= 0
            frames.append(pd.DataFrame(dict(
                task="all", template=w, layer=np.repeat(layer, K)[keep], head=np.repeat(head, K)[keep], readout=r,
                rank=np.tile(np.arange(1, K + 1), H)[keep], token_id=o_idx[oi, wi].ravel()[keep],
                score=o_val[oi, wi].ravel()[keep], above_null=pd.array(o_above[oi, wi].ravel()[keep], dtype="boolean"),
                ubiquitous=o_ubq[oi, wi].ravel()[keep])))
    df = pd.concat(frames, ignore_index=True)
    df["above_null"] = df["above_null"].astype("boolean")
    for c in ("task", "template", "readout"):
        df[c] = df[c].astype("category")
    df[["layer", "head", "rank"]] = df[["layer", "head", "rank"]].astype("int8")
    names = {int(i): tok.decode([int(i)]) for i in np.unique(df["token_id"].to_numpy())}
    df["token"] = df["token_id"].map(names).astype("category")
    df = df[["task", "template", "layer", "head", "readout", "rank", "token", "token_id", "score", "above_null", "ubiquitous"]]
    args.out.mkdir(parents=True, exist_ok=True)
    df["score"] = df["score"].round(4)  # after the null comparison; keeps the file small
    df.to_parquet(args.out / "tokens.parquet", compression="zstd", compression_level=19, index=False)

    rel = (cos >= MIN_COS) & (snr_all >= MIN_SNR)
    hframes = []
    for ri, r in enumerate(RO):
        for ti, t in enumerate(T):
            for wi, w in enumerate(TMPL):
                hframes.append(pd.DataFrame(dict(
                    task=t, template=w, layer=layer, head=head, readout=r, cos_split=cos[ri, ti, wi],
                    jaccard_split=jac[ri, ti, wi], snr=snr_all[ri, ti, wi], reliable=rel[ri, ti, wi],
                    cos_split_z=cosz[ri, ti, wi])))
    hd = pd.concat(hframes, ignore_index=True)
    for c in ("task", "template", "readout"):
        hd[c] = hd[c].astype("category")
    hd[["layer", "head"]] = hd[["layer", "head"]].astype("int8")
    hd.to_parquet(args.out / "heads.parquet", compression="zstd", index=False)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    passages = wk["passages"]
    (args.out / "config.json").write_text(json.dumps(dict(
        date=datetime.date.today().isoformat(), commit=commit, model=spec.hf_model_id, dtype="bfloat16",
        lens=str(jz_path(spec, n_prompts=spec.jz_n_prompts)), half=HALF, seed=SEED, top_k=K,
        prompts={t: {w: len(zt[t][w]["items"]) for w in TEMPLATES} for t in T},
        format_control={t: dict(n=len(zf[t]["items"]), endings=zf[t]["endings"]) for t in T},
        wikitext=dict(n=len(passages), replaced=sum(p["source"] == "replacement" for p in passages),
                      tokens_pctl_5_50_95=np.percentile([p["n_tokens"] for p in passages], [5, 50, 95]).tolist()),
        null=dict(draws=N_NULL, mean_of=NULL_MEAN_OF, quantile=Q_NULL), reliable=dict(min_cos=MIN_COS, min_snr=MIN_SNR),
        ubiquitous_share=UBIQ_SHARE, control=dict(simple.CONTROL), check_top10_overlap_min=float(min(agree)),
        inputs=dict(task_outputs=str(IN.relative_to(ROOT)), r0_readings=f"data/readings/heldout/{HALF}",
                    wikitext_source="data/readings/neutral/wikitext.json")), indent=1))
    print(f"wrote {len(df):,} token rows, {len(hd):,} head rows ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
