# How a head's J-head decoding changes with the readout

Descriptive comparison of six readouts of every attention head's J-head decoding, for the 14 simple tasks.
No head selection, no patching.

## Setup

- Date 2026-11-29; commit `9ac3176` (base of the run; scripts `scripts/readout_compare_collect.py`,
  `scripts/readout_compare.py`, `scripts/readout_compare_report.py`).
- Model meta-llama/Llama-3.1-8B-Instruct, bfloat16, padding masked. Head-JLens maps as stored: `/project/fmerlo/head_level_jlens/results/lenses/llama3.1-8b-it_Jzfit_n1000.pt`.
  Scores s(v) = q_vᵀ J_(l,h) z, q_v the unembedding row times the final-norm gain, standardized per head over the
  vocabulary.
- Half A (fold 1's identification half) only. Head outputs before W_O at the last token on the first
  correctly answered prompts of half A, at most 100 per template (18–100; Yang et al.'s
  five templates: cloze + four question–answer). Per-prompt outputs: `data/readings/readout_compare`.
- Template form: templates 1–4 end in " Q: {x}\nA:" for every task. Template 0 is the cloze form for every task,
  but the text after {x} differs: ' is', ' is located is', ' is the'.
- Baselines use the task mean's template: R2 the other 13 tasks' means of the same template (each task weighted
  equally), R3 the related task's (App. B control pairs), R5 the format control of the same form.
- WikiText: the 1,000 WikiText-103 passages behind the TF-IDF lists (`data/readings/neutral/wikitext.json`),
  each cut after the first sentence end at or after its stored cut (those passages were cut mid-sentence, at a
  token length drawn from the prompts'); 38 paragraphs with no sentence end were replaced by the next
  lines of the same sample. Length 17/34/65 tokens (5/50/95%).
- Format control: per task, 99–100 random half-A items
  (all items of half A where it has fewer than 100), the same for both forms, as " Q: x\nA:" and " x" + the task's cloze ending.
- Template mean: the five templates' standardized scores averaged (R0: shares). Every table below uses it;
  per-template rows are in `tokens.parquet` and `heads.parquet`. A contrast that is exactly zero for a head
  and template (a layer-0 head reading only the last token, on prompt sets that end in the same token; 17 cases)
  has no decoding, and the template mean averages the other templates.
- Split-half: each template's prompts in two random halves (seed 0), every baseline split likewise.
  Cosine between the halves' score vectors (R0: share vectors); signal-to-noise = ‖contrast‖ / ‖task mean of
  half 1 − task mean of half 2‖ in z space (R0: share vectors), root-sum-square over templates for the template
  mean. Reliable: cosine ≥ 0.5 and SNR ≥ 2.
- Null: per head, 500 Gaussian z vectors at the norm of its R2
  contrast, decoded the same way; a token is above the null when its score exceeds the per-token 95th percentile of
  single draws (one template) or of means of n draws (template mean over n templates). R0 has no null.
- Ubiquitous: in the top 20 of more than 10% of the 1,024 heads, per readout, task and template.

Readouts:

- **R0**: single runs: share of prompts with the token in the top 10
- **R1**: task mean
- **R2**: task mean − mean of the other 13 tasks
- **R3**: task mean − related task's mean
- **R4**: task mean − WikiText mean
- **R5**: task mean − format-control mean
- **A-W**: mean of the 14 task means − WikiText mean
- **F-W**: mean of the 14 format-control means − WikiText mean

A-W and F-W are computed once, not per task; their top 20 per head are in `tokens.parquet` (task `all`)
and in the browser.

## 1. Overlap between readouts

Jaccard overlap of the two readouts' top-20 sets, mean over the 1,024 heads. By task:

| pair | ant | syn | sg-pl | pr-pa | cap | cur | land | park | prod | next | prev | fr | de | es | all |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R0–R1 | 0.47 | 0.46 | 0.46 | 0.48 | 0.47 | 0.47 | 0.47 | 0.47 | 0.45 | 0.46 | 0.45 | 0.45 | 0.46 | 0.46 | 0.46 |
| R0–R2 | 0.09 | 0.08 | 0.11 | 0.10 | 0.10 | 0.10 | 0.12 | 0.14 | 0.09 | 0.13 | 0.13 | 0.10 | 0.09 | 0.09 | 0.10 |
| R0–R3 | 0.08 | 0.05 | 0.07 | 0.06 | 0.05 | 0.07 | 0.11 | 0.11 | 0.06 | 0.05 | 0.06 | 0.06 | 0.05 | 0.06 | 0.07 |
| R0–R4 | 0.15 | 0.13 | 0.16 | 0.16 | 0.15 | 0.15 | 0.17 | 0.18 | 0.15 | 0.16 | 0.16 | 0.15 | 0.15 | 0.15 | 0.15 |
| R0–R5 | 0.08 | 0.06 | 0.09 | 0.09 | 0.07 | 0.07 | 0.08 | 0.07 | 0.07 | 0.09 | 0.09 | 0.09 | 0.09 | 0.09 | 0.08 |
| R1–R2 | 0.11 | 0.08 | 0.14 | 0.13 | 0.11 | 0.12 | 0.14 | 0.17 | 0.11 | 0.17 | 0.16 | 0.11 | 0.10 | 0.11 | 0.13 |
| R1–R3 | 0.09 | 0.04 | 0.08 | 0.07 | 0.05 | 0.06 | 0.12 | 0.13 | 0.07 | 0.05 | 0.06 | 0.07 | 0.05 | 0.07 | 0.07 |
| R1–R4 | 0.20 | 0.16 | 0.21 | 0.21 | 0.19 | 0.18 | 0.20 | 0.22 | 0.18 | 0.20 | 0.21 | 0.19 | 0.18 | 0.19 | 0.20 |
| R1–R5 | 0.09 | 0.06 | 0.10 | 0.10 | 0.06 | 0.07 | 0.09 | 0.07 | 0.08 | 0.09 | 0.10 | 0.10 | 0.09 | 0.10 | 0.09 |
| R2–R3 | 0.14 | 0.09 | 0.12 | 0.13 | 0.09 | 0.13 | 0.17 | 0.18 | 0.12 | 0.08 | 0.09 | 0.06 | 0.09 | 0.09 | 0.11 |
| R2–R4 | 0.11 | 0.09 | 0.13 | 0.12 | 0.11 | 0.11 | 0.12 | 0.14 | 0.11 | 0.12 | 0.13 | 0.10 | 0.10 | 0.11 | 0.11 |
| R2–R5 | 0.13 | 0.08 | 0.13 | 0.13 | 0.08 | 0.10 | 0.09 | 0.07 | 0.09 | 0.10 | 0.11 | 0.13 | 0.14 | 0.14 | 0.11 |
| R3–R4 | 0.08 | 0.04 | 0.06 | 0.06 | 0.06 | 0.08 | 0.10 | 0.10 | 0.08 | 0.05 | 0.06 | 0.05 | 0.05 | 0.06 | 0.07 |
| R3–R5 | 0.13 | 0.03 | 0.06 | 0.07 | 0.06 | 0.09 | 0.08 | 0.05 | 0.06 | 0.05 | 0.08 | 0.05 | 0.07 | 0.06 | 0.07 |
| R4–R5 | 0.10 | 0.07 | 0.11 | 0.10 | 0.08 | 0.09 | 0.10 | 0.08 | 0.10 | 0.09 | 0.10 | 0.10 | 0.11 | 0.11 | 0.10 |

By layer (mean over tasks; every layer and task in `overlap_by_task_layer.csv`):

| pair | L0–3 | L4–7 | L8–11 | L12–15 | L16–19 | L20–23 | L24–27 | L28–31 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| R0–R1 | 0.48 | 0.48 | 0.48 | 0.46 | 0.43 | 0.44 | 0.45 | 0.46 |
| R0–R2 | 0.08 | 0.08 | 0.07 | 0.11 | 0.12 | 0.14 | 0.11 | 0.12 |
| R0–R3 | 0.06 | 0.05 | 0.05 | 0.05 | 0.07 | 0.10 | 0.08 | 0.07 |
| R0–R4 | 0.17 | 0.12 | 0.13 | 0.23 | 0.16 | 0.16 | 0.12 | 0.13 |
| R0–R5 | 0.06 | 0.08 | 0.05 | 0.12 | 0.08 | 0.09 | 0.08 | 0.09 |
| R1–R2 | 0.07 | 0.08 | 0.07 | 0.12 | 0.15 | 0.20 | 0.16 | 0.15 |
| R1–R3 | 0.05 | 0.05 | 0.04 | 0.05 | 0.08 | 0.13 | 0.10 | 0.08 |
| R1–R4 | 0.20 | 0.14 | 0.13 | 0.27 | 0.24 | 0.24 | 0.17 | 0.17 |
| R1–R5 | 0.05 | 0.07 | 0.05 | 0.12 | 0.09 | 0.11 | 0.10 | 0.11 |
| R2–R3 | 0.12 | 0.10 | 0.09 | 0.08 | 0.09 | 0.15 | 0.14 | 0.12 |
| R2–R4 | 0.07 | 0.07 | 0.08 | 0.13 | 0.14 | 0.18 | 0.13 | 0.12 |
| R2–R5 | 0.08 | 0.09 | 0.08 | 0.10 | 0.10 | 0.14 | 0.13 | 0.13 |
| R3–R4 | 0.05 | 0.05 | 0.05 | 0.06 | 0.07 | 0.11 | 0.08 | 0.07 |
| R3–R5 | 0.06 | 0.06 | 0.06 | 0.05 | 0.06 | 0.09 | 0.08 | 0.08 |
| R4–R5 | 0.05 | 0.06 | 0.10 | 0.15 | 0.10 | 0.13 | 0.09 | 0.09 |

## 2. Heads whose top 20 changes completely from R0

Share of heads with Jaccard < 0.1 between R0's top 20 and the readout's. By task:

| readout | ant | syn | sg-pl | pr-pa | cap | cur | land | park | prod | next | prev | fr | de | es | all |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R1 | 0.04 | 0.04 | 0.04 | 0.03 | 0.02 | 0.02 | 0.02 | 0.02 | 0.04 | 0.01 | 0.02 | 0.05 | 0.05 | 0.05 | 0.03 |
| R2 | 0.67 | 0.74 | 0.64 | 0.65 | 0.67 | 0.64 | 0.58 | 0.55 | 0.68 | 0.55 | 0.55 | 0.67 | 0.69 | 0.67 | 0.64 |
| R3 | 0.75 | 0.83 | 0.75 | 0.80 | 0.81 | 0.77 | 0.65 | 0.65 | 0.81 | 0.82 | 0.79 | 0.81 | 0.86 | 0.78 | 0.78 |
| R4 | 0.51 | 0.55 | 0.49 | 0.48 | 0.50 | 0.50 | 0.45 | 0.43 | 0.51 | 0.46 | 0.46 | 0.52 | 0.52 | 0.50 | 0.49 |
| R5 | 0.72 | 0.78 | 0.69 | 0.69 | 0.76 | 0.75 | 0.71 | 0.75 | 0.76 | 0.71 | 0.69 | 0.69 | 0.72 | 0.71 | 0.73 |

By layer:

| readout | L0–3 | L4–7 | L8–11 | L12–15 | L16–19 | L20–23 | L24–27 | L28–31 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| R1 | 0.00 | 0.01 | 0.00 | 0.01 | 0.07 | 0.06 | 0.05 | 0.04 |
| R2 | 0.71 | 0.69 | 0.72 | 0.60 | 0.61 | 0.54 | 0.63 | 0.62 |
| R3 | 0.79 | 0.81 | 0.83 | 0.82 | 0.77 | 0.69 | 0.75 | 0.77 |
| R4 | 0.42 | 0.53 | 0.49 | 0.28 | 0.51 | 0.52 | 0.59 | 0.59 |
| R5 | 0.81 | 0.73 | 0.79 | 0.59 | 0.74 | 0.70 | 0.75 | 0.70 |

## 3. Reliable signal

Share of heads with split-half cosine ≥ 0.5 and signal-to-noise ≥ 2, mean over tasks:

| readout | L0–3 | L4–7 | L8–11 | L12–15 | L16–19 | L20–23 | L24–27 | L28–31 | all |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R0 | 1.00 | 1.00 | 1.00 | 0.92 | 0.73 | 0.70 | 0.69 | 0.67 | 0.84 |
| R1 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.86 | 0.86 | 0.96 | 0.96 |
| R2 | 0.98 | 1.00 | 1.00 | 1.00 | 0.93 | 0.83 | 0.82 | 0.93 | 0.94 |
| R3 | 0.93 | 0.98 | 1.00 | 0.98 | 0.87 | 0.80 | 0.83 | 0.91 | 0.91 |
| R4 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 | 0.86 | 0.88 | 0.97 | 0.96 |
| R5 | 0.98 | 1.00 | 1.00 | 1.00 | 0.92 | 0.82 | 0.83 | 0.93 | 0.94 |

Distributions over all heads and tasks (quantiles; histograms in `reliability_hist.csv`). Cosine and Jaccard: between the two halves' readouts; R0's cosine and SNR are on share vectors, the others' cosine on score vectors and SNR in z space:

| readout | measure | 5% | 25% | 50% | 75% | 95% |
|---|--:|--:|--:|--:|--:|--:|
| R0 | cosine | 0.86 | 0.98 | 0.99 | 1.00 | 1.00 |
| R0 | Jaccard | 0.48 | 0.74 | 0.82 | 0.90 | 1.00 |
| R0 | SNR | 1.05 | 2.73 | 5.04 | 8.01 | 14.42 |
| R0 | share cos ≥ 0.5 / SNR ≥ 2 | 1.00 / 0.84 |  |  |  |  |
| R1 | cosine | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| R1 | Jaccard | 0.54 | 0.82 | 0.90 | 1.00 | 1.00 |
| R1 | SNR | 2.12 | 6.02 | 11.24 | 21.12 | 46.95 |
| R1 | share cos ≥ 0.5 / SNR ≥ 2 | 1.00 / 0.96 |  |  |  |  |
| R2 | cosine | 0.94 | 0.99 | 1.00 | 1.00 | 1.00 |
| R2 | Jaccard | 0.38 | 0.67 | 0.82 | 0.90 | 1.00 |
| R2 | SNR | 1.79 | 4.21 | 7.13 | 12.20 | 24.05 |
| R2 | share cos ≥ 0.5 / SNR ≥ 2 | 1.00 / 0.94 |  |  |  |  |
| R3 | cosine | 0.77 | 0.96 | 0.99 | 1.00 | 1.00 |
| R3 | Jaccard | 0.11 | 0.48 | 0.74 | 0.82 | 1.00 |
| R3 | SNR | 1.48 | 3.95 | 7.29 | 13.62 | 29.14 |
| R3 | share cos ≥ 0.5 / SNR ≥ 2 | 0.99 / 0.91 |  |  |  |  |
| R4 | cosine | 0.95 | 0.99 | 1.00 | 1.00 | 1.00 |
| R4 | Jaccard | 0.43 | 0.67 | 0.82 | 0.90 | 1.00 |
| R4 | SNR | 2.23 | 6.27 | 11.79 | 23.01 | 55.96 |
| R4 | share cos ≥ 0.5 / SNR ≥ 2 | 1.00 / 0.96 |  |  |  |  |
| R5 | cosine | 0.74 | 0.96 | 0.99 | 1.00 | 1.00 |
| R5 | Jaccard | 0.11 | 0.54 | 0.74 | 0.82 | 1.00 |
| R5 | SNR | 1.79 | 4.74 | 9.02 | 16.49 | 32.80 |
| R5 | share cos ≥ 0.5 / SNR ≥ 2 | 0.99 / 0.94 |  |  |  |  |

## 4. Task words in the top 20

Share of the top-20 tokens that are above the null, mean over tasks:

| readout | L0–3 | L4–7 | L8–11 | L12–15 | L16–19 | L20–23 | L24–27 | L28–31 | all |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R1 | 0.98 | 0.98 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| R2 | 0.86 | 0.90 | 0.94 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 | 0.95 |
| R3 | 0.80 | 0.81 | 0.87 | 0.95 | 0.98 | 0.99 | 0.98 | 0.99 | 0.92 |
| R4 | 0.98 | 0.98 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| R5 | 0.96 | 0.96 | 0.98 | 0.99 | 0.99 | 0.99 | 1.00 | 0.99 | 0.98 |

Share of heads that are reliable and whose above-null top 20 (R0: top 20) holds a token of the source; mean over tasks. The last column leaves ubiquitous tokens out.

**TF-IDF list word**

| readout | L0–3 | L4–7 | L8–11 | L12–15 | L16–19 | L20–23 | L24–27 | L28–31 | all | no ubiq. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R0 | 0.02 | 0.03 | 0.07 | 0.23 | 0.21 | 0.16 | 0.09 | 0.13 | 0.12 | 0.12 |
| R1 | 0.01 | 0.03 | 0.07 | 0.23 | 0.23 | 0.17 | 0.10 | 0.16 | 0.13 | 0.13 |
| R2 | 0.01 | 0.03 | 0.07 | 0.21 | 0.18 | 0.14 | 0.09 | 0.15 | 0.11 | 0.11 |
| R3 | 0.01 | 0.03 | 0.05 | 0.16 | 0.15 | 0.11 | 0.07 | 0.10 | 0.09 | 0.09 |
| R4 | 0.01 | 0.03 | 0.08 | 0.27 | 0.21 | 0.14 | 0.08 | 0.13 | 0.12 | 0.12 |
| R5 | 0.01 | 0.03 | 0.08 | 0.20 | 0.16 | 0.13 | 0.09 | 0.14 | 0.11 | 0.11 |

**Yang et al. term**

| readout | L0–3 | L4–7 | L8–11 | L12–15 | L16–19 | L20–23 | L24–27 | L28–31 | all | no ubiq. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R0 | 0.00 | 0.01 | 0.01 | 0.05 | 0.05 | 0.05 | 0.02 | 0.03 | 0.03 | 0.03 |
| R1 | 0.00 | 0.01 | 0.01 | 0.05 | 0.05 | 0.05 | 0.02 | 0.04 | 0.03 | 0.03 |
| R2 | 0.00 | 0.01 | 0.02 | 0.06 | 0.05 | 0.05 | 0.02 | 0.05 | 0.03 | 0.03 |
| R3 | 0.00 | 0.01 | 0.01 | 0.05 | 0.05 | 0.04 | 0.02 | 0.03 | 0.03 | 0.03 |
| R4 | 0.00 | 0.00 | 0.01 | 0.07 | 0.05 | 0.05 | 0.02 | 0.03 | 0.03 | 0.03 |
| R5 | 0.00 | 0.01 | 0.01 | 0.07 | 0.07 | 0.05 | 0.02 | 0.05 | 0.03 | 0.03 |

**half-A answer word**

| readout | L0–3 | L4–7 | L8–11 | L12–15 | L16–19 | L20–23 | L24–27 | L28–31 | all | no ubiq. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R0 | 0.01 | 0.01 | 0.03 | 0.09 | 0.08 | 0.07 | 0.05 | 0.08 | 0.05 | 0.05 |
| R1 | 0.01 | 0.01 | 0.03 | 0.11 | 0.13 | 0.10 | 0.08 | 0.13 | 0.07 | 0.07 |
| R2 | 0.01 | 0.02 | 0.05 | 0.13 | 0.13 | 0.10 | 0.10 | 0.14 | 0.09 | 0.09 |
| R3 | 0.01 | 0.02 | 0.04 | 0.11 | 0.11 | 0.08 | 0.08 | 0.10 | 0.07 | 0.07 |
| R4 | 0.01 | 0.01 | 0.03 | 0.11 | 0.13 | 0.09 | 0.09 | 0.10 | 0.07 | 0.07 |
| R5 | 0.01 | 0.02 | 0.03 | 0.10 | 0.09 | 0.07 | 0.08 | 0.11 | 0.06 | 0.06 |

Every task and layer: `task_words_by_task_layer.csv`.

## Ubiquitous tokens

Tokens in the top 20 of more than 10% of the heads (template mean), with the number of tasks where they are (of 14), most tasks first. They are flagged in `tokens.parquet` (`ubiquitous`), in the examples (*) and in the browser.
- **R0** (9): `,` (14), `.\n` (14), `\u00a0` (14), `...\n` (14), `␣...\n` (14), `␣[…]\n` (14), `…\n` (13), `\n` (10), `.` (7)
- **R1** (0): 
- **R2** (2): `\u00a0` (1), `␣[…]\n` (1)
- **R3** (2): `\u00a0` (2), `␣[…]\n` (2)
- **R4** (2): `.\n` (12), `,` (3)
- **R5** (3): `␣[…]\n` (9), `.\n` (3), `\u00a0` (1)
- **A-W** (1): `.\n`
- **F-W** (1): `,`

## 5. Example heads

Per task: the 5 heads reliable under R2 with the largest change from R0 to R2 (1 − Jaccard), then the 5 other heads with the highest R2 signal-to-noise. Top 6 tokens of each readout (template mean); ~ below the null, * ubiquitous, ✗ before a readout that is not reliable. Top 20 in `browser.html`.

### antonym

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L4H16 | change | 41.5 | 1.00 | `␣[…]\n`* `...\n`* `.\n`* `␣...\n`* `\n`* `…\n`* | `␣...\n` `␣[…]\n` `...\n` `…\n` `.\n` `␣…\n` | `␣_` `␣'_` `␣__` `␣'_` `␣'` `␣_\n\n` | `.\n` `\n` `␣...\n` `...\n` `.` `␣**` | `\n` `\u00a0\n` `\u00a0` `␣...\n` `.\n`* `...\n` | `.\n` `...\n` `\n` `.` `\u00a0\n` `…\n` |
| L16H9 | change | 40.1 | 1.00 | `isVisible` `_:*` `.Sin` `'''\n` `=====\n` `.UIManager` | `isVisible` `_:*` `.Sin` `'''\n` `=====\n` `とう` | `␣actionTypes` `">(` `_VERTEX` `...");\n` `']!='` `London` | `␣San` `␣São` `␣Vermont` `␣Leipzig` `␣Sloven` `␣VMware` | `Sony` `␣Sony` `␣Xperia` `␣Colomb` `␣colomb` `␣viewModel` | `␣Tamil` `␣tamil` `␣Chennai` `␣Tennessee` `␣Sloven` `␣Venezuelan` |
| L7H16 | change | 36.7 | 1.00 | `\n`* `␣[…]\n`* `.\n`* `␣[...` `␣[\n` `\u000d\n` | `\n` `␣[...` `␣[…]\n` `\u000d\n` `␣[\n` `.\n` | `␣?\n` `␣______` `␣...` `␣''` `␣<` `␣?\n\n` | `␣?\n` `␣\\'` `␣''` `␣<` `␣__` `␣______` | `␣…` `.\n`* `␣...` `␣[...` `␣...\n` `␣.....` | `␣...` `␣..."` `␣......` `␣.....` `␣...,` `␣..."\n` |
| L0H29 | change | 29.9 | 1.00 | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `@` `␣@` `.@` `(@` `␣(@` `:@` | `'` `?\n\n` `',` `?\n\n\n` `''` `['`~ | `␣—` `-` `␣("` `s`~ `␣--` `-"` | `␣'<` `␣'` `'` `',` `␣'_` `:'` |
| L17H23 | change | 29.4 | 1.00 | `ラク` `␣...` `��` `mongodb` `GBP` `(fabs` | `ラク` `␣...` `さま` `mongodb` `␣Yine` `(fabs` | `郡` `FDA` `␣washington` `␣FDA` `impse` `␣FBI` | `␣Samoa` `␣Fiji` `␣Guam` `␣Hawaii` `␣Hawaiian` `␣Queensland` | `␣rencont` `␣Abu` `␣Ấn` `.AWS` `manda` `印` | `tober` `澳` `NH` `␣Berm` `␣Bermuda` `␣澳` |
| L0H9 | SNR | 88.4 | 0.92 | `,`* `,[` `[[` `[` `:**` `:[` | `,` `:**` `,[` `[` `[[` `##` | `,`~ `,\n` `,[` `␣[…]\n`~ `[…` `…\n\n` | `,` `,[` `@` `[[` `[`~ `:\n\n` | `,` `[` `[[` `**` `:\n\n` `,[` | `,` `,[` `[[` `<` `[` `^` |
| L5H0 | SNR | 72.6 | 0.86 | `␣migrationBuilder` `],&` `ۀ` `␣''` `␣-‐` `\u00a0Bf` | `␣-‐` `],&` `␣''` `-‐` `␣migrationBuilder` `oại` | `␣ๆ` `\u00a0`~ `\u00a0Bf` `␣‐` `,idx` `␣„` | `␣migrationBuilder` `ۀ` `],&` `␣ๆ` `,idx` `گل` | `␣Cir` `␣referencing` `␣setup` `␣COLOR` `␣-‐` `␣Voor` | `␣ๆ` `],&` `--*/\n` `ระ` `␣ş` `ۀ` |
| L4H4 | SNR | 59.0 | 0.67 | `\u00a0\n` `\u00a0`* `...\n`* `␣...\n`* `\u00a0\u00a0` `....\n` | `␣...\n` `\u00a0` `...\n` `\u00a0\n` `\u00a0\u00a0` `␣...` | `<\|end_of_text\|>` `\u00a0\n` `␣...` `\n` `␣.....` `␣\u00a0\n` | `\u00a0` `␣...` `␣...\n` `\u00a0\n` `␣..."\n` `␣.....` | `\u00a0` `\u00a0\n` `␣...\n` `␣...` `\u00a0\u00a0` `\u00a0␣` | `<\|end_of_text\|>` `␣[…]` `␣[…` `[…]` `…` `␣[...]` |
| L13H22 | SNR | 48.6 | 0.26 | `␣opposite` `␣opposing` `␣reverse` `␣oppos` `␣reversed` `␣contrasting` | `␣opposite` `␣opposing` `␣reverse` `␣oppos` `␣reversed` `␣contrast` | `␣opposite` `␣opposing` `␣reverse` `␣oppos` `␣contrast` `␣contrasting` | `␣opposite` `␣reverse` `␣opposing` `␣reversed` `␣reversal` `␣oppos` | `␣opposite` `␣opposing` `␣reverse` `␣oppos` `␣contrast` `␣opposed` | `␣opposite` `␣opposing` `␣reverse` `␣oppos` `␣contrasting` `␣contrast` |
| L6H10 | SNR | 43.1 | 0.95 | `\u00a0`* `\u00a0\n` `.\n`* `.`* `␣...` `\u00a0\u00a0` | `\u00a0` `\u00a0\n` `.\n` `.` `␣...` `\u00a0\u00a0` | `␣...` `\u00a0क` `␣..."\n` `\u00a0`~ `␣').` `␣。` | `\u00a0` `\u00a0\u00a0` `\u00a0\n` `␣\u00a0` `␣“` `\u00a0␣` | `␣\n` `,@` `␣@` `=@` `\u00a0` `␣\n␣\n` | `␣\u200b\u200b` `␣` `␣of` `␣is` `␣was` `␣which` |

### synonym

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L2H28 | change | 76.3 | 1.00 | `␣_` `--;\n\n` `␣stuff` `stuff` `␣luk` `."\n\n` | `␣stuff` `␣_` `--;\n\n` `␣splitted` `␣luk` `ху` | `␣'_` `␣'` `␣''` `␣'<` `␣'"` `␣'-` | `␣'` `␣''` `␣'"` `␣'_` `␣what` `␣'.` | `\u00a0Bf` `BindingUtil` `␣supposed` `␣respective` `\u00a0mph` `␣onwards` | `#{@` `␣#{@` `'',` `肥` `@",` `␣@{` |
| L2H1 | change | 62.7 | 1.00 | `\u00a0`* `␣[…]\n`* `␣[…]` `␣‘` `‘` `–` | `\u00a0` `␣[…]\n` `\u00a0\n` `␣[…]` `\u00a0\u00a0` `␣\u00a0` | `s` `ๆ` `e`~ `a` `␣neighbouring`~ `␣onwards` | `␣*_` `␣...`~ `s` `␣whilst` `␣*` `␣-*` | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `…\n` | `␣"---` `␣\|-` `(^` `␣"^` `␣@"` `␣''(` |
| L0H29 | change | 43.1 | 1.00 | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣@@`~ `␣(@`~ `/@`~ `"@`~ `:@`~ `.@`~ | `␣.....` `␣......` `\u00a0`~ `␣...`~ `<\|end_of_text\|>`~ `␣..."` | `␣—` `␣.....` `\n` `␣•` `␣—\n` `s`~ | `...\\` `...\n\n\n\n\n\n` `␣'_`~ `..\\` `。。\n\n` `␣...\n\n\n\n` |
| L19H25 | change | 38.8 | 1.00 | `␣Palestinian` `␣Hamas` `Serialized` `刻` `␣Abu` `␣Yemen` | `␣Palestinian` `␣Hamas` `␣Abu` `␣Nigerian` `␣Yemen` `Serialized` | `Chicago` `␣Chicago` `芝` `␣chicago` `leveland` `␣Ohio` | `␣Welsh` `␣Ibrahim` `␣Afrika` `␣Somali` `␣Kenya` `Africa` | `␣München` `␣German` `␣Alonso` `␣José` `␣Munich` `German` | `␣Italian` `Italian` `␣Italy` `Italy` `␣Italians` `␣Italia` |
| L16H9 | change | 38.1 | 1.00 | `.Sin` `_:*` `isVisible` `'''\n` `=====\n` `とう` | `.Sin` `isVisible` `_:*` `'''\n` `=====\n` `とう` | `␣actionTypes` `London` `">(` `_VERTEX` `']!='` `␣ویر` | `␣Thames` `␣Nile` `Kansas` `␣Kansas` `Ark` `␣Egyptians` | `Sony` `␣Colomb` `␣Sony` `␣colomb` `␣Xperia` `Oregon` | `␣Tamil` `␣Tennessee` `␣tamil` `␣Nashville` `␣Florida` `Florida` |
| L0H9 | SNR | 106.1 | 0.71 | `,`* `,[` `:**` `[[` `[` `:[` | `:**` `,` `,[` `[` `[[` `##` | `\u00a0`~ `\u00a0\n`~ `\u00a0ob`~ `\u00a0B`~ `\u00a0C`~ `\u00a0pří`~ | `\u00a0` `\u00a0ob` `\u00a0␣`~ `\u00a0B` `\u00a0tom` `\u00a0\n`~ | `,`* `[` `[[` `**` `:\n\n` `\u0000` | `<` `␣_` `{{` `[[` `,<` `␣_(` |
| L1H19 | SNR | 60.8 | 0.79 | `\u00a0`* `\u00a0␣` `␣\u00a0` `\u00a0\n` `\u00a0\u00a0` `\u00a0s` | `\u00a0` `\u00a0\n` `␣\u00a0` `\u00a0␣` `␣\u00a0\n` `\u00a0\u00a0` | `\u00a0`~ `␣\u00a0` `␣\u00a0␣` `\u00a0␣`~ `␣` `␣'` | `␣\\"` `␣'` `\\")` `␣«` `\\"]` `.mixin` | `\u00a0` `\u00a0\n` `␣\u00a0` `\u00a0\u00a0` `␣\u00a0\n` `\u00a0␣` | `,` `;` `:` `[` `<` `’,` |
| L14H12 | SNR | 54.9 | 0.57 | `␣synonyms` `␣synonym` `,\n` `␣␣\n` `、\n` `:\n` | `␣synonyms` `␣synonym` `,\n` `␣␣\n` `、\n` `،\n` | `␣synonyms` `␣comparisons` `␣synonym` `,\n` `、\n` `:\n` | `␣descriptions` `␣references` `␣synonyms` `:"` `":` `''` | `␣synonyms` `␣synonym` `␣␣\n` `,\n` `␣\n` `␣␣␣\n` | `␣synonyms` `,\n` `␣synonym` `、\n` `␣comparisons` `␣\n` |
| L5H0 | SNR | 51.2 | 0.82 | `␣…` `␣…\n` `…` `␣….` `.\n`* `…\n`* | `␣_` `␣…` `␣...` `␣'` `␣'_` `␣...\n`~ | `␣[…]\n` `␣[…]` `␣…` `␣…\n` `␣…\n\n` `␣[…]\n\n` | `<\|end_of_text\|>` `…\n` `␣[…]\n` `**` `…` `[…` | `␣@` `@`~ `␣(@` `,`* `.@`~ `-` | `␣[…]\n`~* `␣[...` `␣[…]\n\n` `␣\\\\\n` `␣…\n` `␣]\n` |
| L21H30 | SNR | 45.1 | 0.71 | `␣programmes` `␣neighbourhood` `␣programme` `␣organisations` `␣organisation` `␣favourite` | `␣programmes` `␣programme` `␣neighbourhood` `␣favourite` `␣organisations` `␣organisation` | `␣favourite` `␣neighbourhood` `␣favourites` `␣fibre` `␣analysed` `␣favoured` | `␣favourite` `␣honoured` `colour` `Colour` `␣honour` `␣flavour` | `␣behaviors` `␣behavior` `␣ๆ` `␣standardized` `␣whilst` `␣Whereas` | ✗ `␣neighbourhood` `colour` `centre` `Colour` `␣labour` `Behaviour` |

### singular-plural

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L0H9 | change | 95.7 | 1.00 | `,`* `,[` `[[` `[` `:**` `:[` | `:**` `,` `[[` `[` `,[` `##` | `--` `--,` `_`~ `'''` `----` `__`~ | `'` `#`~ `___`~ `~~`~ `␣#(` `**`~ | `,` `[` `[[` `**` `:\n\n` `:**` | `<` `␣_` `_` `[[` `{{` `␣_(` |
| L7H19 | change | 61.9 | 1.00 | `␣...` `␣...\n`* `␣...)` `␣..."\n` `␣\\\n` `␣_\n` | `␣...\n` `␣...` `␣...)` `␣…\n` `␣..."\n` `␣..."` | `␣pretty` `␣folks` `␣very` `␣basically` `␣all` `␣many` | `''` `'s`~ `\ufeff#` `[[`~ `,''` `"`~ | `...\n` `…\n` `.\n`* `␣[…]\n` `\u00a0` `␣...\n` | `␣--` `\u00a0`~ `␣seemingly` `␣utilizing` `␣'` `␣seeming` |
| L4H16 | change | 38.6 | 1.00 | `␣...\n`* `...\n`* `\n`* `\u00a0\n` `.\n`* `…\n`* | `...\n` `␣...\n` `␣[…]\n` `…\n` `.\n` `\n` | `␣_`~ `␣'<`~ `\u00a0م`~ `␣&_` `␣␣` `<small` | `#{@` `]\u200f` `␣#{@` `?"\n\n\n\n` `\u00a0Bf`~ `\u00a0क` | `\n` `\u00a0\n` `\u00a0` `␣...\n` `...\n` `␣\u00a0\n` | `...\n` `,` `.\n` `,\n` `:\n` `*` |
| L2H1 | change | 38.5 | 1.00 | `\u00a0`* `␣[…]\n`* `\u00a0\n` `␣‘` `␣[…]` `‘` | `\u00a0` `\u00a0\n` `␣[…]\n` `␣[…]` `␣\u00a0` `\u00a0\u00a0` | `。\\` `..\\` `).^` `isObject` `␣:\\` `.MixedReality` | `\u00a0Bf`~ `\u00a0क`~ `\u00a0م`~ `\u00a0pří`~ `␣-*` `␣*}` | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `␣...\n` | `''` `␣"^` `␣''(` `:^` `␣"*` `'',` |
| L1H23 | change | 33.5 | 1.00 | `@"` `@\\` `@",` `=@` `"@` `#{@` | `@\\` `@"` `@",` `:@` `=@` `/@` | `␣[…`~ `–`~ `␣[…]`~ `,…`~ `––` `—`~ | `␣\u00ad`~ `\u00ad`~ `…\n`~ `␣…`~ `␣…\n`~ `……`~ | `␣"_"` `␣-\n\n` `␣"_` `___\n\n` `ット` `␣_\n\n` | `\u00a0` `␣….` `␣…` `␣\u00a0` `␣...` `␣.....` |
| L1H3 | SNR | 70.3 | 0.86 | `,`* `,\n` `,\n\n` `:\n\n` `;` `,"` | `,` `,\n` `,\n\n` `:\n\n` `;\n\n` `;` | `␣...\n` `␣[…]...\n` `␣[…]\n`~ `␣@@` `␣—\n` `␣...\n\n` | `␣@`~ `@`~ `«` `»` `␣<<` `␣«` | `,` `:\n\n` `,\n\n` `,\n` `;` `:\n` | `,`~ `:\n\n` `â` `␣[...]\n\n` `,’’` `\u2009` |
| L5H6 | SNR | 52.5 | 0.97 | `?.` `␣'''\n` `?\n` `␣'''` `?` `'?` | `␣'''\n` `␣'''` `?.` `␣##` `␣».` `.`~ | `␣[],` `␣\u200b\u200b` `,`~ `␣...\n\n`~ `␣[[`~ `␣[...`~ | `',` `␣whilst` `␣-,` `␣('` `␣''` `␣guys` | `?\n\n\n\n` `?"\n\n` `:\u000d\n\u000d\n` `?\n\n\n` `KANJI` `?\n\n` | `,` `;` `,\n\n` `,[` `–` `\u200a` |
| L7H17 | SNR | 52.3 | 0.89 | `\u00a0Bf` `\u00a0م` `\u00a0mph` `\u00a0क` `\u00a0`* `␣“` | `\u00a0Bf` `\u00a0`~ `\u00a0م` `\u00a0mph` `␣'_` `ised` | `\u00a0` `␣…\n` `␣..\n` `».\n` `\u00a0t` `\u00a0\n`~ | `\u00a0` `␣…\n` `\u00a0\n` `.\n` `␣.\n` `␣...\n` | `£` `<\|end_of_text\|>`~ `»` `€` `␣words` `}@` | `.\n` `.` `!` `’` `‘` `!\n` |
| L13H22 | SNR | 46.9 | 0.67 | `␣twins` `␣twin` `␣brothers` `␣instead` `␣twice` `␣single` | `␣twins` `␣twin` `␣instead` `␣brothers` `␣twice` `␣sibling` | `␣twins` `␣twin` `␣multiples` `plural` `␣Multiple` `␣brothers` | `<\|end_of_text\|>` `\u00a0\n` `-shared` `plural` `␣multit` `␣simultaneous` | `␣twins` `␣twin` `␣twice` `␣brothers` `␣instead` `␣double` | `␣twice` `␣twins` `␣twin` `␣brothers` `␣after` `␣initially` |
| L15H22 | SNR | 40.8 | 0.62 | `␣identical` `␣individual` `␣Individual` `␣individually` `␣einzel` `individual` | `␣individual` `␣identical` `␣Individual` `␣single` `␣individually` `individual` | `␣individual` `␣single` `␣Individual` `␣individually` `␣solo` `individual` | `␣individual` `␣solo` `␣single` `␣individually` `␣Individual` `␣smaller` | `␣individual` `␣identical` `␣Individual` `individual` `␣single` `␣individually` | `␣individual` `␣Individual` `␣identical` `␣single` `␣individually` `individual` |

### present-past

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L2H1 | change | 107.7 | 1.00 | `␣[…]` `␣[…]\n`* `␣‘` `‘` `–` `’` | `\u00a0` `␣[…]\n` `␣[…]` `\u00a0\n` `␣‘` `\u00a0\u00a0` | `。\\` `␣neighbors` `␣neighborhoods` `␣honored` `-colored` `␣''` | `[[`~ `␣[[`~ `[`~ `,`~ `[/`~ `.`~ | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `…\n` | `␣''(` `␣''` `''` `''\n` `␣"---` `␣"--` |
| L7H17 | change | 97.0 | 1.00 | `␣thaimassage` `\u00a0Bf` `\u00a0mph` `\u00a0م` `\u00a0क` `␣swingerclub` | `␣onwards` `ンプ` `␣humour` `ضی` `:'` `␣'_` | `دواج` `{{` `]][` `'''` `رة` `ρέ` | `{{` `,<` `:\n\n` `:</` `\|\|` `[[`~ | `�` `踏` `.party` `Explanation` `رك` `nThe` | `,` `;` `!` `,'` `,)` `=` |
| L0H29 | change | 92.7 | 1.00 | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `@` `(@` `␣@` `.@` `␣(@` `␣[@` | `‘` `?\n` `'` `?` `,` `–` | `␣—` `s` `-` `␣("` `—` `-"` | `␣'<` `'` `␣'` `',` `␣'_` `:'` |
| L1H23 | change | 50.6 | 1.00 | `@"` `@\\` `@",` `=@` `@(` `#{@` | `@\\` `@"` `@",` `:@` `=@` `/@` | `␣[…` `␣[…]` `␣[…]\n`~ `.` `,…` `–` | `␣{{`~ `{{`~ `␣\\"`~ `␣[[`~ `{{$`~ `={{`~ | `␣"_"` `␣-\n\n` `ット` `τί` `×\n\n` `فهوم` | `\u00a0` `␣…` `␣….` `␣...` `␣\u00a0` `\u00a0\u00a0` |
| L5H30 | change | 39.2 | 1.00 | `␣_{}` `␣\u00a0\u00a0` `<\|end_of_text\|>` `␣\u000d` `␣\u00a0` `\u00a0`* | `<\|end_of_text\|>` `␣\u00a0` `␣_{}` `␣@` `␣\u200b\u200b` `␣\u00ad` | `_Anim` `.Disabled` `かし` `␣маз` `たし` `้น` | `:\n\n`~ `␣\u200b\u200b`~ `[[`~ `'''` `,[`~ `′` | `<\|end_of_text\|>` `␣@}` `␣_$` `␣_{}` `{@` `@Resource` | `␣"{{` `/{{` `␣{{` `<small` `]\u200f` `␣"<` |
| L0H31 | SNR | inf | 0.64 | `␣-` `␣---` `␣("` `␣...` `␣—` `␣"...` | `␣-` `␣---` `␣("` `␣...` `␣—` `␣"...` | `␣---` `␣("` `␣"...` `␣-(` `␣—` `␣"*` | `␣_(` `..."\n\n` `...)\n\n` `␣---` `␣—\n\n` `___\n\n` | `␣---` `␣("` `␣-` `␣-(` `␣"...` `␣-*` | `,\n\n`~ `:\n\n`~ `,`~ `’\n\n`~ `!!!\n\n`~ `---\n\n`~ |
| L0H9 | SNR | 76.5 | 0.92 | `,`* `,[` `[[` `[` `:**` `:[` | `,` `:**` `,[` `[` `[[` `##` | `--`~ `--\n`~ `,\n`~ `–`~ `,`~ `\n`~ | `\n`~ `<\|end_of_text\|>`~ `\u00a0\n`~ `␣[\n`~ `␣,\n` `\u000d\n`~ | `,` `[` `[[` `**` `:\n\n` `,[` | `<` `,` `[[` `{{` `,[` `[` |
| L5H0 | SNR | 76.0 | 0.95 | `␣_` `␣'_` `''` `␣'-` `␣'` `␣‘` | `␣_` `␣'_` `''` `␣'` `\\_` `'` | `•` `»` `«` `!»` `�` `·` | `␣„` `„` `「` `“` `':` `•` | `@` `‘` `•` `-,` `,` `\|` | `.”\n\n` `»\n\n` `•` `␣�` `�` `!”\n\n` |
| L14H12 | SNR | 54.3 | 0.92 | `␣␣\n` `_\n` `␣␣␣\n` `␣_\n` `␣__` `_,\n` | `␣␣\n` `_\n` `␣__` `_,\n` `␣_.` `␣␣␣\n` | `␣–\n\n` `␣once` `␣began` `␣finally` `Began` `␣␣\n` | `Began` `␣began` `␣starttime` `rouw` `␣earliest` `Occurred` | `␣␣\n` `␣␣␣\n` `␣\n` `␣__` `␣␣` `_\n` | `␣␣\n` `␣\n` `␣␣␣\n` `_,\n` `,\n` `␣finally` |
| L5H3 | SNR | 48.3 | 0.86 | `␣−` `<\|end_of_text\|>` `␣[…]` `␣…` `␣[…` `␣….` | `<\|end_of_text\|>` `␣[…]` `␣…` `␣—` `␣−` `␣[…` | `,` `.\n` `,\n` `.` `␣[…]\n` `,[` | `,`~ `\u2005` `—"` `—` `\u2009` `",` | `,[` `:[` `."[` `—"` `).[` `",[` | `␣...\n` `␣[…]\n` `␣…\n` `…\n` `...\n` `[…` |

### country-capital

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L5H1 | change | 49.7 | 1.00 | `␣[…]` `␣[…` `.btnAdd` `␣[-]:` `␣__________________\n\n` `usercontent` | `␣[…` `␣[…]` `␣…`~ `__[` `␣[-]:` `␣[…]\n\n`~ | `␣_` `␣_\n` `<\|end_of_text\|>`~ `\n`~ `␣'` `␣,\n` | `␣[[` `[[` `␣'''` `␣{{` `␣<![` `␣{{{` | `␣[…]...\n` `[…` `␣[@` `␣[...` `...\n\n` `...</` | `…\n\n\n` `␣...\n\n\n\n` `␣[…]...\n` `...</` `...\n\n\n\n` `__[` |
| L17H18 | change | 46.4 | 1.00 | `\u00a0K` `␣[…]\n`* `␣Mexico` `␣Poland` `\u00a0`* `␣Italy` | `\u00a0K` `␣Mexico` `␣[…]\n` `␣Poland` `␣Italy` `\u00a0in` | `␣~` `␣~~` `,…` `␣''` `␣'` `,...` | `␣…\n\n` `\u00a0` `\u00a0z` `␣[…]\n\n` `\u00a0b` `\u00a0je` | `␣\u00a0` `␣^{}` `␣^{[` `␣\u00a0\u00a0` `RefCount` `␣?",` | `<strong` `␣␣` `␣\u000d` `**,` `␣…\n\n` `␣'''` |
| L6H9 | change | 46.3 | 1.00 | `蛛` `♀♀` `␣[-]:` `[@` `くと` `,[` | `,[` `[@` `[],` `",[` `␣^{[` `[].` | `_\n\n` `._\n\n` `._` `␣_` `␣'_` `␣'_` | `._\n` `?\n`~ `._\n\n` `?\n\n` `?'\n\n` `␣'**` | `.\n`~* `:\n` `,` `␣[@` `.\n\n` `!\n`~ | `␣_` `␣'_` `␣"_` `␣'_` `-_` `:_` |
| L11H15 | change | 45.8 | 1.00 | `:\n\n` `:\u000d\n` `:</` `␣^{[` `:**` `:[[` | `:\n\n` `:\u000d\n` `:</` `:[[` `:**` `[[` | `\u00a0Bf` `<\|end_header_id\|>` `AXB` `SFML` `␣ทำให` `?"\n\n\n\n` | `<\|end_header_id\|>` `웃` `%X` `_Native` `%S` `ثار` | `␣[…]\n` `…\n` `<\|end_of_text\|>` `...\n` `[…` `␣##` | `\u00a0` `…` `.` `␣…` `….` `\u200b` |
| L8H14 | change | 43.0 | 1.00 | `<\|end_of_text\|>` `␣...\\` `␣...` `␣...(` `...</` `␣..."\n` | `<\|end_of_text\|>` `␣...` `...</` `␣...(` `␣...\\` `…\n\n\n` | `OffsetTable` `.`~ `!.` `bír` `!!.` `organisation` | `.[`~ `,[`~ `॰` `[c` `",[` `).[` | `␣...` `␣..."\n` `␣...)\n` `␣...\\` `␣...\n` `<\|end_of_text\|>` | `.\n` `!\n` `?\n` `.\n\n\n` `。\n` `.\n\n` |
| L16H25 | SNR | 122.8 | 0.40 | `␣cities` `␣Cities` `␣towns` `Cities` `␣city` `␣town` | `␣cities` `␣Cities` `␣towns` `Cities` `␣city` `␣town` | `␣cities` `␣Cities` `␣city` `␣towns` `Cities` `␣town` | `␣cities` `␣city` `␣town` `␣Cities` `␣towns` `-city` | `␣cities` `␣Cities` `␣towns` `␣city` `Cities` `␣town` | `␣cities` `␣Cities` `Cities` `␣towns` `␣city` `␣town` |
| L15H21 | SNR | 77.1 | 0.52 | `␣cities` `␣hometown` `␣Cities` `␣location` `␣Location` `␣locations` | `␣location` `␣locations` `␣cities` `␣hometown` `␣Location` `␣Cities` | `␣location` `␣locations` `␣Location` `␣cities` `location` `␣Locations` | `␣sans` `␣without` `␣centerpiece` `␣вок` `街` `␣downtown` | `␣location` `␣locations` `␣cities` `␣Location` `␣hometown` `␣Locations` | `␣location` `␣locations` `␣cities` `␣Cities` `␣Location` `␣hometown` |
| L3H16 | SNR | 68.7 | 0.97 | `“` `•` `·` `�` `␣·` `␣•` | `“` `␣“` `␣·` `␣•` `•` `�` | `s` `sburg` `␣\\(` `ς` `sah` `\n`~ | `␣stash` `␣savvy` `␣nuanced` `␣tasked` `_________________\n\n` `␣whispers` | `␣“` `”` `“` `•` `\u00a0`~ `.`~ | `\n` `␣...\n` `...\n` `\u00a0`~ `␣…\n`~ `…\n`~ |
| L6H6 | SNR | 68.6 | 0.92 | `␣-` `␣--` `␣---` `␣'` `--` `␣"--` | `␣--` `␣-` `␣---` `␣'--` `--` `␣'` | `\u00a0` `\u00a0\u00a0` `␣("` `␣"\n` `\u00a0␣` `␣\u00a0`~ | `␣--` `␣-` `--`~ `)--` `␣my` `␣folks` | `␣--` `--` `␣-` `---` `␣!\n` `␣'` | `",` `".\n\n` `!"\n\n` `").\n\n` `',` `,"` |
| L4H7 | SNR | 59.6 | 0.89 | `␣\\\\\n` `...\n`* `␣[…]\n`* `…\n`* `␣...\n`* `␣''\n` | `␣\\\\\n` `␣[…]\n` `…\n` `...\n` `␣[[` `␣'''` | `␣cities` `␣city` `␣##` `**` `##` `␣\\(` | `._\n` `:**` `**:` `␣**` `!\n\n` `**,` | `␣\\\\\n` `␣'''` `␣[[` `␣\|\|\n` `␣'''\n` `[[` | `␣_` `␣city` `␣\\(` `␣cities` `␣##` `␣**` |

### country-currency

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L0H30 | change | 203.6 | 1.00 | `␣-` `␣...` `␣---` `␣("` `␣*` `␣—` | `␣-` `␣...` `␣---` `␣("` `␣*` `␣—` | `\u00a0`~ `␣‘`~ `.\n`~ `?\n`~ `\u00a0\u00a0`~ `'.\n` | `"@` `␣\\"` `␣@` `␣\\'` `␣'@` `.@`~ | `\u00a0\n` `\u00a0` `\u00a0\n\n` `␣\n` `␣..."\n` `.\n`* | `s` `␣^{[` `␣<![` `\u2002` `␣\ue075` `␣\ue964` |
| L0H1 | change | 90.4 | 1.00 | `.` `.\n`* `\n`* `,\n` `,`* `—` | `.` `—` `\n` `——` `,` `,\n` | `␣@[` `␣[@` `.@` `␣@` `[@` `␣@_` | `␣'_` `_<` `␣␣` `_${` `␣'<` `␣"_` | `.` `—` `␣—` `——` `,` `*` | `␣what` `␣why` `␣_`~ `␣؟` `␣WHAT` `␣WHY` |
| L13H4 | change | 78.8 | 1.00 | `␣[…]\n`* `␣ISBN` `[…` `␣[…` `␣[…]\n\n` `<\|end_of_text\|>` | `␣sperma` `issan` `ẩm` `␣cialis` `␣frauen` `␣Levitra` | `ationToken` `ónico` `алом` `�m` `lluminate` `데이트` | `␣caffeine` `␣nicotine` `␣lipstick` `␣powdered` `infeld` `␣pornography` | `␣arab` `␣sperma` `␣''` `␣cialis` `␣sildenafil` `ẩm` | `␣nicotine` `␣estrogen` `␣perfume` `ADOR` `␣adul` `␣contraception` |
| L18H8 | change | 66.3 | 1.00 | `␣counties` `␣tribes` `stocks` `␣catalogs` `␣fleets` `␣villages` | `␣counties` `stocks` `␣tribes` `␣fleets` `pickup` `␣stocks` | `�` `isphere` `␣both` `prech` `ラック` `ervers` | `␣there` `␣here` `␣therein` `there` `␣dort` `␣THERE` | `curacy` `rů` `erp` `ields` `実` `.unsplash` | `␣there` `␣THERE` `␣here` `there` `␣There` `There` |
| L2H16 | change | 55.9 | 1.00 | `␣…\n` `…\n`* `␣[…]\n`* `␣...\n`* `...\n`* `…\n\n` | `...\n` `…\n` `␣[…]\n` `␣…\n` `␣...\n` `…\n\n` | `_<` `␣な` `":\n\n` `τί` `___\n\n` `"<` | `␣''\n` `␣?\n`~ `␣—\n`~ `''"` `␣(\n` `␣"\n` | `.\n`* `\u200b` `?\n` `:\n` `;\n` `.` | `...\n\n` `...\n\n\n` `...',\n` `(...)\n` `...\n` `...)\n` |
| L4H18 | SNR | 180.9 | 0.87 | `.\n`* `,\n` `…\n`* `.` `...\n`* `..\n` | `.\n` `,\n` `…\n` `.` `!\n` `...\n` | `.\n` `.` `,` `–` `’` `’s` | `.` `,` `.\n` `,\n` `’` `!` | `.\n`* `.` `’` `”` `,\n` `–` | `.btnClose` `␣...`~ `�다` `oldem` `␣prům` `␣člov` |
| L16H25 | SNR | 156.9 | 0.57 | `␣currencies` `orthand` `␣symbols` `␣�` `␣materials` `␣Cherokee` | `orthand` `␣currencies` `␣symbols` `␣Cherokee` `␣�` `姓` | `orthand` `␣currencies` `␣Cherokee` `␣symbols` `␣�` `␣Greek` | `␣symbols` `␣Symbols` `␣symbol` `␣currencies` `␣gunfire` `␣firearm` | `orthand` `␣currencies` `␣symbols` `␣�` `␣materials` `␣Cherokee` | `␣symbols` `␣currencies` `␣Standard` `␣‘` `␣Symbols` `␣Symbol` |
| L2H30 | SNR | 77.7 | 0.95 | `\\"` `␣>>` `.\n`* `␣>>>` `>>` `.` | `␣>>` `>>` `␣>>>` `\\"` `.` `.\n` | `\u00a0` `\u00a0\n` `@` `\u00a0␣\u00a0` `␣@` `\u00a0␣` | `:**` `'''` `,$` `␣'$` `!\n\n\n\n` `{$` | `@` `>>` `␣>>` `\\u` `»` `\\"` | `—` `—a` `—the` `␣^{[` `—you` `,`~ |
| L13H6 | SNR | 66.9 | 0.97 | `...\n`* `␣[…]...\n` `␣__________________` `␣<` `␣Which` `␣http` | `␣[…]...\n` `...\n` `..\n` `...</` `..` `...\n\n\n\n` | `CLUD` `␣\\(` `␣caffeine` `␣juice` `␣oil` `␣_` | `␣saline` `ۀ` `asil` `␣acupuncture` `istrates` `␣medic` | `...\n` `..\n` `␣\\` `␣<<` `..` `␣[…]...\n` | `␣<<` `...\n` `…\n` `..\n` `…` `..` |
| L6H11 | SNR | 61.7 | 0.79 | `\u200d` `,.\n\n` `\u202f` `».\n\n` `ा।\n\n` `\u2005` | `\u200d` `‑` `\u202f` `ा।\n\n` `\u2005` `,.\n\n` | `\u2005` `‑` `␣^{[`~ `‐` `॰` `。\n\n` | `».\n` `。\n` `».\n\n` `।\n` `«` `().\n` | `ा।\n\n` `».\n\n` `\u200d` `␣Initialise` `Colour` `colour` | `␣pretty` `␣folks` `␣hubby` `␣maybe` `␣kids` `␣kinda` |

### landmark-country

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L1H20 | change | 30.3 | 1.00 | `\u00a0`* `\u00a0\n` `\u00a0\u00a0` `\u00a0␣` `\u00a0\u00a0\n` `\u00a0m` | `\u00a0` `\u00a0\n` `\u00a0\u00a0` `\u00a0␣` `\u00a0\u00a0\n` `␣` | `_\n\n` `␣'_` `__\n\n` `._\n\n` `?\n\n\n\n` `␣\\'` | `␣[…]\n\n` `…\n\n` `……\n\n` `\n\n` `␣@@` `␣[@` | `\u00a0` `\u00a0\n` `\u00a0␣` `\u00a0\u00a0` `\u00a0\u00a0\n` `␣\u00a0␣` | `␣\u00ad` `\u00a0` `\u00ad` `\u2002` `\u2005` `\u000d` |
| L2H16 | change | 26.5 | 1.00 | `…\n`* `␣[…]\n`* `,`* `...\n`* `¬` `...\n\n` | `…\n` `␣[…]\n` `...\n` `,` `␣[…]\n\n` `…\n\n` | `:\n\n` `_,` `__,` `:_` `,_` `'_` | `--` `)--` `--,` `,`~ `␣--` `␣"_` | `\u200b` `,` `.\n` `.` `;` `,”` | `...\n\n` `...\n` `...\n\n\n` `\n`~ `...)\n` `...">\n` |
| L2H8 | change | 23.3 | 1.00 | `␣_` `-_` `␣!_` `␣'_` `=_` `␣-*` | `␣_` `-_` `␣!_` `=_` `␣'_` `␣-*` | `.` `**` `,`~ `:**` `,”` `’s` | `,` `.` `–` `.[` `,[` `.\n` | `":\n\n` `:\n\n` `".\n\n` `?"\n\n` `：\n\n` `':\n\n` | `␣@` `␣[@` `.@` `␣@[` `␣@(` `␣\\@` |
| L1H1 | change | 23.1 | 1.00 | `BindingUtil` `␣--` `␣''` `$__` `SFML` `␣_` | `␣--` `BindingUtil` `SFML` `␣\\"` `.btnSave` `CCCCCC` | `{{` `{{$` `/{{$` `[[`~ `␣{{$` `␣[[` | `␣[@` `.@` `[@` `[[` `␣@@` `&#` | `␣--` `کیل` `**\n\n` `␣--\n` `␣-` `sched` | `␣[[` `[[` `␣'''` `␣([[` `'''` `{{` |
| L1H16 | change | 22.8 | 1.00 | `␣('` `␣'{` `␣’` `␣'<` `␣'(` `␣'_` | `␣'<` `␣'{` `␣{\\` `␣('` `␣'_` `␣''` | `.\n` `?\n` `␣‘` `␣.\n` `␣\u200b` `␣[…` | `␣[…]\n`* `.\n` `\u00a0`* `…\n` `Â` `␣…\n` | `␣'<` `␣{\\` `␣_` `␣'{` `␣('` `␣'_` | `␣('` `␣(` `␣(�` `␣("` `␣nuest` `␣({` |
| L0H2 | SNR | 90.1 | 0.95 | `**\n\n` `)\n\n` `,\n\n` `\n\n` `:\n\n` `页面存档备份` | `**\n\n` `)\n\n`~ `»\n\n` `"\n\n` `页面存档备份` `■■` | `,` `,[` `[` `â` `:[` `;` | `␣\\"` `--` `\\"` `\u00a0`~* `\u00a0␣` `\\u` | `×\n\n` `SFML` `␣{{--<` `بواسطة` `กระท` `␣%"` | `**\n\n` `[[` `页面存档备份` `[` `␣[@` `:\n\n` |
| L1H4 | SNR | 66.3 | 0.97 | `␣...` `␣*` `␣>>>` `␣-->` `␣.....` `␣___` | `␣...` `␣*` `\u00a0` `␣......` `␣.....` `␣>>>` | `——` `␣<!--` `␣→` `---\n\n` `␣---` `…\n\n\n` | `,` `‘` `’` `–` `’,` `’s` | `␣...` `␣...\n` `␣......` `␣..."\n` `␣.....` `␣..\n` | `[[` `␣[@` `@[` `[@` `{{` `␣@[` |
| L1H19 | SNR | 41.2 | 0.92 | `\u00a0`* `s` `\u00a0\n` `\u00a0␣` `\u00a0\u00a0` `␣...` | `s` `\u00a0`~ `␣...\n` `␣...` `...\n` `\u00a0\n`~ | `[` `<` `,[` `_` `[[` `,`~ | `[[` `[` `<` `{{` `##` `[/` | `\u00a0` `\u00a0\n` `␣\u00a0` `\u00a0\u00a0` `␣...` `␣` | `,` `[` `[[` `<` `,[` `;` |
| L3H16 | SNR | 37.6 | 0.95 | `“` `␣·` `•` `”` `�` `·` | `“` `␣“` `␣·` `”` `�` `‘` | `␣connexion` `␣centres` `␣programme` `␣programmes` `␣organisation` `␣behaviour` | `␣neighbouring` `␣programme` `␣favourite` `␣neighbour` `␣labour` `␣centre` | `.` `”` `␣“` `@` `“` `.\n` | `␣[…]\n`* `␣…\n` `…\n` `␣...\n` `...\n` `\u00a0` |
| L0H1 | SNR | 34.5 | 0.86 | `.` `.\n`* `,\n` `\n`* `—` `,`* | `.` `\n` `,\n` `—` `——` `.\n` | `——` `␣—` `—` `,`~ `,\n` `␣—\n` | `,` `——` `,[` `.,` `!,` `————` | `.` `—` `␣—` `——` `,` `\n` | `␣what` `␣_` `\u00a0`~ `␣why` `␣how` `␣Why` |

### park-country

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L1H4 | change | 69.1 | 1.00 | `␣...` `␣*` `␣>>>` `␣.....` `␣-->` `␣......` | `␣...` `␣*` `\u00a0` `␣......` `␣.....` `␣>>>` | `…\n\n` `‐` `…` `…\n` `—` `,…` | `\u00a0` `\u00a0\n` `‐` `␣‘` `␣…\n` `–` | `␣...\n` `␣...` `␣..."\n` `␣......` `␣..\n` `␣.....` | `[[` `[…` `␣[@` `,[` `[@` `␣@[` |
| L2H28 | change | 63.7 | 1.00 | `␣_` `,,` `-_` `."\n\n` `!"\n\n` `":\n\n` | `":\n\n` `:\n\n` `,,` `：\n\n` `):\n\n` `."\n\n` | `...\n\n` `…\n\n`~ `_\n\n` `_\n` `..."\n\n` `...</` | `…\n` `␣[…]\n` `…\n\n` `␣…\n` `␣[…]\n\n` `...\n` | `BindingUtil` `␣supposed` `ayed` `␣till` `␣splitted` `wards` | `■` `),\n\n` `\u0000` `{{` `:\n\n` `页面存档备份` |
| L1H20 | change | 60.7 | 1.00 | `\u00a0`* `\u00a0\n` `\u00a0\u00a0` `\u00a0␣` `\u00a0m` `\u00a0\u00a0\n` | `\u00a0` `\u00a0\n` `\u00a0␣` `\u00a0\u00a0` `\u00a0\u00a0\n` `␣` | `␣'_` `__\n\n` `._\n\n` `?\n\n\n\n` `。\\` `?\\` | `␣'_` `ा।\n\n` `␣'<` `。\\` `','` `?\\` | `\u00a0` `\u00a0\n` `\u00a0␣` `\u00a0\u00a0\n` `␣\u00a0␣` `\u00a0␣\u00a0` | `\u00a0` `␣\u00ad` `\u00a0\n` `\u000d` `\u00ad` `\u2005` |
| L4H31 | change | 55.0 | 1.00 | `,`* `:\n\n` `:\n\n\n` `[[` `:\n` `,[` | `,` `[[` `",` `,,` `:\n\n` `,[` | `␣''` `'.\n` `''` `}'` `"'` `␣freaking` | `␣''` `\u00a0क`~ `␣"` `\u00a0kW`~ `τί` `␣"'` | `,` `--` `--,` `!\n\n` `.\n\n` `,,` | `\u00a0` `␣\u00a0` `\u00a0kW` `\u00a0b` `\u00a0d` `\u00a0in` |
| L2H9 | change | 46.7 | 1.00 | `.…\n\n` `␣_\n` `？”\n\n` `\u00a0\n\n` `␣${\n` `␣…\n\n` | `.…\n\n` `，\n\n` `…"\n\n` `….\n\n` `？”\n\n` `…\n\n\n\n` | `,` `[[` `.@` `,[` `@` `,@` | `,` `[[` `,[` `{{` `:[` `(@` | `␣'_` `␣_` `␣_\n` `__\n` `␣_\n\n` `␣__________________` | `<\|end_of_text\|>` `;\n` `\u00a0\n` `−` `;` `␣\n` |
| L0H2 | SNR | 137.0 | 0.97 | `**\n\n` `)\n\n` `,\n\n` `\n\n` `:\n\n` `页面存档备份` | `**\n\n` `)\n\n`~ `»\n\n` `"\n\n` `×\n\n` `%)\n\n` | `\u00a0` `\u00a0␣` `‐` `␣[…]\n\n` `\u00a0\u00a0` `\u000d` | `\u00a0` `\u00a0␣` `\u00a0\u00a0` `\u00a0\n` `␣.\n` `.\n` | `×\n\n` `SFML` `␣{{--<` `بواسطة` `กระท` `␣จำ` | `**\n\n` `␣[@` `页面存档备份` `',` `_[` `[[` |
| L1H19 | SNR | 80.2 | 0.95 | `\u00a0`* `\u00a0␣` `\u00a0\u00a0` `␣...` `\u00a0\n` `s` | `\u00a0` `␣...\n` `s` `␣...` `...\n` `␣..."\n` | `s` `",` `y` `e` `".\n` `t` | `...`~ `"...` `..."` `....` `",` `".` | `\u00a0` `\u00a0\n` `␣\u00a0` `\u00a0\u00a0` `␣...` `␣` | `[` `:,` `<` `,` `-[` `-,` |
| L2H1 | SNR | 72.6 | 0.67 | `\u00a0`* `␣[…]\n`* `␣[…]` `␣‘` `‘` `’` | `\u00a0` `␣[…]\n` `\u00a0\n` `␣\u00a0` `␣[…]` `\u00a0\u00a0` | `␣‘` `␣\u00a0` `\u00a0`~ `‘` `␣“` `␣[…]\n`~ | `\u00a0`~ `\u00a0\n`~ `␣\u00a0` `␣...\n`~ `␣\u00a0\n`~ `\u00a0␣`~ | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `…\n` | `␣@"\n` `␣"---` `␣@"` `@"` `␣---\n` `"@` |
| L13H6 | SNR | 68.8 | 0.92 | `␣__________________` `␣British` `␣What` `␣Which` `␣Why` `␣Japan` | `␣__________________` `␣What` `␣__________________________________` `␣______` `␣Which` `␣Why` | `␣Africa` `␣--` `␣United` `␣Pakistan` `␣Bangladesh` `␣Somalia` | `␣---` `␣--` `␣Outside` `,__` `␣----` `.Companion` | `␣__________________` `␣What` `␣Why` `␣British` `␣Which` `␣Is` | `␣What` `␣__________________` `␣Why` `␣British` `␣Which` `␣--` |
| L6H29 | SNR | 67.2 | 0.92 | `␣defence` `␣goddess` `␣Newcastle` `␣herself` `␣@` `␣Britain` | `␣goddess` `␣@` `␣throne` `␣japan` `␣earth` `␣supreme` | `␣...\n` `...\n` `␣[…]\n` `␣[...` `␣\\\\\n` `␣[…]...\n` | `\u00a0\n` `␣...\n` `␣[…]\n` `␣…\n` `…\n` `...\n` | `␣@` `?\n` `␣#{@` `.\n` `␣____` `.@` | `.Toolkit` `␣(?)` `␣herself` `␣(` `␣(!` `␣ولك` |

### product-company

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L3H11 | change | 20.3 | 1.00 | `␣choices` `␣kinda` `␣AB` `␣gonna` `␣fierce` `␣teammates` | `␣AB` `␣choices` `␣swiftly` `␣alike` `␣@` `␣similarly` | `\u00a0Bf` `\u00a0pří` `\u00a0tom` `\u00a0क` `\u00a0`~ `\u00a0C` | `='` `>'` `','` `␣'_` `蛛` `':` | `[A` `␣@[` `␣$$` `..\n` `␣@` `␣selfies` | `␣…` `␣presently` `\u00a0pří` `␣...` `␣@` `\u00a0`~ |
| L6H6 | change | 20.3 | 1.00 | `␣--` `)--` `␣'--` `␣--\n\n` `--` `␣---` | `␣--` `␣'--` `␣--\n\n` `␣--\n` `␣---` `␣''` | `␣...\n` `␣\n` `␣…\n` `␣...\n\n` `␣..."\n` `␣[…]\n`~* | `␣[…]\n\n` `␣…\n\n` `␣[…]\n`~ `␣…\n` `…\n\n`~ `…\n\n\n` | `--` `\u00ad` `␣--` `---` `␣’` `)--` | `:\n\n` `…\n\n` `,\n\n` `,` `␣\n\n` `,[` |
| L3H2 | change | 18.1 | 1.00 | `.@` `␣@[` `␣[@` `@` `…\n\n` `␣@` | `␣@[` `.@` `␣[@` `[@` `…\n\n` `️` | `\u00a0mph` `\\")` `␣ๆ` `fragistics` `...\\` `\u00a0mi` | `—` `\u00a0`~ `—"` `,`~ `\u00ad` `,"` | `@` `␣@` `.@` `␣@[` `(@` `␣@@` | `.` `..` `...` `,...` `.\n` `!..` |
| L5H30 | change | 18.0 | 1.00 | `␣\u00a0` `\u00a0`* `␣\u00a0\u00a0` `\u00a0\u00a0` `␣\u00ad` `<\|end_of_text\|>` | `␣\u00a0` `\u00a0` `\u00a0\u00a0` `␣\u00a0\u00a0` `␣\u00ad` `␣\u200b` | `␣…` `␣…\n`~ `␣...` `␣[…]`~ `␣[…]\n`~* `␣[...` | `␣…`~ `␣etc` `␣[…]`~ `␣___` `␣\\(` `␣teh` | `\u00a0` `␣\u00a0` `<\|end_of_text\|>` `\u00a0\u00a0` `␣\u00ad` `␣\u00a0\u00a0` | `␣…\n` `␣[…]\n`~* `␣—\n` `␣[…]`~ `␣(...` `␣...\n`~ |
| L6H10 | change | 17.1 | 1.00 | `.\n`* `.`* `\u00a0`* `\u00a0\n` `␣·` `!\n` | `.\n` `.` `\u00a0` `�` `”` `.”` | `␣merely` `␣incess` `␣‐` `␣nour` `␣aggreg` `␣intriguing` | `␣folks` `␣guys` `␣pretty` `␣creepy` `␣savvy` `␣kids` | `・・・\n\n` `␣_(` `,@` `……\n\n` `␣__(` `␣_:` | `␣like` `␣ones` `␣likes` `␣different` `␣got` `␣behaviors` |
| L3H16 | SNR | 51.1 | 0.86 | `•` `“` `.`* `”` `.\n`* `·` | `“` `\u00a0` `␣·` `”` `␣“` `•` | `.\n` `?\n` `\u00a0`~ `%.\n` `.`~ `␣.\n` | `\u00a0`~ `␣colorful` `\u00a0␣` `␣colors` `␣honors` `\u00a0␣\u00a0` | `.\n`* `.` `”` `\u00a0` `\ufeff` `,”` | `\u00a0` `.\n` `...\n` `␣...\n` `....\n` `?\n` |
| L4H18 | SNR | 47.9 | 0.97 | `.\n`* `!\n` `...\n`* `..\n` `?\n` `,\n` | `.\n` `!\n` `...\n` `?\n` `…\n` `..\n` | `␣Neighborhood` `—is` `␣neighborhoods` `␣neighborhood` `␣Harbor` `␣Behavior` | `␣utilizing` `␣utilizes` `␣societal` `␣incredibly` `␣accountability` `␣advancements` | `.\n`* `\u00a0`~ `”` `’` `–` `?\n` | `<\|end_header_id\|>` `.btnClose` `.btnSave` `BindingUtil` `.btnDelete` `.mixin` |
| L1H19 | SNR | 45.7 | 0.95 | `\u00a0`* `\u00a0␣` `\u00a0s` `\u00a0\n` `␣\u00a0` `\u00a0\u00a0` | `\u00a0` `\u00a0\n` `␣\u00a0` `␣...\n` `␣\u00a0\n` `\u00a0␣` | `␣�` `␣Â` `␣â`~ `␣Ã` `<\|end_of_text\|>`~ `Â`~ | `\u00a0`~ `␣\u00a0`~ `\u00a0Bf` `\u00a0ob`~ `\u00a0क`~ `\u00a0miles`~ | `\u00a0` `\u00a0\n` `␣\u00a0` `\u00a0\u00a0` `␣\u00a0\n` `\u00a0␣` | `.\n` `!\n` `.\n\n` `,` `;\n` `?\n` |
| L4H4 | SNR | 45.3 | 0.71 | `\u00a0`* `␣...\n`* `\u00a0\u00a0` `...\n`* `\u00a0\n` `\u00a0␣` | `\u00a0` `\u00a0\u00a0` `...\n` `␣...\n` `\u00a0\n` `\u00a0␣` | `\u00a0` `\u00a0\u00a0` `\u00a0\n` `\u00a0␣` `␣\u00a0` `\u00a0\u00a0\u00a0` | `\u00a0` `\u00a0\n` `\u00a0\u00a0` `␣\u00a0` `\u00a0␣` `␣\u00a0\n` | `\u00a0` `\u00a0\u00a0` `\u00a0␣` `\u00a0\n` `␣\u00a0` `\u00a0in` | `–` `␣^{[` `␣“[` `‘` `’` `␣[…]` |
| L2H30 | SNR | 35.0 | 0.97 | `␣>>` `.\n`* `\u00a0`* `␣>>>` `.`* `>>` | `␣>>` `␣>>>` `>>` `\\"` `#` `\\u` | `␣[…]...\n` `»\n` `␣»\n` `␣【` `␣[[`~ `␣&#` | `␣'<` `,[`~ `␣'[` `![` `:\n\n\n` `␣'{` | `␣>>` `\\u` `\\"` `>>` `@` `␣>>>` | `,[` `␣[[` `[[` `…\n\n` `,\n\n` `[…` |

### next_item

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L16H9 | change | 25.1 | 1.00 | `'''\n` `=====\n` `岛` `␣[["` `이터` `␣nodeName` | `이터` `'''\n` `=====\n` `岛` `��` `">-->\n` | `␣actionTypes` `">(` `']!='` `...");\n` `_VERTEX` `»,` | `␣Chile` `␣Charlotte` `␣Newcastle` `␣Auckland` `␣Santiago` `␣Glasgow` | `Sony` `␣Sony` `␣Colomb` `␣Scala` `».\n` `␣colomb` | `␣Tamil` `␣Tampa` `␣Cleveland` `␣tamil` `␣Chennai` `␣Nintendo` |
| L1H3 | change | 21.8 | 1.00 | `,`* `,\n\n` `:\n\n` `,\n` `:\n` `,"` | `,` `,\n\n` `:\n\n` `,\n` `;\n\n` `;` | `␣'_` `␣'<` `␣_` `_\n\n` `␣'[` `␣''` | `␣__` `␣\u200b`~ `␣['` `␣~` `␣[/`~ `␣-->` | `,`* `:\n\n` `,\n\n` `,\n` `;` `:\n` | `,` `:\n\n` `,’’` `:\u000d\n` `\u0000` `‐` |
| L2H2 | change | 20.8 | 1.00 | `␣คำ` `.btnClose` `␣neighborhoods` `<\|end_header_id\|>` `WXYZ` `.dtp` | `\u00a0Bf` `␣_` `\u00a0mph` `␣neighborhoods` `#__` `\u00a0क` | `...\n` `&\n` `...)\n` `...` `&` `␣...\n` | `␣[…]\n` `.\n` `**\n` `␣[…]\n\n` `␣[…]` `.` | `:''` `''.` `"):` `andır` `").\n\n` `".\n\n` | `␣[…]\n`* `.\n` `…\n` `[…` `.` `,\n` |
| L4H17 | change | 19.1 | 1.00 | `,`* `,\n` `[…` `␣[…]\n`* `;` `…\n`* | `,` `␣[…]\n` `[…` `…\n` `,\n` `…\n\n` | `␣''` `␣„` `␣\\'` `␣『` `␣‐` `␣\\"` | `.\n`~ `â` `␣â` `.[`~ `—`~ `␣Î` | `␣[…]...\n` `␣[…]` `␣[…]\n` `\n` `␣[...` `␣…` | `␣'_` `␣''` `␣\\"` `␣؟` `␣?.` `␣な` |
| L3H3 | change | 18.7 | 1.00 | `␣[@` `{{` `[[` `␣@@` `.@` `–` | `[[` `{{` `␣[@` `␣@@` `.@` `␣{{` | `␣[…]\n`~ `␣...\n`~ `␣…\n`~ `␣[…]\n\n`~ `␣\n` `[]\n` | `␣[…]\n`~ `␣...\n`~ `␣\n` `␣…\n`~ `\u000d`~ `␣[…]\n\n`~ | `␣[…]\n` `␣...\n` `␣…\n` `␣\n` `...\n` `␣[…]\n\n` | `␣[…]\n`* `\u00a0\n` `␣...\n` `.\n` `␣…\n` `\u00a0`* |
| L2H1 | SNR | 28.4 | 0.92 | `␣[…]\n`* `\u00a0`* `␣[…]` `␣‘` `‘` `␣\u00a0` | `\u00a0` `␣[…]\n` `␣[…]` `␣\u00a0` `␣‘` `\u00a0\n` | `␣'_` `␣'` `␣'\\` `'\\` `␣'"` `\u00a0pří`~ | `。\\` `..\\` `␣'\\`~ `␣'<`~ `␣\\'`~ `␣...\\`~ | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `…\n` | `␣''` `␣"__` `␣''(` `__\n` `''` `␣"---` |
| L2H16 | SNR | 24.6 | 0.40 | `␣[…]\n`* `\u00a0\n` `␣[…]` `␣…\n` `…\n`* `␣[…]\n\n` | `␣[…]\n` `␣…\n` `\u00a0\n` `…\n` `␣[…]` `<\|end_of_text\|>` | `␣[…]\n` `␣[…]` `.\n` `\u00a0\n` `\u00a0`* `␣…\n` | `\u00a0`* `\u00a0\n` `.\n` `\u00a0\u00a0\n` `␣\u00a0\n`~ `\u00a0B` | `.\n`* `\u200b` `.` `␣[…]\n` `␣\u200b` `”` | `...\n` `\n` `␣...\n` `<\|end_of_text\|>` `'\n` `...)\n` |
| L5H0 | SNR | 23.3 | 0.79 | `␣...` `.\n`* `␣...\n`* `&nbsp` `...\n`* `␣'''` | `␣...` `&nbsp` `␣...\n` `␣''` `<br` `␣....` | `␣...\n` `␣[…]\n` `␣[...]` `␣[...` `␣[…]` `...\n` | `␣ๆ` `␣unfavor` `␣unfavorable` `␣García` `␣—\n` `␣Behavior` | `␣Archived` `@`~ `,...` `....` `...,` `www` | `␣''\n` `␣[]\n` `␣'\n` `''\n` `␣[\n` `␣]\n` |
| L7H25 | SNR | 20.0 | 0.82 | `<small` `?"\n\n\n\n` `␣"{{` `。<` `␣_\u000d\n` `�建` | `<small` `?"\n\n\n\n` `␣"{{` `。<` `�建` `\u00a0Bf` | `\u00a0Bf` `�建` `\u00a0क` `\u00a0kW` `\u00a0mph` `\u2005` | `\u00a0Bf` `�建` `\u00a0mph` `\u00a0क` `\u00a0kW` `<small` | `␣@` `␣--` `:\n` `@` `--` `**` | `\u00a0Bf` `␣[…]`~ `\u2005` `\u00a0kW` `␣[…]\n`~* `\u00a0z` |
| L1H23 | SNR | 18.6 | 0.75 | `@"` `@\\` `@",` `#{@` `=@` `@show` | `@\\` `@"` `@",` `=@` `:@` `#{@` | `\u00a0Bf`~ `\u00a0K`~ `\u00a0E`~ `\u00a0B`~ `\u00a0v`~ `\u00a0s`~ | `␣@@`~ `␣@`~ `␣@_`~ `␣\\@`~ `‐`~ `@d`~ | `␣"_"` `␣-\n\n` `ット` `τί` `@"` `.listBox` | `\u00a0`* `␣…` `␣….` `␣\u00a0` `␣...` `␣......` |

### prev_item

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L2H28 | change | 18.0 | 1.00 | `␣stuff` `␣comfy` `�` `␣�` `ww` `--;\n\n` | `�` `␣�` `␣•` `•` `␣stuff` `\u00ad` | `\u00a0` `\u00a0\n` `\u00a0\u00a0` `␣\u00a0` `\u00a0␣` `␣\u00a0\n` | `\u00a0`~ `\u00a0\n` `\u00a0\u00a0` `␣\u00a0\n` `\u00a0␣` `\u00a0\u00a0\n` | `\u00a0` `\u00a0\u00a0` `\u00a0\n` `␣\u00a0` `\u00a0␣` `\u00a0t` | `■` `␣■` `<\|end_of_text\|>` `\u00ad` `,@` `␣�` |
| L1H17 | change | 16.6 | 1.00 | `␣?",` `s` `␣'-` `@",` `␣++;\n` `#__` | `s` `␣?",` `'',` `␣''` `␣'"` `$",` | `\u00a0Bf` `\u00a0`~ `␣\u00a0` `\u00a0д` `\u00a0м` `␣******************************************************************************/\n` | `\u00a0`~ `\u00a0pří` `\u00a0Bf` `\u00a0C` `␣...` `\u00a0E`~ | `'',` `":\n\n` `␣?",` `␣'"` `s` `?"\n\n` | `␣@` `␣@@` `@` `\u00a0␣\u00a0` `@@` `␣\u00a0` |
| L1H3 | change | 15.9 | 1.00 | `,`* `:\n\n` `,\n\n` `,\n` `;\n\n` `;` | `,` `:\n\n` `,\n\n` `,\n` `;\n\n` `;` | `␣\n\n` `s` `)'` `␣'<` `''` `')` | `...\n\n`~ `...\n`~ `␣...\n\n`~ `␣...\n`~ `…\n\n`~ `…\n`~ | `,`* `:\n\n` `,\n\n` `,\n` `;` `:\n` | `:\n\n` `,` `;\n\n` `,\n\n` `,’’` `:\u000d\n` |
| L5H5 | change | 14.1 | 1.00 | `␣[…]` `␣[…` `␣[…]\n`* `␣[…]\n\n` `␣[...]` `[…]` | `␣[…]` `␣[…]\n` `␣[…` `␣[…]\n\n` `[…` `␣[…]...\n` | `',` `','` `='` `\\',` `␣'` `␣\\'` | `,`~ `:\n\n`~ `).\n\n`~ `%).\n\n`~ `!\n\n`~ `-style` | `␣_` `␣'_` `␣&_` `._\n` `␣?\n` `._\n\n` | `␣_` `␣pretty` `3` `2` `␣PR` `1` |
| L10H3 | change | 14.0 | 1.00 | `␣NYC` `␣but` `␣However` `␣however` `␣But` `␣amazing` | `␣but` `␣However` `␣amazing` `␣NYC` `␣however` `␣But` | `_` `␣maybe` `:\n` `␣_` `␣possibly` `␣etc` | `␣'''` `;\n` `.\n`~ `’’` `:\n` `''\n` | `␣...` `␣...)` `ố` `QRS` `␣connexion` `\u00a0Bf` | `␣[[` `[[` `...\n\n\n` `...\n\n` `…\n\n` `\u2005` |
| L1H23 | SNR | 27.1 | 0.75 | `@"` `@\\` `@",` `#{@` `=@` `@show` | `@\\` `@"` `@",` `=@` `#{@` `:@` | `\u00a0K`~ `\u00a0ob`~ `\u00a0N` `\u00a0in`~ `\u00a0E`~ `\u00a0L`~ | `...\n`~ `..\n`~ `..."\n`~ `"...`~ `".\n`~ `.\n`~ | `␣"_"` `@"` `τί` `ット` `␣-\n\n` `.listBox` | `\u00a0` `␣….` `␣\u00a0` `␣…` `\u00a0Bf` `␣...` |
| L2H1 | SNR | 26.8 | 0.79 | `\u00a0`* `␣[…]\n`* `␣[…]` `␣‘` `‘` `␣[…]\n\n` | `\u00a0` `␣[…]\n` `␣[…]` `\u00a0\n` `␣\u00a0` `\u00a0\u00a0` | `␣\u00a0`~ `␣\u00a0\n`~ `␣**` `␣**\n` `␣\u00a0\u00a0`~ `␣.\n`~ | `.\n`~ `␣[…]\n`~ `,`~ `er` `ed` `.`~ | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `…\n` | `␣---\n` `␣--\n` `␣''` `__\n` `--\n` `␣"--` |
| L5H7 | SNR | 20.2 | 0.89 | `,`* `–` `;` `:\n\n` `:\n` `.` | `,` `[` `–` `,[` `;` `[[` | `␣[...`~ `␣[[` `␣{{` `␣...\n\n` `␣...\n`~ `␣...`~ | `␣[…` `␣[…]` `␣##` `␣[.` `␣[...`~ `␣…`~ | `␣[…` `[…` `␣[…]\n` `␣[…]\n\n` `␣[…]` `␣[...` | `␣[…]\n`~ `[…` `␣[…`~ `[…]` `␣…\n\n` `␣[…]`~ |
| L14H5 | SNR | 18.2 | 0.46 | `Previous` `previous` `␣earlier` `␣preceding` `␣previous` `␣prior` | `␣earlier` `␣preceding` `␣previous` `Previous` `previous` `␣سابق` | `␣previous` `␣prior` `␣earlier` `␣preceding` `␣Previous` `Previous` | `␣earlier` `␣previous` `Previous` `␣prior` `␣preceding` `␣Previous` | `␣earlier` `␣previous` `Previous` `␣prior` `␣preceding` `previous` | `␣previous` `␣earlier` `Previous` `␣prior` `previous` `␣preceding` |
| L5H2 | SNR | 18.1 | 0.95 | `).\n\n` `.\n\n` `²` `°}` `.)\n\n` `॰` | `.)\n\n` `,\n\n` `).\n\n` `:\n\n` `：\n\n` `.\n\n` | `␣␣\n\n` `␣␣` `**\n\n` `␣␣␣␣` `␣␣␣` `''` | `.` `\u00a0` `.\n`~ `\u00a0\n` `.”` `”` | `␣defence` `centre` `',` `␣centre` `');\n\n` `):\n\n` | `{{` `␣{{` `:[` `:\n\n` `␣{{{` `[[` |

### english-french

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L3H12 | change | 28.4 | 1.00 | `␣@` `,@` `:@` `/@` `.@` `\u00a0`* | `␣@` `<\|end_of_text\|>` `\u00a0` `,@` `/@` `:@` | `\u200a` `,[` `␣^{[` `\u2005` `:[` `\u2009` | `\u00a0\n` `␣\u00a0\n` `\u00a0\u00a0\n` `␣\n` `␣...\n`~ `\u00a0k` | `␣@` `\u00a0` `␣(@` `@` `,@` `␣@_` | `␣@` `␣[@` `,@` `␣(@` `␣[…]\n` `[@` |
| L0H30 | change | 21.9 | 1.00 | `␣---` `␣("` `␣"...` `␣—` `␣..."` `␣-` | `␣-` `␣---` `␣...` `␣("` `␣—` `␣"...` | `:\n\n`~ `,\n\n`~ `,`~ `,[`~ `;\n\n`~ `...\n\n`~ | `,` `,\n\n` `,\n` `,[` `:\n\n` `,\u000d\n` | `␣\n` `␣..."\n` `.\n`* `...)\n` `..."\n\n` `.\n\n` | `:\n\n` `,`~ `,\n\n` `␣\ue075` `:</` `␣<![` |
| L8H10 | change | 20.5 | 1.00 | `␣-\n` `ा\n` `ा\n\n` `␣&\n` `。”\n\n` `␣/\n` | `␣-\n` `ा\n` `␣-\n\n` `。”\n\n` `␣&\n` `BindingUtil` | `␣␣` `␣--` `␣respective` `␣:</` `␣---` `␣\\'` | `␣nowadays` `␣\u200b\u200b` `␣«` `␣beautiful` `␣everywhere` `␣lovely` | `.ManyToMany` `␣Одна` `*/,\n` `␣соот` `␣␣␣␣␣` `�江` | `␣plethora` `␣entirety` `␣respective` `␣positives` `,:` `␣respectively` |
| L0H22 | change | 19.6 | 1.00 | `...\n`* `␣[…]...\n` `␣[[` `++\n` `[]\n` `␣+\n` | `...\n` `␣[…]...\n` `␣[[` `[[` `[]\n` `++\n` | `\u00a0Bf` `\u00a0pří`~ `\u00a0đ`~ `\u00a0`~ `␣\u00a0`~ `\u00a0م`~ | `[` `␣~` `{` `[[` `,[` `~` | `...\n\n\n\n` `・・・\n\n` `...\n\n` `...)\n\n` `....\n\n` `...\n\n\n\n\n\n` | `␣'` `␣'_` `␣\\"` `␣\\'` `')` `␣'\\` |
| L7H26 | change | 19.1 | 1.00 | `...\n`* `.<` `.\n`* `.\n\n\n` `.`* `。<` | `.\n`~ `...\n` `.<` `.\n\n\n` `␣...\n`~ `s` | `\\` `--`~ `\u001d` `\\_` `<` `**`~ | `.\n`~ `␣...`~ `.`~ `␣(=` `␣(.` `␣(...` | `.<` `。<` `,<` `.\n\n\n` `)<` `,[`~ | `:<` `,<` `."<` `。<` `()<` `moduleName` |
| L0H9 | SNR | 93.2 | 0.67 | `,`* `,[` `[[` `:**` `[` `:[` | `:**` `,` `[[` `,[` `[` `##` | `:**` `,`~ `##` `**` `[[`~ `==` | `\u00a0`~ `\u00a0␣` `␣\u00a0` `␣\u00a0␣` `\u00a0đ`~ `\u00a0क` | `,` `[` `[[` `**` `:\n\n` `:**` | `<` `,` `[[` `{{` `#` `,[` |
| L0H29 | SNR | 34.3 | 0.97 | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣---\n` `␣ๆ`~ `␣===`~ `␣&&\n` `␣&___`~ `␣(\n`~ | ✗ `'` `«`~ `‘`~ `�`~ `~`~ `\u200b`~ | `␣—` `␣---` `␣("` `␣*` `␣—\n` `—"` | `␣--` `␣-` `␣_` `␣---` `␣n` `␣"_` |
| L14H25 | SNR | 30.0 | 0.26 | `␣É` `␣à` `␣«` `␣dé` `␣Ré` `␣French` | `␣«` `␣à` `␣É` `␣dé` `␣French` `«` | `␣French` `␣«` `␣É` `␣à` `␣François` `␣dé` | `␣French` `␣Quebec` `French` `␣France` `法国` `France` | `␣«` `␣à` `␣É` `␣French` `␣dé` `␣Ré` | `␣«` `␣à` `␣dé` `␣É` `␣French` `␣François` |
| L4H16 | SNR | 29.2 | 0.92 | `␣[…]\n`* `...\n`* `.\n`* `␣...\n`* `…\n`* `\n`* | `␣[…]\n` `...\n` `␣...\n` `…\n` `.\n` `␣…\n` | `«` `␣«` `␣[…]\n`~ `␣[…]` `␣[…]\n\n` `␣(«` | `[[` `␣[[` `␣([[` `--[[` `␣[](` `{{` | `\n` `\u00a0\n` `␣...\n` `\u00a0` `...\n` `.\n`* | `.\n`* `\u00a0\n` `...\n` `…\n` `.` `\u00a0` |
| L14H12 | SNR | 29.0 | 0.75 | `␣"_` `␣\n` `␣␣\n` `␣_("` `␣referring` `␣"**` | `␣\n` `␣"_` `␣␣\n` `␣_("` `␣"(` `␣"**` | `␣"[` `:"` `␣"` `␣"(` `␣:"` `␣saying` | `.Accessible` `202` `657` `udies` `␣rumpe` `201` | `␣\n` `␣␣\n` `␣␣␣\n` `␣"_` `␣referred` `␣referring` | `␣\n` `␣␣\n` `\u00a0\n` `".\n` `␣official` `␣Official` |

### english-german

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L3H12 | change | 33.9 | 1.00 | `␣@` `,@` `:@` `/@` `.@` `\u00a0`* | `␣@` `,@` `@` `(@` `.@` `:@` | `,[` `,`~ `:[` `\u200a` `␣^{[` `[` | `␣@` `@` `,@` `.@` `␣[@`~ `(@` | `␣@` `\u00a0` `␣(@` `@` `,@` `.@` | `␣@` `,@` `␣[@` `@` `␣(@` `.@` |
| L0H30 | change | 23.2 | 1.00 | `␣---` `␣("` `␣"...` `␣—` `␣..."` `␣-` | `␣-` `␣---` `␣...` `␣("` `␣—` `␣"...` | `@"`~ `@\\`~ `␣@@`~ `␣\\@`~ `=@`~ `@@`~ | `\u00a0` `␣\u00a0` `\u00a0đ` `␣'` `\u00a0Bf` `\u00a0n` | `␣\n` `␣..."\n` `..."\n\n` `...)\n` `...",\n` `\u00a0\n` | `s` `␣\\@` `␣\ue075` `␣<![` `",@"` `"<?` |
| L18H21 | change | 23.2 | 1.00 | `.\n`* `␣.\n` `␣...\n`* `...\n`* `␣#` `␣Other` | `.\n` `␣.\n` `␣...\n` `...\n` `␣#` `␣…\n` | `␣Hemp` `␣Harper` `␣{{` `DD` `␣CHAPTER` `{{` | `.CG` `xbd` `xbc` `xee` `␣CG` `DMIN` | `␣GT` `␣SG` `SG` `GT` `␣GS` `␣PG` | `TD` `␣TD` `GD` `LD` `␣GMC` `␣DT` |
| L0H22 | change | 21.5 | 1.00 | `...\n`* `␣[…]...\n` `␣[[` `++\n` `[]\n` `␣+\n` | `...\n` `␣[…]...\n` `␣[[` `[[` `++\n` `[]\n` | `\u00a0Bf` `\u00a0pří`~ `\u00a0क`~ `\u00a0م`~ `\u00a0м` `\u00a0д`~ | `\u00a0` `\u00a0tom` `\u00a0क` `\u00a0C` `\u00a0\n` `\u00a0k` | `...\n\n\n\n` `・・・\n\n` `...)\n\n` `...\n\n` `...\n\n\n\n\n\n` `....\n\n` | `␣'` `␣'_` `␣\\"` `')` `␣\\'` `␣'\\` |
| L4H29 | change | 21.3 | 1.00 | `@\\` `␣@` `=@` `:@` `␣@_` `,@` | `␣@` `@\\` `@Xml` `@author` `@brief` `#__` | `:\n\n` `::\n\n` `␣␣` `--\n\n` `：\n\n` `):\n\n` | `,\n` `.\n` `:\n` `,` `␣[…]\n`* `…\n` | `:\n\n` `):\n\n` `:\n` `):\n` `(@` `*);\n\n` | `␣--` `␣\u00a0` `␣--\n\n` `␣\u00a0␣` `--` `␣''` |
| L0H9 | SNR | 76.3 | 0.89 | `,`* `,[` `[[` `[` `:**` `:[` | `,` `:**` `,[` `[` `[[` `##` | `,\n` `\n` `,`~ `.`~ `**\n` `##` | `\n` `\n\n` `,\n` `…\n\n` `\u000d\n` `…\n` | `,` `[` `[[` `**` `:\n\n` `,[` | `,` `<` `,[` `[[` `[` `#` |
| L14H12 | SNR | 37.1 | 0.75 | `␣\n` `␣"_` `␣referred` `␣referring` `␣_("` `␣"(` | `␣\n` `␣"_` `␣_("` `␣referred` `␣"(` `␣referring` | `:"` `␣"[` `␣"(` `␣"` `␣saying` `␣":` | `␣local` `␣locally` `␣Local` `local` `␣locals` `␣LOCAL` | `␣\n` `␣␣\n` `␣referred` `␣referring` `␣␣␣\n` `␣"_` | `␣\n` `\u00a0\n` `".\n` `␣␣\n` `␣renamed` `␣phrases` |
| L1H8 | SNR | 30.0 | 0.95 | `␣_\n` `␣...\n`* `␣..\n` `␣[…]\n`* `␣[...` `␣..."\n` | `␣..."\n` `␣..\n` `␣...\n` `␣[…]\n` `\u00a0\n` `␣[...` | `\u00a0\n` `\u00a0` `<\|end_of_text\|>` `␣\u00a0\n` `.\n` `\u00a0\u00a0\n` | `\u00a0` `\u00a0C` `\u00a0z` `\u00a0K` `\u00a0T` `\u00a0M` | `\n` `,\n` `.\n`* `,` `.` `-\n` | `.` `….` `␣[…` `,…` `␣##` `.…` |
| L2H1 | SNR | 29.3 | 0.79 | `\u00a0`* `␣[…]\n`* `␣‘` `␣[…]` `␣[…]\n\n` `[…` | `\u00a0` `␣[…]\n` `\u00a0\n` `␣[…]` `␣\u00a0` `\u00a0\u00a0` | `<\|end_of_text\|>` `\u00a0` `␣[…]\n` `\u000d` `\u00a0\u00a0` `\u00a0\n`~ | `\u00a0` `\u00a0K` `\u00a0E` `\u00a0v` `\u00a0z` `\u00a0A` | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `…\n` | `--\n` `␣---\n` `''\n` `␣--\n` `---\n` `---` |
| L14H25 | SNR | 27.0 | 0.46 | `␣„` `„` `␣für` `´` `␣[[` `␣ä` | `␣„` `␣für` `„` `␣[[` `´` `␣ä` | `␣„` `„` `␣für` `␣[[` `␣ä` `␣München` | `␣„` `„` `␣München` `␣German` `␣Deutsche` `␣Munich` | `␣„` `␣für` `„` `␣[[` `´` `␣ä` | `␣„` `␣für` `„` `´` `␣[[` `␣Sü` |

### english-spanish

| head | chosen by | R2 SNR | R0→R2 change | R0 | R1 | R2 | R3 | R4 | R5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| L4H29 | change | 42.6 | 1.00 | `:@` `=@` `@\\` `␣@` `␣@_` `@brief` | `@brief` `@\\` `.UNKNOWN` `@Xml` `#__` `@Spring` | `:\n\n` `\u00a0`~ `\u202f` `␣\u202f` `\u00a0क` `::\n\n` | `\u00a0`~ `\u00a0in`~ `\u00a0p` `\u00a0t`~ `\u00a0h`~ `\u00a0H`~ | `:\n\n` `):\n\n` `:\n` `*);\n\n` `):\n` `：\n\n` | `␣\u00a0` `\u00a0` `␣\u00a0␣` `\u00a0␣` `\u00a0␣\u00a0` `&nbsp` |
| L0H29 | change | 41.4 | 1.00 | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣-` `␣---` `␣--` `␣-(` `␣("` `␣—` | `␣(@` `␣@` `s`~ `.@` `@` `:@` | `s`~ `-` `␣(@` `␣(~` `t` `␣("` | `␣—` `s` `␣("` `-` `␣---` `␣-(` | `␣--` `␣-` `-` `␣-(` `␣(~` `␣_` |
| L4H17 | change | 33.4 | 1.00 | `,`* `;` `␣[…]\n`* `[…` `…\n`* `…\n\n` | `,` `[…` `␣[…]\n` `;` `…\n` `,\n` | `#`~ `\u00a0`~ `”`~ `The`~ `␣english` `A` | `[[` `{{` `␣{{` `␣[[` `&#` `[]\n`~ | `␣[…]\n` `␣[…]` `␣@` `Continue` `␣[]\n` `␣[…]...\n` | `␣...\n` `␣...\n\n` `...\n`~ `␣...` `␣[…]...\n` `␣...\n\n\n\n` |
| L5H7 | change | 30.3 | 1.00 | `,`* `–` `;` `”` `[` `␣–` | `,` `␣(&` `[` `*,` `(` `–` | `␣?\n` `？\n` `?)\n` `'\n` `)?\n` `»\n`~ | `␣␣␣` `›`~ `␣␣`~ `』` `␣␣␣␣␣` `␣␣␣␣` | `␣[…]\n` `␣[…` `[…` `␣[…]` `␣[…]\n\n` `␣[...` | `␣[…]\n`~ `␣…\n`~ `␣<![` `\u000b` `␣[…`~ `\u001d` |
| L11H12 | change | 30.0 | 1.00 | `␣'<` `␣_` `␣''` `␣_\n` `␣''` `␣__` | `␣_` `␣''` `␣�` `␣__` `␣'<` `␣_\n` | `šti` `andatory` `eref` `␣...\\` `␣ภาษ` `_blocking` | `..\n` `。\n` `?\n`~ `.\n`~ `!\n` `:.` | `␣...` `␣...\n` `␣` `␣.` `␣\u200b\u200b` `␣\u200b` | `␣...` `␣.` `␣` `...` `␣..` `\u00a0` |
| L0H9 | SNR | 95.5 | 0.89 | `,`* `,[` `[[` `[` `:**` `:[` | `,` `:**` `,[` `[` `[[` `##` | `,\n` `,`~ `.`~ `.\n`~ `,\n\n` `:\n` | `\u200c`~ `␣\\@`~ `@\\`~ `",@"`~ `{@`~ `␣#{@`~ | `,` `[` `[[` `**` `:\n\n` `,[` | `,` `,[` `<` `[[` `[` `:\n\n` |
| L4H16 | SNR | 59.5 | 0.89 | `␣[…]\n`* `...\n`* `.\n`* `␣...\n`* `…\n`* `\n`* | `␣[…]\n` `...\n` `␣...\n` `…\n` `␣…\n` `.\n` | `␣[…]` `␣[…]\n\n`~ `␣[…]\n`~ `␣[…`~ `␣…`~ `␣…\n\n`~ | `␣[…]\n`~ `…\n`~ `␣[]\n` `␣[…]\n\n`~ `␣\\\\\n`~ `...\n`~ | `\n` `\u00a0\n` `␣...\n` `\u00a0` `...\n` `.\n`* | `.\n` `\u00a0\n` `...\n` `…\n` `␣[…]\n` `\u00a0` |
| L2H1 | SNR | 57.3 | 0.82 | `\u00a0`* `␣[…]\n`* `␣[…]` `␣‘` `‘` `’` | `\u00a0` `␣[…]\n` `\u00a0\n` `␣[…]` `␣\u00a0` `\u00a0\u00a0` | `\u00a0`~ `␣[...` `␣[…]\n` `\u00a0\u00a0` `...\n` `\u000d` | `␣transitioning` `’`~ `’s`~ `␣‘`~ `␣referencing` `␣referenced` | `␣[…]\n` `\u00a0` `\u00a0\n` `␣[…]` `␣…\n` `…\n` | `--\n` `␣--\n` `␣---\n` `''\n` `---` `---\n` |
| L14H12 | SNR | 53.4 | 0.82 | `␣"_` `␣\n` `␣␣\n` `␣_("` `␣synonyms` `␣referring` | `␣\n` `␣␣\n` `␣synonyms` `␣_("` `␣"_` `␣referring` | `:"` `␣\n` `␣"[` `␣descriptions` `␣"(` `描述` | `pedia` `␣PubMed` `wiki` `acom` `␣�` `(_:` | `␣\n` `␣␣\n` `␣␣␣\n` `␣referring` `␣referred` `␣synonyms` | `␣\n` `␣␣\n` `\u00a0\n` `␣terminology` `␣synonyms` `␣phrases` |
| L11H1 | SNR | 52.2 | 0.71 | `␣--` `␣''` `␣''` `␣,` `␣&` `␣"` | `␣--` `␣''` `␣''` `␣,` `␣“` `␣&` | `␣...\n` `␣,` `␣--` `␣-` `␣?` `␣...` | `␣&` `␣&\n` `␣amp` `␣''` `␣?\n` `␣/\n` | `...` `␣...` `...\n` `␣...\n` `␣--` `␣[` | `...\n` `␣...\n` `...` `␣...` `....\n` `\n` |

## Findings

- Averaging over prompts (R1) keeps about two-thirds of the old method's top 20; subtracting any baseline (R2–R5) replaces the top 20 of most heads entirely, in every task and layer.
- The four contrasts also disagree with one another: what a head seems to decode under a contrast depends mainly on the baseline. Subtracting WikiText changes the least, the related task and the format control the most.
- The old method's top tokens are crowded with punctuation, line breaks and ellipses that most heads share; averaging and the contrasts remove nearly all of them, except a line-break token under the WikiText contrast.
- At the given thresholds nearly every head is reliable under every readout (fewest for R0 and in layers 16–27), so they barely separate heads. The z-space signal-to-noise is highest in the first layers, where the decoded tokens are mostly symbols and word pieces: it measures how much a head's output differs between tasks, not whether its decoding is readable.
- The null removes few tokens: nearly all top-20 tokens are above it, slightly fewer in early layers and under R2 and R3.
- Heads with a TF-IDF word or a Yang term in their top 20 sit mostly in layers 12–23, and their share hardly changes with the readout. Answer words appear in more heads under the task mean than under R0 on every task, and most often under R2 (11 of 14 tasks).
- Subtracting the related task removes what the pair shares: next- and prev-item lose most of their answer words (both answer with the same kinds of items), and synonym loses most of its TF-IDF words, which it shares with antonym.
- Two caveats on the word measures: the TF-IDF lists were built from single-run readings of these same prompts, which favours R0 and R1; and on tasks with many common-word answers (word relations, translations) almost any English word is the answer of some item.
- Chosen by largest change, the example heads are mostly early-layer heads with symbol-like tokens under every readout; chosen by R2 signal-to-noise, they include heads whose readable tokens persist across readouts (L16H25, 'cities', on country-capital) and layer-0 heads whose output is constant on the task's prompts (infinite SNR).
