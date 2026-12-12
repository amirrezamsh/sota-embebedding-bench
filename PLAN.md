# SOTA embedding-model benchmark: plan and handoff

> Written 2026-12-12 in a session run from `D:\knowledge-explorer` (branch `benchmarking/coir`).
> A fresh session started in THIS directory should read this file first, then build the repo in the
> order given in section 11. Nothing has been implemented yet. This file is the only artifact.
> Facts marked **[verified]** were checked directly in the files / HF API during the planning
> session. **[unverified]** items must be checked before relying on them.

---

## 1. Goal

Compare our Knowledge Explorer (KE) pipeline (BM25 + LLM-SQL shortlist + "Nimble" pointwise
reranker, no embeddings) against three state-of-the-art embedding retrievers, on the **same three
datasets, same queries, same qrels, same metrics**, and additionally measure **timing**
(corpus-embedding time, query-encoding latency, search latency, VRAM).

| Model | HF id | Type |
|---|---|---|
| Qwen3-Embedding-8B | `Qwen/Qwen3-Embedding-8B` | dense, 4096-d, last-token pooling |
| SweRankEmbed-Large | `Salesforce/SweRankEmbed-Large` | dense, 7B (gte-Qwen2-7B-instruct finetune) |
| SPLADE-Code-8B | `naver/splade-code-8B` | learned sparse, 151,936-d vocab space, LoRA on Qwen3-8B |

| Dataset | Short name | Queries |
|---|---|---|
| Our own HDL (RTL + vendor docs) set | `hdl-instantiation` | 74 |
| CoSQA, deduplicated corpus (CoIR) | `cosqa-dedup` | 500 (test) |
| CodeSearchNet Python test, docstrings stripped from the code | `csn-python` | 21,127 (plus KE's seeded 500-query subset) |

Decisions already made by the user:
- **Separate repo** (this one), not inside knowledge-explorer. Reasons: KE is deliberately
  "embedding-free"; its `implementation_hashes()` hashes every `.py` under `knowledge_explorer/`
  (adding torch code there would perturb protocol hashes); torch/transformers add many GB; two of
  the three models are **non-commercial** licensed.
- **Everything dockerized**, run on the GPU server (section 9).
- **The embedding approach is my call** (chunking, aggregation, prompts): decided in section 5.
- No implementation in the planning session. Plan only.

---

## 2. Source locations on this Windows machine

All three datasets are already in **BEIR layout** (`corpus.jsonl` with `_id,title,text[,language]`,
`queries.jsonl` with `_id,text`, `qrels/<split>.tsv` with header `query-id<TAB>corpus-id<TAB>score`).
**No format conversion is needed.** The only work is verifying hashes and copying the files.

| Dataset | Path | Split file |
|---|---|---|
| hdl-instantiation | `D:\knowledge-builder-main\instantiation_pipeline\beir_instantiation\` | `qrels/test.tsv` |
| cosqa-dedup | `D:\knowledge-explorer\.cache\benchmarks\coir-cosqa-dedup\` | `qrels/test.tsv` |
| csn-python (docstrings stripped) | `D:\knowledge-explorer\.cache\benchmarks\codesearchnet-python\` | `qrels/test.tsv` |

Do NOT use these look-alikes: `D:\knowledge-builder-main\dataset\` (805 queries, different corpus
bytes), `sample_50\`, `instantiation_pipeline\dataset\` (non-BEIR layout, different corpus hash),
`...\coir-cosqa\` (non-deduplicated), `...\codesearchnet-python-with-docstrings\` (diagnostic only).

### Expected SHA-256 (verify at startup; abort on mismatch) **[verified]**

`hdl-instantiation`. These equal the hashes recorded by KE server run `inst-sql-74q-gpu-v8`, so
this is exactly the dataset behind our existing 74-query numbers:
```
corpus.jsonl     864dbb9230cdc1f167a17a9fa1472bf38f7a7734af6b1539482f1fa04111839d
queries.jsonl    5fba48a5bc83b420b9e74dc707104990148817785f6587e5488dad69e18095d1
qrels/test.tsv   3921bc3923733e13467d2aac77bc9b3c3b6b6d5184dddb74f9418bd9ef937c14
```
`cosqa-dedup`:
```
corpus.jsonl     7dc177dca66ee4bb8e82bc0d59a777d73fcd5c47ca11f308284615bc7278192f
queries.jsonl    6c9765457f015329fafc85b98be769ab7fa09d85af5ee82e0aa2074cb6e9a8ac
qrels/test.tsv   a5883ddca263edc832dff6639b72377ddc0f2ee17f15a9c1e3df869be4052648
qrels/valid.tsv  e1e029052c67cba26b84d84026ba6df94cbb12c6a56729a53bd51eb03efe81a2   (not used)
```
`csn-python` (docstring-stripped):
```
corpus.jsonl     0d6a51ea54ce4bdfecaf401971740e30891e385adf9e11cbc19e665dab94e381
queries.jsonl    802bf20b743afdec363e849a85f1df36a347d765d3b2d83036169fd96e5d2724
qrels/test.tsv   65730d66e5a8cb2db8babc0f3fbd8439b2b70365355669f133891502ea9825b1
```
The two KE-prepared dataset dirs also contain a `download.json` with provenance (HF revisions,
parquet hashes); copy it alongside. The build scripts are
`D:\knowledge-explorer\scripts\prepare_coir.py` and `prepare_codesearchnet.py`.

### Dataset statistics **[verified]**

| | docs | doc chars (median / tail / max) | queries | qrels |
|---|---|---|---|---|
| hdl-instantiation | 119 files: 36 md, 34 pdf, 24 .v, 21 .vhd, 4 misc | 3,607 / p90 101,736 / **1,049,390**; total 5.03M chars; 6 docs over 200k chars | 74; median 608 chars (long natural-language job descriptions), max 798 | 198 rows, 2-4 positives per query, **graded: 74 rows grade 2 (primary code file), 124 rows grade 1 (secondary code or doc)** |
| cosqa-dedup | 6,267 Python functions | 258 / p95 585 / 6,395 | 20,604 in the file, but only 500 test (+500 valid) have qrels; median 35 chars | 500 test rows |
| csn-python | 22,176 Python functions | 420 / p95 2,364 / 28,720 | 21,127, all unique, median 55 chars | 22,166 rows, up to **57 positives per query** (duplicate functions) |

HDL corpus `_id` values are repo-relative file paths (e.g. `data/xilinx/axi-can/verilog/axi-can.v`).
`text` is already extracted (PDF text is in `text`, no PDF parser needed in this repo). `title` is a
short description (e.g. "DDS Compiler Verilog instantiation template").
Judgments are a **mix of code files and PDF/MD docs** per query (a query wants the RTL template AND
the datasheet that documents its parameters).

### How KE treats the same data (needed for apples-to-apples) **[verified in knowledge_explorer/benchmark/run.py and passages.py]**

- Non-code docs: `text = (title + "\n" + text).strip()` then `chunk_text(docid, text, 2000, 200)`
  (paragraph-boundary-aware chunker, 2000 chars, 200 overlap; the title therefore appears only in
  the first chunk).
- Code docs (.v/.vhd/...): Tree-sitter symbol chunks (46 code modules, 196 chunks). Total corpus is
  3,254 passages.
- Document score = **max over its chunks** (`top_k_chunks_then_max_score_per_document`).
- `ignore_identical_ids=True` (query id == doc id excluded). Irrelevant here (ids differ).
- Query subset logic (`load_dataset`): `query_ids = sorted(qrels)`; if `--limit N`:
  `sorted(random.Random(seed).sample(query_ids, N))`, seed `20261017`. Replicate this exactly for
  the CSN 500-query subset so the queries match KE's `codesearchnet-py-test-500q-*` runs.
- The KE loader hard-fails on: duplicate `_id`, whitespace in `_id`, missing qrels header, qrels
  that reference an unknown query/doc, a query with no positive grade, duplicate query texts.
  The new repo's loader should enforce the same checks.

---

## 3. Models (all public, ungated, no HF token required) **[verified via HF API 2026-12-12]**

| Model | Pinned revision (commit SHA) | License | Weights |
|---|---|---|---|
| `Qwen/Qwen3-Embedding-8B` | `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` | Apache-2.0 | 4 safetensors shards, 7.57B params BF16 (~15-16 GB) |
| `Salesforce/SweRankEmbed-Large` | `b2cbc7dd3a2aed8c268fa65673464cd5ad96f9ff` | CC-BY-NC-4.0 | 3 shards, 7.07B params BF16 (~14 GB) |
| `naver/splade-code-8B` | `fe9fb2fc9fd930187ede95085cd189c7dc5d55a4` | CC-BY-NC-SA-4.0 plus Naver non-commercial license (`Splade-Code LICENSE.txt`) | **LoRA adapter only** (`lora/`); base is `Qwen/Qwen3-8B` rev `b968826d9c46dd6066d109eabc6255188de91218` (Apache-2.0, ~16 GB, downloaded separately) |

Total download is about 47 GB. Pin all four revisions in the repo config and pass `revision=` on
every `from_pretrained` / `snapshot_download`. Never float on `main`.

Non-commercial licenses: fine for internal benchmarking. Do not ship these weights or derivatives
in a product, and keep them out of any image pushed to a shared registry.

### Per-model usage facts

**Qwen3-Embedding-8B** (official HF card, checked):
- Query side needs an instruction: `Instruct: {task}\nQuery:{query}` (NO space after `Query:`).
  Documents get no instruction. The card says omitting the instruction costs about 1-5%.
- Last-token pooling, L2-normalised, left padding (`padding_side="left"`), `max_length` 8192 in
  the card's example (context is 32k), flash-attention-2 recommended.
- Prefer the sentence-transformers path (`prompt_name="query"`) because
  `config_sentence_transformers.json` / `modules.json` encode the official pooling and EOS handling.

**SweRankEmbed-Large**:
- Query prefix is `Instruct: {task}\nQuery: ` (WITH a space after `Query:`; differs from Qwen3).
  The built-in `query` prompt in `config_sentence_transformers.json` is the **GitHub-issue
  localization** instruction ("Given a github issue, identify the code that needs to be changed to
  fix the issue."). Our tasks are natural-language description to code/docs, so override the
  instruction (section 5.4) and report the default-prompt result as an ablation.
- `trust_remote_code=True` (`modeling_qwen.py`, `tokenization_qwen.py`). README requires
  `flash_attn>=2.5.6` **[unverified: whether the custom code runs with the sdpa fallback; test early]**.
- `sentence_bert_config.json`: `max_seq_length` 32768; the README suggests setting 8192.
- Trained on Python issue-to-function localization, so CoSQA / CSN / HDL are partly out of
  distribution for it. Say so in the write-up.
- The README's HF-transformers snippet has typos (`from from`, stray `]`). Follow the
  sentence-transformers config, not the snippet. Last-token pooling plus L2 normalisation.

**SPLADE-Code-8B**:
- `SparseEncoder("naver/splade-code-8B", trust_remote_code=True)` (sentence-transformers with the
  `sparse_encoder` module) or `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`
  followed by `splade.encode(texts, prompt_type="query", top_k_q=...)`.
- Architecture: Qwen3-8B with **bidirectional attention** (`is_causal=False`), `SpladePooling` =
  **max pooling + ReLU** over LM-head vocabulary logits (vocab 151,936). Output is a sparse vector
  over that vocabulary (the README query example had ~1,120 active dims). Similarity = dot product.
- `config_sentence_transformers.json` has `"prompts": {}`, so there is **no instruction prefix by
  default**.
- **[unverified, check first]** `utils.py` (`prepare_tokenizer`, `splade_max`, `encode`) was NOT
  read. Confirm: (a) which `prompt_type` values exist and whether documents need `prompt_type="doc"`
  or similar, (b) default `max_length`, (c) whether `top_k_q` / `top_k_d` pruning is applied by
  default, (d) padding side and attention impl. Equivalence-test the sentence-transformers path
  against the `AutoModelForCausalLM` path on ~20 texts (max absolute score difference) and pick one.
- Needs `peft` (LoRA load) and `huggingface_hub`. `splade.py` runs `snapshot_download` for `lora/*`
  then loads base `Qwen/Qwen3-8B`. In an offline container, pre-populate both repos in the HF cache,
  set `HF_HUB_OFFLINE=1`, and check that the custom code does not try to hit the network with
  unpinned revisions.

### Risks that apply to all three
- `trust_remote_code=True` executes code from the model repos. Pin revisions (done above), read the
  `.py` files at that revision once, and run only inside the container.
- Public benchmarks (CoSQA, CSN) may overlap with the training data of these models
  **[unverified, plausible]**. The HDL set is private and cannot overlap. State this when
  interpreting results.
- 24 GB GPU: an 8B bf16 model is ~16 GB, so one model at a time with activation headroom. Do NOT
  quantise silently (changes accuracy). If quantisation is ever needed, report it as a separate
  variant.

---

## 4. Fairness framing (what is and is not comparable)

- Same corpus bytes, same query ids, same qrels, same metric code means the quality numbers are
  directly comparable to KE's tables.
- KE has **no index-build cost** beyond BM25 + SQLite, and its per-query cost is dominated by LLM
  calls (KE "attributed p50/p95", e.g. ~3.8-7 s/query on HDL and CoSQA). Embedding models have a large
  **one-time corpus-encoding cost** and a tiny per-query cost. Report these as separate columns and
  do not fold them into one number.
- KE-specific columns (candidate recall, Nimble calls/query, SQL stage) have no embedding
  equivalent. Leave them out rather than invent analogues.
- KE reference numbers (re-read the reports in
  `D:\knowledge-explorer\remote-results\results\` instead of trusting this copy):
  - HDL 74q (`inst-sql-74q-gpu-v8`): BM25 nDCG@10 0.393, Recall@10 0.619, MRR@10 0.697;
    Nimble k=20 0.682, k=50 0.712.
  - CoSQA dedup 500q (`cosqa-dedup-test-500q-claude-sonnet-5-5`): BM25 0.344, SQL-only 0.386,
    Nimble k=20 0.455 / k=50 0.452 (Recall@10 0.658).
  - CSN python: `codesearchnet-py-test-500q-claude-sonnet-5-5-v5` (read its .md). The "full" run
    (`...-full-...-v5`) has no summary .md locally, only decisions/protocol/errors files.

---

## 5. Embedding protocol (decided a priori; freeze before looking at test results)

Rationale: maximise each model's accuracy under sensible, documented settings, while keeping the
HDL setup comparable to KE. Tuning on the 74 HDL queries would leak, so the **primary
configuration below is fixed in advance** and any variation is an explicitly labelled
*exploratory ablation*.

### 5.1 Unit of retrieval and aggregation
- **cosqa-dedup and csn-python: whole-document embedding** (one vector per function), truncate at
  `max_length=8192` tokens, and log how many docs were truncated (expect only a handful in CSN; the
  longest doc is 28.7k chars). Splitting short functions hurts more than it helps; the CSN p95 doc is
  only 2.4k chars.
- **hdl-instantiation: chunk, embed, then max-pool per file.** Whole-file embedding is impossible
  (files up to 1.05M chars) and would dilute the signal. Chunk with an exact port of KE's
  `chunk_text` (`D:\knowledge-explorer\knowledge_explorer\passages.py`, pure Python, no
  dependencies; copy verbatim with attribution) at **2000 chars / 200 overlap**, applied to *all* HDL
  files, code included. The Tree-sitter symbol chunker is not ported; record this as a deliberate
  simplification. Document score = `max` over its chunk scores. Ties broken by docid ascending
  (matches KE's `(-score, docid)`).
- Prepend `title + "\n"` to the document text before chunking, exactly like KE (so the title is in
  chunk 0 only). This is also the BEIR convention.
- Why 2000 chars: ~500-600 tokens is a good dense-retrieval passage size, and it equals KE's
  candidate unit, so chunk counts and failure modes are comparable.
- Exploratory ablations (HDL only, labelled "exploratory"): (a) chunk 4000/400; (b) title+path
  header on every chunk; (c) whole-doc truncated at 8192 tokens (shows what is lost); (d) aggregation
  `max` vs `max + 0.1*mean(top3)`; (e) no title.

### 5.2 Query side
- Use the full query text as-is (HDL queries are ~150 tokens; CSN queries are docstring first
  paragraphs, up to 1,480 chars). `max_length` 8192 is far above any query.
- No query rewriting or expansion (no LLM involvement; keep it purely the embedding model).

### 5.3 Numerics
- Load in **bf16** (the checkpoint dtype). L2-normalise embeddings in fp32. Dense scoring = fp32
  matmul of normalised query x chunk matrices on GPU (CSN: 22,176 x 4096 x 4 B = ~360 MB, trivial).
- Sort inputs by token length and use **token-budget batching** (e.g. up to 16k tokens per batch,
  tune per GPU) to minimise padding; restore the original order afterwards. Padding side per model
  card.
- Attention implementation: flash-attention-2 if available, otherwise sdpa. **Record which one ran**
  in the protocol JSON (numerics differ slightly).
- Determinism: eval mode, `torch.inference_mode()`, fixed seed, no dropout. Embeddings are cached
  to disk keyed by `sha256(model_rev + dataset_hashes + protocol_config)` so re-scoring does not
  re-encode. The **timing pass always re-encodes from scratch** (never from cache).

### 5.4 Task instructions (fixed in advance)
- Qwen3-Embedding-8B query format: `Instruct: {task}\nQuery:{q}`
- SweRankEmbed-Large query format: `Instruct: {task}\nQuery: {q}`
- SPLADE-Code-8B: no instruction (per its config); revisit after reading `utils.py`.

| Dataset | `{task}` |
|---|---|
| cosqa-dedup | `Given a web search query, retrieve the Python function that answers the query` |
| csn-python | `Given a function description, retrieve the Python function that implements it` |
| hdl-instantiation | `Given a description of an FPGA/RTL design task, retrieve the HDL source files and vendor documentation needed to implement it` |

Ablations: no instruction; and SweRank's built-in GitHub-issue instruction. Documents never get an
instruction for any model.

### 5.5 SPLADE specifics
- Encode docs/chunks to sparse vectors with **no pruning in the primary run** (best accuracy).
  Store as CSR (scipy) or torch sparse and score with a sparse dot product. CSN scale: 22k docs x
  ~1k non-zeros = ~22M nnz, which is fine in RAM/VRAM.
- Report index size (nnz, bytes) and mean active dims for queries and docs. Optional stretch: a
  pruned variant (top-k terms per doc) to show the accuracy/efficiency trade-off.
- Optionally dump top terms for a few queries (interpretability material for the write-up).

### 5.6 Query subsets
Encode and score **all** queries once. Compute metrics for (i) the full set and (ii) KE's seeded
subset (CSN 500, seed 20261017). The corpus is always the complete corpus, never sampled.

---

## 6. Metrics (reuse KE's definitions exactly)

Port `evaluate_rankings` and `bootstrap` from
`D:\knowledge-explorer\knowledge_explorer\benchmark\run.py` (lines ~493-540) into this repo, with a
parity test against KE's output on one stored ranking.
- pytrec_eval (`pytrec-eval-terrier==0.5.11`): `ndcg_cut.10`, `recall.10,100`, `P.10`; hand-rolled
  `MRR@10` (first relevant rank in the top 10; relevance = grade > 0).
- Rankings are exported as ordinal scores (`len(rows) - rank`) after deterministic tie-breaking so
  trec_eval evaluates the exact order returned. Empty runs count as zero.
- Return the **full ranked list over all documents** per query (or at least the top 100) so
  Recall@100 is meaningful. HDL has only 119 docs, so return all.
- 95% CI = paired query bootstrap, 10,000 samples, seed 20261017, over per-query nDCG@10. Also
  compute delta vs BM25 if KE's per-query BM25 values are supplied (they live in the KE result JSONs
  under `per_query.bm25`).
- HDL qrels are graded (2/1): nDCG uses the grades, recall/MRR use grade > 0. Worthwhile HDL
  breakdown: code-file vs non-code-doc recall (KE reports `code_*` / `doc_*` splits; classify by
  extension .v/.vhd/.sv/.vh/.svh/.vhdl).

### Result files (match KE so its dashboard can ingest them) **[partly verified]**
KE result JSON top-level keys: `protocol, queries_completed, summary, per_query, qrels,
load_and_index_ms_this_invocation, sessions, completed_at`. `summary` is `{variant: {ndcg_at_10,
recall_at_10, recall_at_100, precision_at_10, mrr_at_10, ndcg_95ci{mean,low,high},
ndcg_delta_vs_bm25_95ci, attributed_p50_ms, attributed_p95_ms, ...}}`; `per_query` is
`{variant: {qid: {metric: value}}}`. `D:\knowledge-explorer\scripts\build_dashboard.py` identifies
datasets by the first 10 hex chars of the three `file_sha256` values, so emit
`protocol.file_sha256 = {corpus.jsonl, queries.jsonl, qrels/<split>.tsv}` identically. Whether the
dashboard tolerates the missing Nimble-only fields is **[unverified]**; check later, not a blocker.
Write `<run-id>.json`, `<run-id>.md` (table + protocol) and `<run-id>.protocol.json` (all config,
revisions, hashes, library versions, GPU info).

---

## 7. Timing protocol

Measure and report separately, per model x dataset, with `torch.cuda.synchronize()` around every
timed region, after a warm-up (at least 3 batches, discarded):
1. **Model load time** (disk to GPU) and peak VRAM after load.
2. **Corpus encoding**: wall time, docs (or chunks) per second, tokens per second, number of
   chunks/tokens, peak VRAM (`torch.cuda.max_memory_allocated`). One timed pass per model/dataset
   (CSN is the long one; repeat only for HDL and CoSQA if time allows, and report n).
3. **Query encoding latency** at batch size 1: p50 / p95 over all queries (3 or more repeats on
   HDL/CoSQA), plus throughput at the batch size used for evaluation.
4. **Search time**: scoring plus ranking per query (dense matmul; SPLADE sparse dot product),
   p50 / p95, and total end-to-end per-query latency = (3) + (4).
5. Index footprint: dense = n_chunks x dim x bytes; SPLADE = nnz and bytes.
6. Environment block: GPU model / driver / CUDA / torch / transformers / sentence-transformers /
   flash-attn versions, attention impl, batch/token budget, and an `nvidia-smi` snapshot **before**
   the run (assert free VRAM; see section 9 on Ollama).

Report timing on the **server GPU only** and state which GPU. KE's `docs/remote.md` says RTX 4090,
24 GB **[unverified for this run; confirm with nvidia-smi]**. Do not mix numbers from different
hardware.

---

## 8. Proposed repo layout

```
sota-embedding-bench/
  PLAN.md                      <- this file
  README.md                    <- how to run (written during implementation)
  pyproject.toml, uv.lock      <- pinned deps, own lockfile
  Dockerfile, compose.yaml, .dockerignore, .gitignore
  configs/
    models.yaml                <- HF id, pinned revision, dtype, pooling, prompt templates, max_len
    datasets.yaml              <- name, path under /data, expected sha256, task instruction, mode (whole|chunk)
  src/embbench/
    datasets.py                <- BEIR loader + hash verification + KE-identical validation + subset sampler
    chunking.py                <- verbatim port of KE chunk_text (+ tests)
    models/{base,dense_st,splade}.py
    encode.py                  <- length-sorted token-budget batching, caching
    search.py                  <- dense matmul / sparse dot, MaxP aggregation, deterministic tie-break
    metrics.py                 <- port of evaluate_rankings + bootstrap (+ parity test)
    timing.py                  <- synced timers, VRAM, env capture
    report.py                  <- json/md/protocol writers (KE-compatible schema)
    cli.py                     <- verify-datasets | download | run | report
  tests/                       <- unit tests (CPU only, tiny fake model) + optional GPU smoke tests
  scripts/
    sync_results.py            <- pull results from the server (copy the pattern of KE remote-results/sync.py)
    push_datasets.ps1/.sh      <- scp -O the three dataset dirs to the server
  datasets/                    <- gitignored; see section 2
  results/                     <- gitignored except small summary .md files
```
Keep datasets, the HF cache and results **out of git and out of the image** (mounted volumes).
The HDL corpus contains vendor datasheet text (Xilinx/AMD PDFs) and third-party RTL, so keep the
repo private and do not commit the data.

---

## 9. Docker / server plan

Known about the server (from KE files **[verified]**): ssh host `chipnexus-eda-srv1`, KE lives at
`/home/amousavi/knowledge-explorer`, results are synced with `scp -O` (`remote-results/sync.py`),
the GPU compose file uses the NVIDIA Container Toolkit (`gpus: all`), the docs say RTX 4090 24 GB,
and KE's Ollama service keeps `nimble` + `qwen2.5-coder:7b` resident in VRAM.

Design:
- **Base image**: a CUDA-enabled PyTorch image (e.g. `pytorch/pytorch:<ver>-cuda12.x-cudnn9-runtime`,
  or `nvidia/cuda` + uv), **pinned by digest** once chosen. Pick a Python version the models' custom
  code supports, then lock it.
- **Dependencies** via uv with a committed lockfile: torch, transformers (a version compatible with
  the Qwen3 bidirectional custom code; the SPLADE config records `transformers_version 4.51.0`),
  sentence-transformers (the `SparseEncoder` needs a recent 5.x release; **[unverified exact
  minimum, check]**), peft, huggingface_hub, accelerate, scipy, numpy, pytrec-eval-terrier, pyyaml.
  **flash-attn** is optional: build arg `INSTALL_FLASH_ATTN=1` (needs the `-devel` image / nvcc or a
  matching prebuilt wheel); otherwise fall back to sdpa. Record the choice in `protocol.json`.
- **compose.yaml** (single service `bench`, `gpus: all`), volumes: `hf-cache:/models` (env
  `HF_HOME=/models`), `./datasets:/data:ro`, `./results:/results`. `HF_HUB_OFFLINE` is 0 for the
  download step and 1 for runs (after the cache is populated). Run as a non-root user. No secrets
  are needed (no HF token; the models are ungated).
- **Commands** (to implement in `cli.py`):
  ```
  docker compose build
  docker compose run --rm bench verify-datasets
  docker compose run --rm bench download --models all           # fills hf-cache with pinned revisions
  docker compose run --rm bench run --model qwen3-embedding-8b --dataset hdl-instantiation
  docker compose run --rm bench run --model all --dataset all    # full matrix (long; CSN dominates)
  docker compose run --rm bench run ... --timing-only | --score-only
  ```
  Resumability: cache embeddings per (model, dataset) on disk; a crashed CSN encode should resume
  from batch checkpoints (the CSN corpus is the long job).
- **GPU hygiene**: before every run the harness reads `nvidia-smi` and aborts (or warns loudly) if
  free VRAM is below model size plus headroom. On the server KE's Ollama keeps models loaded: stop
  it (`docker compose stop ollama` in the KE directory, or `ollama stop <model>`) before
  benchmarking, otherwise expect OOM and contaminated timings. Run **one model at a time** (separate
  container invocations are the cleanest way to free VRAM between models).
- **Getting bits onto the server**: datasets via `scp -O` (about 40 MB total). Model weights are
  ~47 GB. **[unverified] Does the server have outbound internet to huggingface.co / PyPI / the
  Docker registry?** If not, run `download` on a machine that does, then transfer the HF cache
  volume (tar + scp/rsync) and ship the image with `docker save | ssh ... docker load`.
- **Results back**: `scripts/sync_results.py`, modelled on KE's `remote-results/sync.py` (scan the
  remote dir, copy missing/changed files with `scp -O`).

---

## 10. Expected cost (rough estimates, **not measured**)

8B bf16 forward on an RTX 4090: HDL ~3k chunks x ~600 tokens is ~2M tokens; CSN 22k docs x ~150
tokens is ~3.5M tokens (plus 21k short queries); CoSQA 6.3k docs x ~80 tokens is ~0.5M tokens.
Likely minutes per model per dataset and tens of minutes for the full matrix, not hours. Measure
and report the real numbers. The 47 GB download may be the slowest step.

---

## 11. Implementation order for the fresh session

1. `git init` here; create `pyproject.toml` and `.gitignore` (datasets/, results/, `.venv`, HF cache).
2. Copy the three datasets into `datasets/<short-name>/{corpus.jsonl, queries.jsonl,
   qrels/test.tsv, download.json}` and implement `verify-datasets` against the section 2 hashes.
   **Gate: all three hash sets match.**
3. `datasets.py` loader with KE-identical validation and the seeded subset sampler. Tests: for
   `csn-python`, `limit=500, seed=20261017` reproduces KE's query-id list (compare with the
   `query_ids` in the protocol JSON under `D:\knowledge-explorer\remote-results\results\
   codesearchnet-py-test-500q-claude-sonnet-5-5-v5\`). For HDL, the 74 query ids must equal the list
   in `inst-sql-74q-gpu-v8.protocol.json`.
4. `chunking.py` (port) plus a test. KE reports 3,254 passages in total for HDL, 196 of them
   Tree-sitter code chunks; our code-file chunk count will differ by design. Just record it.
5. `metrics.py` (port) plus a parity test against a stored KE ranking/metrics.
6. Read `utils.py` / `splade.py` of `naver/splade-code-8B` at the pinned revision and settle the
   SPLADE prompt / pooling / max-length questions (section 3).
7. Dockerfile + compose; build; smoke-test GPU visibility on the server (`nvidia-smi` inside the
   container) and the VRAM preflight.
8. `download` the pinned revisions; then bring up the dense models (Qwen3 first, simplest), then
   SweRank, then SPLADE. Sanity checks per model before the full matrix: (a) a toy
   query/document pair (a factorial function) ranks correctly; (b) the sentence-transformers path
   and the raw-transformers path give the same embeddings (cosine > 0.999); (c) norms are ~1 after
   normalisation, no NaN/inf; (d) batch-composition independence within tolerance.
9. Run HDL (74 queries) first as the cheapest end-to-end test, then CoSQA, then CSN.
10. Produce `.json/.md/.protocol.json` per run, a combined comparison table including KE's numbers,
    a timing table, and the exploratory ablations clearly separated.
11. Optional: add these results to the KE dashboard (check `scripts/build_dashboard.py`
    `KNOWN_DATASETS` and the result-schema expectations).

---

## 12. Open questions for the user (do not block on them; use the stated defaults)

1. Repo location/name: default `D:\sota-embedding-bench` (this directory). Remote git host?
2. Does `chipnexus-eda-srv1` have internet access to huggingface.co / PyPI / the Docker registry?
   (default assumption: yes for build and download; the offline fallback is in section 9.)
3. GPU on the server: confirm model and free VRAM (docs say 4090 24 GB).
4. HDL code files: OK to use plain text chunking instead of KE's Tree-sitter symbol chunks?
   (default: yes, documented simplification.)
5. Include the CoSQA **valid** split? (default: no, test only, matching KE's headline numbers.)
6. Run the ablations (sections 5.1 / 5.4) at all, or only the frozen primary config?
   (default: run them, labelled exploratory.)
