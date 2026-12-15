# sota-embedding-bench

Benchmark of three state-of-the-art embedding retrievers against Knowledge Explorer (KE) on the same
datasets, queries, qrels and metric code, plus timing. The design is in `PLAN.md`; this file is how to run it.

| Model | Type | License |
|---|---|---|
| `Qwen/Qwen3-Embedding-8B` | dense, last-token pooling | Apache-2.0 |
| `Salesforce/SweRankEmbed-Large` | dense (7B) | CC-BY-NC-4.0 |
| `naver/splade-code-8B` (+ `Qwen/Qwen3-8B` base) | learned sparse (LoRA) | CC-BY-NC-SA-4.0 + Naver NC |

Two models are **non-commercial**: internal benchmarking only. Keep the HF cache volume and the image out of
any shared registry. The repo holds third-party RTL and vendor datasheet text (`datasets/`): keep it private.

## Quick start (GPU server)

```bash
docker compose build
docker compose run --rm bench verify-datasets          # gate: all three hash sets must match
HF_HUB_OFFLINE=0 docker compose run --rm bench download --models all     # ~47 GB, pinned revisions
# STOP anything else holding the GPU first (e.g. KE's Ollama): the harness aborts on low free VRAM.
docker compose run --rm bench smoke --model qwen3-embedding-8b   # GPU sanity checks, per model
docker compose run --rm bench run --model qwen3-embedding-8b --dataset hdl-instantiation --timing
docker compose run --rm bench run --model all --dataset all --timing        # full matrix, CSN dominates
docker compose run --rm bench run --model all --dataset hdl-instantiation --variant ablations   # exploratory
docker compose run --rm bench report --ke-results /ke-results   # results/comparison.md (mount KE results to use)
```

Set `EMBBENCH_UID=$(id -u) EMBBENCH_GID=$(id -g)` so `./results` is writable. Datasets go to the server with
`scripts/push_datasets.sh` (or `.ps1`); results come back with `scripts/sync_results.py`.

Locally (CPU only, no models): `uv venv && uv pip install numpy scipy pyyaml pytest pytrec-eval-terrier==0.5.11 && pytest`.

## LlamaIndex systems (branch `feature/llamaindex`)

Two frozen LlamaIndex pipelines (`configs/systems.yaml`), compared on the same datasets, qrels and metric code.
LlamaIndex is a framework, not a model: its quality is that of the embedder, chunker, retriever and reranker we
plug in. Both use `BAAI/bge-small-en-v1.5` (33M params, MIT) as embedder:

| System | Chunking | Retrieval | Rerank |
|---|---|---|---|
| `llamaindex-default` | LlamaIndex `SentenceSplitter` defaults (1024 tokens / 200 overlap) | dense vector | none |
| `llamaindex-code-hybrid-rerank` | `CodeSplitter` for Python/Verilog/VHDL (text-splitter fallback if a file does not parse), 320-token sentence chunks otherwise | BM25 + vector, reciprocal-rank fusion | `BAAI/bge-reranker-base` on the top 50 chunks |

Runs on **CPU** (service `bench-cpu`, no GPU request), so it works while the host's NVIDIA runtime is broken:

```bash
docker compose build                                   # rebuild: new dependencies (llama-index, tree-sitter pin)
docker compose run --rm bench-cpu verify-datasets
HF_HUB_OFFLINE=0 docker compose run --rm bench-cpu download --models none --systems all   # ~1.2 GB + tokenizer vocab
docker compose run --rm bench-cpu run-system --system llamaindex-default --dataset hdl-instantiation --device cpu --smoke 5
docker compose run --rm bench-cpu run-system --system all --dataset hdl-instantiation --device cpu
docker compose run --rm bench-cpu run-system --system all --dataset cosqa-dedup --device cpu
docker compose run --rm bench-cpu run-system --system all --dataset csn-python --device cpu    # subsets only, see below
docker compose run --rm bench-cpu report
```

Use `--device cuda` with service `bench` once the GPU works (the pre-flight then needs ~2.5 GiB free).

Restricting CSN to a named list of query ids (`configs/query_sets.yaml`): `ke-6647` is the 6,647 queries Knowledge
Explorer completed in its `codesearchnet-py-test-full-claude-sonnet-5-5-v5` run (hash-checked; the list is a random
sample of the 21,127, not the seeded 100/500 subsets). The run is written to its own folder
`<system>__csn-python__primary__ke-6647` (the 500-query run is never overwritten) with one `<system>@ke6647` row:

```bash
docker compose run --rm bench run-system --system all --dataset csn-python --query-set ke-6647 --smoke 20   # quick check
docker compose run --rm bench run-system --system all --dataset csn-python --query-set ke-6647
```

`report` then shows these next to the SweRank / SPLADE full runs rescored on the same ids and KE's published numbers.

Things to know when reading the results:
- **CSN is evaluated on the seeded subsets (100 + 500 queries, union), not all 21,127**: LlamaIndex's in-memory vector
  retrieval costs ~0.35 s/query at 6k docs, hours for the full set. Summary rows carry an `@100q` / `@500q` suffix and
  the protocol says `query_scope: subsets-union`. `--queries full` forces the whole set.
- Chunking differs from the other models (token-based, not 2000 characters). `llamaindex-default` chunks (1024 tiktoken
  tokens) are larger than the embedder's 512-token window, so many are truncated at embedding time. The count is in the
  report. That is the genuine out-of-the-box behaviour, not a bug.
- LlamaIndex's `CodeSplitter` raises on any syntax error: the 16 Xilinx Verilog instantiation templates in the HDL
  corpus (markdown-fenced bare instantiations) do not parse and fall back to the text splitter; 30 files parse.
- Guards (each has a test): the document id is excluded from the embedded/reranked text (LlamaIndex otherwise embeds
  node metadata, which would leak file paths into this system only); no LLM is ever used (the fusion retriever is given
  a mock LLM, as it otherwise resolves an OpenAI one); the reranker runs with `trust_remote_code=False` (LlamaIndex
  defaults it to True).
- Timing: `end_to_end` is one full LlamaIndex `retrieve()` per query at batch size 1; corpus time includes chunking,
  embedding and index build. `tree-sitter-language-pack` must stay on 1.6.2 (2.x removed the API LlamaIndex calls).

## What a run does

1. Loads the dataset, **aborts on any hash mismatch**, applies KE's validation rules.
2. HDL: KE's `chunk_text` (2000/200) on `title + "\n" + text`, every file; embed chunks; document score = max over
   chunks. CoSQA / CSN: one vector per function, truncated at 8192 tokens (truncation counts are logged).
3. Encodes with length-sorted token-budget batches (bf16, L2-norm in fp32); embeddings are cached on disk keyed by
   model revision + dataset hashes + protocol, with batch checkpoints so a crashed CSN job resumes.
4. Scores (dense fp32 matmul / sparse dot product), ties broken by docid ascending, full ranking on HDL, top-100 elsewhere.
5. Metrics via KE's own `evaluate_rankings` / `bootstrap` (nDCG@10, Recall@10/100, P@10, MRR@10, paired-bootstrap CI),
   on the full query set and on seeded subsets. `--ke-results` adds the delta vs KE's BM25.
6. `--timing`: synced timers; a from-scratch corpus-encoding pass (cache bypassed), query latency at batch size 1,
   search latency, end-to-end p50/p95, VRAM, index footprint, `nvidia-smi` snapshot.

Outputs: `results/<run-id>/<run-id>.{json,md,protocol.json}` (KE schema; `protocol.file_sha256` matches KE's so its
dashboard can identify the dataset). Ablations are labelled `exploratory-ablation` everywhere.

## Verified so far (CPU only; no model was downloaded or run)

- All three datasets match the PLAN hashes; evaluated query sets equal KE's (HDL 74, CoSQA 500) and the seeded CSN
  sampler reproduces KE's runs exactly.
- `chunk_text` port: non-code HDL chunks = 3,058 = KE's 3,254 passages minus its 196 Tree-sitter chunks.
- Metrics port reproduces KE's stored per-query metrics, bootstrap CIs and code/doc split to 1e-9 on KE's stored run.
- Pipeline on the real datasets with a TF-IDF stand-in encoder lands near KE's BM25 (HDL nDCG@10 0.47 vs 0.39,
  CoSQA 0.32 vs 0.34), which validates chunking / max-pooling / ranking / metrics end to end.
- `pytest`: unit + integration tests with fake encoders.

## NOT verified (needs the GPU server): do these first

- `embbench smoke --model <m>` for each model. It checks: factorial toy ranking, finite and unit-norm outputs,
  batch-composition independence, sentence-transformers vs raw-transformers equivalence (dense), and for SPLADE the
  model-card example (top terms, ~1120 active dims), chunked-vs-reference equivalence and **bidirectionality**.
- Whether SweRank's custom code runs with `sdpa` (the loader falls back flash-attn -> sdpa -> default; the attention
  implementation that actually ran is recorded in `protocol.json`).
- Whether the installed transformers honours SPLADE's `is_causal=false`. If not, the encoder patches the mask and
  re-probes; if that fails it raises rather than producing wrong numbers.
- Docker build, image size, and GPU visibility inside the container. Real timings and VRAM peaks.

## Deviations from PLAN.md (and why)

- **CSN subset**: KE's run directory `codesearchnet-py-test-500q-...-v5` really contains **100** queries. The 100-query
  subset (seed 20261017) is the one comparable to KE's published CSN numbers; the plan's 500 subset is also computed.
- **SPLADE pooling** is `log(1 + ReLU(logits))` max-pooled, not plain ReLU; the repo's own `encode()` defaults to
  `max_length=1024`, we use 8192 for parity with the dense models. Its custom code ignores `revision=` and would pull
  `Qwen/Qwen3-8B` from `main`, so `hub.py` builds a local snapshot whose adapter points at the pinned base revision.
- SPLADE logits are computed in position chunks (the reference forward would need ~5 GB per intermediate at 16k tokens).
- `requirements.lock.txt` (uv-resolved against the pinned base image) replaces a `uv.lock`: torch comes from the image.
- `--score-only` is not implemented: re-running reuses the embedding cache automatically (the model still loads).
- Non-code HDL files and code files both use plain `chunk_text` (KE uses Tree-sitter for code): 200 vs 196 code chunks.

## Layout

`configs/` model + system + dataset registry (pinned revisions, hashes, task instructions) · `src/embbench/` datasets, chunking
(verbatim KE port), metrics (verbatim KE port), encode, search, models, systems (LlamaIndex adapter), runner, system_runner, report, compare, smoke, cli ·
`tests/` · `scripts/` server helpers · `datasets/`, `results/` (gitignored).
