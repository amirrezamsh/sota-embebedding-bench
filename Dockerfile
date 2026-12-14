# syntax=docker/dockerfile:1.7
# CUDA 12.6 variant: widest driver compatibility (needs driver >= 560). Pinned by digest.
# For flash-attn, build with:  --build-arg BASE_IMAGE=pytorch/pytorch:2.9.1-cuda12.6-cudnn9-devel --build-arg INSTALL_FLASH_ATTN=1
ARG BASE_IMAGE=pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime@sha256:28fb54912f51b59d80f696da9e551ac1da601ce761195f5ff8dd59dccdcd1516
FROM ${BASE_IMAGE}

ARG INSTALL_FLASH_ATTN=0

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    EMBBENCH_CONFIG_DIR=/app/configs \
    EMBBENCH_DATA=/data \
    EMBBENCH_RESULTS=/results \
    EMBBENCH_CACHE=/results/.embcache \
    TIKTOKEN_CACHE_DIR=/models/tiktoken \
    TOKENIZERS_PARALLELISM=false

# Dependencies: torch/triton/nvidia-* come from the base image; everything else is pinned in the lock.
COPY requirements.lock.txt /tmp/requirements.lock.txt
RUN pip install uv \
 && grep -viE '^(nvidia|triton|torch)' /tmp/requirements.lock.txt > /tmp/req.txt \
 && uv pip install --system --no-deps -r /tmp/req.txt \
 && if [ "$INSTALL_FLASH_ATTN" = "1" ]; then pip install flash-attn --no-build-isolation; fi

WORKDIR /app
COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
RUN uv pip install --system --no-deps .

# Non-root runtime user; /models (HF cache) and /results are volumes owned by it.
RUN useradd -m -u 1000 bench && mkdir -p /models /results /data && chown -R bench /models /results
USER bench

# Fail the build if the pinned stack is inconsistent (no GPU needed for this check).
RUN python -c "import torch, transformers, sentence_transformers, peft, scipy, numpy, pytrec_eval, embbench; print('ok', torch.__version__, transformers.__version__)" \
 && python -c "import sys, llama_index.core, llama_index.retrievers.bm25, llama_index.embeddings.huggingface, tree_sitter_language_pack as t; assert hasattr(t, 'get_parser'), 'tree-sitter-language-pack too new'; print('llamaindex ok', llama_index.core.__version__, 'python', sys.version.split()[0])"

ENTRYPOINT ["embbench"]
CMD ["--help"]
