# LLM4VFD replication package
We provide the replication material of below:

## Dataset

the bigvulfix dataset file is `20240913_bigvulfix_dataset.parquet`

## Prompt

see prompt used in our study in `prompts.py`

## RAG

we provide instruction on how to build your RAG system of historical vulnerability in `build_rag.py`

we use qwen embedding model in our paper since its open-source, however it require local gpu to run it, you can use openai embedding api to do the embedding and its much faster.

To host the chromaDB, see [ChromaDB](https://docs.trychroma.com/) doc.


## Running LLM4VFD
in the file `main.py`, we provide how to run LLM4VFD on the `bigvulfix` dataset.



vllm serve google/gemma-3-27b-it --async-scheduling --tensor-parallel-size 8

vllm serve Qwen/Qwen3-Embedding-8B --async-scheduling --tensor-parallel-size 8 --task embed

vllm serve Qwen/Qwen3-Embedding-8B --runner pooling

chroma run --path ./data/baselines/LLM4VFD/chroma_db




Generate 3-aspect summary for each patch in the complete cvevc dataset

```bash
python 3aspect_summary.py \
  --openai-api-endpoint https://vllm1.andstor.dev/v1 \
  --openai-api-key sk-111111111111111111111111111111111111111111111111 \
  --model deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct \
  --num-threads 4
```


Build RAG system for historical vulnerabilities

```bash
python build_rag.py \
  --openai-embedding-api-endpoint https://vllm2.andstor.dev/v1 \
  --openai-embedding-api-key sk-111111111111111111111111111111111111111111111111 \
  --model google/gemma-3-27b-it \
  --embedding-model Qwen/Qwen3-Embedding-8B \
  --num-threads 128
```


For candidate subsets, e.g., `PatchFinder_top10`, run the classification

```bash
python classify.py \
  --subset PatchFinder_top10 \
  --output-dir ../../data/baselines/LLM4VFD/output2 \
  --openai-api-endpoint https://vllm1.andstor.dev/v1 \
  --openai-embedding-api-endpoint https://vllm2.andstor.dev/v1 \
  --model google/gemma-3-27b-it \
  --embedding-model Qwen/Qwen3-Embedding-8B \
  --num-threads 4
```


