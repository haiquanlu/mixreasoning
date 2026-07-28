export CUDA_VISIBLE_DEVICES=0,1,2,3

lora_path=concise_lora_path

vllm serve Qwen/Qwen3-8B \
    -tp 4 \
    --enable-prefix-caching \
    --port 8000 \
    --gpu-memory-utilization 0.9 \
    --return-tokens-as-token-ids \
    --enable-lora \
    --max-lora-rank 32 \
    --lora-modules concise=$lora_path