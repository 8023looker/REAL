export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm serve /etc/ssd1/keerlu/huggingface_models/bge-m3 \
  --served-model-name bge-m3 \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.7 \
  --max-num-seqs 32 \
  --max-model-len 8k \
  --dtype float16 \
  --port 8123 \
  --trust-remote-code