source /etc/ssd1/keerlu/miniconda3/bin/activate
conda activate vllm0130

export VLLM_WORKER_MULTIPROC_METHOD=spawn

export http_proxy=http://oversea-squid2.ko.txyun:11080 https_proxy=http://oversea-squid2.ko.txyun:11080 no_proxy=localhost,127.0.0.1,localaddress,localdomain.com,internal,corp.kuaishou.com,test.gifshow.com,staging.kuaishou.com

export CUDA_VISIBLE_DEVICES=6,7

# vllm serve /etc/ssd1/keerlu/huggingface_models/Qwen3-32B \
#     --served-model-name Qwen3-32B \
#     --tensor-parallel-size 2 \
#     --gpu-memory-utilization 0.7 \
#     --max-num-seqs 32 \
#     --max-model-len 40960 \
#     --dtype float16 \
#     --port 8123 \
#     --trust-remote-code

vllm serve /etc/ssd1/keerlu/huggingface_models/Llama-3.3-70B-Instruct \
    --served-model-name Llama-3.3-70B-Instruct \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.7 \
    --max-num-seqs 32 \
    --max-model-len 131072 \
    --dtype float16 \
    --port 8123 \
    --trust-remote-code