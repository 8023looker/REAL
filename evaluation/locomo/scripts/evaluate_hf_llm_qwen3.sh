# sets necessary environment variables
cd /etc/ssd2/keerlu/agent_memory/datasets/general/locomo
source scripts/env.sh

source /etc/ssd2/liyouquan/miniconda3/bin/activate
conda activate locomo
export http_proxy=http://oversea-squid2.ko.txyun:11080 https_proxy=http://oversea-squid2.ko.txyun:11080 no_proxy=localhost,127.0.0.1,localaddress,localdomain.com,internal,corp.kuaishou.com,test.gifshow.com,staging.kuaishou.com

# run models
# for MODEL in /etc/ssd2/liyouquan/huggingface_models/Qwen2.5-72B-Instruct; do
for MODEL in /etc/ssd2/keerlu/agent_memory/ckpt/hf_format/Qwen3-8B/Qwen3-8B_grpo_gs48_20260306 /etc/ssd2/keerlu/agent_memory/ckpt/hf_format/Qwen3-8B/Qwen3-8B_grpo_gs52_20260306 /etc/ssd2/keerlu/agent_memory/ckpt/hf_format/Qwen3-8B/Qwen3-8B_grpo_gs92_20260306; do
    MODEL_NAME="${MODEL##*/}"
    echo $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_${MODEL_NAME}.json
    CUDA_VISIBLE_DEVICES=4,5,6,7 \
    python3 task_eval/evaluate_qa.py \
        --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_${MODEL_NAME}.json \
        --model $MODEL --use-4bit --batch-size 1
done

# model_path: /etc/ssd2/liyouquan/huggingface_models/Qwen3-8B
# /etc/ssd2/liyouquan/huggingface_models/Llama-3.1-8B-Instruct

# to be editted!!!
# ./task_eval/hf_llm_utils.py
