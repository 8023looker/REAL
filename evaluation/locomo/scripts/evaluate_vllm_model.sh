source /etc/ssd1/keerlu/miniconda3/bin/activate
conda activate locomo

export http_proxy=http://oversea-squid2.ko.txyun:11080 https_proxy=http://oversea-squid2.ko.txyun:11080 no_proxy=localhost,127.0.0.1,localaddress,localdomain.com,internal,corp.kuaishou.com,test.gifshow.com,staging.kuaishou.com

# sets necessary environment variables
source scripts/env.sh

SUBSTRING=Llama-3.3-70B-Instruct # Qwen3-32B
# Evaluate DeepSeek-V3
# echo $DATA_FILE_PATH

# echo $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_deepseek-v3.json

# echo  $OUT_DIR/$QA_OUTPUT_FILE

# python3 task_eval/evaluate_qa.py \
#     --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_deepseek-v3.json \
#     --model deepseek-v3

# python3 task_eval/evaluate_qa.py \
#     --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_deepseek-v3.json \
#     --model deepseek-v3

# for MODEL in $SUBSTRING; do
#     python3 task_eval/evaluate_qa.py \
#         --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_${SUBSTRING}.json \
#         --model $MODEL --use-4bit --batch-size 10
# done


for MODEL in $SUBSTRING; do
    python3 task_eval/evaluate_qa.py \
        --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_${SUBSTRING}.json \
        --model $MODEL --use-4bit --batch-size 10
done
