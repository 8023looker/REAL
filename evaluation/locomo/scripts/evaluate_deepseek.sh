# sets necessary environment variables
source scripts/env.sh

SUBSTRING=deepseek-v3
# Evaluate DeepSeek-V3
# echo $DATA_FILE_PATH

echo $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_deepseek-v3-kg.json

# echo  $OUT_DIR/$QA_OUTPUT_FILE

# python3 task_eval/evaluate_qa.py \
#     --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_deepseek-v3.json \
#     --model deepseek-v3

# python3 task_eval/evaluate_qa.py \
#     --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_deepseek-v3.json \
#     --model deepseek-v3

for MODEL in deepseek-v3; do
    python3 task_eval/evaluate_qa.py \
        --data-file $DATA_FILE_PATH --out-file $OUT_DIR/${QA_OUTPUT_FILE:0:-5}_deepseek-v3-kg.json \
        --model $MODEL --use-4bit --batch-size 1
done