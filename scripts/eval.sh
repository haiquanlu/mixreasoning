DATASET=math500

initial_mode=base
thres_low=14
thres_high=16
conf_group_size=16

for repeat_exp_num in {0..4}; do

    CSV_FILE="results/Qwen3-8B-${DATASET}-exp-mixreasoning_${thres_low}-${thres_high}_g${conf_group_size}-repeat-${repeat_exp_num}.csv"
            
    python -u eval.py \
        --dataset $DATASET \
        --csv-file $CSV_FILE \
        --model Qwen/Qwen3-8B \
        --exp mixreasoning_${thres_low}-${thres_high}_g${conf_group_size} \
        --repeat_exp_num $repeat_exp_num
done