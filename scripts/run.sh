#!/bin/bash

thres_low=14
thres_high=16
conf_group_size=16

for repeat_exp_num in {0..4}; do
    for DATASET in math500;do
        for index in {0..500}; do
            python -u run_main.py \
                --port 8000 \
                --model Qwen/Qwen3-8B \
                --dataset $DATASET \
                --index $index \
                --repeat_exp_num $repeat_exp_num \
                --max-tokens 16384 \
                --enable-mixreaoning \
                --conf_group_size $conf_group_size \
                --thres_low $thres_low \
                --thres_high $thres_high \
                --save-results \
                --exp mixreasoning_${thres_low}-${thres_high}_g${conf_group_size} &
        done
        wait
    done
done
