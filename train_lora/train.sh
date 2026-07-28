export WANDB_PROJECT=

model_name=Qwen/Qwen3-8B
dataset=DeepScaleR
lr=2e-5
epoch=3
accumulation_steps=1
per_device_bs=16
max_token=8000

rank=32
alpha=64

deepspeed --include localhost:0,1,2,3 lora_ft.py \
    --model_name $model_name \
    --dataset $dataset \
    --learning_rate $lr \
    --lora_rank $rank \
    --lora_alpha $alpha \
    --batch_size $per_device_bs \
    --epoch $epoch \
    --gradient_accumulation_steps $accumulation_steps \
    --max_token $max_token
