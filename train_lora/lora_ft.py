import csv  # NEW
import re
import argparse

import torch
from trl import SFTTrainer, SFTConfig
from transformers import TrainingArguments, AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq

from peft import LoraConfig, get_peft_model
from datasets import load_dataset


import os
os.environ["WANDB_PROJECT"] = os.getenv("WANDB_PROJECT", "lora_ft")


def answer_format(args, example, eos_token, only_answer=False):
    if args.dataset == 'gsm8k':
        answer = example['answer']
    else:
        answer = example['Answer']

    if args.dataset == 'gsm8k':
        # answer reformatting
        answer_value = re.search(r'####\s*(.*)', answer)
        if answer_value:
            if only_answer:
                reformat_answer = f"**Final Answer** \n\n \\[ \\boxed{{{answer_value.group(1)}}} \\]" + "\n</think>"
            else:
                reformat_answer = answer.split('#### ')[0] + f"**Final Answer** \n\n \\[ \\boxed{{{answer_value.group(1)}}} \\]" + "\n</think>"
        else:
            raise ValueError("No Answer Find")
    else:
        reformat_answer = answer + "\n</think>"
    
    return reformat_answer
         
def question_format(args, example):
    if args.dataset == 'gsm8k':
        return example['question']
    else:
        return example['Question']


def preprocess_dataset(dataset, tokenizer, args):
    def tokenizer_one_prompt(example):

        question = question_format(args, example)
        answer = answer_format(args, example, tokenizer.eos_token, args.only_answer)
        
        instruction = "Please reason step by step, and put your final answer within \\boxed{}."
        messages = [
            {"role": "user", "content": f"{instruction}\n{question}"},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        prompt_ids = tokenizer(
            text,
            truncation=True,
            max_length=args.max_token,
            padding=False,
        )["input_ids"]

        model_inputs = tokenizer(
            text + answer,
            truncation=True,
            max_length=args.max_token,
        )

        # By default: train on full sequence (prompt + answer).
        # If enabled: mask prompt tokens so loss is only on the completion/answer.
        labels = list(model_inputs["input_ids"])
        if args.mask_prompt:
            prompt_len = min(len(prompt_ids), len(labels))
            labels[:prompt_len] = [-100] * prompt_len

        model_inputs["labels"] = labels
        return model_inputs

    tokenized_dataset = dataset.map(tokenizer_one_prompt, load_from_cache_file=False, num_proc=16)
    return tokenized_dataset

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--model_name", type=str, required=True)
    args.add_argument("--dataset", type=str, required=True)

    args.add_argument("--lora_rank", type=int, default=16)
    args.add_argument("--lora_alpha", type=int, default=16)
    args.add_argument("--learning_rate", type=float, default=5e-5)
    args.add_argument("--wd", type=float, default=0.01)
    args.add_argument("--epoch", type=int, default=1)
    args.add_argument("--gradient_accumulation_steps", type=int, default=1)
    args.add_argument("--batch_size", type=int, default=1)

    args.add_argument("--only_answer", action="store_true", default=False)
    args.add_argument(
        "--mask_prompt",
        action="store_true",
        default=False,
        help="If set, mask prompt tokens (train on completion/answer only).",
    )


    args.add_argument("--target", type=str, default="all")
    args.add_argument("--max_token", type=int, default=512)

    args.add_argument("--local_rank", type=int, default=-1, help="Local process rank passed by the launcher")
    
    args = args.parse_args()


    model_name = args.model_name.split("/")[-1]


    # 1. prepare training dataset
    if args.dataset == 'gsm8k':
        dataset = load_dataset('openai/gsm8k', 'main', split="train")
    elif args.dataset == 'mix-DeepScaleR':
        dataset = load_dataset(
            'haiquanlu/mix-DeepscaleR-30k',
            split="train"
        )
    else:
        raise NotImplementedError
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name,)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized_dataset = preprocess_dataset(dataset, tokenizer, args)

    max_seq_length = args.max_token

    # 2. lora config
    if args.target == "att":
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif args.target == "all":
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    elif args.target == "mlp":
        target_modules = ["gate_proj", "up_proj", "down_proj"]
    elif args.target == "kv":
        target_modules = ["k_proj", "v_proj"]
    elif args.target == "qkv":
        target_modules = ["q_proj", "k_proj", "v_proj"]
    elif args.target == "mlp_o_q":
        target_modules = ["q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    elif args.target == "mlp_o":
        target_modules = ["o_proj", "gate_proj", "up_proj", "down_proj"]
    else:
        raise NotImplementedError

    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules = target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # 3. load model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        # attn_implementation="flash_attention_2" # Flash Attention 2.0
    )

    # model.gradient_checkpointing_enable()

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    if args.mask_prompt:
        OUTPUT_DIR = f"outputs/{model_name}/{args.dataset}/target_{args.target}/bsz_64/ep_{args.epoch}_lr_{args.learning_rate}/rank_{args.lora_rank}_alpha_{args.lora_alpha}_mask"
    else:
        OUTPUT_DIR = f"outputs/{model_name}/{args.dataset}/target_{args.target}/bsz_64/ep_{args.epoch}_lr_{args.learning_rate}/rank_{args.lora_rank}_alpha_{args.lora_alpha}_no_mask"


    # 4. training
    trainer = SFTTrainer(
        model,
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        ),
        args=SFTConfig(
            learning_rate=args.learning_rate,
            per_device_train_batch_size = args.batch_size,
            gradient_accumulation_steps = args.gradient_accumulation_steps,
            weight_decay = args.wd,
            warmup_ratio = 0.05,
            num_train_epochs= args.epoch,
            logging_steps = 1,
            save_strategy="epoch",
            save_total_limit = 5,
            output_dir = OUTPUT_DIR,
            bf16 = True,
            report_to = "wandb",

            # new
            ddp_find_unused_parameters=False,
            deepspeed="config/ds_config.json"
        ),
    )
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    
    trainer.train()
