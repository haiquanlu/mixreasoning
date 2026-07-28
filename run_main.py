import argparse
import csv
import json
import os
from utils.utils import load_dataset
from clients import vllmClientModel
from pytorch_lightning import seed_everything
seed_everything(42)
from utils.utils import compute_token_deepconf_group, compute_token_topprob_group
import time

import tiktoken
import numpy as np
# set tokenizer
tokenizer = tiktoken.encoding_for_model("o1")

# measure tge token usage 
def token_measure(text):
    """
    Count the number of tokens in a text using o1-like tokenizer.
    
    Args:
        text: Text to measure

    Returns:
        int: Number of tokens in the text
    """
    return len(tokenizer.encode(text, disallowed_special=()))


def parse_args():
    parser = argparse.ArgumentParser(description="ConciseHint Experiment")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset to use (gsm8k, aime24, aime25, gpqa_diamond, math500)",
    )
    parser.add_argument("--index", type=int, required=True, help="Index of the data point to process")
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        help="Name or path of the model to use",
    )
 
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000/v1",
        help="URL listened by the vLLM server",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="token-abc123",
        help="API key of the model to use",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Maximum number of tokens per request",
    )
    parser.add_argument(
        "--port", type=int, default=8000
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6, help="Sampling temperature"
    )
    parser.add_argument("--top-p", type=float, default=0.95, help="Top p for sampling")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--exp", type=str, default="exp", help="annotation for this exp")
    parser.add_argument("--repeat_exp_num", default=0, type=int, help="Repeat experiment number (used for file naming)")
    parser.add_argument("--save-results", action='store_true', help="store the answers and token confidences")

    ### MixReasoning params
    parser.add_argument("--interval", type=int, default=16384, help="interval size for mixreasoning")
    parser.add_argument(
        "--generate-mode",
        type=str,
        default="base",
        help="Switch between base-only, concise LoRA, or detailed LoRA generation. (vllm requrest model)",
    )
    parser.add_argument("--enable-mixreaoning", action='store_true', default=False, help="if enable MixReasoning")
    parser.add_argument("--conf_type", type=str, default='deepconf', help="confidence type")
    parser.add_argument("--conf_group_size", type=int, default=1, help="group size for confidence")
    parser.add_argument("--thres_high", type=float, default=28, help="threshold for confidence")
    parser.add_argument("--thres_low", type=float, default=12, help="threshold for confidence")

    return parser.parse_args()


def load_model(model_name, url, api_key):
    return vllmClientModel(model_name, url, api_key)


print_sample = True

# generate answer for a single question
def execute_question(
    args,
    model,
    generate_mode,
    question,
    top_p=0.95,
    temperature=0.6,
    max_token_length = 16384,
):

    # original input prompt
    input_prompt = model.prepare_prompt(question)

    total_tokens_num = 0

    ### modify the input prompt
    if args.dataset=="gpqa_diamond":
        if 'Qwen3' in args.model or 'QwQ' in args.model:
            input_prompt = (
                "<|im_start|>user\n"
                + question + "\nGive your final answer in the format: The correct answer is <Your choice among A, B, C, and D>.<|im_end|>\n"
                + "<|im_start|>assistant\n"
            )
        else:
            input_prompt = (
                "<|User|>"
                + question + "\nGive your final answer in the format: The correct answer is <Your choice among A, B, C, and D>.\n"
                + "<|Assistant|>"
            )

    # if the question is finished, stopped or exceed the max length
    is_finished = False
    # record completions of current round of generation
    completion = ""
    # record entire generation
    result = ""

    # injection interval
    interval_token_num = args.interval

    ### generation mode
    generate_mode_actual = model.model_name if generate_mode == "base" else generate_mode

    # initial mode select
    if args.generate_mode == "concise":
        thres_high = 100
        thres_low = args.thres_low
    else:
        thres_high = args.thres_high
        thres_low = -1

    ### token confidence
    token_confidences = []
    ### tokens aligned with token_confidences (per generated token)
    token_list = []

    ### early stopping
    early_stopping = args.enable_mixreaoning

    switch_place = []
    switch_type = []

    current_prompt = input_prompt
    while True:
        if is_finished:
            break

        # generate...
        responses = model.generate_batch(
                [current_prompt],
                max_tokens=[interval_token_num], 
                is_actives=[not is_finished],
                top_p=top_p,
                temperature=temperature,
                generate_modes=[generate_mode_actual],
                early_stoppings=[early_stopping],
                thres_highs=[thres_high],
                thres_lows=[thres_low],
            )

        response = responses[0]
        if response is None:
            break

        text = response.choices[0].text
        finish_reason = response.choices[0].finish_reason
        completion = text

        ### compute token confidence
        logprobs = getattr(response.choices[0], "logprobs", None)
        # record tokens aligned with confidences (server returns token *strings*)
        tokens = getattr(logprobs, 'tokens', None)
        token_list += list(tokens)

        if args.conf_type == 'deepconf':
            token_confidences += compute_token_deepconf_group(logprobs, args.conf_group_size)
        elif args.conf_type == 'topprob':
            token_confidences += compute_token_topprob_group(logprobs, args.conf_group_size)

        
        current_prompt = current_prompt + completion
        interval_token_num -= len(tokens)

        # if reach the final answer rather than exceed the length limitation
        if finish_reason != "length": 
            stop_reason = getattr(response.choices[0], "stop_reason", None)
            if stop_reason == "<early_stopping>":
                # Record where we switch:
                # - switch_place: number of generated answer tokens so far
                # - switch_type: direction (base -> concise: 0, concise -> base: 1)
                switch_place.append(len(token_list))

                base_mode_name = model.model_name
                concise_mode_name = "concise"

                if generate_mode_actual == concise_mode_name:
                    switch_type.append(1)
                    generate_mode_actual = base_mode_name
                    thres_high = args.thres_high
                    thres_low = -1

                elif generate_mode_actual == base_mode_name or generate_mode_actual == "base":
                    switch_type.append(0)
                    generate_mode_actual = concise_mode_name
                    thres_high = 100
                    thres_low = args.thres_low

            else:
                is_finished = True
                overall_output = current_prompt
                token_num = token_measure(overall_output)
                total_tokens_num += token_num
                global print_sample
                if print_sample:
                    print('-'*100)
                    print(overall_output) # debug
                    print('token num:',token_num )
                    print('-'*100)
                    print_sample = False
                    print('='*50+' End '+'='*50)
                result = overall_output.replace(input_prompt, "")

        # terminate if exceed the max length
        if token_measure(current_prompt) > max_token_length or interval_token_num <= 0: 
            is_finished = True
            overall_output = current_prompt
            token_num = token_measure(overall_output)
            total_tokens_num += token_num
            result = overall_output.replace(input_prompt, "")
            print(f"Token length={token_measure(current_prompt)}, Exceed max len, truncate.")
    
    return result, total_tokens_num, token_confidences, token_list, switch_place, switch_type



def main():

    args = parse_args()
    data = load_dataset(args.dataset)
    args.url = f"http://localhost:{args.port}/v1"

    # Validate index
    if args.index < 0 or args.index >= len(data):
        raise ValueError(f"Index {args.index} is out of range [0, {len(data)-1}]")

    model = load_model(args.model, args.url, args.api_key)
    
    # Process single data point
    data_point = data[args.index]
    question = data_point["problem"].strip()
    target = data_point["answer"].strip()
    
    # generate answer for the question
    (
        result,
        total_tokens_num,
        token_confidences,
        token_list,
        switch_place,
        switch_type,
    ) = execute_question(
        args,
        model,
        args.generate_mode,
        question,
        top_p=args.top_p,
        temperature=args.temperature,
        max_token_length=args.max_tokens
    )
    
    ### save results and token confidences
    if args.save_results:
        csv_dir = "results"
        os.makedirs(csv_dir, exist_ok=True)
        csv_filename = f"{args.model.split('/')[-1]}-{args.dataset}-exp-{args.exp}-repeat-{args.repeat_exp_num}.csv"
        csv_path = os.path.join(csv_dir, csv_filename)
        
        # Check if file exists to determine if we need to write header
        file_exists = os.path.isfile(csv_path)
        
        with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "index",
                    "question",
                    "target",
                    "answer",
                    "confidence",
                    "token_ids",
                    "switch_place",
                    "switch_type",
                    "token_num",
                ],
            )
            if not file_exists:
                writer.writeheader()
            
            # [""token_id:151667"", ""token_id:198"", ""token_id:32313"", ...]
            token_ids = [int(tok.split("token_id:")[1]) for tok in token_list if "token_id:" in tok]

            writer.writerow(
                {
                    "index": args.index,
                    "question": question,
                    "target": target,
                    "answer": result,
                    "confidence": json.dumps(token_confidences, ensure_ascii=False),
                    "token_ids": json.dumps(token_ids, ensure_ascii=False),
                    "switch_place": json.dumps(switch_place, ensure_ascii=False),
                    "switch_type": json.dumps(switch_type, ensure_ascii=False),
                    "token_num": total_tokens_num,
                }
            )
        # Result for this index has been saved to CSV at csv_path


if __name__ == "__main__": 
    main()
