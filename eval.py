import argparse
import csv
import os
import re
from utils.utils import eval_results
import sys

# Increase CSV field size limit to handle large fields (e.g., long answers, confidence arrays)
csv.field_size_limit(sys.maxsize)
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Results from CSV")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset to use (gsm8k, aime24, aime25, gpqa_diamond, math500)",
    )
    parser.add_argument(
        "--csv-file",
        type=str,
        required=True,
        help="Path to the CSV file containing results",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        help="Name or path of the model (for logging purposes)",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default="exp",
        help="annotation for this exp (for logging purposes)",
    )
    parser.add_argument(
        "--repeat_exp_num",
        type=int,
        required=True,
        help="Repeat experiment number (used for log identification)",
    )

    return parser.parse_args()


def extract_accuracies_from_log(log_file_path):
    """Extract all accuracies from previous log entries.
    Looks for "Evaluation Results" blocks and extracts accuracy values.
    """
    accuracies = []
    if not os.path.exists(log_file_path):
        return accuracies
    
    try:
        with open(log_file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Find all "Evaluation Results" blocks
        # Pattern: "Evaluation Results (repeat_exp_num=X)" followed by accuracy
        eval_blocks = re.finditer(
            r'Evaluation Results.*?repeat_exp_num=(\d+).*?Accuracy["\']:\s*["\']?(\d+\.?\d*)%',
            content,
            re.DOTALL
        )
        
        for match in eval_blocks:
            try:
                acc = float(match.group(2))
                accuracies.append(acc)
            except (ValueError, IndexError):
                continue
        
        # Also try simpler pattern for cases where format is different
        if not accuracies:
            # Look for any "Accuracy": "XX.XX%" pattern in evaluation context
            simple_matches = re.findall(r'["\']Accuracy["\']:\s*["\']?(\d+\.?\d*)%', content)
            for match in simple_matches:
                try:
                    acc = float(match)
                    accuracies.append(acc)
                except ValueError:
                    continue
    except Exception:
        # If there's any error reading the log, just return empty list
        pass
    
    return accuracies


def extract_token_nums_from_log(log_file_path):
    """Extract all avg token nums from previous log entries.
    Looks for "Evaluation Results" blocks and extracts avg token num values.
    """
    token_nums = []
    if not os.path.exists(log_file_path):
        return token_nums
    
    try:
        with open(log_file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Find all "Evaluation Results" blocks and extract avg token num
        # Pattern: "avg token num": XX.XX or 'avg token num': XX.XX
        eval_blocks = re.finditer(
            r'Evaluation Results.*?repeat_exp_num=(\d+).*?["\']avg token num["\']:\s*(\d+\.?\d*)',
            content,
            re.DOTALL
        )
        
        for match in eval_blocks:
            try:
                token_num = float(match.group(2))
                token_nums.append(token_num)
            except (ValueError, IndexError):
                continue
        
        # Also try simpler pattern for cases where format is different
        if not token_nums:
            # Look for any "avg token num": XX.XX pattern in evaluation context
            simple_matches = re.findall(r'["\']avg token num["\']:\s*(\d+\.?\d*)', content)
            for match in simple_matches:
                try:
                    token_num = float(match)
                    token_nums.append(token_num)
                except ValueError:
                    continue
    except Exception:
        # If there's any error reading the log, just return empty list
        pass
    
    return token_nums


def main():
    args = parse_args()

    log_filename = f"eval-{args.model.split('/')[-1]}-{args.dataset}-exp-{args.exp}.log"
    log_file_path = os.path.join("experiment_logs", log_filename)
    
    logger = setup_logger(
        name="eval_logger",
        log_dir="experiment_logs",
        log_filename=log_filename,
    )

    # Read results from CSV
    results = []
    targets = []
    indices = []
    questions = []
    token_nums = []

    if not os.path.exists(args.csv_file):
        raise FileNotFoundError(f"CSV file not found: {args.csv_file}")

    logger.info("=" * 50 + f" Reading results from {args.csv_file} " + "=" * 50)

    with open(args.csv_file, "r", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            idx = int(row["index"])
            indices.append(idx)
            questions.append(row["question"])
            results.append(row["answer"])
            targets.append(row["target"])
            # token_num is stored per example in CSV by run_main.py
            token_num = 0.0
            if "token_num" in row and row["token_num"] != "":
                try:
                    token_num = float(row["token_num"])
                except ValueError:
                    pass
            token_nums.append(token_num)

    # Sort by index to ensure correct order
    if indices:
        sorted_data = sorted(
            zip(indices, questions, results, targets, token_nums), key=lambda x: x[0]
        )
        indices, questions, results, targets, token_nums = zip(*sorted_data)
        indices = list(indices)
        questions = list(questions)
        results = list(results)
        targets = list(targets)
        token_nums = list(token_nums)

    logger.info(f"Loaded {len(results)} results from CSV")
    if indices:
        logger.info(f"Index range: {min(indices)} to {max(indices)}")

    # Evaluate answers
    accuracy, incorrect_problem_indices = eval_results(args.dataset, results, targets)
    avg_token_num = sum(token_nums) / len(token_nums) if token_nums else 0.0

    # Extract previous accuracies and token nums BEFORE writing current result to log
    previous_accuracies = extract_accuracies_from_log(log_file_path)
    previous_token_nums = extract_token_nums_from_log(log_file_path)
    
    logger.info("=" * 50 + f" Evaluation Results (repeat_exp_num={args.repeat_exp_num}) " + "=" * 50)
    logger.info(
        {
            "repeat_exp_num": args.repeat_exp_num,
            "Accuracy": f"{accuracy * 100:.2f}%",
            "Dataset": args.dataset,
            "model": args.model,
            "problem nums": len(results),
            "avg token num": avg_token_num,
            "exp": args.exp,
            "incorrect problem idx": incorrect_problem_indices,
        }
    )
    
    # Calculate average including current result
    all_accuracies = previous_accuracies + [accuracy * 100]
    average_accuracy = sum(all_accuracies) / len(all_accuracies) if all_accuracies else 0.0
    
    all_token_nums = previous_token_nums + [avg_token_num]
    average_token_num = sum(all_token_nums) / len(all_token_nums) if all_token_nums else 0.0
    
    logger.info("=" * 50 + f" Average Accuracy (over {len(all_accuracies)} runs) " + "=" * 50)
    logger.info(f"Average Accuracy: {average_accuracy:.2f}%")
    logger.info(f"Average Token Num: {average_token_num:.2f}")
    logger.info("=" * 50 + " Finish Evaluation " + "=" * 50)

    # Also print to console
    print("=" * 50 + f" Evaluation Results (repeat_exp_num={args.repeat_exp_num}) " + "=" * 50)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print(f"Problem nums: {len(results)}")
    print(f"Avg token num: {avg_token_num:.2f}")
    print(f"Exp: {args.exp}")
    print(f"Repeat exp num: {args.repeat_exp_num}")
    print(f"Incorrect problem indices: {incorrect_problem_indices}")
    print("=" * 50 + f" Average Accuracy (over {len(all_accuracies)} runs) " + "=" * 50)
    print(f"Average Accuracy: {average_accuracy:.2f}%")
    print(f"Average Token Num: {average_token_num:.2f}")
    print("=" * 50 + " Finish Evaluation " + "=" * 50)


if __name__ == "__main__":
    main()
