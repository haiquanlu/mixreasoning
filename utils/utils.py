import json
import datasets 

def load_dataset(dataset_name):
    data = []
    if dataset_name=="gsm8k":
        data_main = datasets.load_dataset("openai/gsm8k", "main", split='test')
        for d in data_main:
            data.append({
                'problem': d['question'].strip(),
                'answer': f"{d['answer']}",
            })
    elif dataset_name=="aime24":
        data_main = datasets.load_dataset("Maxwell-Jia/AIME_2024", split="train")
        for d in data_main:
            data.append({
                'problem': d['Problem'].strip(),
                'answer': f"{d['Answer']}".strip(),
            })

    ### add math500 and aime25
    elif dataset_name=="math500":
        data_main = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")
        for d in data_main:
            data.append({
                'problem': d['problem'].strip(),
                'answer': f"{d['answer']}".strip(),
            }) 
    elif dataset_name=="aime25":
        data_main = datasets.load_dataset("math-ai/aime25", split="test")
        for d in data_main:
            data.append({
                'problem': d['problem'].strip(),
                'answer': f"{d['answer']}".strip(),
            })

    elif dataset_name=="gpqa_diamond":
        with open('./data/gpqa-diamond.json', 'r', encoding='utf-8') as file:
            data_main = json.load(file)
        for d in data_main:
            data.append({
                'problem': d['question'].strip(),
                'answer': f"{d['answer']}".strip(),
            })
    else:
        raise NotImplementedError
    return data


# create GPQA dataset
def create_and_save_gpqa():
    import datasets
    import random
    import json
    data_main = datasets.load_dataset("Idavidrein/gpqa", "gpqa_diamond", split='train')
    data_list = []
    for data in data_main:
        options = [data['Correct Answer'].strip(), data['Incorrect Answer 1'].strip(), data['Incorrect Answer 2'].strip(), data['Incorrect Answer 3'].strip()]
        random.shuffle(options)
        print(options)
        item = {
            "question":f"{data['Question'].strip()}\nWhat is the correct answer to this question?\nA:{options[0]}\nB:{options[1]}\nC:{options[2]}\nD:{options[3]}\n",
            "answer": ['A','B','C','D'][options.index(data['Correct Answer'].strip())]
        }
        data_list.append(item)
        print(item)
    with open("gpqa-diamond.json", 'w', encoding='utf-8') as f:
      json.dump(data_list, f, indent=4)  # Use indent for readability


from utils.evaluator import Evaluator
from utils.grader import grade_answer
# eval if the answer is correct
def eval_results(dataset, results, targets):
    correct_num = 0
    incorrect_problem_indices = []
    for idx, (result, target) in enumerate(zip(results, targets)):
        if dataset == "gsm8k":
            target = Evaluator.find_answer_gsm8k(target)
        if dataset=="gsm8k" or dataset=="aime24" or dataset=="aime25" or dataset=="math500":
            correct = (target==Evaluator.extract_predicted_answer(result)) or (r"\boxed{"+str(target)+r"}" in result) \
                    or grade_answer(target,  Evaluator.extract_predicted_answer(result))
            extracted_last_k = Evaluator.extract_predicted_answer(result, last=3) 
            correct = correct or (isinstance(extracted_last_k, tuple) and any(grade_answer(target, answer) for answer in extracted_last_k)) # corner cases where \boxed is not in answer and the last number is also not the answer
        
        elif dataset=="gpqa_diamond":

            def find_last_answer(response, strings):
                indices = [response.rfind(string) for string in strings]
                return response[max(indices):]
            answer_patterns = [
                "The correct answer is", r"\boxed{", 
                "the correct answer is", "the correct answer would be", "Final Answer",
                "the answer should be", "the answer is"
            ]
            result = find_last_answer(result, answer_patterns)
            correct = f"The correct answer is {target}" in result or f"The correct answer is **{target}**" in result or f"The correct answer is **{target}" in result \
                        or f"The correct answer is <{target}>" in result  or f"The correct answer is <{target}" in result or r"\boxed{"+str(target) in result \
                        or r"\boxed{\text{"+str(target) in result \
                        or f"the correct answer is {target}"  in result \
                        or f"**The correct answer is <Your choice among A, B, C, and D> {target}." in result \
                        or f"the correct answer is option {target}" in result or f"the correct answer would be option {target}" in result \
                        or f"Final Answer:** {target}" in result or f"the correct answer would be {target}" in result \
                        or f"the answer should be {target}" in result \
                        or f"the answer is {target}" in result \
                        or f"the correct answer is **{target}" in result or f"The correct option is **{target}" in result or f"The correct answer is** <{target}" in result \
                        or f"the correct answer is <{target}" in result or f"the correct answer is** <{target}" in result \
                        or f"The correct answer is **<{target}" in result or f"the correct answer is **<{target}" in result 
                        
        else:
            raise NotImplementedError
        if correct:
            correct_num += 1
        else:
            incorrect_problem_indices.append(idx)
            
    accuracy = correct_num/len(results)
    return accuracy, incorrect_problem_indices

### different confidence metrics
def compute_token_deepconf(logprobs):
    top_logprobs = getattr(logprobs, "top_logprobs", None)
    tokens = getattr(logprobs, "tokens", None)

    confs = []
    if not tokens or not top_logprobs:
        return confs

    for idx, token in enumerate(tokens):
        candidates = top_logprobs[idx] if idx < len(top_logprobs) else None
        if not candidates:
            confs.append(0.0)
            continue
        negatives = [-lp for tok, lp in candidates.items() if tok != token]
        if not negatives:
            confs.append(0.0)
            continue
        confs.append(sum(negatives) / len(negatives))

    return confs

def compute_token_conf_topprob(logprobs):
    top_logprobs = getattr(logprobs, "top_logprobs", None)
    tokens = getattr(logprobs, "tokens", None)

    confs = []
    if not tokens or not top_logprobs:
        return confs

    for idx, token in enumerate(tokens):
        candidates = top_logprobs[idx] if idx < len(top_logprobs) else None
        if not candidates:
            confs.append(0.0)
            continue
        # real token logprob
        selected_logprob = candidates.get(token, None)
        if selected_logprob is None:
            confs.append(0.0)
            continue
        confs.append(-selected_logprob)

    return confs

def compute_token_topprob_group(logprobs, group_size=1, prev_confs=None):
    """
    Compute group confidence for tokens.
    Each token's confidence is the average of its own confidence and the 
    previous (group_size-1) tokens' confidences.
    
    Args:
        logprobs: logprobs object containing top_logprobs and tokens
        group_size: size of the group for averaging
        prev_confs: list of previous tokens' confidences from earlier batches
    
    Returns:
        list of group-averaged confidence values
    """
    top_logprobs = getattr(logprobs, "top_logprobs", None)
    tokens = getattr(logprobs, "tokens", None)

    if not tokens or not top_logprobs:
        return []

    # First, compute individual token confidences
    individual_confs = []
    for idx, token in enumerate(tokens):
        candidates = top_logprobs[idx] if idx < len(top_logprobs) else None
        if not candidates:
            individual_confs.append(0.0)
            continue
        # real token logprob
        selected_logprob = candidates.get(token, None)
        if selected_logprob is None:
            individual_confs.append(0.0)
            continue
        individual_confs.append(-selected_logprob)

    # Combine with previous confidences if provided
    all_confs = (prev_confs or []) + individual_confs
    
    # Compute group-averaged confidences for current batch
    group_confs = []
    start_idx = len(prev_confs or [])
    
    for idx in range(len(individual_confs)):
        current_idx = start_idx + idx
        # Get current token confidence
        current_conf = individual_confs[idx]
        
        # Calculate how many previous tokens we need
        num_prev_needed = group_size - 1
        # Get the indices of previous tokens to include
        prev_start_idx = max(0, current_idx - num_prev_needed)
        
        # Get the group of confidences (current + previous tokens)
        group = all_confs[prev_start_idx:current_idx + 1]
        
        # Compute average
        if group:
            group_avg = sum(group) / len(group)
            group_confs.append(group_avg)
        else:
            group_confs.append(current_conf)
    
    return group_confs

def compute_token_deepconf_group(logprobs, group_size=1, prev_confs=None):
    """
    Compute group confidence for tokens using a deepconf-style score.

    Per token position i, we compute an individual score by averaging the *negative*
    log-probabilities over the top-k candidates returned in ``top_logprobs[i]``:

        conf_i = mean_j( -logp(candidate_j) )

    Note: this implementation averages over *all* top-k candidates in ``top_logprobs[i]``.
    It does NOT exclude the sampled/selected token (if that token appears in the top-k list,
    it is included like any other candidate).

    Finally, we apply a simple smoothing over time: each output confidence is the mean of the
    current token's score and up to (group_size - 1) previous token scores. ``prev_confs`` can
    be provided to allow the smoothing window to span across batches.

    Interpretation: with fixed top-k, larger values typically correspond to a more "peaked"
    top-k distribution (i.e., one/few candidates have relatively high probability and many
    alternatives have very low probability), while smaller values correspond to a flatter
    top-k distribution.
    
    Args:
        logprobs: logprobs object containing top_logprobs and tokens
        group_size: size of the group for averaging
        prev_confs: list of previous tokens' confidences from earlier batches
    
    Returns:
        list of group-averaged confidence values
    """
    top_logprobs = getattr(logprobs, "top_logprobs", None)
    tokens = getattr(logprobs, "tokens", None)

    if not tokens or not top_logprobs:
        return []

    # First, compute individual token confidences using deepconf method
    individual_confs = []
    for idx, token in enumerate(tokens):
        candidates = top_logprobs[idx] if idx < len(top_logprobs) else None
        if not candidates:
            individual_confs.append(0.0)
            continue
        # deepconf-style: mean(-logp) over all top-k candidates (includes sampled token if in top-k).
        # With fixed k, larger values typically indicate a more peaked top-k distribution.
        negatives = [-lp for tok, lp in candidates.items()]
        if not negatives:
            individual_confs.append(0.0)
            continue
        individual_confs.append(sum(negatives) / len(negatives))

    # Combine with previous confidences if provided
    all_confs = (prev_confs or []) + individual_confs
    
    # Compute group-averaged confidences for current batch
    group_confs = []
    start_idx = len(prev_confs or [])
    
    for idx in range(len(individual_confs)):
        current_idx = start_idx + idx
        # Get current token confidence
        current_conf = individual_confs[idx]
        
        # Calculate how many previous tokens we need
        num_prev_needed = group_size - 1
        # Get the indices of previous tokens to include
        prev_start_idx = max(0, current_idx - num_prev_needed)
        
        # Get the group of confidences (current + previous tokens)
        group = all_confs[prev_start_idx:current_idx + 1]
        
        # Compute average
        if group:
            group_avg = sum(group) / len(group)
            group_confs.append(group_avg)
        else:
            group_confs.append(current_conf)
    
    return group_confs