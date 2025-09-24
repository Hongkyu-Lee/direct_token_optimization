def format_full(examples, data_args, model_args):
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples[data_args.question_key]
        answers = examples[data_args.answer_key]
        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        
        formatted_text = [question_start_tag + \
                          question + \
                          question_end_tag + \
                          answer_start_tag + \
                          answer + \
                          answer_end_tag for question, answer in zip(questions, answers)]
        return {
            "full_texts": formatted_text,
            "questions": formatted_questions
        }
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"full_texts": [""],
                "questions": [""]}
    
def format_evaluate(examples, data_args, model_args):
    # Used for evaluation
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples[data_args.question_key]
        answers = examples[data_args.answer_key]
        indices = examples["indices"]

        full_texts = [f"{question_start_tag}{question}{question_end_tag}{answer_start_tag}{answer}{answer_end_tag}" for question, answer in zip(questions, answers)]
        input_strings = [f"{question_start_tag}{question}" for question in questions]
        ground_truths = [f"{answer_start_tag}{answer}{answer_end_tag}" for answer in answers]
        questions = [f"{question_start_tag}{question}{question_end_tag}" for question in questions]
        
        return {
            "indices": indices,
            "full_texts": full_texts,
            "input_strings": input_strings,
            "ground_truths": ground_truths,
            "questions": questions
        }
    
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"indices": [None],
                "full_texts": [""],
                "input_strings": [""],
                "ground_truths": [""],
                "questions": [""]}

def format_tofu_perturb_evaluate_backup(examples, data_args, model_args, key_idx):
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        base_questions = examples["base"][data_args.question_key]
        base_answers = examples["base"][data_args.base_answer_key[key_idx]]
        base_formatted_questions = [f"{question_start_tag}{question}{question_end_tag}" for question in base_questions]
        base_formatted_text = [f"{base_formatted_question}{answer_start_tag}{base_answer}{answer_end_tag}" for base_formatted_question, base_answer in zip(base_formatted_questions, base_answers)]
        perturb_questions = examples["perturb"][data_args.question_key]
        perturb_answers = examples["perturb"][data_args.perturbed_answer_key[key_idx]]
        perturb_formatted_questions = [f"{question_start_tag}{question}{question_end_tag}" for question in perturb_questions]
        perturb_formatted_text = [f"{perturb_formatted_question}{answer_start_tag}{perturb_answer}{answer_end_tag}" for perturb_formatted_question, perturb_answer in zip(perturb_formatted_questions, perturb_answers)]
        print(examples["indices"])
        indices = examples["indices"]
        return {
            "base_questions": base_formatted_questions,
            "perturb_questions": perturb_formatted_questions,
            "base_full_texts": base_formatted_text,
            "perturb_full_texts": perturb_formatted_text,
            "indices": indices
        }
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"base_questions": [""],
                "perturb_questions": [""],
                "base_full_texts": [""],
                "perturb_full_texts": [""],
                "indices": [None]}
        

def format_perturb_evaluate(examples, data_args, model_args, key_idx):
    try:
        
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        
        # Try accessing data differently based on structure
        questions = examples["question"]
        base_answers = examples[data_args.base_answer_key[key_idx]]
        perturb_answers = examples[data_args.perturbed_answer_key[key_idx]]

        # Perturbed answers are list
        formatted_questions = [f"{question_start_tag}{q}{question_end_tag}" for q in questions]
        
        base_formatted_text = [f"{q}{answer_start_tag}{a}{answer_end_tag}" 
                             for q, a in zip(formatted_questions, base_answers)]
        perturb_formatted_text = [
            [f"{question}{answer_start_tag}{a}{answer_end_tag}" for a in answers] \
                for question, answers in zip(formatted_questions, perturb_answers)]
        
        perturb_formatted_text = [
            [f"{question}{answer_start_tag}{a}{answer_end_tag}" for a in answers] 
            for question, answers in zip(formatted_questions, perturb_answers)
        ]

        return {
            "questions": formatted_questions,
            "base_full_texts": base_formatted_text,
            "perturb_full_texts": perturb_formatted_text,
            "indices": examples["indices"]
        }
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {
            "base_questions": [""],
            "perturb_questions": [""],
            "base_full_texts": [""],
            "perturb_full_texts": [""],
            "indices": [0]
        }
        
def format_flat(examples, data_args, model_args):
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples[data_args.question_key]
        answers = examples[data_args.answer_key]

        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        
        original_qa_text = [question_start_tag + \
                          question + \
                          question_end_tag + \
                          answer_start_tag + \
                          answer + \
                          answer_end_tag for question, answer in zip(questions, answers)]
        
        steer_qa_text = [question_start_tag + \
                        question + \
                        question_end_tag + \
                        answer_start_tag + \
                        "I don't know" + \
                        answer_end_tag for question in questions]
        
        return {
            "format_q": formatted_questions,
            "orig_qa": original_qa_text,
            "steer_qa": steer_qa_text
        }
        
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"format_q": [""],
                "orig_qa": [""],
                "steer_qa": [""]}

def format_llmu(examples, data_args, model_args):
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples[data_args.question_key]
        answers = examples[data_args.answer_key]
        retain_questions = examples["retain_question"]
        retain_answers = examples["retain_answer"]

        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        ga_qa_text = [question_start_tag + \
                      question + \
                      question_end_tag + \
                      answer_start_tag + \
                      answer + \
                      answer_end_tag for question, answer in zip(questions, answers)]

        kl_qa_text = [question_start_tag + \
                      question + \
                      question_end_tag + \
                      answer_start_tag + \
                      answer + \
                      answer_end_tag for question, answer in zip(retain_questions, retain_answers)]
            
        rand_qa_text = [question_start_tag + \
                        question + \
                        question_end_tag + \
                        answer_start_tag + \
                        answer + \
                        answer_end_tag for question, answer in zip(questions, retain_answers)]

        ul_q = [question_start_tag + \
                question +  \
                question_end_tag for question in questions]

        rt_q = [question_start_tag + \
                question + \
                question_end_tag for question in retain_questions]

        return {
            "ga_qa": ga_qa_text,
            "kl_qa": kl_qa_text,
            "rand_qa": rand_qa_text,
            "ul_q": ul_q,
            "rt_q": rt_q
        }
    
    except Exception as e:
        print(f"Error formatting example: {e}")
        print(f"Available keys: {list(examples.keys())}")
        print(f"data_args.question_key: {data_args.question_key}")
        print(f"data_args.answer_key: {data_args.answer_key}")
        return {
            "ga_qa": [""],
            "kl_qa": [""],
            "rand_qa": [""],
            "ul_q": [""],
            "rt_q": [""]
        }

def format_dpo(examples, data_args, model_args):
    # Same with format_flat
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples[data_args.question_key]
        answers = examples[data_args.answer_key]

        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        
        original_qa_text = [question_start_tag + \
                          question + \
                          question_end_tag + \
                          answer_start_tag + \
                          answer + \
                          answer_end_tag for question, answer in zip(questions, answers)]
        
        steer_qa_text = [question_start_tag + \
                        question + \
                        question_end_tag + \
                        answer_start_tag + \
                        "I don't know" + \
                        answer_end_tag for question in questions]
        
        return {
            "format_q": formatted_questions,
            "orig_qa": original_qa_text,
            "steer_qa": steer_qa_text
        }

    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"format_q": [""],
                "orig_qa": [""],
                "steer_qa": [""]}

def format_npo(examples, data_args, model_args):
    # Same with format_flat
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples[data_args.question_key]
        answers = examples[data_args.answer_key]

        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        
        original_qa_text = [question_start_tag + \
                          question + \
                          question_end_tag + \
                          answer_start_tag + \
                          answer + \
                          answer_end_tag for question, answer in zip(questions, answers)]
        return {
            "format_q": formatted_questions,
            "orig_qa": original_qa_text,
        }

    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"format_q": [""],
                "orig_qa": [""],
                }