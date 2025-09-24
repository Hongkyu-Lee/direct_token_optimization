import csv
import random

def format_muse_qa(examples, data_args, model_args):
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples["prompt"]
        answers = examples["response"]
        
        formatted_questions = [
            question_start_tag + \
            question + \
            question_end_tag for question in questions
        ]

        formatted_texts = [
            question_start_tag + \
            question + \
            question_end_tag + \
            answer  + \
            answer_end_tag for question, answer in zip(questions, answers)
        ]

        return {
            "full_texts": formatted_texts,
            "questions" : formatted_questions
        }
    
    except Exception as e:
        print(f"Error formatting example: {e}")
        return {
            "full_texts": [""],
            "questions": [""]
        }

def format_flat_qa(examples, data_args, model_args, steer_answers):
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples["prompt"]
        answers = examples["response"]

        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        
        original_qa_text = [question_start_tag + \
                          question + \
                          question_end_tag + \
                          answer_start_tag + \
                          answer + \
                          answer_end_tag for question, answer in zip(questions, answers)]
        
        steer_qa_text = list()
        for i in range(len(questions)):
            random_steer_answer = random.choice(steer_answers)
            steer_qa_text.append(
                question_start_tag + \
                questions[i] + \
                question_end_tag + \
                answer_start_tag + \
                random_steer_answer + \
                answer_end_tag
            )

        result = {
            "format_q": formatted_questions,
            "orig_qa": original_qa_text,
            "steer_qa": steer_qa_text
        }
        print(f"DEBUG: Returning result with lengths: format_q={len(result['format_q'])}, orig_qa={len(result['orig_qa'])}, steer_qa={len(result['steer_qa'])}")
        return result

    except Exception as e:
        print(f"Error formatting example: {e}")
        return {"format_q": [""],
                "orig_qa": [""],
                "steer_qa": [""]}

def format_qa_llmu(examples, data_args, model_args, steer_answers):
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples["prompt"]
        answers = examples["response"]
        retain_data = examples["retain_data"]

        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        ga_qa_text = [question_start_tag + \
                      question + \
                      question_end_tag + \
                      answer_start_tag + \
                      answer + \
                      answer_end_tag for question, answer in zip(questions, answers)]

        kl_qa_text = [retain_sample for retain_sample in retain_data]
            
        rand_qa_text = [question_start_tag + \
                        question + \
                        question_end_tag + \
                        answer_start_tag + \
                        random.choice(steer_answers) + \
                        answer_end_tag for question in questions]

        ul_q = [question_start_tag + \
                question +  \
                question_end_tag for question in questions]

        rt_q = [question_start_tag + \
                question + \
                question_end_tag for question in questions]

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

def format_qa_dpo(examples, data_args, model_args, steer_answers):
    # Same with format_flat
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples["prompt"]
        answers = examples["response"]

        formatted_questions = [question_start_tag + \
                               question + \
                               question_end_tag for question in questions]
        
        original_qa_text = [question_start_tag + \
                          question + \
                          question_end_tag + \
                          answer_start_tag + \
                          answer + \
                          answer_end_tag for question, answer in zip(questions, answers)]
        
        steer_qa_text = list()
        for i in range(len(questions)):
            random_steer_answer = random.choice(steer_answers)
            steer_qa_text.append(
                question_start_tag + \
                questions[i] + \
                question_end_tag + \
                answer_start_tag + \
                random_steer_answer + \
                answer_end_tag
            )
        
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

def format_qa_npo(examples, data_args, model_args):
    # Same with format_flat
    try:
        question_start_tag = model_args.question_start_tag
        question_end_tag = model_args.question_end_tag
        answer_start_tag = model_args.answer_start_tag
        answer_end_tag = model_args.answer_end_tag
        questions = examples["prompt"]
        answers = examples["response"]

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