import torch
from datasets import Dataset

def convert_to_unlearn_format(examples):
    input_ids = examples["input_ids"]
    
    attention_mask = [
        torch.ones(len(_input_id), dtype=torch.long)
        for _input_id in input_ids
    ]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask
    }

def convert_to_unlearn_qa_format(examples, tokenizer, data_args):
    # Get formatted texts from examples
    idx = examples["idx"]
    texts = examples["full_texts"]
    questions = examples["questions"]

    print("data_args now", data_args)
    
    # Initialize lists for batch processing
    all_input_ids = []
    all_labels = []
    all_attention_masks = []
    all_start_idx = []

    for text, question in zip(texts, questions):
        # Tokenize with special tokens
        num_question_tokens = len(tokenizer.tokenize(question,
                                                     add_special_tokens=True))
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            max_length=data_args.max_seq_length,
            truncation=True,
        )

        # Handle padding
        pad_length = data_args.max_seq_length - len(encoded.input_ids)
        pad_input_ids = encoded['input_ids'] + [tokenizer.eos_token_id] * pad_length
        pad_attention_mask = encoded['attention_mask'] + [0] * pad_length
        
        # Create labels
        if len(encoded.input_ids) == data_args.max_seq_length:
            label = encoded.input_ids
        else:
            label = encoded['input_ids'] + [tokenizer.eos_token_id] + [-100] * (pad_length-1)
        
        # Mask question tokens in labels
        for i in range(num_question_tokens):
            label[i] = -100
            
        all_input_ids.append(pad_input_ids)
        all_labels.append(label)
        all_attention_masks.append(pad_attention_mask)
        # if data_args.use_masked_loss is True:
        all_start_idx.append(num_question_tokens)
    
    start_idx = torch.tensor(all_start_idx)

    return {
            "idx": torch.tensor(idx),       
            "input_ids": torch.tensor(all_input_ids),
            "labels": torch.tensor(all_labels),
            "attention_mask": torch.tensor(all_attention_masks),
            "start_idx": start_idx
    }

def convert_to_flat_format(examples, tokenizer, data_args):
    # Get formatted texts from examples
    idx = examples["idx"]
    questions = examples["format_q"]
    orig_qa = examples["orig_qa"]
    steer_qa = examples["steer_qa"]

    def _process_dataset(text_set):
        all_input_ids = []
        all_labels = []
        all_attention_masks = []
        all_start_idx = []
        for text, question in zip(text_set, questions):
            # Tokenize with special tokens
            num_question_tokens = len(tokenizer.tokenize(question,
                                                        add_special_tokens=True))
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                max_length=data_args.max_seq_length,
                truncation=True,
            )

            # Handle padding
            pad_length = data_args.max_seq_length - len(encoded.input_ids)
            pad_input_ids = encoded['input_ids'] + [tokenizer.eos_token_id] * pad_length
            pad_attention_mask = encoded['attention_mask'] + [0] * pad_length
            
            # Create labels (size: seq_len)
            if len(encoded.input_ids) == data_args.max_seq_length:
                label = encoded.input_ids
            else:
                label = encoded.input_ids + [tokenizer.eos_token_id] + [-100] * (pad_length-1)
            
            # Mask question tokens in labels
            for i in range(num_question_tokens):
                label[i] = -100
                    
            all_input_ids.append(pad_input_ids)
            all_labels.append(label)
            all_attention_masks.append(pad_attention_mask)
            # if data_args.use_masked_loss is True:
            all_start_idx.append(num_question_tokens)

        return all_input_ids, all_labels, all_attention_masks, all_start_idx

    f_input_ids, f_labels, f_attention_mask, f_start_idx = _process_dataset(orig_qa)
    e_input_ids, e_labels, e_attention_mask, e_start_idx = _process_dataset(steer_qa)
    
    return {
            "idx": torch.tensor(idx),
            "f_input_ids": torch.tensor(f_input_ids),
            "f_labels": torch.tensor(f_labels),
            "f_attention_mask": torch.tensor(f_attention_mask),
            "e_input_ids": torch.tensor(e_input_ids),
            "e_labels": torch.tensor(e_labels),
            "e_attention_mask": torch.tensor(e_attention_mask),
    }

def convert_to_llmu_format(examples, tokenizer, data_args):
    # Get formatted text from examples
    ul_questions = examples["ul_q"]
    rt_questions = examples["rt_q"]
    ga_texts = examples["ga_qa"]
    kl_texts = examples["kl_qa"]
    rand_texts = examples["rand_qa"]

    def _process_qa_dataset(text_set, questions):
        all_input_ids = []
        all_labels = []
        all_attention_masks = []
        for text, question in zip(text_set, questions):
            # tokenize with special tokens
            num_question_tokens = len(tokenizer.tokenize(question,
                                                        add_special_tokens=True))
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                max_length=data_args.max_seq_length,
                truncation=True,
            )

            # Handle padding
            pad_length = data_args.max_seq_length - len(encoded.input_ids)
            pad_input_ids = encoded['input_ids'] + [tokenizer.eos_token_id] * pad_length
            pad_attention_mask = encoded['attention_mask'] + [0] * pad_length

            labels_mask = [1.0] * data_args.max_seq_length
            for i in range(num_question_tokens):
                labels_mask[i] = 0.0
            for i in range(len(encoded.input_ids)-1, data_args.max_seq_length):
                labels_mask[i] = 0.0

            all_input_ids.append(pad_input_ids)
            all_labels.append(labels_mask)
            all_attention_masks.append(pad_attention_mask)

        return all_input_ids, all_labels, all_attention_masks

    ga_input_ids, ga_label_masks, ga_attention_mask = _process_qa_dataset(ga_texts, ul_questions)
    rand_input_ids, rand_label_masks, rand_attention_mask = _process_qa_dataset(rand_texts, ul_questions)
    kl_input_ids, kl_label_masks, kl_attention_mask = _process_qa_dataset(kl_texts, rt_questions)

    return {
        "ga_input_ids": ga_input_ids,
        "ga_label_masks": ga_label_masks,
        "ga_attention_mask": ga_attention_mask,
        "kl_input_ids": kl_input_ids,
        "kl_label_masks": kl_label_masks,
        "kl_attention_mask": kl_attention_mask,
        "rand_input_ids": rand_input_ids,
        "rand_label_masks": rand_label_masks,
        "rand_attention_mask": rand_attention_mask
    }
    
def convert_to_dpo_format(examples, tokenizer, data_args):
    questions = examples["format_q"]
    orig_qa = examples["orig_qa"]
    steer_qa = examples["steer_qa"]

    def _process_dataset(text_set): 
        all_input_ids = []
        all_labels = []
        all_attention_masks = []
        all_start_idx = []
        for text, question in zip(text_set, questions):
            # Tokenize with special tokens
            num_question_tokens = len(tokenizer.tokenize(question,
                                                        add_special_tokens=True))
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                max_length=data_args.max_seq_length,
                truncation=True,
            )

            # Handle padding
            pad_length = data_args.max_seq_length - len(encoded.input_ids)
            pad_input_ids = encoded['input_ids'] + [tokenizer.eos_token_id] * pad_length
            pad_attention_mask = encoded['attention_mask'] + [0] * pad_length

            labels_mask = [1.0] * data_args.max_seq_length
            for i in range(num_question_tokens):
                labels_mask[i] = 0.0
            for i in range(len(encoded.input_ids)-1, data_args.max_seq_length):
                labels_mask[i] = 0.0
    
            all_input_ids.append(pad_input_ids)
            all_labels.append(labels_mask)
            all_attention_masks.append(pad_attention_mask)
        
        return all_input_ids, all_labels, all_attention_masks

    f_input_ids, f_labels_mask, f_attention_mask = _process_dataset(orig_qa)
    e_input_ids, e_labels_mask, e_attention_mask = _process_dataset(steer_qa)

    return {
        "f_input_ids": torch.tensor(f_input_ids),
        "f_labels_mask": torch.tensor(f_labels_mask),
        "f_attention_mask": torch.tensor(f_attention_mask),
        "e_input_ids": torch.tensor(e_input_ids),
        "e_labels_mask": torch.tensor(e_labels_mask), 
        "e_attention_mask": torch.tensor(e_attention_mask)
    }

def convert_to_npo_format(examples, tokenizer, data_args):
    questions = examples["format_q"]
    orig_qa = examples["orig_qa"]
    
    def _process_dataset(text_set): 
        all_input_ids = []
        all_labels = []
        all_attention_masks = []
        all_start_idx = []
        for text, question in zip(text_set, questions):
            # Tokenize with special tokens
            num_question_tokens = len(tokenizer.tokenize(question,
                                                        add_special_tokens=True))
            encoded = tokenizer(
                text,
                add_special_tokens=True,
                max_length=data_args.max_seq_length,
                truncation=True,
            )

            # Handle padding
            pad_length = data_args.max_seq_length - len(encoded.input_ids)
            pad_input_ids = encoded['input_ids'] + [tokenizer.eos_token_id] * pad_length
            pad_attention_mask = encoded['attention_mask'] + [0] * pad_length

            labels_mask = [1.0] * data_args.max_seq_length
            for i in range(num_question_tokens):
                labels_mask[i] = 0.0
            for i in range(len(encoded.input_ids)-1, data_args.max_seq_length):
                labels_mask[i] = 0.0

            all_input_ids.append(pad_input_ids)
            all_labels.append(labels_mask)
            all_attention_masks.append(pad_attention_mask)
        
        return all_input_ids, all_labels, all_attention_masks

    f_input_ids, f_labels_mask, f_attention_mask = _process_dataset(orig_qa)
    
    return {
        "f_input_ids": torch.tensor(f_input_ids),
        "f_labels_mask": torch.tensor(f_labels_mask),
        "f_attention_mask": torch.tensor(f_attention_mask),
    }
