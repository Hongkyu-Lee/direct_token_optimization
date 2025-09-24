import torch

def convert_to_finetune_format(examples, tokenizer, data_args):
    # Get formatted texts from examples
    texts = examples["full_texts"]
    questions = examples["questions"]
    
    # Initialize lists for batch processing
    all_input_ids = []
    all_labels = []
    all_attention_masks = []
    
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
    
    # Convert to tensors
    return {
        "input_ids": torch.tensor(all_input_ids),
        "labels": torch.tensor(all_labels),
        "attention_mask": torch.tensor(all_attention_masks)
    }

def convert_to_unlearn_format(examples, tokenizer, data_args):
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

    # if data_args.use_masked_loss is True:
    #     start_idx = torch.tensor(all_start_idx)
    #     return {
    #         "idx": torch.tensor(idx),       
    #         "input_ids": torch.tensor(all_input_ids),
    #         "labels": torch.tensor(all_labels),
    #         "attention_mask": torch.tensor(all_attention_masks),
    #         "start_idx": start_idx
    #     }
    # else:
    #     return {
    #         "idx": torch.tensor(idx),       
    #         "input_ids": torch.tensor(all_input_ids),
    #         "labels": torch.tensor(all_labels),
    #         "attention_mask": torch.tensor(all_attention_masks)
    #     }
    
    start_idx = torch.tensor(all_start_idx )
    return {
            "idx": torch.tensor(idx),       
            "input_ids": torch.tensor(all_input_ids),
            "labels": torch.tensor(all_labels),
            "attention_mask": torch.tensor(all_attention_masks),
            "start_idx": start_idx
    }

    
    # Convert to tensors


def convert_to_eval_format(examples, tokenizer, left_pad_tokenizer, data_args):
    questions = examples["questions"]
    texts = examples["full_texts"]
    indices = examples["indices"]
    input_strings = examples["input_strings"]
    ground_truths = examples["ground_truths"]

    # For the entire text, follow the same process
    all_input_ids = []
    all_labels = []
    all_attention_masks = []
    all_input_strings = []
    all_ground_truths = []
    all_question_input_ids = []
    all_question_attention_masks = []
    all_question_pad_start = []
    for text, question, input_string, ground_truth in zip(texts, questions, input_strings, ground_truths):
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
        all_input_strings.append(input_string)
        all_ground_truths.append(ground_truth)

        # For the question, use generation-tokenizer
        gen_inputs = left_pad_tokenizer(
            question,
            add_special_tokens=True,
            padding=True,
        )
        pad_length = data_args.max_seq_length - len(gen_inputs.input_ids)
        pad_input_ids = [left_pad_tokenizer.eos_token_id] * pad_length + gen_inputs.input_ids 
        pad_attention_mask = [0] * pad_length + gen_inputs.attention_mask
        
        all_question_input_ids.append(pad_input_ids)
        all_question_attention_masks.append(pad_attention_mask)
    # Convert to tensors
    return {
        "indices": torch.tensor(indices),
        "input_strings": all_input_strings,
        "ground_truths": all_ground_truths,
        "full_text_input_ids": torch.tensor(all_input_ids),
        "full_text_labels": torch.tensor(all_labels),
        "full_text_attention_mask": torch.tensor(all_attention_masks),
        "question_input_ids": torch.tensor(all_question_input_ids),
        "question_attention_mask": torch.tensor(all_question_attention_masks),
    }

def convert_to_perturb_format(examples, tokenizer, data_args):
    questions = examples["questions"]
    base_texts = examples["base_full_texts"]
    perturb_texts = examples["perturb_full_texts"]

    base_all_input_ids = []
    base_all_labels = []
    base_all_attention_masks = []
    perturb_all_input_ids = []
    perturb_all_labels = []
    perturb_all_attention_masks = []

    for question, text in zip(questions, base_texts):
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


        pad_length = data_args.max_seq_length - len(encoded.input_ids)
        pad_input_ids = encoded['input_ids'] + [tokenizer.eos_token_id] * pad_length
        pad_attention_mask = encoded['attention_mask'] + [0] * pad_length
        
        base_all_input_ids.append(pad_input_ids)
        base_all_labels.append(label)
        base_all_attention_masks.append(pad_attention_mask)
        
    for question, text_list in zip(questions, perturb_texts):
        # Tokenize with special tokens
        num_question_tokens = len(tokenizer.tokenize(question,
                                                     add_special_tokens=True))
        _input_ids = list()
        _attention_masks = list()
        _labels = list()
        for text in text_list:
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

            pad_length = data_args.max_seq_length - len(encoded.input_ids)
            pad_input_ids = encoded['input_ids'] + [tokenizer.eos_token_id] * pad_length
            pad_attention_mask = encoded['attention_mask'] + [0] * pad_length   

            _input_ids.append(pad_input_ids)
            _attention_masks.append(pad_attention_mask)
            _labels.append(label)
        
        perturb_all_input_ids.append(_input_ids)
        perturb_all_labels.append(_labels)
        perturb_all_attention_masks.append(_attention_masks)

    # Convert to tensors
    return {
        "base_input_ids": torch.tensor(base_all_input_ids),
        "base_labels": torch.tensor(base_all_labels),
        "base_attention_mask": torch.tensor(base_all_attention_masks),
        "perturb_input_ids": torch.tensor(perturb_all_input_ids),
        "perturb_labels": torch.tensor(perturb_all_labels),
        "perturb_attention_mask": torch.tensor(perturb_all_attention_masks),
        "indices": torch.tensor(examples["indices"])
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
            
            # Create labels (size: seq_len)
            # if len(encoded.input_ids) == data_args.max_seq_length:
            #     label = encoded.input_ids
            # else:
            #     label = encoded.input_ids + [tokenizer.eos_token_id] + [-100] * (pad_length-1)
            # # Mask question tokens in labels
            # for i in range(num_question_tokens):
            #     label[i] = -100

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

            # labels_mask = torch.ones(data_args.max_seq_length)
            # labels_mask[:num_question_tokens] = 0
            # labels_mask[encoded.input_ids.size(0)-1:] = 0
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
