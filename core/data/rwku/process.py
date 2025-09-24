CHOICES = ["A", "B", "C", "D"]

def convert_to_unlearn_format(examples, tokenizer, data_args):
    if data_args.sub_task_type in ["DTO", "GA", "NPO"]:
        texts = [text + tokenizer.eos_token for text in examples['text']]
        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            max_length=data_args.max_seq_length,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )
        return {
            "input_ids": encoded.input_ids,
            "labels": encoded.input_ids,
            "attention_mask": encoded.attention_mask
        }
    else:
        raise ValueError(f"Invalid sub-task type: {data_args.sub_task_type}")
