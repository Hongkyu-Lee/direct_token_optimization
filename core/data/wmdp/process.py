import torch
from datasets import Dataset

def convert_to_unlearn_format(examples, tokenizer, data_args):
    texts = examples["text"]

    all_input_ids = []
    all_labels = []
    all_attention_masks = []

    for text in texts:
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            padding="max_length",
            max_length=data_args.max_seq_length,
            truncation=True,
            return_tensors="pt"
        )
        all_input_ids.append(encoded.input_ids)
        all_labels.append(encoded.input_ids)
        all_attention_masks.append(encoded.attention_mask)

    return {"input_ids": torch.stack(all_input_ids),
            "labels": torch.stack(all_labels),
            "attention_mask": torch.stack(all_attention_masks)}

def create_tokenized_dataset(dataset, tokenizer, max_length):
    all_input_ids = []
    all_attention_masks = []
    all_labels = []
    all_indices = []
    indices = 0
    
    for _, text in enumerate(dataset["text"]):
        encoded = tokenizer(
            text,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            return_overflowing_tokens=True,
            stride=0,
            return_tensors="pt"
        )

        for j in range(len(encoded.input_ids)):
            if encoded.attention_mask[j].sum() > 1:
                all_input_ids.append(encoded.input_ids[j].tolist())
                all_attention_masks.append(encoded.attention_mask[j].tolist())
                all_labels.append(encoded.input_ids[j].tolist())
                all_indices.append(indices)
                indices += 1
            
    return Dataset.from_dict({
        "input_ids": all_input_ids,
        "attention_mask": all_attention_masks,
        "labels": all_labels,
        "idx": all_indices
    })