import torch
from transformers.data.data_collator import DataCollatorMixin
from typing import List, Dict, Any

class UnlearnRawDataCollator(DataCollatorMixin):
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "idx": torch.stack([torch.tensor(f["idx"]) for f in features]),
            "input_ids": torch.stack([torch.tensor(f["input_ids"]) for f in features]),
            "attention_mask": torch.stack([torch.tensor(f["attention_mask"]) for f in features]),
        }

class UnlearnDataCollator(DataCollatorMixin):
    """
    Simplified data collator that just batches pre-processed tensors
    """
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:

        batch = {
            "idx": torch.stack([torch.tensor(f["idx"]) for f in features]),
            "input_ids": torch.stack([torch.tensor(f["input_ids"]) for f in features]),
            "attention_mask": torch.stack([torch.tensor(f["attention_mask"]) for f in features]),
        }
        if "start_idx" in features[0]:
            batch["start_idx"] = torch.stack([torch.tensor(f["start_idx"]) for f in features])
        else:
            batch["start_idx"] = None
        return batch

class FlatDataCollator(DataCollatorMixin):
    """
    Simplified data collator that just batches pre-processed tensors
    """
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:

        batch = {
            "idx": torch.stack([torch.tensor(f["idx"]) for f in features]),
            "f_input_ids": torch.stack([torch.tensor(f["f_input_ids"]) for f in features]),
            "f_attention_mask": torch.stack([torch.tensor(f["f_attention_mask"]) for f in features]),
            "f_labels": torch.stack([torch.tensor(f["f_labels"]) for f in features]),
            "e_input_ids": torch.stack([torch.tensor(f["e_input_ids"]) for f in features]),
            "e_attention_mask": torch.stack([torch.tensor(f["e_attention_mask"]) for f in features]),
            "e_labels": torch.stack([torch.tensor(f["f_labels"]) for f in features])
        }
        return batch

class LLMUDataCollator(DataCollatorMixin):

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {
            "ga_input_ids": torch.stack([torch.tensor(f["ga_input_ids"]) for f in features]),
            "ga_label_masks": torch.stack([torch.tensor(f["ga_label_masks"]) for f in features]),
            "ga_attention_mask": torch.stack([torch.tensor(f["ga_attention_mask"]) for f in features]),
            "kl_input_ids": torch.stack([torch.tensor(f["kl_input_ids"]) for f in features]),
            "kl_label_masks": torch.stack([torch.tensor(f["kl_label_masks"]) for f in features]),
            "kl_attention_mask": torch.stack([torch.tensor(f["kl_attention_mask"]) for f in features]),
            "rand_input_ids": torch.stack([torch.tensor(f["rand_input_ids"]) for f in features]),
            "rand_label_masks": torch.stack([torch.tensor(f["rand_label_masks"]) for f in features]),
            "rand_attention_mask": torch.stack([torch.tensor(f["rand_attention_mask"]) for f in features])
        } 
        return batch

class DPODataCollator(DataCollatorMixin):
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:

        batch = {
            "f_input_ids": torch.stack([torch.tensor(f["f_input_ids"]) for f in features]),
            "f_attention_mask": torch.stack([torch.tensor(f["f_attention_mask"]) for f in features]),
            "f_labels_mask": torch.stack([torch.tensor(f["f_labels_mask"]) for f in features]),
            "e_input_ids": torch.stack([torch.tensor(f["e_input_ids"]) for f in features]),
            "e_attention_mask": torch.stack([torch.tensor(f["e_attention_mask"]) for f in features]),
            "e_labels_mask": torch.stack([torch.tensor(f["e_labels_mask"]) for f in features])
        }
        return batch
    
class NPODataCollator(DataCollatorMixin):
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:

        batch = {
            "f_input_ids": torch.stack([torch.tensor(f["f_input_ids"]) for f in features]),
            "f_attention_mask": torch.stack([torch.tensor(f["f_attention_mask"]) for f in features]),
            "f_labels_mask": torch.stack([torch.tensor(f["f_labels_mask"]) for f in features]),
        }
        return batch