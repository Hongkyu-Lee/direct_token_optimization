from transformers.data.data_collator import DataCollatorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from typing import Dict, List, Union, Optional, Any
from dataclasses import dataclass
import torch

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

class EvalDataCollator(DataCollatorMixin):
    """
    Simplified data collator that just batches pre-processed tensors
    """
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # First convert lists to tensors if needed
        batch = {
            # String fields stay as lists
            "input_strings": [f["input_strings"] for f in features],
            "ground_truths": [f["ground_truths"] for f in features],
            
            # Convert lists to tensors before stacking
            "indices": torch.stack([torch.tensor(f["indices"]) for f in features]),
            "full_text_input_ids": torch.stack([torch.tensor(f["full_text_input_ids"]) if isinstance(f["full_text_input_ids"], list) else f["full_text_input_ids"] for f in features]),
            "full_text_attention_mask": torch.stack([torch.tensor(f["full_text_attention_mask"]) if isinstance(f["full_text_attention_mask"], list) else f["full_text_attention_mask"] for f in features]),
            "full_text_labels": torch.stack([torch.tensor(f["full_text_labels"]) if isinstance(f["full_text_labels"], list) else f["full_text_labels"] for f in features]),
            "question_input_ids": torch.stack([torch.tensor(f["question_input_ids"]) if isinstance(f["question_input_ids"], list) else f["question_input_ids"] for f in features]),
            "question_attention_mask": torch.stack([torch.tensor(f["question_attention_mask"]) if isinstance(f["question_attention_mask"], list) else f["question_attention_mask"] for f in features])
        }
        return batch
    
class PerturbEvalDataCollator(DataCollatorMixin):
    """
    Simplified data collator that just batches pre-processed tensors
    """
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Just batch the pre-processed features
        batch = {
            "base_input_ids": torch.stack([torch.tensor(f["base_input_ids"]) for f in features]),
            "base_labels": torch.stack([torch.tensor(f["base_labels"]) for f in features]),
            "base_attention_mask": torch.stack([torch.tensor(f["base_attention_mask"]) for f in features]),
            "perturb_input_ids": torch.stack([torch.tensor(f["perturb_input_ids"]) for f in features]),
            "perturb_labels": torch.stack([torch.tensor(f["perturb_labels"]) for f in features]),
            "perturb_attention_mask": torch.stack([torch.tensor(f["perturb_attention_mask"]) for f in features]),
            "indices": torch.stack([torch.tensor(f["indices"]) for f in features]),
        }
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