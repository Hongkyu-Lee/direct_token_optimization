import torch
from transformers.data.data_collator import DataCollatorMixin
from typing import List, Dict, Any
    
class WmdpUnlearnDataCollator(DataCollatorMixin):
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Create the output dictionary
        output = {
            "input_ids": torch.stack([torch.tensor(f["input_ids"]) for f in features]),
            "attention_mask": torch.stack([torch.tensor(f["attention_mask"]) for f in features]),
            "idx": torch.stack([torch.tensor(f["idx"]) for f in features])
        }
        
        return output