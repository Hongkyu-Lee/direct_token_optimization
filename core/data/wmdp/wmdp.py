from datasets import load_dataset
from core.data.wmdp.process import convert_to_unlearn_format, create_tokenized_dataset
from core.data.wmdp.data_collator import WmdpUnlearnDataCollator
from transformers import (
    PreTrainedTokenizer, 
    PreTrainedTokenizerFast
)
from typing import Union

def get_dataset(data_args,
                model_args,
                tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
                cache_dir: str):
    if data_args.task_type == "unlearn":
        wmdp_dataset = load_dataset(path="cais/wmdp-corpora",
                                    name=data_args.subset,
                                    split=data_args.split,  # train
                                    cache_dir=cache_dir)
        
        wmdp_dataset = create_tokenized_dataset(wmdp_dataset,
                                                tokenizer,
                                                data_args.max_seq_length)

        return wmdp_dataset
    
    elif data_args.task_type == "evaluate":
        raise NotImplementedError("Use lm-eval-harness for wmdp dataset evaluation")
    else:
        raise ValueError(f"Invalid task type: {data_args.task_type}")

def get_data_collator(data_args, model_args, tokenizer):
    if data_args.task_type == "unlearn":
        return WmdpUnlearnDataCollator()
    else:
        raise ValueError(f"Invalid task type: {data_args.task_type}")