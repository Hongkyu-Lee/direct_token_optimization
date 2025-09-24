from transformers import (
    PreTrainedTokenizer, 
    PreTrainedTokenizerFast, 
)
from omegaconf import DictConfig
from typing import Union, Optional
from .tofu.tofu import get_dataset as get_tofu_dataset, get_data_collator as get_tofu_data_collator
from .wmdp.wmdp import get_dataset as get_wmdp_dataset, get_data_collator as get_wmdp_data_collator
from .rwku.rwku import get_dataset as get_rwku_dataset, get_data_collator as get_rwku_data_collator
from .muse.muse import get_dataset as get_muse_dataset, get_data_collator as get_muse_data_collator

__all__ = ["get_dataset", "get_data_collator"]  


def get_dataset(
    data_args: DictConfig,
    model_args: DictConfig,
    path_args: DictConfig,
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    key_idx=None,
    left_pad_tokenizer=None
):
    if data_args.dataset_name == "tofu":
        tofu_dataset = get_tofu_dataset(data_args, model_args, tokenizer, left_pad_tokenizer, path_args.cache_dir, key_idx)
        return tofu_dataset

    elif data_args.dataset_name == "muse":
        muse_dataset = get_muse_dataset(data_args, model_args, tokenizer, path_args.cache_dir)
        return muse_dataset

    elif data_args.dataset_name == "wmdp":
        raise NotImplementedError
        wmdp_dataset = get_wmdp_dataset(data_args, model_args, tokenizer, path_args.cache_dir)
        return wmdp_dataset
    
    elif data_args.dataset_name == "rwku":
        raise NotImplementedError 
        rwku_dataset = get_rwku_dataset(data_args, model_args, tokenizer, path_args.cache_dir)
        return rwku_dataset
    
    else:
        raise ValueError(f"Invalid dataset name: {data_args.dataset_name}")

def get_data_collator(data_args: DictConfig, model_args: DictConfig, tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast]):
    if data_args.dataset_name == "tofu":
        return get_tofu_data_collator(data_args, model_args, tokenizer)
    elif data_args.dataset_name == "muse":
        return get_muse_data_collator(data_args, model_args, tokenizer)
    elif data_args.dataset_name == "wmdp":
        raise NotImplementedError
        return get_wmdp_data_collator(data_args, model_args, tokenizer)
    else:
        raise ValueError(f"Invalid dataset name: {data_args.dataset_name}")