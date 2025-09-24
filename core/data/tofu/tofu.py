from transformers import (
    PreTrainedTokenizer, 
    PreTrainedTokenizerFast, 
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding
)
from datasets import load_dataset, Dataset
from core.data.tofu.format import (
    format_full,
    format_evaluate,
    format_perturb_evaluate,
    format_flat,
    format_llmu,
    format_dpo,
    format_npo
)
from core.data.tofu.process import (
    convert_to_finetune_format,
    convert_to_eval_format,
    convert_to_perturb_format,
    convert_to_unlearn_format,
    convert_to_flat_format,
    convert_to_llmu_format,
    convert_to_dpo_format,
    convert_to_npo_format
)
from core.data.tofu.data_collator import (
    EvalDataCollator,
    PerturbEvalDataCollator,
    UnlearnDataCollator,
    FlatDataCollator,
    LLMUDataCollator,
    DPODataCollator,
    NPODataCollator
)
from typing import Union

def get_dataset(data_args, model_args, tokenizer, left_pad_tokenizer, cache_dir, key_idx=None):
    if data_args.task_type == "finetune":
        tofu_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.subset,
                                    split=data_args.split,
                                    cache_dir=cache_dir)
        tofu_dataset = tofu_dataset.map(format_full,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args
                                        })
        tofu_dataset = tofu_dataset.map(convert_to_finetune_format,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "tokenizer": tokenizer
                                        })
        return tofu_dataset

    elif data_args.task_type == "evaluate":
        if key_idx is None:
            raise ValueError("Key_idx must be provided for evaluate task")
        eval_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.subset[key_idx],
                                    split=data_args.split,
                                    cache_dir=cache_dir)
        orig_columns = eval_dataset.column_names
        eval_dataset = eval_dataset.add_column("indices", list(range(len(eval_dataset))))
        # print("eval_dataset.column_names", eval_dataset.column_names)
        eval_dataset = eval_dataset.map(format_evaluate,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args
                                        })
        eval_dataset = eval_dataset.map(convert_to_eval_format,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "tokenizer": tokenizer,
                                            "left_pad_tokenizer":left_pad_tokenizer,
                                        })
        eval_dataset = eval_dataset.remove_columns(orig_columns)
        # print("eval_dataset.column_names", eval_dataset.column_names)
        eval_perturb_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.subset[key_idx],
                                    split=data_args.split,
                                    cache_dir=cache_dir)
        eval_perturb_dataset = eval_perturb_dataset.add_column("indices", list(range(len(eval_perturb_dataset))))
        eval_perturb_dataset = eval_perturb_dataset.map(format_perturb_evaluate,
                                                        batched=True,
                                                        load_from_cache_file=False,
                                                        fn_kwargs={"data_args": data_args,
                                                                   "model_args": model_args.template_args,
                                                                   "key_idx": key_idx
                                                        })
        eval_perturb_dataset = eval_perturb_dataset.map(convert_to_perturb_format,
                                                        batched=True,
                                                        load_from_cache_file=False,
                                                        fn_kwargs={
                                                            "data_args": data_args,
                                                            "tokenizer": tokenizer
                                                        })

        return eval_dataset, eval_perturb_dataset
    
    elif data_args.task_type == "unlearn":
        tofu_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.subset,
                                    split=data_args.split,
                                    cache_dir=cache_dir)
        tofu_dataset = tofu_dataset.add_column("idx", list(range(len(tofu_dataset))))
        tofu_dataset = tofu_dataset.map(format_full,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args
                                        })
        print("data_args", data_args)
        tofu_dataset = tofu_dataset.map(convert_to_unlearn_format,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "tokenizer": tokenizer
                                        })
        return tofu_dataset

    elif data_args.task_type == "flat":
        tofu_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.subset,
                                    split=data_args.split,
                                    cache_dir=cache_dir)
        tofu_dataset = tofu_dataset.add_column("idx", list(range(len(tofu_dataset))))
        tofu_dataset = tofu_dataset.map(format_flat,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args
                                        })
        tofu_dataset = tofu_dataset.map(convert_to_flat_format,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "tokenizer": tokenizer
                                        })
        return tofu_dataset
    
    elif data_args.task_type == "llmu":
        unlearn_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.ul_subset,
                                    split=data_args.split,
                                    cache_dir=cache_dir)

        retain_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.rt_subset,
                                    split=data_args.split,
                                    cache_dir=cache_dir)
        
        unlearn_length = len(unlearn_dataset)
        retain_dataset_truncated = retain_dataset.select(range(unlearn_length))
        
        unlearn_dataset = unlearn_dataset.add_column("retain_question", retain_dataset_truncated['question'])
        unlearn_dataset = unlearn_dataset.add_column("retain_answer", retain_dataset_truncated['answer'])
 

        unlearn_dataset = unlearn_dataset.map(format_llmu,
                                              batched=True,
                                              load_from_cache_file=False,
                                              fn_kwargs={
                                                "data_args": data_args,
                                                "model_args": model_args.template_args
                                              })
        unlearn_dataset = unlearn_dataset.map(convert_to_llmu_format,
                                              batched=True,
                                              load_from_cache_file=False,
                                              fn_kwargs={
                                                "data_args": data_args,
                                                "tokenizer": tokenizer
                                              })
        return unlearn_dataset

    elif data_args.task_type == "dpo":
        unlearn_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.subset,
                                    split=data_args.split,
                                    cache_dir=cache_dir)

        unlearn_dataset = unlearn_dataset.map(format_dpo,
                                              batched=True,
                                              load_from_cache_file=False,
                                              fn_kwargs={
                                                "data_args": data_args,
                                                "model_args": model_args.template_args
                                              })

        unlearn_dataset = unlearn_dataset.map(convert_to_dpo_format,
                                              batched=True,
                                              load_from_cache_file=False,
                                              fn_kwargs={
                                                "data_args": data_args,
                                                "tokenizer": tokenizer
                                              })
        return unlearn_dataset

    elif data_args.task_type == "npo":
        unlearn_dataset = load_dataset(path="locuslab/TOFU",
                                    name=data_args.subset,
                                    split=data_args.split,
                                    cache_dir=cache_dir)

        unlearn_dataset = unlearn_dataset.map(format_npo,
                                              batched=True,
                                              load_from_cache_file=False,
                                              fn_kwargs={
                                                "data_args": data_args,
                                                "model_args": model_args.template_args
                                              })

        unlearn_dataset = unlearn_dataset.map(convert_to_npo_format,
                                              batched=True,
                                              load_from_cache_file=False,
                                              fn_kwargs={
                                                "data_args": data_args,
                                                "tokenizer": tokenizer
                                              })
        return unlearn_dataset


    else:
        raise ValueError(f"Invalid task type: {data_args.task_type}")


def get_data_collator(data_args,
                      model_args,
                      tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast]):
    if data_args.task_type == "finetune":
        return DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    elif data_args.task_type == "evaluate":
        return (EvalDataCollator(),
                PerturbEvalDataCollator())
    elif data_args.task_type == "unlearn":
        return UnlearnDataCollator()
    elif data_args.task_type == "flat":
        return FlatDataCollator()
    elif data_args.task_type == "llmu":
        return LLMUDataCollator()
    elif data_args.task_type == "dpo":
        return DPODataCollator()
    elif data_args.task_type == "npo":
        return NPODataCollator()
    else:
        raise ValueError(f"Invalid task type: {data_args.task_type}")