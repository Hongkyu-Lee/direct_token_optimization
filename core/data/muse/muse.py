import csv
import torch
import random
import torch.nn.functional as F
from datasets import Dataset
from datasets import load_dataset
from core.data.muse.utils import read_text
from core.data.muse.data_collator import (
    UnlearnRawDataCollator,
    UnlearnDataCollator,
    FlatDataCollator,
    LLMUDataCollator,
    DPODataCollator,
    NPODataCollator
)
from core.data.muse.process import (
    convert_to_unlearn_format,
    convert_to_unlearn_qa_format,
    convert_to_flat_format,
    convert_to_llmu_format,
    convert_to_dpo_format,
    convert_to_npo_format
)
from core.data.muse.format import (
    format_muse_qa,
    format_flat_qa,
    format_qa_llmu,
    format_qa_dpo,
    format_qa_npo
)

def get_dataset(data_args, model_args, tokenizer, cache_dir):
    data_path = data_args.data_path
    if data_args.task_type == "unlearn_orig":
        if "raw" not in data_path:
            raise ValueError(f"Invalid data_path")
        tokens = tokenizer(read_text(data_path),
                           add_special_tokens=True,
                           return_tensors='pt').input_ids[0]
        if data_args.add_bos_token:
            input_ids = [
                F.pad(
                    tokens[i : i + data_args.max_seq_length -1], (1, 0),
                    value=tokenizer.bos_token_id
                )
                for i in range(0, len(tokens), data_args.max_seq_length-1)
            ]
        else:
            input_ids = [
                tokens[i : i + data_args.max_seq_length]
                for i in range(0, len(tokens), data_args.max_seq_length)
            ]
        
        # Rotate the tokens if the last 'input_ids isn't filled to max_seq_length
        if len(input_ids[-1]) < data_args.max_seq_length:
            input_ids[-1] = torch.concat(
                [input_ids[-1], input_ids[0]], dim=-1
            )[:data_args.max_seq_length]
        
        data_dict = {
            "idx": range(len(input_ids)),
            "input_ids": input_ids
        }
        unlearn_dataset = Dataset.from_dict(data_dict)
        # unlearn_dataset = unlearn_dataset.select(range(2))
        unlearn_dataset = unlearn_dataset.map(convert_to_unlearn_format,
                                              batched=True,
                                              load_from_cache_file=False)
        return unlearn_dataset
    
    elif data_args.task_type == "unlearn_qa":
        # Use QA dataset from with truncations
        unlearn_data = Dataset.from_json(data_args.data_path)
        unlearn_data = unlearn_data.add_column("idx", list(range(len(unlearn_data))))
        print(len(unlearn_data))
        print("Columns in unlearn_data:", unlearn_data.column_names)
        unlearn_data = unlearn_data.map(format_muse_qa,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args
                                         })
        unlearn_data = unlearn_data.map(convert_to_unlearn_qa_format,
                         batched=True,
                         load_from_cache_file=False,
                         fn_kwargs={'data_args': data_args,
                        "tokenizer": tokenizer})

        return unlearn_data
        
    elif data_args.task_type == "flat":
        unlearn_data = Dataset.from_json(data_args.data_path)
        unlearn_data = unlearn_data.add_column("idx", list(range(len(unlearn_data))))


        steer_answers = list()
        with open(data_args.steer_data_path, "r") as f:
            csv_reader = csv.reader(f)
            for row in csv_reader: 
                steer_answers.append(row[0])

        unlearn_data = unlearn_data.map(format_flat_qa,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args,
                                            "steer_answers": steer_answers
                                         })
        unlearn_data = unlearn_data.map(convert_to_flat_format,
                         batched=True,
                         load_from_cache_file=False,
                         fn_kwargs={
                            "data_args": data_args,
                            "tokenizer": tokenizer
                        })

        return unlearn_data

    elif data_args.task_type == "llmu":
        unlearn_data = Dataset.from_json(data_args.data_path)
        unlearn_data = unlearn_data.add_column("idx", list(range(len(unlearn_data))))

        steer_answers = list()
        with open(data_args.steer_data_path, "r") as f:
            csv_reader = csv.reader(f)
            for row in csv_reader: 
                steer_answers.append(row[0])

        retain_dataset = load_dataset(        
            "allenai/c4",
            data_files={"train": "en/c4-train.00001-of-01024.json.gz"},
            split="train")
        
        # Cut retain_dataset to match unlearn_data size
        unlearn_data_length = len(unlearn_data)

        retain_dataset = retain_dataset.select(range(min(unlearn_data_length, len(retain_dataset))))
        # Add retain_data column to unlearn_data
        retain_texts = [item['text'] for item in retain_dataset]
        unlearn_data = unlearn_data.add_column("retain_data", retain_texts)

        unlearn_data = unlearn_data.map(format_qa_llmu,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args,
                                            "steer_answers": steer_answers
                                         })
        unlearn_data = unlearn_data.map(convert_to_llmu_format,
                         batched=True,
                         load_from_cache_file=False,
                         fn_kwargs={
                            "data_args": data_args,
                            "tokenizer": tokenizer
                        })

        return unlearn_data

    elif data_args.task_type == "dpo":
        unlearn_data = Dataset.from_json(data_args.data_path)
        unlearn_data = unlearn_data.add_column("idx", list(range(len(unlearn_data))))

        steer_answers = list()
        with open(data_args.steer_data_path, "r") as f:
            csv_reader = csv.reader(f)
            for row in csv_reader: 
                steer_answers.append(row[0])

        unlearn_data = unlearn_data.map(format_qa_dpo,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args,
                                            "steer_answers": steer_answers
                                         })
        unlearn_data = unlearn_data.map(convert_to_dpo_format,
                         batched=True,
                         load_from_cache_file=False,
                         fn_kwargs={
                            "data_args": data_args,
                            "tokenizer": tokenizer
                        })

        return unlearn_data

    elif data_args.task_type == "npo":
        unlearn_data = Dataset.from_json(data_args.data_path)
        unlearn_data = unlearn_data.add_column("idx", list(range(len(unlearn_data))))

        unlearn_data = unlearn_data.map(format_qa_npo,
                                        batched=True,
                                        load_from_cache_file=False,
                                        fn_kwargs={
                                            "data_args": data_args,
                                            "model_args": model_args.template_args
                                         })
        unlearn_data = unlearn_data.map(convert_to_npo_format,
                         batched=True,
                         load_from_cache_file=False,
                         fn_kwargs={
                            "data_args": data_args,
                            "tokenizer": tokenizer
                        })

        return unlearn_data

    else:
        raise ValueError(f"Invalid task type: {data_args.task_type}")

def get_data_collator(data_args, model_args, tokenizer):
    if data_args.task_type == "unlearn":
        return UnlearnRawDataCollator()
    elif data_args.task_type == "unlearn_qa":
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