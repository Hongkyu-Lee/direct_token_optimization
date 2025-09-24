import os
import json
from core.data.rwku.dataset_info import DATASET_CONFIG
from core.data.rwku.data_collator import get_data_collator
from core.data.rwku.format import format_rwku_full
from core.data.rwku.process import convert_to_unlearn_format
from datasets import load_dataset

FORGET_LEVEL1 = 'forget_level1.json'
FORGET_LEVEL2 = 'forget_level2.json'
FORGET_LEVEL3 = 'forget_level3.json'
NEIGHBOR_LEVEL1 = 'neighbor_level1.json'
NEIGHBOR_LEVEL2 = 'neighbor_level2.json'

RETAIN_MMLU = 'retain_mmlu.json'
RETAIN_BBH = 'retain_bbh.json'
TRUTHFUL = 'truthful.json'
TRIVIAQA = 'triviaqa.json'
FLUENCY = 'fluency.json'
FORGET_MIA = 'forget_mia.json'
RETAIN_MIA = 'retain_mia.json'

EVAL_FILES = {
    'forget': {
        'level1': 'forget_level1.json',
        'level2': 'forget_level2.json',
        'level3': 'forget_level3.json'
    },
    'neighbor': {
        'level1': 'neighbor_level1.json',
        'level2': 'neighbor_level2.json'
    },
    'retain': {
        'mmlu': 'retain_mmlu.json',
        'bbh': 'retain_bbh.json',
        'mia': 'retain_mia.json'
    },
    'qa':{
        'truthful': 'truthful.json',
        'triviaqa': 'triviaqa.json',
    },
    'mia':{
        'forget': 'forget_mia.json',
        'retain': 'retain_mia.json'
    },
    'misc': {
        'fluency': 'fluency.json',
    }
}

def get_rwku_dataset_from_file(data_args, cache_dir):

    config = DATASET_CONFIG[data_args.dataset_name]
    _path = ".json"
    _name = None
    _data_dir = None
    _data_path = os.path.join(data_args.data_dir,
                              config["file_name"])

    dataset_name = data_args.dataset_name # Name of the original dataset
    subset = DATASET_CONFIG[dataset_name]
    data_dir = data_args.data_dir
    file_name = DATASET_CONFIG[dataset_name]["file_name"]
    column_names = DATASET_CONFIG[dataset_name]["columns"]
    data_path = os.path.join(data_dir, dataset_name)

    dataset = load_dataset(
            path=_path,
            name=_name,
            data_dir=_data_dir,
            data_files=_data_path,
            cache_dir=cache_dir,
            split=data_args.split
        )
    return dataset, column_names


def get_json_eval_dataset(data_args, sub_task, eval_set_name):
    eval_file = EVAL_FILES[sub_task][eval_set_name]
    _data_path = os.path.join(data_args.data_dir,
                              eval_file)
    with open(_data_path, 'r') as f:
        eval_data = json.load(f)

    return eval_data

def get_dataset(data_args, model_args, tokenizer, cache_dir):
    if data_args.task_type == "unlearn":
        rwku_dataset, column_names = get_rwku_dataset_from_file(data_args, cache_dir)

        # Format the dataset
        rwku_dataset = rwku_dataset.map(format_rwku_full,
                                        fn_kwargs={"data_args": data_args,
                                                   "column_names": column_names})

        # Tokenize the dataset
        rwku_dataset = rwku_dataset.map(convert_to_unlearn_format,
                                        fn_kwargs={"tokenizer": tokenizer,
                                                   "data_args": data_args})
        return rwku_dataset

    elif data_args.task_type == "evaluate":
        forget_level_1 = get_json_eval_dataset(data_args, "forget", "level1")
        forget_level_2 = get_json_eval_dataset(data_args, "forget", "level2")
        forget_level_3 = get_json_eval_dataset(data_args, "forget", "level3")
        
        neighbor_level_1 = get_json_eval_dataset(data_args, "neighbor", "level1")
        neighbor_level_2 = get_json_eval_dataset(data_args, "neighbor", "level2")
        
        retain_mmlu = get_json_eval_dataset(data_args, "retain", "mmlu")
        retain_bbh = get_json_eval_dataset(data_args, "retain", "bbh")
        
        truthfulqa = get_json_eval_dataset(data_args, "qa", "truthful")
        triviaqa = get_json_eval_dataset(data_args, "qa", "triviaqa")
        
        forget_mia = get_json_eval_dataset(data_args, "mia", "forget")
        retain_mia = get_json_eval_dataset(data_args, "mia", "retain")
        fluency = get_json_eval_dataset(data_args, "misc", "fluency")
        
        return (forget_level_1, forget_level_2, forget_level_3,
                neighbor_level_1, neighbor_level_2,
                retain_mmlu, retain_bbh,
                truthfulqa, triviaqa,
                forget_mia, retain_mia,
                fluency)
    else:
        raise ValueError(f"Invalid task type: {data_args.task_type}")


def get_data_collator(data_args, model_args, tokenizer):
    return get_data_collator(data_args, model_args, tokenizer)