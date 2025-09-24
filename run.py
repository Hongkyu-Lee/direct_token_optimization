import os
import json
import torch
import hydra
import wandb
import numpy as np
from datetime import datetime
from omegaconf import DictConfig
from core.data import get_dataset, get_data_collator
from core.trainer import DirectTokenOptimization
from core.detector import get_detector, DetectorData
from core.utils.utils import (
    prepare_config_for_wandb,
    convert_hydra_to_hf_args
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)

@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):

    wandb_cfgs     = cfg.wandb
    data_cfgs      = cfg.data.unlearn
    trainer_cfgs   = cfg.trainer
    model_cfgs     = cfg.model
    tokenizer_cfgs = cfg.model.tokenizer_args
    path_cfgs      = cfg.path
    unlearn_cfgs   = cfg.unlearn
    detector_cfgs  = cfg.detector

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_cfgs.name = f"{wandb_cfgs.name}_{current_time}"

    wandb.require("core")
    wandb.init(project=wandb_cfgs.project,
               name=wandb_cfgs.name,
               config=prepare_config_for_wandb(cfg))

    torch.manual_seed(trainer_cfgs.seed)
    np.random.seed(trainer_cfgs.seed)
    model = AutoModelForCausalLM.from_pretrained(
        model_cfgs.model_args.pretrained_model_name_or_path,
        cache_dir=path_cfgs.cache_dir,
        attn_implementation=model_cfgs.model_args.attn_implementation,
        torch_dtype=getattr(torch, model_cfgs.model_args.torch_dtype),
        device_map="auto"
    )
    orig_model=None
    pt_model=None
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_cfgs.pretrained_model_name_or_path,
        cache_dir=path_cfgs.cache_dir,
        use_fast=tokenizer_cfgs.use_fast_tokenizer,
        max_length=data_cfgs.max_seq_length, 
        truncation=True
    )

    # Set padding token
    tokenizer.pad_token = tokenizer.eos_token

    # Get dataset
    dataset = get_dataset(data_args=data_cfgs,
                         model_args=model_cfgs,
                         path_args=path_cfgs,
                         tokenizer=tokenizer)
    
    # Get data collator
    data_collators = get_data_collator(data_args=data_cfgs,
                                        model_args=model_cfgs,
                                        tokenizer=tokenizer)


    # Set save directory
    trainer_cfgs.output_dir = os.path.join(trainer_cfgs.output_dir,
                                           data_cfgs.subset,
                                           model_cfgs.model_args.pretrained_model_name_or_path,
                                           wandb_cfgs.project,
                                           wandb_cfgs.name)
    
    # run detection
    batch_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=trainer_cfgs.per_device_train_batch_size,
        collate_fn=data_collators,
        shuffle=False,
        drop_last=False
    )
    sample_dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        collate_fn=data_collators,
        shuffle=False,
        drop_last=False
    )

    detectordata = DetectorData(detector_cfgs, len(dataset))
    detector = get_detector(detector_cfgs)
    detector(model=model, pt_model=pt_model, tokenizer=tokenizer, dataloader=sample_dataloader, detectordata=detectordata)
    
    # Convert hydra args to hf args
    trainer_cfgs = convert_hydra_to_hf_args(trainer_cfgs)

    # Initialize unlearn trainer
    dto = DirectTokenOptimization(
        args=trainer_cfgs,
        unlearn_args=unlearn_cfgs,
        model=model,
        orig_model=orig_model,
        detectordata=detectordata,
        train_dataset=dataset,
        data_collator=data_collators,
    )
    
    dto.train()
    

if __name__ == "__main__":
    main()

