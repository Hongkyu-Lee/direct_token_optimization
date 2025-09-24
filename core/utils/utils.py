from transformers import TrainingArguments
from omegaconf import DictConfig
from omegaconf import OmegaConf


def prepare_config_for_wandb(cfg):
    # Convert to primitive types that can be serialized
    cfg_dict = OmegaConf.to_container(
        cfg,
        resolve=True,  # Resolve all references
        enum_to_str=True,  # Convert enums to strings
    )
    return cfg_dict

def convert_hydra_to_hf_args(trainer_cfg: DictConfig):
    # Convert trainer configs
    training_args = TrainingArguments(
        output_dir=trainer_cfg.output_dir,
        num_train_epochs=trainer_cfg.num_train_epochs,
        learning_rate=trainer_cfg.learning_rate,
        weight_decay=trainer_cfg.weight_decay,
        per_device_train_batch_size=trainer_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=trainer_cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=trainer_cfg.gradient_accumulation_steps,
        optim=trainer_cfg.optim,
        # AdamW specific parameters
        adam_beta1=trainer_cfg.get('adam_beta1', 0.9),
        adam_beta2=trainer_cfg.get('adam_beta2', 0.999),
        adam_epsilon=trainer_cfg.get('adam_epsilon', 1e-8),
        bf16=trainer_cfg.bf16,
        bf16_full_eval=trainer_cfg.bf16_full_eval,
        fp16=trainer_cfg.fp16,
        fp16_full_eval=trainer_cfg.fp16_full_eval,
        fp16_backend=trainer_cfg.fp16_backend,
        max_grad_norm=trainer_cfg.max_grad_norm,
        save_strategy=trainer_cfg.save_strategy,
        save_steps=trainer_cfg.save_steps,
        save_total_limit=trainer_cfg.save_total_limit,
        save_safetensors=trainer_cfg.save_safetensors,
        evaluation_strategy=trainer_cfg.evaluation_strategy,
        eval_steps=trainer_cfg.eval_steps,
        eval_accumulation_steps=trainer_cfg.eval_accumulation_steps,
        logging_strategy=trainer_cfg.logging_strategy,
        logging_steps=trainer_cfg.logging_steps,
        logging_first_step=trainer_cfg.logging_first_step,
        load_best_model_at_end=trainer_cfg.load_best_model_at_end,
        metric_for_best_model=trainer_cfg.metric_for_best_model,
        greater_is_better=trainer_cfg.greater_is_better,
        lr_scheduler_type=trainer_cfg.get('lr_scheduler_type', None),
        warmup_steps=trainer_cfg.get('warmup_steps', 0),
        seed=trainer_cfg.seed,
        report_to=["wandb"]
    )

    return training_args