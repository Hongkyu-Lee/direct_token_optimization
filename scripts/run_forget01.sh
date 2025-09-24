#!/bin/bash

# wandb setup
export WANDB_MODE="online"

# triton cache setup
export TRITON_CACHE_DIR="~/.triton_cache"
mkdir -p $TRITON_CACHE_DIR

# call your anaconda env
source ~/.anaconda/bin/activate
conda activate YOUR_ENV

python run.py \
    data.unlearn.dataset_name=tofu \
    data.unlearn.subset=forget01 \
    path.output_dir="./output" \
    path.cache_dir="~/.cache/" \
    unlearn.target_lr=1e-5 \
    unlearn.non_target_lr=1e-5 \
    unlearn.ul_loss_type="ce" \
    unlearn.rt_loss_type="kl" \
    unlearn.update_type=0 \
    unlearn.update_non_target=true \
    detector=multiple_no_ref \
    detector.for_unlearn=["delta"] \
    detector.for_retain=["none"] \
    detector.delta.k=0.2 \
    detector.delta.suffix_size=0.25 \
    trainer.num_train_epochs=10 \
    trainer.save_total_limit=10 \
    trainer.save_safetensors=true \
    trainer.evaluation_strategy="no" \
    trainer.eval_steps=None \
    wandb.project=YOUR_WANDB_PROEJCT
