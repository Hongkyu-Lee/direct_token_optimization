import os
import sys
import time
import math
import torch
import shutil
import logging
import torch.nn as nn
from transformers import Trainer
from omegaconf import DictConfig
from .utils import (
get_per_token_loss,
get_per_token_loss_batch
)
from .grads import (
    grad_get,
    grad_zero,
    grad_insert,
    grad_default_combine,
    grad_orthogonalize,
    grad_orthogonalize_both,
    grad_clip_n_descent,
)
from .loss import (
    get_loss_fn
)
from transformers.trainer import (
    is_accelerate_available,
    has_length,
    skip_first_batches,
    get_model_param_count,
    speed_metrics,
    TrainOutput,
    TrainerState,
    ExportableState
)
from typing import Dict

logger = logging.getLogger()

class DirectTokenOptimization(Trainer):
    def __init__(self, *args, unlearn_args: DictConfig, detectordata, orig_model=None, **kwargs):
        super().__init__(*args, **kwargs)

        self.target_loss_fn = get_loss_fn(unlearn_args.ul_loss_type, "ul")
        self.non_target_loss_fn = get_loss_fn(unlearn_args.rt_loss_type, "rt")
        self.non_target_loss_type = unlearn_args.rt_loss_type
        self.detectordata = detectordata
        self.create_optimizers(unlearn_args.target_lr, unlearn_args.non_target_lr)
        if unlearn_args.ul_loss_type == "ce":
            self.ascent_target=True
        else:
            self.ascent_target=False
        self.stepwise_update = unlearn_args.stepwise_update
        self.update_type = unlearn_args.update_type
        self.update_non_target = unlearn_args.update_non_target
        self.orig_model = orig_model # Will be set to none if we do not use this.
    

    def _remove_unused_columns(self, dataset, description):
        used_columns = [
            "idx",
            "input_ids",
            "attention_mask",
            "start_idx"
        ]
        dataset_columns = list(dataset.features.keys())
        unused_columns = [col for col in dataset_columns if col not in used_columns]
        dataset = dataset.remove_columns(unused_columns)
        return dataset

    def create_optimizers(self, target_lr, non_target_lr):
        """
        Setup optimizers for both target and non-target
        """ 
        decay_parameters = self.get_decay_parameter_names(self.model)
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.model.named_parameters() if (n in decay_parameters and p.requires_grad)
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    p for n, p in self.model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, self.model)
        # Overwrite `params` in case it's created by `get_optimizer_cls_and_kwargs`
        # e.g. for GaLore optimizer.
        if "params" in optimizer_kwargs:
            optimizer_grouped_parameters = optimizer_kwargs.pop("params")

        # Overwrite `model` in case it's created by `get_optimizer_cls_and_kwargs`
        # e.g. for LOMO optimizer.
        if "model" in optimizer_kwargs:
            optimizer_grouped_parameters = optimizer_kwargs.pop("model")

        # For layer-wise dummy optimizers we overwrite optimizer_grouped_parameters with `optimizer_dict`
        # to avoid arguments conflicts.
        if "optimizer_dict" in optimizer_kwargs:
            optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

        # Create member optimizer with custom learning rate
        target_kwargs = optimizer_kwargs.copy()
        try:
            target_kwargs["lr"] = target_lr
        except AttributeError:
            logger.info(f"Target learning rate not found.. using the default learning rate {target_kwargs['lr']}")

        self.target_optim = optimizer_cls(optimizer_grouped_parameters, **target_kwargs)

        # Create non-member optimizer with custom learning rate
        non_target_kwargs = optimizer_kwargs.copy()
        try:
            non_target_kwargs["lr"] = non_target_lr
        except AttributeError:
            logger.info(f"Non-target learning rate not found.. using the default learning rate {non_target_kwargs['lr']}")
        
        self.non_target_optim = optimizer_cls(optimizer_grouped_parameters, **non_target_kwargs)

        # The base Trainer expects self.optimizer to be defined when saving checkpoints.
        # We map it to target_optim so `state_dict()` is available during checkpointing.
        self.optimizer = self.target_optim

        # Create a constant LR scheduler so checkpoint saving works even though we aren't
        # actively using a learning-rate schedule. This avoids NoneType errors during
        # `Trainer` checkpointing.
        from torch.optim.lr_scheduler import LambdaLR
        # Constant lambda returning 1.0 keeps LR fixed.
        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda=lambda _: 1.0)

    def compute_loss(self, model, inputs):
        idxs = inputs['idx']
        input_ids = inputs['input_ids']
        attention_masks = inputs['attention_mask']
        
        # Get model output
        outputs = model(input_ids, attention_mask=attention_masks)
        logits = outputs.logits

        # Use the batch_processing
        target_tk = self.detectordata.get_target_batch(idxs, attention_masks) # returns [batch_size, seq_size-1] 
        non_target_tk, retain_logits = self.detectordata.get_non_target_batch(idxs, attention_masks) # returns [batch_size, seq_size-1]

        # Move tensors to GPU
        target_tk = target_tk.cuda()
        non_target_tk = non_target_tk.cuda()

        target_labels = input_ids[:, 1:]   # [batch_size, seq_size-1]
        if retain_logits is not None and self.non_target_loss_type == "kl":
            non_target_labels = retain_logits
        else:            
            non_target_labels = input_ids[:, 1:]

        target_loss = self.target_loss_fn(logits=logits[:, :-1], labels=target_labels, mask=target_tk)
        non_target_loss = self.non_target_loss_fn(logits=logits[:, :-1], labels=non_target_labels, mask=non_target_tk)

        return target_loss, non_target_loss

    def compute_train_loss(self, model, inputs, target=False):
        idxs = inputs['idx']
        input_ids = inputs['input_ids']
        attention_masks = inputs['attention_mask']

        # Get model output
        outputs = model(input_ids.cuda(), attention_mask=attention_masks.cuda())
        logits = outputs.logits

        if target:
            select_tk = self.detectordata.get_target_batch(idxs, attention_masks)
            select_tk = select_tk.cuda()
            labels = input_ids[:, 1:]
            logits = logits[:, :-1, :]
            loss = self.target_loss_fn(logits=logits, labels=labels, mask=select_tk)

        else:
            if self.orig_model is not None:
                # get_non_target_batch returns None if retain_logits is not available
                select_tk, retain_logits = self.detectordata.get_non_target_batch(idxs, attention_masks)
                # get the retain_logits
                with torch.no_grad():
                    retain_out = self.orig_model(input_ids, attention_mask=attention_masks)
                retain_logits = retain_out.logits
                select_tk = select_tk.cuda()      
                if self.non_target_loss_type == "kl":
                    labels=retain_logits.cuda()[:, :-1, :]
                else:
                    labels=input_ids[:, 1:].cuda()
                logits = logits[:, :-1, :]
                print(logits.shape)
                print(labels.shape)
                print(select_tk.shape)
                loss = self.non_target_loss_fn(logits=logits, labels=labels, mask=select_tk)

            else:
                # Use the saved_logits
                select_tk, retain_logits = self.detectordata.get_non_target_batch(idxs, attention_masks)  
                # print(retain_logits) 
                if retain_logits is not None:
                    print("retain_logits: ", retain_logits.shape, " ", retain_logits.dtype, logits.dtype)
                select_tk = select_tk.cuda()      
                if self.non_target_loss_type == "kl":
                    labels=retain_logits.cuda()
                else:
                    labels=input_ids[:, 1:].cuda()
                
                logits = logits[:, :-1, :]
                # print(logits.shape)
                # print(labels.shape)
                # print(select_tk.shape)
                loss = self.non_target_loss_fn(logits=logits, labels=labels, mask=select_tk)


        return loss

    def training_step(self, model, inputs, target):
        """
        1. Get loss
        2. Get gradient
        3. Orthogonalize
        """
        def _process_gradients(_target, _grad_backup):
            with self.compute_loss_context_manager(): 
                loss = self.compute_train_loss(model, inputs, target=_target)

            # Get gradient
            # 1. Check if we are using accelerator
            # 2. Check if we need to do the gradient ascent
            if is_accelerate_available():
                if (_target and self.ascent_target):
                    self.accelerator.backward(-loss)
                else:
                    self.accelerator.backward(loss)
            else:
                if (_target and self.ascent_target):
                    (-loss).backward()
                else:
                    loss.backward()
            
            # check orthogonalization
            # update_type = 0 : No orthogonalization
            # update_type = 1 : orthogonalize (to other gradient)
            if (self.update_type == 0):
                return loss
                # grad_target = grad_get(model)
                # grad_insert(model=model, grads=(grad_target, _grad_backup))   
                # return loss
        
            elif (self.update_type == 1):
                # Need to do the orthogonalization
                grad_target = grad_get(model)
                grad_zero(model)

                # Get loss of the non-target     
                with self.compute_loss_context_manager():
                    loss_aux = self.compute_train_loss(model, inputs, target=not _target)
                
                # Get gradient
                # 1. Check if we are using accelerator
                if is_accelerate_available():
                    if (not _target and self.ascent_target):
                        self.accelerator.backward(-loss_aux)
                    else:
                        self.accelerator.backward(loss_aux)
                else:
                    if (not _target and self.ascent_target):
                        (-loss_aux).backward()
                    else:
                        loss_aux.backward()
                
                grad_non_target = grad_get(model)
                grad_ortho = grad_orthogonalize(grad_main=grad_target, grad_aux=grad_non_target)
                grad_insert(model=model, grads=(grad_ortho, _grad_backup))
                return loss

            else:
                raise ValueError(f"Error: Unexpected gradient update type {self.update_type}")

        model.train()

        # Backup residual gradients (if there are any)
        grad_backup = grad_get(model)
        grad_zero(model)

        # get loss
        # target = 0 : Obtain the grad w.r.t. the target loss only
        # target = 1 : Obtain the grad w.r.t. the non-target loss only
        # target = 2 : Obtain the grad w.r.t. both target and non_target
        if (target == 0): # Get target loss, and gradeint w.r.t. target only
            loss = _process_gradients(_target=True, _grad_backup=grad_backup)
            return loss, None

        elif (target ==  1):
            loss = _process_gradients(_target=False, _grad_backup=grad_backup)
            return loss, None

        elif (target == 2):
            # Get gradients from both loss terms
            # Combine gradients
            # 1. Get target grad first
            with self.compute_loss_context_manager():
                target_loss = self.compute_train_loss(model, inputs, target=True)
            
            if is_accelerate_available():
                if self.ascent_target:
                    self.accelerator.backward(-target_loss)
                else:
                    self.accelerate.backward(target_loss)
            else:
                if self.ascent_target:
                    (-target_loss).backward()
                else:
                    target_loss.backward()

            grad_target = grad_get(model)
            grad_zero(model)

            # 2. Get non-target grad
            with self.compute_loss_context_manager():
                non_target_loss = self.compute_train_loss(model, inputs, target=False)
            
            if is_accelerate_available():
                self.accelerator.backward(non_target_loss)
            else:
                non_target_loss.backward()
            
            grad_non_target = grad_get(model)
            grad_zero(model)

            # 3. Combine grads
            # update_type = 0 : basic add
            # update_type = 1 : orthogonalize
            if (self.update_type == 0):
                grad_combined = grad_default_combine(grad_target, grad_non_target)
                grad_insert(model=model, grads=(grad_combined, grad_backup))
            
            elif (self.update_type == 1):
                grad_combined = grad_orthogonalize_both(grad_target, grad_non_target)
                grad_insert(model=model, grads=(grad_combined, grad_backup))

            return target_loss, non_target_loss

        else:
            raise ValueError(f"Error: Unexpected target setting {target}")

    def _inner_training_loop(self,
                             batch_size=None,
                             args=None,
                             resume_from_checkpoint=None,
                             trial=None,
                             ignore_keys_for_eval=None):
        # Need to call training_step
        # Need to take a gradient step here

        self.accelerator.free_memory()
        self._train_batch_size=batch_size

        # Get train_dataloader
        train_dataloader = self.get_train_dataloader()

        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = self._train_batch_size * args.gradient_accumulation_steps * args.world_size

        len_dataloader = None
        num_train_tokens = None
        if has_length(train_dataloader):
            len_dataloader = len(train_dataloader)
            num_update_steps_per_epoch = len_dataloader // args.gradient_accumulation_steps
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            num_examples = self.num_examples(train_dataloader)
            if args.max_steps > 0:
                max_steps = args.max_steps
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                )
                # May be slightly incorrect if the last batch in the training dataloader has a smaller size but it's
                # the best we can do.
                num_train_samples = args.max_steps * total_train_batch_size
                if args.include_tokens_per_second:
                    num_train_tokens = (
                        self.num_tokens(train_dataloader, args.max_steps) * args.gradient_accumulation_steps
                    )
            else:
                max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(args.num_train_epochs)
                num_train_samples = self.num_examples(train_dataloader) * args.num_train_epochs
                if args.include_tokens_per_second:
                    num_train_tokens = self.num_tokens(train_dataloader) * args.num_train_epochs
        elif args.max_steps > 0:  # Rely on max_steps when dataloader does not have a working size
            max_steps = args.max_steps
            # Setting a very large number of epochs so we go as many times as necessary over the iterator.
            num_train_epochs = sys.maxsize
            num_update_steps_per_epoch = max_steps
            num_examples = total_train_batch_size * args.max_steps
            num_train_samples = args.max_steps * total_train_batch_size
            if args.include_tokens_per_second:
                num_train_tokens = self.num_tokens(train_dataloader, args.max_steps) * args.gradient_accumulation_steps
        else:
            raise ValueError(
                "args.max_steps must be set to a positive value if dataloader does not have a length, was"
                f" {args.max_steps}"
            )
        
        self.state = TrainerState(
            stateful_callbacks=[
                cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)
            ]
        )
        self.state.is_hyper_param_search = trial is not None
        self.state.train_batch_size = self._train_batch_size

        # Compute absolute values for logging, eval, and save if given as ratio
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        self.state.eval_steps=None
        # if args.eval_steps is not None:
        #     if args.eval_steps < 1:
        #         self.state.eval_steps = math.ceil(max_steps * args.eval_steps)
        #     else:
        #         self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps

        # Configure accelerator
        self.model.train()
        if hasattr(self.lr_scheduler, "step"):
            if self.use_apex:
                model=self.accelerator.prepare(self.model)
            else:
                model, self.target_optim, self.non_target_optim = self.accelerator.prepare(self.model, self.target_optim, self.non_target_optim)
        else:
            model, self.target_optim, self.non_target_optim, self.lr_scheduler = self.accelerator.prepare(self.model, self.target_optim, self.non_target_optim, self.lr_scheduler)
        
        # Begin training
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples:,}")
        logger.info(f"  Num Epochs = {num_train_epochs:,}")
        logger.info(f"  Instantaneous batch size per device = {self.args.per_device_train_batch_size:,}")
        if self.args.per_device_train_batch_size != self._train_batch_size:
            logger.info(f"  Training with DataParallel so batch size has been adjusted to: {self._train_batch_size:,}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size:,}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_steps:,}")
        logger.info(f"  Number of trainable parameters = {get_model_param_count(model, trainable_only=True):,}")

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        # Update the references
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader

        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        # tr_loss = torch.tensor(0.0).to(args.device)
        target_loss = torch.tensor(0.0).to(args.device)
        non_target_loss = torch.tensor(0.0).to(args.device)
        unlearn_loss = torch.tensor(0.0).to(args.device)
        # _total_loss_scalar is updated everytime .item() has to be called on tr_loss and stores the sum of all losses
        self._total_loss_scalar = 0.0
        self._target_loss_scalar = 0.0
        self._non_target_loss_scalar = 0.0
        self._unlearn_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        total_batched_samples = 0
        for epoch in range(epochs_trained, num_train_epochs):
            epoch_iterator = train_dataloader

            if hasattr(epoch_iterator, "set_epoch"):
                epoch_iterator.set_epoch(epoch)

            # Reset the past mems state at the beginning of each epoch if necessary.
            if args.past_index >= 0:
                self._past = None

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            if epoch == epochs_trained and resume_from_checkpoint is not None and steps_trained_in_current_epoch == 0:
                self._load_rng_state(resume_from_checkpoint)

            rng_to_sync = False
            steps_skipped = 0
            if steps_trained_in_current_epoch > 0:
                epoch_iterator = skip_first_batches(epoch_iterator, steps_trained_in_current_epoch)
                steps_skipped = steps_trained_in_current_epoch
                steps_trained_in_current_epoch = 0
                rng_to_sync = True

            step = -1
            for step, inputs in enumerate(epoch_iterator):
                total_batched_samples += 1

                if rng_to_sync:
                    self._load_rng_state(resume_from_checkpoint)
                    rng_to_sync = False

                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if steps_trained_progress_bar is not None:
                        steps_trained_progress_bar.update(1)
                    if steps_trained_in_current_epoch == 0:
                        self._load_rng_state(resume_from_checkpoint)
                    continue
                elif steps_trained_progress_bar is not None:
                    steps_trained_progress_bar.close()
                    steps_trained_progress_bar = None

                # Check stepwise update
                if self.stepwise_update:
                    # Do a stepwise update
                    # Take a gradient update on target loss
                    target_loss_step = None
                    non_target_loss_step = None
                    with self.accelerator.accumulate(model):
                        target_loss_step, _ = self.training_step(model, inputs, target=0)
                    
                    if target_loss_step is not None:
                        target_loss += target_loss_step / (1+self.state.global_step - self._globalstep_last_logged)

                    grad_clip_n_descent(self.target_optim, model, args.max_grad_norm)
                    model.zero_grad()

                    # Take a gradient update on non-target loss
                    if self.update_non_target:
                        with self.accelerator.accumulate(model):
                            non_target_loss_step, _ = self.training_step(model, inputs, target=1)
                        
                        if non_target_loss_step is not None:
                            non_target_loss += non_target_loss_step / (1+self.state.global_step - self._globalstep_last_logged)
                        
                        grad_clip_n_descent(self.non_target_optim, model, args.max_grad_norm)
                        model.zero_grad()

                else:
                    # Do a single update
                    target_loss_step, non_target_loss_step = self.training_step(model, inputs, target=2)
                    
                    if target_loss_step is not None:
                        target_loss += target_loss_step / (1+self.state.global_step - self._globalstep_last_logged)
                    if non_target_loss_step is not None:
                        non_target_loss += non_target_loss_step / (1+self.state.global_step - self._globalstep_last_logged)

                    grad_clip_n_descent(self.target_optim, args.max_grad_norm)

                self.state.global_step += 1
                self.state.epoch = epoch + (step + 1 + steps_skipped) / steps_in_epoch
                self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                self._maybe_log_save_evaluate_train(target_loss, non_target_loss, None, model, trial, epoch, ignore_keys_for_eval)
            
            if step < 0:
                logger.warning(
                    "There seems to be not a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}! This is expected if you're using an IterableDataset and set"
                    f" num_steps ({max_steps}) higher than the number of available samples."
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            self._maybe_log_save_evaluate_train(target_loss, non_target_loss, None, model, trial, epoch, ignore_keys_for_eval)

            if self.control.should_training_stop:
                break
        
        logger.info("\n\nTraining completed")
        
        self._target_loss_scalar += target_loss.item()
        self._non_target_loss_scalar += non_target_loss.item()
        effective_global_step = max(self.state.global_step, 0.001)
        target_loss = self._target_loss_scalar / effective_global_step
        non_target_loss = self._non_target_loss_scalar / effective_global_step

        metrics = speed_metrics(
            "train",
            start_time,
            num_samples=num_train_samples,
            num_steps=self.state.max_steps,
            num_tokens=num_train_tokens,
        )
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["unlearn_loss"] = unlearn_loss
        metrics["target_loss"] = target_loss
        metrics["non_target_loss"] = non_target_loss

        self.is_in_train = False

        self._memory_tracker.stop_and_update_metrics(metrics)

        self.log(metrics)

        run_dir = self._get_output_dir(trial)
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=False, output_dir=run_dir)

        # Delete the last checkpoint when save_total_limit=1 if it's different from the best checkpoint and process allowed to save.
        if self.args.should_save and self.state.best_model_checkpoint is not None and self.args.save_total_limit == 1:
            for checkpoint in checkpoints_sorted:
                if not os.path.samefile(checkpoint, self.state.best_model_checkpoint):
                    logger.info(f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit")
                    shutil.rmtree(checkpoint, ignore_errors=True)

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)

        # Wait for the checkpoint to be uploaded.
        self._finish_current_push()

        # After training we make sure to retrieve back the original forward pass method
        # for the embedding layer by removing the forward post hook.
        if self.neftune_noise_alpha is not None:
            self._deactivate_neftune(self.model)

        return TrainOutput(self.state.global_step, unlearn_loss, metrics)
                    

    def prediction_step(self):
        # This is called during evaluate
        pass

    def evaluate(self):
        # Main evaluate function.
        # Need to call prediction_step()
        pass

    # Functions for loggings and etc.

    def _maybe_log_save_evaluate_train(self, target_loss, non_target_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval):
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:

            logs: Dict[str, float] = {}

            # all_gather + mean() to get average loss over all processes
            target_loss_scalar = self._nested_gather(target_loss).mean().item()
            non_target_loss_scalar = self._nested_gather(non_target_loss).mean().item()

            # reset tr_loss to zero
            # member_loss -= member_loss
            # non_member_loss -= non_member_loss

            logs["member_loss"] = round(target_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            logs["non_member_loss"] = round(non_target_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            if grad_norm is not None:
                logs["grad_norm"] = grad_norm.detach().item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            logs["learning_rate"] = self._get_learning_rate()

            self._target_loss_scalar += target_loss_scalar
            self._non_target_loss_scalar += non_target_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()

            self.log(logs)

        metrics = None
        if self.control.should_evaluate:
            metrics = self._evaluate(trial, ignore_keys_for_eval)

        if self.control.should_save:
            self._save_checkpoint(model, trial, metrics=metrics)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)