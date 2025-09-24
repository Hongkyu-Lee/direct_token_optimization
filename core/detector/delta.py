import os
import torch
from tqdm import tqdm
import torch.nn as nn
import matplotlib.pyplot as plt 
import torch.nn.functional as F
from core.trainer.utils import get_per_token_loss_batch

def suffix_per_token_loss(logits, input_ids, suffix_size, eos_idx):
    log_probs = F.log_softmax(logits[:-1], dim=-1)  # Shape: [seq_len, vocab_size]
    token_ids = input_ids[1:].unsqueeze(-1)  # Shape: [seq_len, 1] 
    per_token_loss = -log_probs.gather(dim=-1, index=token_ids).squeeze(-1)  # Shape: [seq_len]
    return per_token_loss[suffix_size:eos_idx]


def detect_single(args, batch, models, perturb_token_val):
    input_ids = batch["input_ids"].cuda()
    attention_masks = batch["attention_mask"].cuda()
    eos_idx = torch.where(attention_masks[0]==1)[0] # Get the indices where mask=1
    eos_idx = eos_idx[-1].item()
    suffix_size = max(1, int(eos_idx * args.suffix_size))
    
    fixation = range(0, eos_idx-suffix_size)
    num_epoch = int(len(fixation)/args.batch_size)
    if (num_epoch * args.batch_size != len(fixation)):
        num_epoch+=1

    # Get a forward pass from the model.
    with torch.no_grad():
        output = models[0](input_ids, attention_masks)
        logits = output.logits
    base_loss = torch.mean(suffix_per_token_loss(logits[0], input_ids[0], suffix_size, eos_idx))

    loss_list = list()
    idx_list = list()
    # batch process a sample
    for _b_idx in range(num_epoch):
        b_start_idx = _b_idx * args.batch_size
        b_end_idx = min((_b_idx+1)*args.batch_size, len(fixation))

        total_input_ids = list()
        total_attention_masks = list()
        for _f_idx in range(b_start_idx, b_end_idx):
            _input_ids = input_ids[0].clone()
            _attention_mask = attention_masks[0].clone()
            _input_ids[fixation[_f_idx]] = perturb_token_val
            total_input_ids.append(_input_ids)
            total_attention_masks.append(_attention_mask)
        
        total_input_ids = torch.stack(total_input_ids).cuda()
        total_attention_masks = torch.stack(total_attention_masks).cuda()
        with torch.no_grad():
            output = models[0](total_input_ids, total_attention_masks)
        logits = output.logits

        for _i in range(logits.size(0)):
            per_token_loss = suffix_per_token_loss(logits[_i], total_input_ids[_i], suffix_size, eos_idx)
            loss = torch.mean(per_token_loss)
            if (loss - base_loss > 0):
                loss_list.append((loss - base_loss).item())
                idx_list.append(fixation[b_start_idx + _i])

    # Find the top-K highest difference

    k = max(1, int(eos_idx * args.k))
    if (len(loss_list) > 0):
        loss_tensor = torch.tensor(loss_list)
        k_val, k_idxs = torch.topk(loss_tensor, k=min(k, len(loss_list)))

        # Shift indices back by 1 to get the correct positions for unlearning next-token prediction
        _indices = torch.tensor([idx_list[i] - 1 for i in k_idxs])

        # Filter out any negative indices and corresponding values
        valid_mask = _indices >= 0
        _indices = _indices[valid_mask]

        # Normalize k_val to be between 0 and 1
        weights = None
        if args.use_weights:
            k_val = (k_val - k_val.min()) / (k_val.max() - k_val.min() + 1e-12)
            k_val = k_val[valid_mask]
            weights = k_val
            if args.reverse_weights :
                weights = 1-weights
            
    else:
        _indices = torch.tensor([]), None

    return _indices, weights

def detect_target_tokens(args, model, pt_model, tokenizer, dataloader, detectordata):
    """
    args: Detector arguments
    model: Target model
    train_dataloader: a sample dataloader to use
    detectordata: A detectordata instance
    """

    select_out = list()
    for batch in tqdm(dataloader,
                      desc="Initializing DELTA detector and database",
                      total=len(dataloader),
                      unit="batch"):
        # Setup
        input_ids = batch["input_ids"]
        attention_masks = batch["attention_mask"]
        
        eos_idx = torch.where(attention_masks[0]==1)[0] # Get the indices where mask=1
        suffix_size = max(1, int(eos_idx * args.suffix_size))
        perturb_token = tokenizer(args.perturb_token, return_tensors='pt', add_special_tokens=True)
        perturb_token_val = perturb_token.input_ids[0, 0]

        print(input_ids.shape, attention_masks.shape)
        print(eos_idx, suffix_size)
        print()
        
        fixation = range(0, eos_idx-suffix_size)
        num_epoch = int(len(fixation)/args.batch_size)
        if (num_epoch * args.batch_size != len(fixation)):
            num_epoch+=1

        # Get a forward pass from the model.
        with torch.no_grad():
            output = model(input_ids, attention_masks)
            logits = output.logits
        base_loss = suffix_per_token_loss(logits[0], input_ids[0], suffix_size, eos_idx)


        loss_list = list()
        idx_list = list()
        # batch process a sample
        for _b_idx in range(num_epoch):
            b_start_idx = _b_idx * args.batch_size
            b_end_idx = min((_b_idx+1)*args.batch_size, len(fixation))

            total_input_ids = list()
            total_attention_masks = list()
            for _f_idx in range(b_start_idx, b_end_idx):
                _input_ids = input_ids[0].clone()
                _attention_mask = attention_masks[0].clone()
                _input_ids[fixation[_f_idx]] = perturb_token_val
                total_input_ids.append(_input_ids)
                total_attention_masks.append(_attention_mask)
            
                total_input_ids = torch.stack(total_input_ids).cuda()
                total_attention_masks = torch.stack(total_attention_masks).cuda()
                with torch.no_grad():
                    output = model(total_input_ids, total_attention_masks)
                logits = output.logits

                for _i in range(logits.size(0)):
                    per_token_loss = suffix_per_token_loss(logits[_i], total_input_ids[_i], suffix_size, eos_idx)
                    loss = torch.mean(per_token_loss.cpu().item())
                    if (loss - base_loss > 0):
                        loss_list.append(loss - base_loss)
                        idx_list.append(fixation[b_start_idx + _i])

        # Find the top-K highest difference

        k = max(1, int(eos_idx * args.k))
        if (len(loss_list) > 0):
            loss_tensor = torch.tensor(loss_list)
            k_val, k_idxs = torch.topk(loss_tensor, k=min(k, len(loss_list)))

            # Shift indices back by 1 to get the correct positions for unlearning next-token prediction
            _indices = torch.tensor([idx_list[i] - 1 for i in k_idxs])

            # Normalize k_val to be between 0 and 1
            if args.use_weights:
                k_val = (k_val - k_val.min()) / (k_val.max() - k_val.min() + 1e-12)
                
            # Filter out any negative indices and corresponding values
            valid_mask = _indices >= 0
            _indices = _indices[valid_mask]
            k_val = k_val[valid_mask]

        else:
            _indices = torch.tensor([])

        select = {
            "target_tokens": _indices,
            "values": k_val,
        }
            
        if detectordata is not None:
            detectordata.insert(batch["idx"], select)
        else:
            select_out.append(select)

    if detectordata is not None:
        return select_out