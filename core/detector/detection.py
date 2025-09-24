import torch
from tqdm import tqdm 
from core.trainer.utils import get_per_token_loss_batch


def detect_single(args, batch, models):
    input_ids = batch["input_ids"].cuda()
    attention_masks = batch["attention_mask"].cuda()

    with torch.no_grad():
        outputs = models[0](input_ids, attention_masks)
        orig_logits = outputs.logits

        pt_outputs = models[1](input_ids, attention_masks)
        pt_logits = pt_outputs.logits

    select = diff01(input_ids=input_ids,
                    attention_masks=attention_masks,
                    logits=orig_logits,
                    pt_logits=pt_logits,
                    K_ratio=args.k)

    if args.use_weights:
        return select[0]["target_tokens"].cpu(), select[0]["values"].cpu()
    
    else:
        return select[0]["target_tokens"], None


def detect_target_tokens(args, model, pt_model, tokenizer, dataloader, detectordata=None):
    """
    args: Detector arguments
    model: Target model
    pt_model: pretrained model
    train_dataloader: dataset to use
    detectordata: A DetectorData instance.
    """

    if detectordata is None:
        selection_list = list()
    for batch in tqdm(dataloader,
                      desc="Initializing detector and database",
                      total=len(dataloader),
                      unit="batch"):
        input_ids = batch["input_ids"].cuda()
        attention_masks = batch["attention_mask"].cuda()
        with torch.no_grad():
            output = model(input_ids, attention_masks)
            logits = output.logits

            pt_output = pt_model(input_ids, attention_masks)
            pt_logits = pt_output.logits

            select = diff01(input_ids, attention_masks, logits, pt_logits, K_ratio=args.k)
            if detectordata is None:
                selection_list.extend(select)
        if detectordata is not None:
            for idx, _data in zip(batch["idx"], select):
                detectordata.insert(idx, _data)
    
    if detectordata is None:
        return selection_list

def diff01(input_ids, attention_masks, logits, pt_logits, K_ratio):
    """
    logits: logits from the target model
    pt_logtis: logits from the pretrained model

    diff01: Measure the difference between logits and pt_logits.
            Find token positions such that
                 1. has high loss on pt_model
            2. has low loss on target model
    """

    orig_per_token_loss = get_per_token_loss_batch(logits, input_ids)
    pt_per_token_loss = get_per_token_loss_batch(pt_logits, input_ids)

    orig_per_token_loss = orig_per_token_loss * attention_masks[:, :-1]
    pt_per_token_loss = pt_per_token_loss * attention_masks[:, :-1]

    diff = pt_per_token_loss - orig_per_token_loss
    
    select_out = list()

    for _idx, _attn_mask, _pt_logits  in zip(range(diff.size(0)), attention_masks, pt_logits):
        _k = int(torch.sum(_attn_mask).item() * K_ratio)
        _values, _indices = torch.topk(diff[_idx], _k)
        positive_indices = torch.where(_values > 0)[0]
        _values = _values[positive_indices]
        _indices = _indices[positive_indices]

        _values = (_values - _values.min()) / (_values.max() - _values.min() + 1e-12)

        select_out.append({
            "target_tokens": _indices,
            "values": _values,
            "retain_logit": _pt_logits[:-1, :].cpu()
        })

    return select_out 