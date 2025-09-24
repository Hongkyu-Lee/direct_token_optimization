import os
import torch
from tqdm import tqdm
from functools import partial
from omegaconf import OmegaConf
from core.detector import DetectorData
from core.detector.delta import detect_single as delta


def multi_select(args, model, pt_model, tokenizer, dataloader, detectordata):
    """
    args: detector arguments
    model: target model
    pt_model: reference model
    tokenizer: tokenizer,
    detectordata: A DetectorData instance
    
    use multiple detectors and aggregate the selection
    """
    
    print(args)
    
    # Filter out the detection techniques
    detectors = list()
    detector_args_list = list()
    for _type in args.select:
        # Handle both string references and configuration objects
        detector_type = _type
        detector_args = OmegaConf.create(args[_type])
        detector_args_list.append(detector_args)
        
        # Synchronize k value with the main k value
            
        if detector_type == "delta":
            perturb_token = tokenizer(detector_args.perturb_token, return_tensors='pt', add_special_tokens=True)
            perturb_token_val = perturb_token.input_ids[0, 0]
            detectors.append(partial(delta, args=detector_args, perturb_token_val=perturb_token_val))
        else:
            raise ValueError(f"Error: unknown detector_type: {detector_type}")

    for batch in tqdm(dataloader,
                      desc="Initializing detector and database",
                      total=len(dataloader),
                      unit="batch"):
        selections = list()
        
        for _detector, _args in zip(detectors,detector_args_list):
            _k = int(torch.sum(batch["attention_mask"]).item() * _args.k)
            select = _detector(batch=batch, models=(model, pt_model))
            selections.append(select)
        
        if args.aggregate == "and":
            select = select_and(selections)
        elif args.aggregate == "all":
            select = select_all(selections)
        elif args.aggregate == "random":
            select = select_random(selections)
        elif args.aggregate == "k":
            select = select_k(selections, _k)
        else:
            raise ValueError("Unknown select type")
        select = {"target_tokens": select}
        detectordata.insert(batch["idx"], select)

def select_and(selections):
    # Select indices that appear in every tensor (intersection)
    if not selections:
        return torch.tensor([])
    
    # Convert all tensor selections to sets for efficient intersection
    selection_sets = [set(sel.tolist()) for sel in selections]
    
    # Find the intersection of all sets
    common_indices = selection_sets[0]
    for sel_set in selection_sets[1:]:
        common_indices = common_indices.intersection(sel_set)
    
    # Convert back to a sorted tensor
    return torch.tensor(sorted(list(common_indices)), dtype=selections[0].dtype)

def select_all(selections):
    # Select all indices from all selections (union)
    if not selections:
        return torch.tensor([])
    
    # Convert all tensor selections to sets for efficient union
    selection_sets = [set(sel.tolist()) for sel in selections]
    
    # Find the union of all sets
    all_indices = set()
    for sel_set in selection_sets:
        all_indices = all_indices.union(sel_set)
    
    # Convert back to a sorted tensor
    return torch.tensor(sorted(list(all_indices)), dtype=selections[0].dtype)

def select_random(selections, K):
    # Randomly select K indices from all selections
    if not selections:
        return torch.tensor([])
    
    # Get all unique indices from all selections
    all_indices = set()
    for sel in selections:
        all_indices = all_indices.union(set(sel.tolist()))
    
    # Convert to list and randomly sample K indices
    all_indices_list = list(all_indices)
    if len(all_indices_list) <= K:
        # If we have fewer indices than K, return all of them
        selected_indices = all_indices_list
    else:
        # Randomly sample K indices
        import random
        selected_indices = random.sample(all_indices_list, K)
    
    # Convert back to a sorted tensor
    return torch.tensor(sorted(selected_indices), dtype=selections[0].dtype)

def filter_non_target(target_selections, non_target_selections):
 
    # Get all target indices as a set for efficient lookup
    target_indices = set()
    for target_sel in target_selections:
        target_indices.update(target_sel.tolist())
    
    # Filter each non-target selection to remove target indices
    filtered_selections = []
    for non_target_sel in non_target_selections:
        # Convert to list, filter out target indices, then back to tensor
        filtered_indices = [idx for idx in non_target_sel.tolist() if idx not in target_indices]
        if filtered_indices:  # Only add non-empty selections
            filtered_selections.append(torch.tensor(filtered_indices, dtype=non_target_sel.dtype))
    
    return filtered_selections

def select_k(selections, K):
    print("selections", selections)

    # First select intersections, then evenly select from all selections until reaching K
    if not selections:
        return torch.tensor([])
    
    # First get the intersection (common indices)
    common_indices = select_and(selections)
    print("common_indices", common_indices)
    
    # If we already have K or more common indices, return the first K
    if len(common_indices) >= K:
        return common_indices[:K]
    
    # Otherwise, we need to add more indices from all selections
    selected_indices = set(common_indices.tolist())
    remaining_K = K - len(common_indices)
    
    # Get all unique indices from all selections
    all_indices = set()
    for sel in selections:
        all_indices = all_indices.union(set(sel.tolist()))
    
    # Remove already selected common indices
    available_indices = all_indices - selected_indices
    
    # Evenly distribute the remaining K indices across all selections
    if available_indices:
        available_indices_list = list(available_indices)
        if len(available_indices_list) <= remaining_K:
            # If we have fewer available indices than needed, take all
            additional_indices = available_indices_list
        else:
            # Evenly sample from available indices
            import random
            additional_indices = random.sample(available_indices_list, remaining_K)
        
        # Add the additional indices
        selected_indices.update(additional_indices)
    
    # Convert back to a sorted tensor
    return torch.tensor(sorted(list(selected_indices)), dtype=selections[0].dtype)


def _select_both_target_n_nontarget(args, model, pt_model, tokenizer, dataloader, detectordata):
    """
    args: detector arguments
    model: target model
    pt_model: pretrained model
    tokenizer: tokenizer
    detectordata: A detectordata instance
    """

    detectors = list()
    detector_args_list = list()
    
    for _type in args.select:
        detector_type = _type
        detector_args = OmegaConf.create(args[_type])
        detector_args_list.append(detector_args)

        # Synchronize k value with the main k value
            
        if detector_type == "delta":
            perturb_token = tokenizer(detector_args.perturb_token, return_tensors='pt', add_special_tokens=True)
            perturb_token_val = perturb_token.input_ids[0, 0]
            detectors.append(partial(delta, args=detector_args, perturb_token_val=perturb_token_val))
        else:
            raise ValueError(f"Error: unknown detector_type: {detector_type}")

    for batch in tqdm(dataloader,
                      desc="Initializing detectors",
                      total=len(dataloader),
                      unit="sample"):
        target_selection = list()
        non_target_selection = list()
        
        write_data = {}
        _k = int(torch.sum(batch["attention_mask"]).item() * detector_args_list[0].k)
        for _detector, _type, _args in zip(detectors, args.select, detector_args_list):
            
            select = _detector(batch=batch, models=(model, pt_model))
            if _type == "reference" or _type == "mink":
                _select, orig_logits = select
                print(f"selection {_type} was used for target")
                target_selection.append(_select)
                if orig_logits is not None:
                    write_data['retain_logit'] = orig_logits
            else:
                non_target_selection.append(select)
                print(f"selection {_type} was used for non-target")

        # Process target_selections first
        if len(target_selection) == 1:
            target_select = target_selection[0]

        # process non-target_selection
        non_target_selection = filter_non_target(target_selection, non_target_selection)
        if len(non_target_selection) == 1:
            non_target_select = non_target_selection[0]
        if args.aggregate == "and":
            non_target_select = select_and(non_target_selection)
        elif args.aggregate == "all":
            non_target_select = select_all(non_target_selection)
        elif args.aggregate == "random":
            non_target_select = select_random(non_target_selection)
        elif args.aggregate == "k":
            non_target_select = select_k(non_target_selection, _k)
        else:
            raise ValueError("Unknown non-target-select type")

        if args.flip_non_target:
            # Flip the selection
            input_ids = batch["input_ids"]
            attn_mask = batch["attention_mask"]
            input_ids = input_ids *  attn_mask
            input_ids_idx = torch.where(input_ids > 0)
            flipped_select = torch.tensor([idx for idx in input_ids_idx[1].tolist() 
                                         if idx not in non_target_select.tolist() 
                                         and idx not in target_select.tolist()], 
                                         dtype=torch.long)
            print("target_select", target_select)
            print("non_target_select", non_target_select)
            print("flipped_select", flipped_select)
            non_target_select = flipped_select
        else:
            print("use the ordinary non_target_select")
        
        write_data["target_tokens"] = target_select
        write_data["non_target_tokens"] = non_target_select
        detectordata.insert(batch["idx"], write_data)


def select_both_target_n_nontarget(args, model, pt_model, tokenizer, dataloader, detectordata):
    """
    args: detector arguments
    model: target model
    pt_model: pretrained model
    tokenizer: tokenizer
    detectordata: A detectordata instance
    """

    unlearn_detectors = list()
    unlearn_detector_args = list()
    retain_detectors = list()
    retain_detector_args = list()

    for _type in args.for_unlearn:
        _detector_type = _type
        _detector_args = OmegaConf.create(args[_type])
        unlearn_detector_args.append(_detector_args)

        # Synchronize k value with the main k value

        if _detector_type == "delta":
            perturb_token = tokenizer(_detector_args.perturb_token, return_tensors='pt', add_special_tokens=True)
            perturb_token_val = perturb_token.input_ids[0, 0]
            unlearn_detectors.append(partial(delta, args=_detector_args, perturb_token_val=perturb_token_val))
        else:
            raise ValueError(f"Error: unknown detector_type: {_detector_type}")

    for _type in args.for_retain:
        _detector_type = _type
        if _type == "none": continue
        _detector_args = OmegaConf.create(args[_type])
        retain_detector_args.append(_detector_args)

        # Synchronize k value with the main k value

        if _detector_type == "delta":
            perturb_token = tokenizer(_detector_args.perturb_token, return_tensors='pt', add_special_tokens=True)
            perturb_token_val = perturb_token.input_ids[0, 0]
            retain_detectors.append(partial(delta, args=_detector_args, perturb_token_val=perturb_token_val))
        else:
            raise ValueError(f"Error: unknown detector_type: {_detector_type}")

    for batch in tqdm(dataloader,
                      desc="Initializing detectors",
                      total=len(dataloader),
                      unit="sample"):
        target_selection = list()
        target_weight = list()
        non_target_selection = list()
        non_target_weight = list()

        write_data = {}
        
        for _detector, _type, _args in zip(unlearn_detectors, args.for_unlearn,  unlearn_detector_args):
            with torch.no_grad():
                if pt_model is not None:
                    output = pt_model(batch["input_ids"].cuda(), batch["attention_mask"].cuda())
                else:
                    output = model(batch["input_ids"].cuda(), batch["attention_mask"].cuda())
                write_data["retain_logit"] = output.logits[0, :-1, :].cpu()
                # write_data["retain_logit"] = output.logits[0, :, :].cpu()
            _k = int(torch.sum(batch["attention_mask"]).item() *_args.k)    
            select = _detector(batch=batch, models=(model, pt_model))
            _select, _weight = select
            target_selection.append(_select)
            target_weight.append(_weight)


        # Process target_selections first
        if len(target_selection) == 1:
            target_select = target_selection[0]
            target_weight = target_weight[0]
        else:
            target_weight = None
            if args.aggregate == "and":
                target_select = select_and(target_selection)
            elif args.aggregate == "all":
                target_select = select_all(target_selection)
            elif args.aggregate == "random":
                target_select = select_random(target_selection)
            elif args.aggregate == "k":
                target_select = select_k(target_selection, _k)
            else:
                raise ValueError("Unknown non-target-select type")

        for _detector, _type, _args in zip(retain_detectors, args.for_retain, retain_detector_args):
            _k = int(torch.sum(batch["attention_mask"]).item() * _args.k)
            select = _detector(batch=batch, models=(model, pt_model))
            _select, _weight = select
            non_target_selection.append(_select)
            non_target_weight.append(_weight)

        # process non-target_selection
        if len(non_target_selection) == 0:
            non_target_select = None
        else:
            non_target_selection = filter_non_target(target_selection, non_target_selection)
            if len(non_target_selection) == 1:
                non_target_select = non_target_selection[0]
                non_target_weight = non_target_weight[0]
            else:
                non_target_weight = None
                if args.aggregate == "and":
                    non_target_select = select_and(non_target_selection)
                elif args.aggregate == "all":
                    non_target_select = select_all(non_target_selection)
                elif args.aggregate == "random":
                    non_target_select = select_random(non_target_selection)
                elif args.aggregate == "k":
                    non_target_select = select_k(non_target_selection, _k)
                else:
                    raise ValueError("Unknown non-target-select type")

            if args.flip_non_target:
                # Flip the selection
                input_ids = batch["input_ids"]
                attn_mask = batch["attention_mask"]
                input_ids = input_ids *  attn_mask
                input_ids_idx = torch.where(input_ids > 0)
                flipped_select = torch.tensor([idx for idx in input_ids_idx[1].tolist() 
                                            if idx not in non_target_select.tolist() 
                                            and idx not in target_select.tolist()], 
                                            dtype=torch.long)
                print("target_select", target_select)
                print("non_target_select", non_target_select)
                print("flipped_select", flipped_select)
                non_target_select = flipped_select
            else:
                print("use the ordinary non_target_select")
            
        write_data["target_tokens"] = target_select
        write_data["target_weights"] = target_weight
        write_data["non_target_tokens"] = non_target_select
        write_data["non_target_weights"] = non_target_weight
        detectordata.insert(batch["idx"], write_data)

    if detectordata.save_data:
        detectordata.save() 

def select_both_target_n_nontarget_save(args, model, pt_model, tokenizer, dataloader, detectordata):
    """
    args: detector arguments
    model: target model
    pt_model: pretrained model
    tokenizer: tokenizer
    detectordata: A detectordata instance
    """

    # Setup save_path
    import json
    save_path = os.path.join(detectordata.detectordata_path, "live_save")
    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, "target_tokens")

    unlearn_detectors = list()
    unlearn_detector_args = list()
    retain_detectors = list()
    retain_detector_args = list()

    for _type in args.for_unlearn:
        _detector_type = _type
        _detector_args = OmegaConf.create(args[_type])
        unlearn_detector_args.append(_detector_args)

        # Synchronize k value with the main k value

        if _detector_type == "delta":
            perturb_token = tokenizer(_detector_args.perturb_token, return_tensors='pt', add_special_tokens=True)
            perturb_token_val = perturb_token.input_ids[0, 0]
            unlearn_detectors.append(partial(delta, args=_detector_args, perturb_token_val=perturb_token_val))
        else:
            raise ValueError(f"Error: unknown detector_type: {_detector_type}")

    for _type in args.for_retain:
        _detector_type = _type
        if _type == "none": continue
        _detector_args = OmegaConf.create(args[_type])
        retain_detector_args.append(_detector_args)

        # Synchronize k value with the main k value

        if _detector_type == "delta":
            perturb_token = tokenizer(_detector_args.perturb_token, return_tensors='pt', add_special_tokens=True)
            perturb_token_val = perturb_token.input_ids[0, 0]
            retain_detectors.append(partial(delta, args=_detector_args, perturb_token_val=perturb_token_val))
        else:
            raise ValueError(f"Error: unknown detector_type: {_detector_type}")


    for batch in tqdm(dataloader,
                      desc="Initializing detectors",
                      total=len(dataloader),
                      unit="sample"):
        target_selection = list()
        target_weight = list()
        non_target_selection = list()
        non_target_weight = list()

        write_data = {}
        
        for _detector, _type, _args in zip(unlearn_detectors, args.for_unlearn,  unlearn_detector_args):
            with torch.no_grad():
                if pt_model is not None:
                    output = pt_model(batch["input_ids"].cuda(), batch["attention_mask"].cuda())
                else:
                    output = model(batch["input_ids"].cuda(), batch["attention_mask"].cuda())
                write_data["retain_logit"] = output.logits[0, :-1, :].cpu()
            _k = int(torch.sum(batch["attention_mask"]).item() *_args.k)    
            select = _detector(batch=batch, models=(model, pt_model))
            _select, _weight = select
            target_selection.append(_select)
            target_weight.append(_weight)


        # Process target_selections first
        if len(target_selection) == 1:
            target_select = target_selection[0]
            target_weight = target_weight[0]
        else:
            target_weight = None
            if args.aggregate == "and":
                target_select = select_and(target_selection)
            elif args.aggregate == "all":
                target_select = select_all(target_selection)
            elif args.aggregate == "random":
                target_select = select_random(target_selection)
            elif args.aggregate == "k":
                target_select = select_k(target_selection, _k)
            else:
                raise ValueError("Unknown non-target-select type")

        for _detector, _type, _args in zip(retain_detectors, args.for_retain, retain_detector_args):
            _k = int(torch.sum(batch["attention_mask"]).item() * _args.k)
            select = _detector(batch=batch, models=(model, pt_model))
            _select, _weight = select
            non_target_selection.append(_select)
            non_target_weight.append(_weight)

        # process non-target_selection
        if len(non_target_selection) == 0:
            non_target_select = None
        else:
            non_target_selection = filter_non_target(target_selection, non_target_selection)
            if len(non_target_selection) == 1:
                non_target_select = non_target_selection[0]
                non_target_weight = non_target_weight[0]
            else:
                non_target_weight = None
                if args.aggregate == "and":
                    non_target_select = select_and(non_target_selection)
                elif args.aggregate == "all":
                    non_target_select = select_all(non_target_selection)
                elif args.aggregate == "random":
                    non_target_select = select_random(non_target_selection)
                elif args.aggregate == "k":
                    non_target_select = select_k(non_target_selection, _k)
                else:
                    raise ValueError("Unknown non-target-select type")

            if args.flip_non_target:
                # Flip the selection
                input_ids = batch["input_ids"]
                attn_mask = batch["attention_mask"]
                input_ids = input_ids *  attn_mask
                input_ids_idx = torch.where(input_ids > 0)
                flipped_select = torch.tensor([idx for idx in input_ids_idx[1].tolist() 
                                            if idx not in non_target_select.tolist() 
                                            and idx not in target_select.tolist()], 
                                            dtype=torch.long)
                print("target_select", target_select)
                print("non_target_select", non_target_select)
                print("flipped_select", flipped_select)
                non_target_select = flipped_select
            else:
                print("use the ordinary non_target_select")
            
        write_data["target_tokens"] = target_select
        write_data["target_weights"] = target_weight
        write_data["non_target_tokens"] = non_target_select
        write_data["non_target_weights"] = non_target_weight

        save_data = dict()
        save_data["target_tokens"] = write_data["target_tokens"].to(torch.int).tolist()
        batch_idx = batch["idx"].item()
        batch_file_path = f"{file_path}_batch_{batch_idx}.json"
        with open(batch_file_path, 'w') as f:
            json.dump(save_data, f, indent=2)

        
def select_individual(args, model, pt_model, tokenizer, dataloader, detectordata):
    """
    Debugging function
    args: detector arguments
    model: target model
    pt_model: pre-trained model
    tokenizer: tokenizer
    """

    detector_data_list = list()
    unlearn_detectors = list()
    unlearn_detector_args = list()

    for _type in args.for_unlearn:
        _detector_type = _type
        _detector_args = OmegaConf.create(args[_type])
        unlearn_detector_args.append(_detector_args)

        # Synchronize k value with the main k value

        if _detector_type == "delta":
            perturb_token = tokenizer(_detector_args.perturb_token, return_tensors='pt', add_special_tokens=True)
            perturb_token_val = perturb_token.input_ids[0, 0]
            unlearn_detectors.append(partial(delta, args=_detector_args, perturb_token_val=perturb_token_val))
        else:
            raise ValueError(f"Error: unknown detector_type: {_detector_type}")
        # register a detectordata
        detector_data_list.append(DetectorData(args=args, size=len(dataloader)))
    

    for _detector, _type, _args, _detectordata in zip(unlearn_detectors, args.for_unlearn, unlearn_detector_args, detector_data_list):
        target_selection = list()
        target_weight = list()
        non_target_selection = list()
        non_target_weight = list()

        for batch in tqdm(dataloader,
                        desc="Initializing detectors",
                        total=len(dataloader),
                        unit="sample"):

            write_data = {}
            select = _detector(batch=batch, models=(model,None))
            _select, _weight = select

            write_data["target_tokens"] = _select
            write_data["target_weight"] = _weight
            _detectordata.insert(batch["idx"], write_data)
            
    return detector_data_list



