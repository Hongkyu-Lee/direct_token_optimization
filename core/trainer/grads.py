import torch
import logging
import torch.nn as nn

logger = logging.getLogger()  # Gets the root logger

def grad_get(model):
    _grad = dict()
    for name, param in model.named_parameters():
        if param.grad is not None:
            _grad[name] = param.grad.clone()
        else:
            _grad[name] = None
    
    return _grad

def grad_zero(model):
    for name, param in model.named_parameters():
        if param.grad is not None:
            param.grad.zero_()

def grad_insert(model, grads, global_step=None):
    combined_norm = 0.0
    param_count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # Extract the valid gradients that exist for this parameter
        valid_grads = list()
        for grad_dict in grads:
            # Skip if grad_dict is None
            if grad_dict is None:
                continue
            # Get gradient if it exists in the dictionary
            if name in grad_dict:
                grad = grad_dict[name]
                if grad is not None:
                    valid_grads.append(grad)
        
        # Combine gradients if we have any valid ones
        if len(valid_grads) > 0:
            combined_grad = sum(valid_grads)
            
            # Ensure the gradient has the same dtype and device as the parameter
            combined_grad = combined_grad.to(dtype=param.dtype, device=param.device)
            
            # Properly set the gradient
            if param.grad is None:
                param.grad = combined_grad.clone()
            else:
                param.grad.copy_(combined_grad)
            
            # Debug: accumulate norm
            combined_norm += param.grad.norm().item() ** 2
            param_count += 1
        else:
            param.grad = None
    
    # Debug: log combined norm inside function
    if param_count > 0:
        combined_norm = combined_norm ** 0.5
        logger.info(f"Step {global_step} - _combine_grads result norm: {combined_norm:.6f}")
    else:
        logger.info(f"Step {global_step} - _combine_grads: No gradients combined")

def grad_default_combine(grad1, grad2):
    """
    Combine two gradients by averaging them
    Args:
        grad1: First gradient dictionary {param_name: gradient_tensor}
        grad2: Second gradient dictionary {param_name: gradient_tensor}
    Returns:
        Dictionary containing averaged gradients
    """
    out_grads = dict()
    
    # Ensure both gradients have the same parameters
    assert set(grad1.keys()) == set(grad2.keys()), "Gradient dictionaries must have the same parameters"
    
    # Average gradients for each parameter
    for param_name in grad1.keys():
        out_grads[param_name] = (grad1[param_name] + grad2[param_name]) / 2.0
        
    return out_grads

def grad_orthogonalize(grad_main, grad_aux):
    out_grads = dict()
    for name in grad_main.keys():
        g1 = grad_main.get(name)
        g2 = grad_aux.get(name)
        
        if g2 is None:
            out_grads[name] = g1.clone() if g1 is not None else None
        elif g1 is not None:
            with torch.no_grad():
                # Calculate projection in one shot
                inner_prod = torch.sum(g1 * g2)
                g2_norm_squared = torch.sum(g2 * g2)
                
                # Add numerical stability check
                if g2_norm_squared > 1e-12:  # Avoid division by very small numbers
                    projection = inner_prod / g2_norm_squared
                    # Calculate orthogonal component without modifying original
                    orthogonal_g1 = g1 - projection * g2
                    del inner_prod, g2_norm_squared, projection
                else:
                    # If g2 is essentially zero, just return g1 unchanged
                    orthogonal_g1 = g1.clone()
                    del inner_prod, g2_norm_squared    
                out_grads[name] = orthogonal_g1
                torch.cuda.empty_cache()
        else:
            out_grads[name] = None

    return out_grads

def grad_orthogonalize_both(grad1, grad2):
    """
    Find the common direction between two gradients by:
    1. Orthogonalizing grad1 with respect to grad2
    2. Orthogonalizing grad2 with respect to grad1
    3. Taking the average of the remaining components
    """
    out_grads = dict()
    
    # First orthogonalize grad1 with respect to grad2
    grad1_orth = grad_orthogonalize(grad1, grad2)
    # Then orthogonalize grad2 with respect to grad1
    grad2_orth = grad_orthogonalize(grad2, grad1)
    
    # Combine the orthogonal components
    for name in grad1.keys():
        g1_orth = grad1_orth.get(name)
        g2_orth = grad2_orth.get(name)
        
        if g1_orth is None or g2_orth is None:
            out_grads[name] = None
            continue
            
        with torch.no_grad():
            # Calculate the average of orthogonal components
            # This gives us the direction that both gradients agree on
            combined_grad = (g1_orth + g2_orth) / 2.0
            
            # Normalize the combined gradient
            norm = torch.norm(combined_grad)
            if norm > 1e-12:  # Numerical stability check
                combined_grad = combined_grad / norm
                
            out_grads[name] = combined_grad
            torch.cuda.empty_cache()
    
    return out_grads
    

def grad_clip_n_descent(optim, model, max_grad_norm):
    if (max_grad_norm is not None and max_grad_norm > 0):
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optim.step()
