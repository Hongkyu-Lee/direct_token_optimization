import torch
import torch.nn.functional as F

def get_loss_fn(loss_type, task):
    if loss_type == "kl":
        if task == "ul":
            return ul_kl
        elif task == "rt":
            return rt_kl
    elif loss_type == "ce":
        if task == "ul":
            return ce
        elif task == "rt":
            return ce
    else:
        raise ValueError(f"Invalid loss_type: {loss_type}")
    
def ul_kl(logits, labels, mask):
    """
    logits: [batch_size, seq_len-1, vocab_size]
    labels: Not used
    """
    uniform_target = torch.ones_like(logits) / logits.size(2)
    
    probs = torch.softmax(logits, dim=-1)
    
    # Compute KL divergence: KL(uniform_target || probs)
    # KL(p||q) = sum(p * log(p/q))
    kl_div = torch.sum(uniform_target * (torch.log(uniform_target) - torch.log(probs)), dim=-1)  # [batch_size, seq_len-1]
    
    # Apply mask and take mean only over non-masked positions
    masked_kl_div = kl_div * mask
    return masked_kl_div.sum() / (mask.sum() + 1e-12)  # Add small epsilon to avoid division by zero

    
def rt_kl(logits, labels, mask):
    """
    logits: [batch_size, seq_len-1, vocab_size]
    labels: [batch_size, seq_len-1, vocab_size]
    """
    
    # Convert to probabilities
    probs = torch.softmax(logits, dim=-1)
    targets = torch.softmax(labels, dim=-1)

    # Compute KL divergence: KL(targets || probs)
    # KL(p||q) = sum(p * log(p/q))
    kl_div = torch.sum(targets * (torch.log(targets + 1e-12) - torch.log(probs + 1e-12)), dim=-1)  # [batch_size, seq_len-1]

    # Apply mask and take mean only over non-masked positions
    masked_kl_div = kl_div * mask
    return masked_kl_div.sum() / (mask.sum() + 1e-12)  # Add small epsilon to avoid division by zero

def ce(logits, labels, mask):
    """
    logits: [batch_size, seq_len-1, vocab_size]
    labels: [batch_size, seq_len-1]
    """
    
    # Compute cross entropy loss explicitly
    log_probs = F.log_softmax(logits, dim=-1)  # [batch_size, seq_len-1, vocab_size]
    token_ids = labels.unsqueeze(-1).long()    # [batch_size, seq_len-1, 1] and convert to long
    per_token_loss = -log_probs.gather(dim=-1, index=token_ids).squeeze(-1)  # [batch_size, seq_len-1]
    
    # Apply mask and take mean only over non-masked positions
    masked_ce_loss = per_token_loss * mask
    return masked_ce_loss.sum() / (mask.sum() + 1e-12)  # Add small epsilon to avoid division by zero
