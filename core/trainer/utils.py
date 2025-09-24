import torch.nn.functional as F

def get_per_token_loss(logits, input_ids):
    """
    Get per-token loss for each token in the input
    - logits: [seq_len, vocab_size]
    - inpu_ids: [seq_len]
    """

    log_probs = F.log_softmax(logits[:-1], dim=-1)  # [seq_len-1, vocab_size]
    token_ids = input_ids[1:].unsqueeze(-1)         # [seq_len-1, 1]
    per_token_loss = -log_probs.gather(dim=-1, index=token_ids).squeeze(-1) # [seq_len-1]

    return per_token_loss

def get_per_token_loss_batch(logits, input_ids):
    """
    Get per-token loss for each token in the batched input
    - logits: [batch_size, seq_len, vocab_size]
    - input_ids: [batch_size, seq_len]
    Returns:
    - per_token_loss: [batch_size, seq_len-1]
    """
    # Shift logits and input_ids to align for next token prediction
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)  # [batch_size, seq_len-1, vocab_size]
    token_ids = input_ids[:, 1:].unsqueeze(-1)            # [batch_size, seq_len-1, 1]
    
    # Gather the log probabilities for the target tokens
    per_token_loss = -log_probs.gather(dim=-1, index=token_ids).squeeze(-1)  # [batch_size, seq_len-1]
    
    return per_token_loss