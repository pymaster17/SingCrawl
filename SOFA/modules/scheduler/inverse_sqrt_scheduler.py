import math

import torch.optim.lr_scheduler as lr_scheduler


class InverseSquareRootScheduler(lr_scheduler.LRScheduler):
    """
    Inverse Square Root Learning Rate Scheduler with Linear Warmup.
    
    Based on the original Transformer paper "Attention is All You Need".
    
    Formula:
        - During warmup (step <= warmup_steps): 
            lr = base_lr * step / warmup_steps
        - After warmup (step > warmup_steps): 
            lr = base_lr * sqrt(warmup_steps / step)
    
    Args:
        optimizer: Wrapped optimizer
        warmup_steps: Number of warmup steps for linear warmup
        last_epoch: The index of last epoch (default: -1)
    """
    
    def __init__(self, optimizer, warmup_steps, last_epoch=-1):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        step = max(1, self.last_epoch + 1)  # Avoid division by zero
        
        if step <= self.warmup_steps:
            # Linear warmup: lr increases linearly from 0 to base_lr
            scale = step / self.warmup_steps
        else:
            # Inverse square root decay: lr = base_lr * sqrt(warmup_steps / step)
            scale = math.sqrt(self.warmup_steps / step)
        
        return [base_lr * scale for base_lr in self.base_lrs]
