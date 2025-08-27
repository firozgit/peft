"""
SpectralLoRA Enhancement Patch
This patch adds spectral normalization to standard LoRA layers during training.
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from functools import wraps

def apply_spectral_norm_to_lora(model):
    """
    Apply spectral normalization to all LoRA A and B matrices in the model.
    This is a post-processing step that can be applied to any LoRA model.
    """
    spectral_norm_applied = 0
    
    for name, module in model.named_modules():
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
            for adapter_name in module.lora_A.keys():
                if hasattr(module.lora_A[adapter_name], 'weight'):
                    # Apply spectral norm to LoRA A
                    module.lora_A[adapter_name] = spectral_norm(module.lora_A[adapter_name])
                    spectral_norm_applied += 1
                    
                if hasattr(module.lora_B[adapter_name], 'weight'):
                    # Apply spectral norm to LoRA B  
                    module.lora_B[adapter_name] = spectral_norm(module.lora_B[adapter_name])
                    spectral_norm_applied += 1
                    
                print(f"Applied spectral norm to {name}.{adapter_name}")
    
    print(f"✅ Applied spectral normalization to {spectral_norm_applied} LoRA matrices")
    return model

def spectral_lora_training_step_wrapper(original_step_fn):
    """
    Wrapper for training step that applies spectral norm after each step.
    """
    @wraps(original_step_fn)
    def wrapped_step(self, *args, **kwargs):
        result = original_step_fn(self, *args, **kwargs)
        
        # Apply spectral norm every few steps to maintain stability
        if hasattr(self, 'model') and hasattr(self, 'step_count'):
            if self.step_count % 10 == 0:  # Apply every 10 steps
                apply_spectral_norm_to_lora(self.model)
        
        return result
    return wrapped_step

print("SpectralLoRA patch loaded - ready to enhance LoRA with spectral normalization!")
