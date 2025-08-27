#!/usr/bin/env python3
"""
Example: Implementing GatedLoRA - A Novel LoRA Variant
"""

import torch
import torch.nn as nn
import math

class GatedLoraLayer(nn.Module):
    def __init__(self, base_layer, r=8, lora_alpha=8):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.scaling = lora_alpha / r
        
        # Standard LoRA matrices
        in_features = base_layer.in_features
        out_features = base_layer.out_features
            
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        
        # NOVEL: Add gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(in_features, r // 2),
            nn.ReLU(),
            nn.Linear(r // 2, 1),
            nn.Sigmoid()
        )
        
        # Initialize weights
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
    def forward(self, x):
        # Base layer computation
        result = self.base_layer(x)
        
        # NOVEL: Compute adaptive gate
        gate_value = self.gate(x)
        
        # LoRA computation with gating
        lora_out = x @ self.lora_A.weight.T @ self.lora_B.weight.T
        gated_lora = lora_out * gate_value * self.scaling
        
        return result + gated_lora

print("Novel GatedLoRA implementation created!")
print("Key innovation: Learnable gates control LoRA contribution")
