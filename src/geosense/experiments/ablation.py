from __future__ import annotations
from itertools import product

def ablation_configs(base, factors):
    """Generate deterministic one-factor-at-a-time ablations around a baseline."""
    configs=[dict(base,ablation='baseline')]
    for key,values in factors.items():
        for value in values:
            c=dict(base); c[key]=value; c['ablation']=f'{key}={value}'; configs.append(c)
    return configs
