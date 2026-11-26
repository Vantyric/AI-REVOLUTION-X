"""Controlled small causal models for studying depth-wise parameter sharing."""
from __future__ import annotations


def build_shared_decoder(*, width=64, depth=2, shared=False, context=64, vocab_size=256):
    import torch
    from torch import nn

    if width%4 or width<16 or not 1<=depth<=8:
        raise ValueError('Unsupported architecture experiment')

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(vocab_size,width)
            self.position=nn.Embedding(context,width)
            self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(
                width,4,4*width,dropout=0.0,activation='gelu',batch_first=True,norm_first=True)
                for _ in range(1 if shared else depth)])
            self.norm=nn.LayerNorm(width)
            self.apply(self.initialize)

        @staticmethod
        def initialize(module):
            if isinstance(module,(nn.Linear,nn.Embedding)):
                nn.init.normal_(module.weight,std=0.02)
                if getattr(module,'bias',None) is not None: nn.init.zeros_(module.bias)

        def forward(self,tokens):
            length=tokens.shape[1]
            if not 1<=length<=context: raise ValueError('Context exceeded')
            positions=torch.arange(length,device=tokens.device)[None,:]
            hidden=self.embedding(tokens)+self.position(positions)
            mask=torch.ones(length,length,device=tokens.device,dtype=torch.bool).triu(1)
            for index in range(depth):
                hidden=self.blocks[0 if shared else index](hidden,src_mask=mask)
            return torch.nn.functional.linear(self.norm(hidden),self.embedding.weight)

    return Decoder()
