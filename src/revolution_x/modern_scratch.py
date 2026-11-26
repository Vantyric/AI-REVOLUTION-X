"""Small established RMSNorm/RoPE/GQA/SwiGLU decoder for controlled experiments."""


def build_modern_decoder(width=64, depth=2, context=16, shared=False):
    import torch
    from torch import nn
    import torch.nn.functional as F
    if width%8 or width<32 or not 1<=depth<=8 or not 1<=context<=512:
        raise ValueError('Unsupported small-model configuration')
    heads,kvheads=4,2
    dim=width//heads

    class RMS(nn.Module):
        def __init__(self):
            super().__init__();self.weight=nn.Parameter(torch.ones(width))
        def forward(self,x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*self.weight

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1=RMS();self.norm2=RMS()
            self.q=nn.Linear(width,width,bias=False)
            self.k=nn.Linear(width,kvheads*dim,bias=False);self.v=nn.Linear(width,kvheads*dim,bias=False)
            self.out=nn.Linear(width,width,bias=False)
            self.gate=nn.Linear(width,3*width,bias=False);self.up=nn.Linear(width,3*width,bias=False)
            self.down=nn.Linear(3*width,width,bias=False)
            self.register_buffer('inverse_frequency',10000.0**(-torch.arange(0,dim,2).float()/dim))

        def rotate(self,x):
            angle=torch.arange(x.shape[-2],device=x.device)[:,None]*self.inverse_frequency[None,:]
            a,b=x[...,0::2],x[...,1::2]
            return torch.stack((a*angle.cos()-b*angle.sin(),a*angle.sin()+b*angle.cos()),dim=-1).flatten(-2)

        def forward(self,x):
            b,t,_=x.shape
            y=self.norm1(x)
            q=self.rotate(self.q(y).view(b,t,heads,dim).transpose(1,2))
            k=self.rotate(self.k(y).view(b,t,kvheads,dim).transpose(1,2)).repeat_interleave(heads//kvheads,dim=1)
            v=self.v(y).view(b,t,kvheads,dim).transpose(1,2).repeat_interleave(heads//kvheads,dim=1)
            attention=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
            x=x+self.out(attention.transpose(1,2).reshape(b,t,width))
            y=self.norm2(x)
            return x+self.down(F.silu(self.gate(y))*self.up(y))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(256,width)
            self.blocks=nn.ModuleList([Block() for _ in range(1 if shared else depth)])
            self.norm=RMS()
            for module in self.modules():
                if isinstance(module,(nn.Linear,nn.Embedding)):nn.init.normal_(module.weight,std=.02)
        def forward(self,tokens):
            if not 1<=tokens.shape[1]<=context:raise ValueError('Context exceeded')
            hidden=self.embedding(tokens)
            for i in range(depth):hidden=self.blocks[0 if shared else i](hidden)
            return F.linear(self.norm(hidden),self.embedding.weight)
    return Decoder()
