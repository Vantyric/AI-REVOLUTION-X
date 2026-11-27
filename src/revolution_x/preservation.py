"""Memory-bounded reference distributions for token-level rehearsal KL."""


def reference_bins(logits,k=32):
    import mlx.core as mx
    if logits.ndim!=2 or not 1<=k<logits.shape[-1]:raise ValueError('Invalid reference shape or bin count')
    probabilities=mx.softmax(logits.astype(mx.float32),axis=-1)
    ids=mx.argsort(probabilities,axis=-1)[:,-k:]
    mass=mx.take_along_axis(probabilities,ids,axis=-1)
    distribution=mx.concatenate([mass,mx.maximum(1-mass.sum(-1,keepdims=True),1e-8)],axis=-1)
    distribution=distribution/distribution.sum(-1,keepdims=True)
    return mx.stop_gradient(ids),mx.stop_gradient(distribution)


def reference_kl(logits,ids,reference):
    import mlx.core as mx
    probabilities=mx.softmax(logits.astype(mx.float32),axis=-1)
    mass=mx.take_along_axis(probabilities,ids,axis=-1)
    distribution=mx.concatenate([mass,mx.maximum(1-mass.sum(-1,keepdims=True),1e-8)],axis=-1)
    distribution=distribution/distribution.sum(-1,keepdims=True)
    return mx.sum(reference*(mx.log(mx.maximum(reference,1e-8))-mx.log(mx.maximum(distribution,1e-8))),axis=-1).mean()
