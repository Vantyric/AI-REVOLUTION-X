"""Explicit Metal checks; skipped in ordinary CPU-only test runs."""
import os
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('RX_TEST_METAL') != '1', reason='Explicit local Metal session required')


def test_loss_gradient_excludes_padding_and_prompt():
    import mlx.core as mx
    from revolution_x.sft import assistant_loss
    batch=mx.array([[10,11,12,13,0,0,0]])
    lengths=mx.array([[2,4]])
    logits=mx.zeros((1,6,20))
    def objective(x):
        return assistant_loss(lambda _:x,batch,lengths)[0]
    loss,tokens=assistant_loss(lambda _:logits,batch,lengths)
    grad=mx.grad(objective)(logits)
    assert int(tokens)==2
    assert float(mx.abs(grad[:,0,:]).sum())==0
    assert float(mx.abs(grad[:,3:,:]).sum())==0
    assert float(mx.abs(grad[:,1:3,:]).sum())>0
    other=mx.array([[10,2,12,13,5,6,7]])
    changed,_=assistant_loss(lambda _:logits,other,lengths)
    assert float(changed)==float(loss)


def test_fixed_template_has_only_assistant_answer_targets():
    from pathlib import Path
    from mlx_lm import load
    from revolution_x.sft import encode_chat,render_chat
    root=Path('<local>/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots')
    # Tokenizer only: do not load the model a second time during unit checks.
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(next(root.iterdir())),local_files_only=True)
    messages=[{'role':'system','content':'Be accurate.'},{'role':'user','content':'6*7?'},{'role':'assistant','content':'42'}]
    tokens,offset=encode_chat(tok,messages)
    assert tok.decode(tokens[offset:])=='42<|im_end|>\n'
    native=tok.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True,return_dict=False)
    assert tokens[:offset]==native
