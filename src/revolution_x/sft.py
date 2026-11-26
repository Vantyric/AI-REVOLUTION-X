"""Auditable, assistant-only SFT. No changes to installed MLX-LM packages."""
from __future__ import annotations

# Restricted single-turn ChatML rendering, equivalent to the upstream Qwen3
# Instruct-2507 template for system/user/assistant text without tools.
# https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/tokenizer_config.json
INSTRUCT_TEMPLATE = """{%- for m in messages %}{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"""


def render_chat(tokenizer, messages, *, tokenize=True, add_generation_prompt=False):
    if [m.get('role') for m in messages] not in (['system', 'user'], ['system', 'user', 'assistant']):
        raise ValueError('Restricted Qwen Instruct single-turn renderer')
    return tokenizer.apply_chat_template(messages, tokenize=tokenize, return_dict=False,
        add_generation_prompt=add_generation_prompt, chat_template=INSTRUCT_TEMPLATE)


def target_positions(offset: int, length: int, padded_length: int) -> list[int]:
    """Token indices in the *original* sequence, not shifted-logit indices."""
    if not 1 <= offset < length <= padded_length:
        raise ValueError('Invalid assistant offset or sequence length')
    return list(range(offset, length))


def encode_chat(tokenizer, messages: list[dict], max_length: int = 512, *, native_template=False):
    if [m.get('role') for m in messages] != ['system', 'user', 'assistant']:
        raise ValueError('Only single-turn system/user/assistant records supported')
    if not all(isinstance(m.get('content'), str) and m['content'].strip() for m in messages):
        raise ValueError('Empty or malformed messages')
    if native_template:
        options = dict(tokenize=True, return_dict=False, enable_thinking=False)
        tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **options)
        prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **options)
    else:
        tokens = render_chat(tokenizer, messages)
        prefix = render_chat(tokenizer, messages[:-1], add_generation_prompt=True)
    if tokens[:len(prefix)] != prefix:
        raise ValueError('Training template is not prefixed by inference template')
    if len(tokens) > max_length:
        raise ValueError('Refuse truncation: assistant supervision could be lost')
    target_positions(len(prefix), len(tokens), len(tokens))
    return tokens, len(prefix)


def assistant_loss(model, batch, lengths):
    import mlx.core as mx
    import mlx.nn as nn
    logits = model(batch[:, :-1])
    targets = batch[:, 1:]
    positions = mx.arange(1, targets.shape[1] + 1)
    # length is a count; position == length is the first padding token.
    mask = (positions >= lengths[:, 0:1]) & (positions < lengths[:, 1:])
    ntokens = mask.sum()
    losses = nn.losses.cross_entropy(logits, targets).astype(mx.float32)
    return mx.where(mask, losses, 0).sum() / ntokens, ntokens


class EncodedDataset:
    def __init__(self, rows, tokenizer, max_length=512, *, native_template=False):
        self.items = [encode_chat(tokenizer, row['messages'], max_length,
                                  native_template=native_template) for row in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]
