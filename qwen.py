"""Loading the frozen model, reading hidden states, short greedy replies."""
import re
import numpy as np
import torch

MODEL = 'Qwen/Qwen3-1.7B'
REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'  # same checkpoint as MotorCircuitLLM2


def pick_device(name='auto'):
    if name != 'auto':
        return name
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def load(model_id=MODEL, revision=REVISION, device='auto'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = pick_device(device)
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    kw = {} if revision in (None, '', 'none') else {'revision': revision}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw).eval().to(device)
    return prepare(model, tok)


def prepare(model, tok):
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def n_blocks(model):
    return model.config.num_hidden_layers


@torch.no_grad()
def hidden_last(model, tok, texts, batch=16, blocks=None):
    """Last-token residual after each decoder block, as float32 numpy.

    Returns an array [n_blocks, len(texts), d]. Index i is the output of
    zero-based block i (hidden_states[i + 1] in Hugging Face terms).
    """
    L = n_blocks(model)
    blocks = list(range(L)) if blocks is None else list(blocks)
    out = None
    dev = next(model.parameters()).device
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], return_tensors='pt', padding=True, return_token_type_ids=False).to(dev)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        chunk = torch.stack([hs[b + 1][:, -1, :] for b in blocks]).float().cpu().numpy()
        out = chunk if out is None else np.concatenate([out, chunk], axis=1)
    return out


def chat(tok, user):
    msgs = [{'role': 'user', 'content': user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def reply(model, tok, users, max_new_tokens=12, batch=16):
    dev = next(model.parameters()).device
    outs = []
    for s in range(0, len(users), batch):
        texts = [chat(tok, u) for u in users[s:s + batch]]
        enc = tok(texts, return_tensors='pt', padding=True, return_token_type_ids=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        new = gen[:, enc['input_ids'].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
    return outs


ACTION_WORDS = [('straight', 'straight'), ('ahead', 'straight'), ('forward', 'straight'),
                ('left', 'left'), ('right', 'right')]


def final_part(text):
    """Text after the last 'final', or the whole reply when there is none."""
    low = text.lower()
    i = low.rfind('final')
    return low[i + 5:] if i >= 0 else low


def parse_action(text):
    """First action word after the last 'Final', else in the whole reply; or None."""
    low = final_part(text)
    best = None
    for word, act in ACTION_WORDS:
        m = re.search(r'\b' + word + r'\b', low)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), act)
    return None if best is None else best[1]


def parse_direction(text, names):
    """First compass word after the last 'Final', else in the whole reply; or None."""
    low = final_part(text)
    best = None
    for i, name in sorted(enumerate(names), key=lambda x: -len(x[1])):
        for m in re.finditer(r'\b' + name + r'\b', low):
            if best is None or m.start() < best[0]:
                best = (m.start(), i)
    return None if best is None else best[1]


def tiny(seed=0, extra_texts=()):
    """A tiny randomly initialised Qwen3 and a word-level tokenizer, for offline tests."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    words = set()
    for t in extra_texts:
        words.update(re.findall(r"\w+|[^\w\s]", t.lower()))
    specials = ['<pad>', '<unk>', '<eos>', '<user>', '<assistant>']
    vocab = {w: i for i, w in enumerate(specials + sorted(words))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token='<unk>'))
    tk.normalizer = normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token='<unk>', pad_token='<pad>',
                                  eos_token='<eos>')
    tok.chat_template = ("{% for m in messages %}<user> {{ m['content'] | lower }} {% endfor %}"
                         "{% if add_generation_prompt %}<assistant>{% endif %}")
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=16, max_position_embeddings=512, pad_token_id=0,
                      eos_token_id=2, tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg).eval()
    return prepare(model, tok)
