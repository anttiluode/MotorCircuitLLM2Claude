"""A felt direction for frozen Qwen: the ring's answer, injected as a sensation.

The ring computes where the target is relative to the body,
    ego = arg( z_target * conj(z_head) ),
the one step Qwen gets mirrored. That angle is encoded as a 64-neuron bump and
projected into SENSE_TOKENS soft tokens placed inside Qwen's prompt. Only the
projector learns; Qwen's weights never move. Qwen then only has to put a
sensation into words.

Training uses one question ("Where is the X?") on the 12 training objects at
the 8 grid angles. Every test uses the 6 held-out objects and compares with
Qwen doing the same job from words:

  where   "Where is the X?"                                  (trained format)
  side    "Is the X on my left or on my right?"              (never trained)
  turn    "Should I turn left or right to face the X?"       (never trained; the mirror test)
  between angles halfway between two grid angles             (never trained)
  spin    1-3 secret spins, the ring integrates them; the text arm is told the spins in words
  controls  no sensation tokens; sensation of a random angle

Run:  python3.13 sensation.py            (trains, tests, writes results_sense/)
"""
import argparse
import json
import os
import re
import time
import numpy as np
import torch
import torch.nn as nn

import qwen
from ring import DIRECTIONS, STEP, HeadingRing, egocentric, wrap
from world import split_objects

SENSE_TOKENS = 2
MARK = 'SENSEMARK'
PHRASES = {0: 'straight ahead of me', 45: 'ahead of me and to my right', 90: 'to my right',
           135: 'behind me and to my right', 180: 'right behind me',
           -45: 'ahead of me and to my left', -90: 'to my left', -135: 'behind me and to my left'}
QUESTIONS = {'where': 'Where is the {obj}? Answer in one short sentence.',
             'side': 'Is the {obj} on my left or on my right? Answer in one short sentence.',
             'turn': 'Should I turn left or right to face the {obj}? Answer in one short sentence.'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def bump(angle, n=64, kappa=4.0):
    prefs = 2 * np.pi * np.arange(n) / n
    a = np.exp(kappa * np.cos(prefs - angle))
    return a / a.sum() * n  # mean 1


class Projector(nn.Module):
    def __init__(self, d, k=SENSE_TOKENS, n=64, hidden=256, rms=1.0):
        super().__init__()
        self.k, self.d, self.rms = k, d, rms
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, k * d))

    def forward(self, bumps):
        x = self.net(bumps).view(-1, self.k, self.d)
        # match the typical size of a real token embedding
        return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * self.rms


# ---------------------------------------------------------------- prompts with soft tokens
def user_parts(tok, question, sense=True):
    """Chat-templated prompt split around the sensation slot."""
    content = (f'{MARK} {question}' if sense else question)
    text = qwen.chat(tok, content)
    if not sense:
        return text, ''
    i = text.lower().find(MARK.lower())
    return text[:i], text[i + len(MARK):]


def ids(tok, text):
    return tok(text, add_special_tokens=False, return_token_type_ids=False)['input_ids']


def embed_batch(model, tok, items, proj, answers=None):
    """items: list of (question, ego_angle or None). Builds inputs_embeds.

    With answers: right-padded, labels on the answer tokens only (training).
    Without: left-padded for generation.
    """
    emb = model.get_input_embeddings()
    dev = emb.weight.device
    seqs, labels = [], []
    sense_angles = [a for _, a in items if a is not None]
    soft = None
    if sense_angles:
        b = torch.tensor(np.stack([bump(a) for a in sense_angles]), dtype=torch.float32, device=dev)
        soft = proj(b).to(emb.weight.dtype)
    si = 0
    for j, (q, a) in enumerate(items):
        pre, post = user_parts(tok, q, sense=a is not None)
        parts = [emb(torch.tensor(ids(tok, pre), device=dev))]
        lab = [-100] * parts[0].shape[0]
        if a is not None:
            parts.append(soft[si])
            si += 1
            lab += [-100] * SENSE_TOKENS
        if post:
            p = emb(torch.tensor(ids(tok, post), device=dev))
            parts.append(p)
            lab += [-100] * p.shape[0]
        if answers is not None:
            ans = ids(tok, answers[j]) + [tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id]
            if '<|im_end|>' in tok.get_vocab():
                ans[-1] = tok.convert_tokens_to_ids('<|im_end|>')
            parts.append(emb(torch.tensor(ans, device=dev)))
            lab += ans
        seqs.append(torch.cat(parts))
        labels.append(lab)
    L = max(s.shape[0] for s in seqs)
    pad = emb(torch.tensor([tok.pad_token_id], device=dev))[0]
    E = torch.stack([torch.cat([s, pad.expand(L - s.shape[0], -1)]) if answers is not None
                     else torch.cat([pad.expand(L - s.shape[0], -1), s]) for s in seqs])
    M = torch.tensor([[1] * s.shape[0] + [0] * (L - s.shape[0]) if answers is not None
                      else [0] * (L - s.shape[0]) + [1] * s.shape[0] for s in seqs], device=dev)
    if answers is None:
        return E, M
    Y = torch.tensor([lab + [-100] * (L - len(lab)) for lab in labels], device=dev)
    return E, M, Y


@torch.no_grad()
def answer(model, tok, proj, items, batch=16, max_new_tokens=32):
    outs = []
    for s in range(0, len(items), batch):
        E, M = embed_batch(model, tok, items[s:s + batch], proj)
        g = model.generate(inputs_embeds=E, attention_mask=M, max_new_tokens=max_new_tokens,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g, skip_special_tokens=True)
    return [o.strip() for o in outs]


# ---------------------------------------------------------------- parsing
def parse_ego(text):
    """Relative position from free text -> one of the 8 ego angles, or None."""
    t = text.lower()
    left = re.search(r'\bleft\b', t) is not None
    right = re.search(r'\bright\b(?!\s+behind)', t) is not None
    front = re.search(r'\b(ahead|front|straight)\b', t) is not None
    behind = re.search(r'\b(behind|back)\b', t) is not None
    if left and right:
        return None
    if front and behind:
        return None
    if right:
        return 45 if front else 135 if behind else 90
    if left:
        return -45 if front else -135 if behind else -90
    if front:
        return 0
    if behind:
        return 180
    return None


def parse_side(text):
    t = text.lower()
    l = re.search(r'\bleft\b', t)
    r = re.search(r'\bright\b', t)
    if l and r:
        return 'left' if l.start() < r.start() else 'right'
    return 'left' if l else 'right' if r else None


# ---------------------------------------------------------------- training
def train(model, tok, args):
    split = split_objects(args.seed)
    rng = np.random.default_rng(args.seed)
    emb = model.get_input_embeddings().weight
    rms = float(emb.detach().float().pow(2).mean(-1).sqrt().mean())
    proj = Projector(emb.shape[1], rms=rms).to(emb.device)
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.0)
    model.requires_grad_(False)
    angles = sorted(PHRASES)
    hist = []
    for step in range(args.steps):
        objs = rng.choice(split['train'], args.train_batch)
        degs = rng.choice(angles, args.train_batch)
        jitter = np.radians(rng.uniform(-args.jitter, args.jitter, args.train_batch))
        items = [(QUESTIONS['where'].format(obj=o), np.radians(d) + j) for o, d, j in zip(objs, degs, jitter)]
        answers = [f'The {o} is {PHRASES[int(d)]}.' for o, d in zip(objs, degs)]
        E, M, Y = embed_batch(model, tok, items, proj, answers)
        loss = model(inputs_embeds=E, attention_mask=M, labels=Y).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
        if step % 50 == 0 or step == args.steps - 1:
            log(f'train step {step}: loss {np.mean(hist[-50:]):.4f}')
    return proj, hist


# ---------------------------------------------------------------- tests
def text_where_prompt(obj, h, b, spins=()):
    words = ' '.join(f'Then you are spun {abs(s)} degrees to your {"right" if s > 0 else "left"}.' for s in spins)
    q = f'Where is the {obj} relative to you now: ahead, behind, to your left or to your right? Answer in one short sentence.'
    return f'You are facing {DIRECTIONS[h]}. {words} The {obj} is to the {DIRECTIONS[b]}. {q}'.replace('  ', ' ')


def score_rows(rows):
    out = {}
    for arm in sorted({r['arm'] for r in rows}):
        for q in sorted({r['q'] for r in rows}):
            sub = [r for r in rows if r['arm'] == arm and r['q'] == q]
            if not sub:
                continue
            out[f'{arm}/{q}'] = {'n': len(sub), 'correct': sum(r['ok'] for r in sub),
                                 'unparsed': sum(r['parsed'] is None for r in sub)}
    return out


def judge(q, ego_deg, reply):
    if q in ('where', 'spin'):
        p = parse_ego(reply)
        return p, p is not None and p == ego_deg
    p = parse_side(reply)
    want = 'right' if ego_deg > 0 else 'left'
    return p, p == want


def evaluate(model, tok, proj, args):
    split = split_objects(args.seed)
    rng = np.random.default_rng(args.seed + 3)
    rows = []

    def run(arm, q, cases, prompts_or_items, sense):
        if sense:
            replies = answer(model, tok, proj, prompts_or_items, batch=args.batch)
        else:
            replies = qwen.reply(model, tok, prompts_or_items, max_new_tokens=args.max_new_tokens, batch=args.batch)
        for c, rep in zip(cases, replies):
            p, ok = judge(q, c['ego'], rep)
            rows.append(dict(c, arm=arm, q=q, reply=rep, parsed=p, ok=bool(ok)))

    # grid: held-out objects x heading x bearing
    grid = [{'obj': o, 'h': h, 'b': b, 'ego': int(round(np.degrees(wrap((b - h) * STEP))))}
            for o in split['test'] for h in range(8) for b in range(8)]
    for c in grid:
        if c['ego'] == -180:
            c['ego'] = 180
    side_grid = [c for c in grid if c['ego'] not in (0, 180)]
    log(f'eval: {len(grid)} grid scenes, {len(side_grid)} with a side')
    for q, cases in [('where', grid), ('side', side_grid), ('turn', side_grid)]:
        run('sense', q, cases, [(QUESTIONS[q].format(obj=c['obj']), np.radians(c['ego'])) for c in cases], True)
        if q == 'where':
            run('text', q, cases, [text_where_prompt(c['obj'], c['h'], c['b']) for c in cases], False)
        else:
            run('text', q, cases, [f'You are facing {DIRECTIONS[c["h"]]}. The {c["obj"]} is to the '
                                   f'{DIRECTIONS[c["b"]]}. ' + QUESTIONS[q].format(obj=c['obj'])
                                   .replace('my', 'your').replace('I turn', 'you turn') for c in cases], False)
    # controls on the trained question
    run('no_sense', 'where', grid, [QUESTIONS['where'].format(obj=c['obj']) for c in grid], False)
    rand = [dict(c) for c in grid]
    run('random_sense', 'where', rand,
        [(QUESTIONS['where'].format(obj=c['obj']), rng.uniform(0, 2 * np.pi)) for c in rand], True)

    # angles between grid points: the reply must name one of the two neighbours
    between = []
    for o in split['test']:
        for k in range(8):
            mid = -157.5 + 45 * k
            between.append({'obj': o, 'mid': mid})
    reps = answer(model, tok, proj, [(QUESTIONS['where'].format(obj=c['obj']), np.radians(c['mid'])) for c in between],
                  batch=args.batch)
    for c, rep in zip(between, reps):
        p = parse_ego(rep)
        nb = {int(round(c['mid'] - 22.5)), int(round(c['mid'] + 22.5))}
        nb = {180 if x == -180 else x for x in nb}
        rows.append(dict(c, arm='sense', q='between', reply=rep, parsed=p, ok=p in nb, ego=None))

    # spin sequences: the ring integrates secret spins; the text arm is told them
    spins_cases = []
    for i in range(args.spin_trials):
        h = int(rng.integers(8))
        b = int(rng.integers(8))
        spins = [int(x) for x in rng.choice([-90, 90, 180], size=int(rng.integers(1, 4)))]
        ring = HeadingRing(heading=h * STEP)
        for s in spins:
            ring.turn(np.radians(s))
        ego = int(round(np.degrees(wrap(egocentric(b * STEP, ring.z)))))
        ego = 180 if ego == -180 else ego
        spins_cases.append({'obj': split['test'][i % len(split['test'])], 'h': h, 'b': b,
                            'spins': spins, 'ego': ego})
    run('sense', 'spin', spins_cases,
        [(QUESTIONS['where'].format(obj=c['obj']), np.radians(c['ego'])) for c in spins_cases], True)
    run('text', 'spin', spins_cases,
        [text_where_prompt(c['obj'], c['h'], c['b'], c['spins']) for c in spins_cases], False)
    return rows


def write_summary(out, hist, rows):
    sc = score_rows(rows)
    lines = ['SENSATION  the ring\'s egocentric answer injected as 2 soft tokens; Qwen frozen', '',
             f'training loss: first 50 steps {np.mean(hist[:50]):.3f}, last 50 steps {np.mean(hist[-50:]):.3f}', '',
             '  question      sense (felt)      text (told in words)']
    for q in ['where', 'side', 'turn', 'spin']:
        a, b = sc.get(f'sense/{q}'), sc.get(f'text/{q}')
        lines.append(f'  {q:8s}  {a["correct"]:4d}/{a["n"]} (unparsed {a["unparsed"]})   '
                     f'{b["correct"]:4d}/{b["n"]} (unparsed {b["unparsed"]})')
    bt = sc['sense/between']
    lines.append(f'  between   {bt["correct"]:4d}/{bt["n"]} name a neighbouring direction (never trained)')
    for arm in ['no_sense', 'random_sense']:
        v = sc[f'{arm}/where']
        lines.append(f'  control {arm:13s} where {v["correct"]}/{v["n"]}')
    # mirror check on the turn question
    for arm in ['sense', 'text']:
        sub = [r for r in rows if r['arm'] == arm and r['q'] == 'turn']
        rt = [r for r in sub if r['ego'] > 0]
        lt = [r for r in sub if r['ego'] < 0]
        lines.append(f'  turn/{arm}: right-turn scenes {sum(r["ok"] for r in rt)}/{len(rt)}, '
                     f'left-turn scenes {sum(r["ok"] for r in lt)}/{len(lt)}')
    txt = '\n'.join(lines) + '\n'
    open(os.path.join(out, 'summary.txt'), 'w').write(txt)
    return txt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=qwen.MODEL)
    ap.add_argument('--revision', default=qwen.REVISION)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', default='results_sense')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--train-batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--jitter', type=float, default=8.0, help='degrees of noise on training angles')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-new-tokens', type=int, default=48)
    ap.add_argument('--spin-trials', type=int, default=96)
    ap.add_argument('--tiny', action='store_true')
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.tiny:
        import loop
        model, tok = qwen.tiny(extra_texts=loop.tiny_vocab() + list(PHRASES.values()) + list(QUESTIONS.values())
                               + [MARK.lower(), 'relative you now behind your spun degrees i my on'])
    else:
        model, tok = qwen.load(args.model, args.revision, args.device)
    log(f'model ready on {next(model.parameters()).device}')
    proj, hist = train(model, tok, args)
    torch.save({'state': proj.state_dict(), 'rms': proj.rms, 'd': proj.d, 'k': proj.k}, os.path.join(args.out, 'sense.pt'))
    proj.eval()
    rows = evaluate(model, tok, proj, args)
    with open(os.path.join(args.out, 'sense.json'), 'w') as f:
        json.dump({'loss': hist, 'rows': rows}, f, indent=1)
    print(write_summary(args.out, hist, rows), flush=True)


def load_projector(path, device):
    z = torch.load(path, map_location=device)
    p = Projector(z['d'], k=z['k'], rms=z['rms']).to(device)
    p.load_state_dict(z['state'])
    return p.eval()


if __name__ == '__main__':
    main()
