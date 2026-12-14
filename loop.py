"""Read - rotate - act. Qwen reads where things are; a ring does the turning.

Run everything (Windows, CUDA):  python3.13 loop.py
Each stage writes its results to the output folder:

  sensor    fit Qwen's compass plane on direct wording, test on held-out
            objects and on wording with no compass word at all
  openloop  ask Qwen to track its heading through 1-4 spoken turns (no ring)
  ego       one decision: turn left, right or go straight to face the object;
            Qwen answering in words vs. Qwen's plane + ring phasor arithmetic
  episodes  walk to a target in a 2D world; text vs ring vs controls
"""
import argparse
import json
import os
import time
import numpy as np

import qwen
import sensor
from ring import DIRECTIONS, STEP, HeadingRing, correct_actions, decide, egocentric, index_of, wrap
from world import CUES, Episode, FAMILIES, OBJECTS, sensor_set, split_objects


def save(out, name, obj):
    with open(os.path.join(out, name), 'w') as f:
        json.dump(obj, f, indent=1)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------- sensor
POSITIONS = {
    # last token of the plain sentence
    'end': lambda text, obj: text,
    # the point where Qwen is about to name the direction
    'probe': lambda text, obj: f'{text} So the {obj} is to the',
}


def stage_sensor(model, tok, args):
    split = split_objects(args.seed)
    sets = {
        'train': sensor_set(split['train'], ['direct']),
        'val': sensor_set(split['val'], ['direct']),
        'test_direct': sensor_set(split['test'], ['direct']),
        'test_indirect': sensor_set(split['test'], ['indirect']),
        # label-free centring: val objects, every direction, each template
        'calib': sensor_set(split['val'], ['direct', 'indirect']),
    }
    report = {'positions': {}, 'used': 'probe'}
    for pos, make in POSITIONS.items():
        texts = sorted({make(r['text'], r['obj']) for rows in sets.values() for r in rows})
        log(f'sensor [{pos}]: {len(texts)} sentences, {qwen.n_blocks(model)} blocks')
        H = qwen.hidden_last(model, tok, texts, batch=args.batch)
        idx = {t: i for i, t in enumerate(texts)}

        def X(rows, b):
            return H[b, [idx[make(r['text'], r['obj'])] for r in rows]]

        def D(rows):
            return np.array([r['d'] for r in rows])

        def centers(b):
            c = {}
            for fam, ts in FAMILIES.items():
                for t in range(len(ts)):
                    rows = [r for r in sets['calib'] if r['family'] == fam and r['template'] == t]
                    c[(fam, t)] = X(rows, b).mean(0)
            return c

        curve = []
        for b in range(H.shape[0]):
            p = sensor.fit(X(sets['train'], b), D(sets['train']))
            v = sensor.score(sensor.angles(X(sets['val'], b), p), D(sets['val']))
            cs = centers(b)
            ind = sets['test_indirect']
            a = np.concatenate([sensor.angles(X([r], b), p, cs[(r['family'], r['template'])]) for r in ind])
            curve.append({'block': b, 'val_acc8': v['acc8'], 'val_err': v['mean_err_deg'],
                          'indirect_acc8_centered': sensor.score(a, D(ind))['acc8']})
        best = max(curve, key=lambda c: (c['val_acc8'], -c['val_err']))['block']
        log(f'sensor [{pos}]: best block {best} by validation (direct wording, held-out objects)')

        plane = sensor.fit(X(sets['train'], best), D(sets['train']))
        shuffled = sensor.fit(X(sets['train'], best), D(sets['train']), np.random.default_rng(args.seed), True)
        cs = centers(best)
        rep = {'block': best, 'curve': curve, 'families': {}}
        for name in ['test_direct', 'test_indirect']:
            rows = sets[name]
            for t in sorted({r['template'] for r in rows}):
                sub = [r for r in rows if r['template'] == t]
                strict = sensor.score(sensor.angles(X(sub, best), plane), D(sub))
                cen = sensor.score(sensor.angles(X(sub, best), plane, cs[(sub[0]['family'], t)]), D(sub))
                ctrl = sensor.score(sensor.angles(X(sub, best), shuffled, cs[(sub[0]['family'], t)]), D(sub))
                z = sensor.project(X(sub, best), plane, cs[(sub[0]['family'], t)])
                rep['families'][f'{name}/{t}'] = {'example': make(sub[0]['text'], sub[0]['obj']),
                                                  'strict': strict, 'centered': cen, 'shuffled_plane': ctrl,
                                                  'points': [[float(v.real), float(v.imag), int(r['d'])]
                                                             for v, r in zip(z, sub)]}
        report['positions'][pos] = rep
        if pos == report['used']:
            np.savez(os.path.join(args.out, 'plane.npz'), block=best, mu=plane['mu'], W=plane['W'],
                     shuffled_W=shuffled['W'], shuffled_mu=shuffled['mu'], position=pos,
                     center_keys=np.array([f'{k[0]}/{k[1]}' for k in cs]),
                     centers=np.stack(list(cs.values())))
        del H
    save(args.out, 'sensor.json', report)
    return report


def load_plane(out):
    z = np.load(os.path.join(out, 'plane.npz'))
    centers = {str(k): v for k, v in zip(z['center_keys'], z['centers'])}
    centers['position'] = str(z['position']) if 'position' in z else 'end'
    return (int(z['block']), {'mu': z['mu'], 'W': z['W']},
            {'mu': z['shuffled_mu'], 'W': z['shuffled_W']}, centers)


def read_bearings(model, tok, args, scenes, plane, centers, block):
    """scenes: list of (text, family, template, obj). Returns compass phasors."""
    make = POSITIONS[centers['position']]
    H = qwen.hidden_last(model, tok, [make(s[0], s[3]) for s in scenes], batch=args.batch, blocks=[block])[0]
    C = np.stack([centers[f'{f}/{t}'] for _, f, t, _ in scenes])
    P = ((H - C) @ plane['W'])
    return P[:, 0] + 1j * P[:, 1]


# ---------------------------------------------------------------- openloop
def stage_openloop(model, tok, args):
    rng = np.random.default_rng(args.seed + 1)
    trials = []
    for start in range(8):
        for length in range(1, 5):
            for rep in range(args.openloop_reps):
                turns = list(rng.choice(['left', 'right'], size=length))
                words = ' '.join(f'Then you turn {t} by 90 degrees.' for t in turns)
                q = (f'You are facing {DIRECTIONS[start]}. {words} Which compass direction are '
                     f'you facing now? Think briefly if you need to, then end with one line: Final: <direction>.')
                ring = HeadingRing(heading=start * STEP)
                for t in turns:
                    ring.turn(-np.pi / 2 if t == 'left' else np.pi / 2)
                trials.append({'start': start, 'turns': turns, 'prompt': q,
                               'truth': index_of(ring.heading)})
    log(f'openloop: {len(trials)} replies')
    answers = qwen.reply(model, tok, [t['prompt'] for t in trials], max_new_tokens=args.max_new_tokens, batch=args.batch)
    for t, a in zip(trials, answers):
        t['reply'] = a
        t['answer'] = qwen.parse_direction(a, DIRECTIONS)
    by_len = {}
    for L in range(1, 5):
        sub = [t for t in trials if len(t['turns']) == L]
        by_len[L] = {'n': len(sub),
                     'qwen_correct': sum(t['answer'] == t['truth'] for t in sub),
                     'qwen_says_start': sum(t['answer'] == t['start'] for t in sub),
                     'start_is_truth': sum(t['start'] == t['truth'] for t in sub),
                     'unparsed': sum(t['answer'] is None for t in sub),
                     'ring_correct': len(sub)}
    save(args.out, 'openloop.json', {'by_length': by_len, 'trials': trials})
    return by_len


# ---------------------------------------------------------------- ego
OPTIONS = ['left', 'right', 'straight']


def closing(rng):
    """Ask for a Final line, listing the three options in a random order."""
    order = list(rng.permutation(OPTIONS))
    return order, (f'Think briefly if you need to, then end with one line that starts with '
                   f'"Final:" followed by one of these words: {order[0]}, {order[1]}, {order[2]}.')


def stage_ego(model, tok, args):
    block, plane, shuffled, centers = load_plane(args.out)
    test = split_objects(args.seed)['test']
    rows = []
    for oi, obj in enumerate(test):
        for fam, ts in FAMILIES.items():
            for h in range(8):
                for b in range(8):
                    t = (oi + h + b) % len(ts)
                    text = ts[t].format(obj=obj, d=DIRECTIONS[b],
                                        cue=CUES[DIRECTIONS[b]])
                    rows.append({'obj': obj, 'family': fam, 'template': t, 'h': h, 'b': b,
                                 'text': text, 'ego_deg': int(round(float(np.degrees(wrap((b - h) * STEP)))))})
    log(f'ego: {len(rows)} scenes')
    orng = np.random.default_rng(args.seed + 7)
    prompts = []
    for r in rows:
        r['options'], tail = closing(orng)
        prompts.append(f'You are facing {DIRECTIONS[r["h"]]}. {r["text"]} To face the {r["obj"]}, '
                       f'should you turn left, turn right, or keep going straight? {tail}')
    replies = qwen.reply(model, tok, prompts, max_new_tokens=args.max_new_tokens, batch=args.batch)
    zs = read_bearings(model, tok, args, [(r['text'], r['family'], r['template'], r['obj']) for r in rows],
                       plane, centers, block)
    zc = read_bearings(model, tok, args, [(r['text'], r['family'], r['template'], r['obj']) for r in rows],
                       shuffled, centers, block)
    for r, rep, z, c in zip(rows, replies, zs, zc):
        ok = correct_actions(np.radians(r['ego_deg']))
        r['reply'] = rep
        r['text_action'] = qwen.parse_action(rep)
        head = HeadingRing(heading=r['h'] * STEP)  # the ring holds the heading, Qwen never sees it
        r['ring_action'] = decide(egocentric(z, head.z))
        r['shuffled_action'] = decide(egocentric(c, head.z))
        r['sensor_deg'] = float(np.degrees(np.angle(z) % (2 * np.pi)))
        for arm in ['text', 'ring', 'shuffled']:
            r[arm + '_ok'] = r[arm + '_action'] in ok
    summary = {}
    for fam in list(FAMILIES) + ['all']:
        sub = [r for r in rows if fam in ('all', r['family'])]
        s = {'n': len(sub)}
        for arm in ['text', 'ring', 'shuffled']:
            s[arm] = sum(r[arm + '_ok'] for r in sub)
        s['text_unparsed'] = sum(r['text_action'] is None for r in sub)
        s['text_says_first_option'] = sum(r['text_action'] == r['options'][0] for r in sub)
        s['text_answers'] = {a: sum(r['text_action'] == a for r in sub)
                             for a in ['left', 'right', 'straight', None]}
        by = {}
        for e in sorted({r['ego_deg'] for r in sub}):
            es = [r for r in sub if r['ego_deg'] == e]
            by[str(int(e))] = {'n': len(es), 'text': sum(r['text_ok'] for r in es),
                               'ring': sum(r['ring_ok'] for r in es)}
        s['by_ego_deg'] = by
        summary[fam] = s
    save(args.out, 'ego.json', {'block': block, 'summary': summary, 'rows': rows})
    return summary


# ---------------------------------------------------------------- episodes
ARMS = ['oracle', 'ring', 'ring_noisy', 'ring_shuffled', 'sensor_no_ring', 'text']


def stage_episodes(model, tok, args, arms=ARMS, fname='episodes.json'):
    block, plane, shuffled, centers = load_plane(args.out)
    tcenters = load_think(args.out) if 'ring_think' in arms else None
    results = {}
    for arm in arms:
        test = split_objects(args.seed)['test']  # objects never used to fit the plane
        eps = [Episode(np.random.default_rng(args.seed * 1000 + i), args.max_steps, test)
               for i in range(args.episodes)]
        noise = args.noisy_ring if arm == 'ring_noisy' else args.ring_noise
        orng = np.random.default_rng(args.seed + 11)
        rings = [HeadingRing(heading=e.heading_true, noise=noise, seed=i)
                 for i, e in enumerate(eps)]
        records = [[] for _ in eps]
        while True:
            live = [i for i, e in enumerate(eps) if not e.done]
            if not live:
                break
            scenes = [eps[i].scene() for i in live]
            if arm == 'text':
                prompts = []
                for i, sc in zip(live, scenes):
                    _, tail = closing(orng)
                    prompts.append(f'You are facing {DIRECTIONS[index_of(eps[i].heading_true)]}. {sc[1]} '
                                   f'To reach the {eps[i].obj}, should you turn left, turn right, or go '
                                   f'straight ahead? {tail}')
                acts = [qwen.parse_action(a) for a in qwen.reply(model, tok, prompts, max_new_tokens=args.max_new_tokens, batch=args.batch)]
            elif arm == 'oracle':
                acts = [decide(egocentric(d * STEP, eps[i].heading_true)) for i, (d, _) in zip(live, scenes)]
            elif arm == 'ring_think':
                thoughts, combined = think_texts(model, tok, args, [(s[1], eps[i].obj) for i, s in zip(live, scenes)])
                H = qwen.hidden_last(model, tok, combined, batch=args.batch, blocks=[block])[0]
                C = np.stack([tcenters[f'{eps[i].family}/{eps[i].template}'] for i in live])
                P = (H - C) @ plane['W']
                acts = [decide(egocentric(complex(x, y), rings[i].z)) for i, (x, y) in zip(live, P)]
            else:
                p = shuffled if arm == 'ring_shuffled' else plane
                zs = read_bearings(model, tok, args,
                                   [(s[1], eps[i].family, eps[i].template, eps[i].obj) for i, s in zip(live, scenes)],
                                   p, centers, block)
                if arm == 'sensor_no_ring':
                    # no integrator: treat the world bearing as if it were already egocentric
                    acts = [decide(float(np.angle(z))) for z in zs]
                else:
                    acts = [decide(egocentric(z, rings[i].z)) for i, z in zip(live, zs)]
            for i, (d, text), a in zip(live, scenes, acts):
                truth = correct_actions(wrap(d * STEP - eps[i].heading_true))
                records[i].append({'scene': text, 'action': a, 'ok': a in truth})
                if arm == 'ring_think':
                    records[i][-1]['thought'] = thoughts[live.index(i)]
                eps[i].act(a if a else 'stay')
                if a == 'left':
                    rings[i].turn(-STEP)
                elif a == 'right':
                    rings[i].turn(STEP)
        steps = [r for rec in records for r in rec]
        results[arm] = {
            'success': sum(e.success for e in eps), 'n': len(eps),
            'mean_steps_success': float(np.mean([e.steps for e in eps if e.success])) if any(e.success for e in eps) else None,
            'mean_final_distance': float(np.mean([np.linalg.norm(e.pos - e.target) for e in eps])),
            'step_decisions_ok': sum(r['ok'] for r in steps), 'step_decisions': len(steps),
            'unparsed': sum(r['action'] is None for r in steps),
            'episodes': [{'target': e.target.tolist(), 'path': [p.tolist() for p in e.path],
                          'family': e.family, 'success': e.success, 'steps': rec}
                         for e, rec in zip(eps, records)]}
        log(f'episodes {arm}: {results[arm]["success"]}/{len(eps)} reached')
    save(args.out, fname, results)
    return {k: {kk: v for kk, v in r.items() if kk != 'episodes'} for k, r in results.items()}


# ---------------------------------------------------------------- think
def clean(reply):
    line = next((x for x in reply.strip().splitlines() if x.strip()), '')
    line = line.replace('*', '').strip()[:200]
    return line if line.endswith(('.', '!', '?')) else line + '.'


def think_texts(model, tok, args, scenes):
    """scenes: list of (sentence, obj). Qwen says one sentence about where the object
    is; the plane is then read at the probe placed after Qwen's own words."""
    prompts = [f'{t} Where is the {o}? Reply with one short sentence.' for t, o in scenes]
    replies = qwen.reply(model, tok, prompts, max_new_tokens=args.think_tokens, batch=args.batch)
    thoughts = [clean(r) for r in replies]
    combined = [f'{t} {th} So the {o} is to the' for (t, o), th in zip(scenes, thoughts)]
    return thoughts, combined


def load_think(out):
    z = np.load(os.path.join(out, 'think.npz'))
    return {str(k): v for k, v in zip(z['center_keys'], z['centers'])}


def stage_think(model, tok, args):
    block, plane, shuffled, centers = load_plane(args.out)
    split = split_objects(args.seed)
    sets = {'calib': sensor_set(split['val'], ['direct', 'indirect']),
            'test_direct': sensor_set(split['test'], ['direct']),
            'test_indirect': sensor_set(split['test'], ['indirect'])}
    keys = sorted({(r['text'], r['obj']) for rows in sets.values() for r in rows})
    log(f'think: {len(keys)} scenes, one reply each, plane at block {block}')
    thoughts, combined = think_texts(model, tok, args, keys)
    H = qwen.hidden_last(model, tok, combined, batch=args.batch, blocks=[block])[0]
    at = {k: i for i, k in enumerate(keys)}

    def X(rows):
        return H[[at[(r['text'], r['obj'])] for r in rows]]

    tc = {}
    for fam, ts in FAMILIES.items():
        for t in range(len(ts)):
            rows = [r for r in sets['calib'] if r['family'] == fam and r['template'] == t]
            tc[f'{fam}/{t}'] = X(rows).mean(0)
    np.savez(os.path.join(args.out, 'think.npz'), center_keys=np.array(list(tc)),
             centers=np.stack(list(tc.values())))
    report = {'block': block, 'families': {}}
    for name in ['test_direct', 'test_indirect']:
        rows = sets[name]
        for t in sorted({r['template'] for r in rows}):
            sub = [r for r in rows if r['template'] == t]
            d = np.array([r['d'] for r in sub])
            th = [thoughts[at[(r['text'], r['obj'])]] for r in sub]
            words = [qwen.parse_direction(x, DIRECTIONS) for x in th]
            cen = sensor.score(sensor.angles(X(sub), plane, tc[f'{sub[0]["family"]}/{t}']), d)
            strict = sensor.score(sensor.angles(X(sub), plane), d)
            report['families'][f'{name}/{t}'] = {
                'strict': strict, 'centered': cen,
                'thought_word_correct': int(sum(w == k for w, k in zip(words, d))),
                'thought_no_compass_word': int(sum(w is None for w in words)), 'n': len(sub),
                'examples': [{'scene': r['text'], 'thought': x, 'truth': DIRECTIONS[r['d']]}
                             for r, x in list(zip(sub, th))[:8]]}
    save(args.out, 'think.json', report)
    log('think: walking with ring vs ring_think')
    stage_episodes(model, tok, args, arms=['ring', 'ring_think'], fname='think_episodes.json')
    return report


# ---------------------------------------------------------------- summary
def write_summary(out):
    lines = ['MotorCircuitLLM2Claude - read, rotate, act', '']
    p = os.path.join(out, 'sensor.json')
    if os.path.exists(p):
        allpos = json.load(open(p))
        for pos, s in allpos['positions'].items():
            used = ' - used downstream' if pos == allpos['used'] else ''
            lines.append(f'SENSOR [{pos}{used}]  compass plane at zero-based block {s["block"]} '
                         f'(chosen on validation, direct wording)')
            lines.append('  8-way accuracy on held-out objects  strict / centred / shuffled-label plane')
            for k, v in s['families'].items():
                lines.append(f'  {k:16s} {v["strict"]["acc8"]:.2f} / {v["centered"]["acc8"]:.2f} / '
                             f'{v["shuffled_plane"]["acc8"]:.2f}   err {v["centered"]["mean_err_deg"]:.0f} deg  '
                             f'ordered {v["centered"]["ordered_steps"]}/8   "{v["example"]}"')
            lines.append('  block curve (val acc8, indirect acc8 centred): ' + ' '.join(
                f'{c["block"]}:{c["val_acc8"]:.2f}/{c["indirect_acc8_centered"]:.2f}' for c in s['curve']))
            lines.append('')
    p = os.path.join(out, 'openloop.json')
    if os.path.exists(p):
        s = json.load(open(p))['by_length']
        lines.append('OPEN LOOP  heading after N spoken 90-degree turns (Qwen alone vs ring)')
        for L, v in s.items():
            lines.append(f'  {L} turns: Qwen {v["qwen_correct"]}/{v["n"]}  ring {v["ring_correct"]}/{v["n"]}  '
                         f'Qwen says start {v["qwen_says_start"]} (start is truth {v["start_is_truth"]})  '
                         f'unparsed {v["unparsed"]}')
        lines.append('')
    p = os.path.join(out, 'ego.json')
    if os.path.exists(p):
        s = json.load(open(p))['summary']
        lines.append('EGO  one decision: left / right / straight to face the object')
        for fam, v in s.items():
            lines.append(f'  {fam:9s} text {v["text"]}/{v["n"]}  ring {v["ring"]}/{v["n"]}  '
                         f'shuffled {v["shuffled"]}/{v["n"]}  text answers {v["text_answers"]}  '
                         f'text says first-listed option {v.get("text_says_first_option", "-")}')
        v = s['all']['by_ego_deg']
        lines.append('  by egocentric angle (text/ring): ' + '  '.join(
            f'{k}:{x["text"]}/{x["ring"]} of {x["n"]}' for k, x in v.items()))
        lines.append('')
    p = os.path.join(out, 'episodes.json')
    if os.path.exists(p):
        s = json.load(open(p))
        lines.append('EPISODES  walk to the target (max steps per episode, 45-degree turns, 1-unit steps)')
        for arm, v in s.items():
            lines.append(f'  {arm:15s} reached {v["success"]}/{v["n"]}  step decisions ok '
                         f'{v["step_decisions_ok"]}/{v["step_decisions"]}  unparsed {v["unparsed"]}  '
                         f'mean final distance {v["mean_final_distance"]:.2f}')
    p = os.path.join(out, 'think.json')
    if os.path.exists(p):
        s = json.load(open(p))
        lines.append('')
        lines.append(f'THINK  Qwen says one sentence first, then the plane is read after it (block {s["block"]})')
        lines.append('  8-way accuracy  plane strict / plane centred  |  compass word in its sentence correct / none')
        for k, v in s['families'].items():
            lines.append(f'  {k:16s} {v["strict"]["acc8"]:.2f} / {v["centered"]["acc8"]:.2f}   err '
                         f'{v["centered"]["mean_err_deg"]:.0f} deg  ordered {v["centered"]["ordered_steps"]}/8  |  '
                         f'{v["thought_word_correct"]}/{v["n"]}  none {v["thought_no_compass_word"]}   '
                         f'e.g. "{v["examples"][0]["thought"]}"')
    p = os.path.join(out, 'think_episodes.json')
    if os.path.exists(p):
        s = json.load(open(p))
        lines.append('  walks:')
        for arm, v in s.items():
            fam = {f: (sum(e['success'] for e in v['episodes'] if e['family'] == f),
                       sum(e['family'] == f for e in v['episodes'])) for f in FAMILIES}
            lines.append(f'  {arm:12s} reached {v["success"]}/{v["n"]}  ' +
                         '  '.join(f'{f} {a}/{b}' for f, (a, b) in fam.items()))
    txt = '\n'.join(lines) + '\n'
    open(os.path.join(out, 'summary.txt'), 'w').write(txt)
    return txt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=qwen.MODEL)
    ap.add_argument('--revision', default=qwen.REVISION)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', default='results_v3')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stages', default='sensor,openloop,ego,episodes')
    ap.add_argument('--episodes', type=int, default=32)
    ap.add_argument('--max-steps', type=int, default=30)
    ap.add_argument('--ring-noise', type=float, default=0.0)
    ap.add_argument('--noisy-ring', type=float, default=0.1, help='bump noise for the ring_noisy arm')
    ap.add_argument('--openloop-reps', type=int, default=3)
    ap.add_argument('--max-new-tokens', type=int, default=96)
    ap.add_argument('--think-tokens', type=int, default=48)
    ap.add_argument('--tiny', action='store_true', help='random tiny Qwen3, offline test only')
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if args.tiny:
        model, tok = qwen.tiny(extra_texts=tiny_vocab())
    else:
        model, tok = qwen.load(args.model, args.revision, args.device)
    log(f'model ready on {next(model.parameters()).device}')
    for st in args.stages.split(','):
        {'sensor': stage_sensor, 'openloop': stage_openloop,
         'ego': stage_ego, 'episodes': stage_episodes, 'think': stage_think}[st](model, tok, args)
        print(write_summary(args.out), flush=True)


def tiny_vocab():
    from world import CUES, INDIRECT, DIRECT
    words = ['you are facing then turn by 90 degrees which compass direction now answer with one word',
             'to face the should left right or keep going straight reach ahead , . : ?',
             'where reply short sentence so final " these words of',
             ' '.join(OBJECTS), ' '.join(DIRECTIONS), ' '.join(CUES.values()),
             ' '.join(DIRECT + INDIRECT).replace('{obj}', '').replace('{d}', '').replace('{cue}', '')]
    return words


if __name__ == '__main__':
    main()
