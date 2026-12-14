"""Talk to a creature that feels where things are.

The ring holds the body's heading. When you mention an object, the ring works
out where it is relative to the body and Qwen receives that as a felt
sensation (the trained soft tokens). Qwen is never told its heading, never told
any compass word, and never told about your turns or spins.

python3.13 talk.py                (after sensation.py has written results_sense/sense.pt)

Commands
  left | right        turn 45 degrees
  spin <degrees>      spin the body (positive = clockwise), e.g. spin 180
  walk [n]            step forward n units (default 1)
  go <object>         walk to an object; the ring steers, Qwen says where it is at each step
  look                show the true state (for the viewer, not for Qwen)
  quit
  anything else       a question for Qwen, e.g. "Is the lamp on my left or my right?"

The token only works inside the sentence it was trained on, so every question
that names an object goes in two steps:
  1. felt   Qwen answers the trained question "Where is the X?" with the
            sensation tokens -> e.g. "The piano is behind me and to my left."
  2. answer Qwen answers your own question, given that felt sentence as what
            its body senses (inner speech), in one or two sentences.
Qwen never sees your commands, its heading or any compass word.
"""
import argparse
import re
import numpy as np
import torch

import qwen
import sensation as S
from ring import DIRECTIONS, STEP, HeadingRing, decide, egocentric, index_of
from world import bearing

WORLD = {'lamp': (0.0, 6.0), 'well': (6.0, 1.0), 'piano': (-5.0, -3.0), 'boat': (2.0, -7.0)}


class Creature:
    def __init__(self):
        self.pos = np.zeros(2)
        self.heading = 0.0  # the true body heading
        self.ring = HeadingRing(heading=0.0)

    def turn(self, rad):
        self.heading = (self.heading + rad) % (2 * np.pi)
        self.ring.turn(rad)  # the ring hears the turn, as a vestibular signal

    def walk(self, n=1.0):
        h = self.ring.heading
        self.pos = self.pos + n * np.array([np.sin(h), np.cos(h)])

    def felt(self, obj):
        """Where the object is relative to the body, as the ring computes it."""
        return egocentric(bearing(self.pos, WORLD[obj]), self.ring.z)


def mentioned(text):
    for name in WORLD:
        if re.search(r'\b' + name + r'\b', text.lower()):
            return name
    return None


def ask(model, tok, proj, question, angle, max_new_tokens=60):
    return S.answer(model, tok, proj, [(question, angle)], batch=1, max_new_tokens=max_new_tokens)[0]


def felt(model, tok, proj, c, obj):
    """The trained sentence, the only place the token is reliable."""
    return ask(model, tok, proj, S.QUESTIONS['where'].format(obj=obj), c.felt(obj), 24)


def converse(model, tok, line, report=None):
    sense = f' Your body senses: "{report}"' if report else ''
    prompt = (f'You are a small creature standing in a world.{sense} Answer the question from your own '
              f'point of view in one or two short sentences. Question: {line}')
    return qwen.reply(model, tok, [prompt], max_new_tokens=60, batch=1)[0].strip()


WORDS = {'ok', 'okay', 'please', 'now', 'then', 'and', 'turn'}


def command(line):
    """Find a movement command even inside a sentence like "ok turn left"."""
    words = [w for w in re.findall(r"[a-z0-9.+-]+", line.lower()) if w not in WORDS]
    if not words:
        return None, []
    return words[0], words[1:]


def look(c):
    print(f'  [viewer] position ({c.pos[0]:.1f}, {c.pos[1]:.1f}), facing {DIRECTIONS[index_of(c.heading)]}'
          f' ({np.degrees(c.heading):.0f} deg)')
    for name in WORLD:
        print(f'  [viewer] {name:6s} felt at {np.degrees(c.felt(name)):+5.0f} deg '
              f'(distance {np.linalg.norm(np.array(WORLD[name]) - c.pos):.1f})')


def go(model, tok, proj, c, obj, max_steps=30):
    for _ in range(max_steps):
        if np.linalg.norm(np.array(WORLD[obj]) - c.pos) < 1.0:
            print(f'  arrived at the {obj}.')
            return
        a = c.felt(obj)
        said = felt(model, tok, proj, c, obj)
        act = decide(a)
        print(f'  Qwen: {said:45s} ring: {act}')
        if act == 'straight':
            c.walk()
        else:
            c.turn(STEP if act == 'right' else -STEP)
    print('  gave up.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sense', default='results_sense/sense.pt')
    ap.add_argument('--model', default=qwen.MODEL)
    ap.add_argument('--revision', default=qwen.REVISION)
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()
    model, tok = qwen.load(args.model, args.revision, args.device)
    proj = S.load_projector(args.sense, next(model.parameters()).device)
    c = Creature()
    print('Objects in the world:', ', '.join(WORLD), '- type "look" to see the true state.')
    while True:
        try:
            line = input('you> ').strip()
        except EOFError:
            break
        if not line:
            continue
        cmd, rest = command(line)
        if cmd == 'quit':
            break
        elif cmd in ('left', 'right') and len(rest) == 0:
            c.turn(STEP if cmd == 'right' else -STEP)
            print(f'  (turned {cmd} 45 degrees; Qwen is not told)')
        elif cmd == 'spin' and rest:
            c.turn(np.radians(float(rest[0])))
            print(f'  (spun {rest[0]} degrees; Qwen is not told)')
        elif cmd == 'walk':
            c.walk(float(rest[0]) if rest else 1.0)
            print('  (walked; Qwen is not told)')
        elif cmd == 'look':
            look(c)
        elif cmd == 'go' and rest and rest[0] in WORLD:
            go(model, tok, proj, c, rest[0])
        else:
            obj = mentioned(line)
            with torch.no_grad():
                report = felt(model, tok, proj, c, obj) if obj else None
                if report:
                    print('felt>', report)
                print('Qwen>', converse(model, tok, line, report))


if __name__ == '__main__':
    main()
