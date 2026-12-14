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
        said = ask(model, tok, proj, f'Where is the {obj}? Answer in one short sentence.', a, 24)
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
        cmd, *rest = line.split()
        cmd = cmd.lower()
        if cmd == 'quit':
            break
        elif cmd in ('left', 'right'):
            c.turn(STEP if cmd == 'right' else -STEP)
        elif cmd == 'spin' and rest:
            c.turn(np.radians(float(rest[0])))
        elif cmd == 'walk':
            c.walk(float(rest[0]) if rest else 1.0)
        elif cmd == 'look':
            look(c)
        elif cmd == 'go' and rest and rest[0] in WORLD:
            go(model, tok, proj, c, rest[0])
        else:
            obj = mentioned(line)
            angle = c.felt(obj) if obj else None
            with torch.no_grad():
                print('Qwen>', ask(model, tok, proj, line, angle))


if __name__ == '__main__':
    main()
