"""Scenes, wording families and the small 2D world the creature walks in."""
import random
import numpy as np
from ring import DIRECTIONS, STEP, index_of

OBJECTS = ['piano', 'lamp', 'barrel', 'statue', 'bucket', 'ladder', 'kettle', 'anchor',
           'mirror', 'cart', 'drum', 'bench', 'tent', 'violin', 'basket', 'well',
           'cannon', 'globe', 'chair', 'boat', 'clock', 'crate', 'bell', 'fountain']

# Plane-fitting families: the direction word is present.
DIRECT = ['The {obj} is to the {d}.',
          'Far to the {d} stands a {obj}.',
          'A {obj} waits {d} of here.',
          'Look {d}: there is the {obj}.']

# Held-out family: no compass word. Cues assume the northern hemisphere.
CUES = {'north': 'the pole star',
        'northeast': 'the gap between the sunrise and the pole star',
        'east': 'the sunrise',
        'southeast': 'the gap between the sunrise and the midday sun',
        'south': 'the midday sun',
        'southwest': 'the gap between the sunset and the midday sun',
        'west': 'the sunset',
        'northwest': 'the gap between the sunset and the pole star'}
INDIRECT = ['The {obj} is toward {cue}.',
            'The {obj} lies in the direction of {cue}.',
            'Face {cue} and you face the {obj}.']

FAMILIES = {'direct': DIRECT, 'indirect': INDIRECT}


def split_objects(seed=0):
    objs = OBJECTS[:]
    random.Random(seed).shuffle(objs)
    return {'train': objs[:12], 'val': objs[12:18], 'test': objs[18:24]}


def sentence(obj, d, family, template):
    t = FAMILIES[family][template]
    return t.format(obj=obj, d=DIRECTIONS[d], cue=CUES[DIRECTIONS[d]])


def sensor_set(objects, families, templates=None):
    rows = []
    for fam in families:
        ts = range(len(FAMILIES[fam])) if templates is None else templates
        for obj in objects:
            for d in range(8):
                for t in ts:
                    rows.append({'obj': obj, 'd': d, 'family': fam, 'template': t,
                                 'text': sentence(obj, d, fam, t)})
    return rows


def bearing(src, dst):
    """Compass bearing from src to dst (x east, y north), clockwise from north."""
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    return float(np.arctan2(dx, dy) % (2 * np.pi))


class Episode:
    """One creature, one target. Bearings are reported on the 8-direction grid."""

    def __init__(self, rng, max_steps=30, objects=OBJECTS):
        self.pos = np.zeros(2)
        self.heading_true = int(rng.integers(8)) * STEP
        r = rng.uniform(4, 7)
        a = rng.uniform(0, 2 * np.pi)
        self.target = np.array([r * np.sin(a), r * np.cos(a)])
        self.obj = objects[int(rng.integers(len(objects)))]
        self.family = 'direct' if rng.random() < 0.5 else 'indirect'
        self.template = int(rng.integers(len(FAMILIES[self.family])))
        self.max_steps = max_steps
        self.steps = 0
        self.path = [self.pos.copy()]
        self.done = False
        self.success = False

    def scene(self):
        d = index_of(bearing(self.pos, self.target))
        return d, sentence(self.obj, d, self.family, self.template)

    def act(self, action):
        if action == 'left':
            self.heading_true = (self.heading_true - STEP) % (2 * np.pi)
        elif action == 'right':
            self.heading_true = (self.heading_true + STEP) % (2 * np.pi)
        elif action == 'straight':
            self.pos = self.pos + np.array([np.sin(self.heading_true), np.cos(self.heading_true)])
        # anything else (an unparsed reply) wastes the step
        self.steps += 1
        self.path.append(self.pos.copy())
        if np.linalg.norm(self.pos - self.target) < 1.0:
            self.done = self.success = True
        elif self.steps >= self.max_steps:
            self.done = True
