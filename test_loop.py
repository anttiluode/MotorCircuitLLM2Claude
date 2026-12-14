"""Offline checks. A tiny random Qwen3 exercises the plumbing; it says nothing
about what the real model does."""
import os
import tempfile
import unittest
import numpy as np

import loop
import qwen
import sensor
from ring import DIRECTIONS, STEP, HeadingRing, correct_actions, decide, egocentric, index_of
from world import Episode, bearing, sensor_set, split_objects


class RingTests(unittest.TestCase):
    def test_turns_compose(self):
        r = HeadingRing(heading=0.0)
        for _ in range(3):
            r.turn(STEP)
        self.assertEqual(index_of(r.heading), 3)
        r.turn(-4 * STEP)
        self.assertEqual(index_of(r.heading), 7)

    def test_many_turns_no_drift(self):
        r = HeadingRing(heading=STEP)
        rng = np.random.default_rng(1)
        total = STEP
        for _ in range(1000):
            d = rng.choice([-STEP, STEP])
            r.turn(d)
            total += d
        self.assertLess(abs(np.angle(np.exp(1j * (r.heading - total)))), 1e-6)

    def test_egocentric_sign(self):
        # facing north, object east -> turn right; facing east, object north -> left
        self.assertEqual(decide(egocentric(2 * STEP, 0.0)), 'right')
        self.assertEqual(decide(egocentric(0.0, 2 * STEP)), 'left')
        self.assertEqual(decide(egocentric(5 * STEP, 5 * STEP)), 'straight')
        self.assertEqual(correct_actions(np.pi), {'left', 'right'})


class WorldTests(unittest.TestCase):
    def test_bearing(self):
        self.assertAlmostEqual(bearing((0, 0), (1, 0)), np.pi / 2)
        self.assertAlmostEqual(bearing((0, 0), (0, -1)), np.pi)

    def test_oracle_reaches_targets(self):
        ok = 0
        for i in range(50):
            e = Episode(np.random.default_rng(i))
            while not e.done:
                d, _ = e.scene()
                e.act(decide(egocentric(d * STEP, e.heading_true)))
            ok += e.success
        self.assertGreaterEqual(ok, 48)

    def test_splits_disjoint(self):
        s = split_objects(0)
        self.assertFalse(set(s['train']) & set(s['test']))


class SensorTests(unittest.TestCase):
    def test_plane_recovers_planted_circle(self):
        rng = np.random.default_rng(0)
        d = rng.integers(0, 8, 400)
        basis = np.linalg.qr(rng.standard_normal((50, 2)))[0]
        X = sensor.targets(d) @ basis.T * 3 + 0.3 * rng.standard_normal((400, 50))
        p = sensor.fit(X[:300], d[:300])
        s = sensor.score(sensor.angles(X[300:], p), d[300:])
        self.assertGreater(s['acc8'], 0.95)
        self.assertEqual(s['ordered_steps'], 8)


class PipelineTests(unittest.TestCase):
    def test_tiny_end_to_end(self):
        with tempfile.TemporaryDirectory() as out:
            loop.main(['--tiny', '--out', out, '--episodes', '3', '--max-steps', '5',
                       '--openloop-reps', '1', '--batch', '32'])
            for f in ['sensor.json', 'openloop.json', 'ego.json', 'episodes.json',
                      'summary.txt', 'plane.npz']:
                self.assertTrue(os.path.exists(os.path.join(out, f)), f)
            loop.main(['--tiny', '--out', out, '--stages', 'think', '--episodes', '3', '--max-steps', '4',
                       '--think-tokens', '6', '--batch', '32'])
            for f in ['think.json', 'think.npz', 'think_episodes.json']:
                self.assertTrue(os.path.exists(os.path.join(out, f)), f)

    def test_parsers(self):
        self.assertEqual(qwen.parse_action('You should turn Left.'), 'left')
        self.assertEqual(qwen.parse_action('Go straight ahead, not right'), 'straight')
        self.assertIsNone(qwen.parse_action('north'))
        self.assertEqual(qwen.parse_direction('Facing northeast now', DIRECTIONS), 1)
        self.assertEqual(qwen.parse_direction('west, then north', DIRECTIONS), 6)
        self.assertEqual(qwen.parse_action('The piano is on my left, so...\nFinal: right'), 'right')
        self.assertEqual(qwen.parse_direction('Facing east. Turn left.\nFinal: north', DIRECTIONS), 0)


class SensationTests(unittest.TestCase):
    def test_parse_ego(self):
        import sensation as S
        for deg, phrase in S.PHRASES.items():
            self.assertEqual(S.parse_ego(f'The well is {phrase}.'), deg, phrase)
        self.assertEqual(S.parse_ego('It is on your right side.'), 90)
        self.assertIsNone(S.parse_ego('It is to the north.'))
        self.assertEqual(S.parse_side('Turn right to face it.'), 'right')

    def test_creature_feels(self):
        import talk
        c = talk.Creature()
        self.assertAlmostEqual(np.degrees(c.felt('lamp')), 0, delta=1)   # lamp is north
        c.turn(np.pi / 2)                                                 # now facing east
        self.assertAlmostEqual(np.degrees(c.felt('lamp')), -90, delta=1)  # lamp on the left

    def test_tiny_sensation_run(self):
        import sensation as S
        with tempfile.TemporaryDirectory() as out:
            S.main(['--tiny', '--out', out, '--steps', '3', '--spin-trials', '4',
                    '--max-new-tokens', '4', '--batch', '64'])
            for f in ['sense.pt', 'sense.json', 'summary.txt']:
                self.assertTrue(os.path.exists(os.path.join(out, f)), f)
            p = S.load_projector(os.path.join(out, 'sense.pt'), 'cpu')
            self.assertEqual(p.k, S.SENSE_TOKENS)


if __name__ == '__main__':
    unittest.main()
