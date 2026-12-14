"""A heading ring in the style of the fly's ellipsoid body.

N neurons sit around a circle. Their activity is a smooth bump whose angle is
the heading. A turn does not compute a new heading symbolically: it shifts the
bump, exactly, by rotating every Fourier mode of the activity pattern
(mode k is multiplied by e^{-ik*delta}). The heading is read back as the angle
of the first Fourier mode (the population vector).

Angles are compass angles in radians, measured clockwise from north:
north = 0, east = pi/2, south = pi, west = 3*pi/2.
"""
import numpy as np

DIRECTIONS = ['north', 'northeast', 'east', 'southeast',
              'south', 'southwest', 'west', 'northwest']
STEP = np.pi / 4


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def phasor(angle):
    """Compass angle -> unit complex number. Real part is north, imaginary is east."""
    return np.exp(1j * np.asarray(angle))


def index_of(angle):
    """Nearest of the eight compass directions."""
    return int(np.round(np.asarray(angle) % (2 * np.pi) / STEP)) % 8


class HeadingRing:
    def __init__(self, n=64, kappa=4.0, heading=0.0, noise=0.0, seed=0):
        self.n = n
        self.kappa = kappa
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.prefs = 2 * np.pi * np.arange(n) / n
        self.set(heading)

    def set(self, heading):
        a = np.exp(self.kappa * np.cos(self.prefs - heading))
        self.activity = a / a.sum()

    def turn(self, delta):
        """Shift the bump by delta radians (clockwise positive)."""
        k = np.fft.rfftfreq(self.n, d=1.0 / self.n)
        spec = np.fft.rfft(self.activity) * np.exp(-1j * k * delta)
        a = np.fft.irfft(spec, n=self.n)
        if self.noise:
            a = a + self.noise * self.rng.standard_normal(self.n) * a.max()
        # Attractor step: keep the bump positive and normalised.
        a = np.clip(a, 0, None)
        self.activity = a / a.sum()

    @property
    def heading(self):
        z = (self.activity * np.exp(1j * self.prefs)).sum()
        return float(np.angle(z) % (2 * np.pi))

    @property
    def z(self):
        return phasor(self.heading)


def egocentric(target, heading):
    """Fly-style vector step: rotate the world bearing into the body frame.

    target and heading are complex phasors (or angles). Returns the angle of
    target * conj(heading): positive means the target is to the right.
    """
    t = target if np.iscomplexobj(target) else phasor(target)
    h = heading if np.iscomplexobj(heading) else phasor(heading)
    return float(np.angle(t * np.conj(h)))


def decide(ego, cone=np.pi / 8):
    """Map an egocentric angle to one action."""
    if abs(ego) < cone:
        return 'straight'
    return 'right' if ego > 0 else 'left'


def correct_actions(ego):
    """Set of actions accepted as correct for an egocentric angle on the 8-grid."""
    e = wrap(ego)
    if abs(e) < 1e-6:
        return {'straight'}
    if abs(abs(e) - np.pi) < 1e-6:
        return {'left', 'right'}
    return {'right'} if e > 0 else {'left'}
