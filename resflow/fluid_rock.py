"""Quadratic Corey curves and the entropy solution of a waterflood Riemann problem."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class Corey:
    swc: float = .20
    sor: float = .20
    krw_end: float = .35
    kro_end: float = .85
    mu_w: float = .0006   # Pa s
    mu_o: float = .0024
    pc_scale: float = 15000.  # Pa

    def __post_init__(self):
        if (min(self.swc, self.sor, self.pc_scale) < 0 or self.span <= 0
                or min(self.krw_end, self.kro_end, self.mu_o, self.mu_w) <= 0):
            raise ValueError("Invalid Corey parameters")

    @property
    def span(self):
        return 1 - self.sor - self.swc

    def effective(self, sw):
        return np.clip((np.asarray(sw) - self.swc) / self.span, 0., 1.)

    def krw(self, sw):
        return self.krw_end * self.effective(sw)**2

    def kro(self, sw):
        return self.kro_end * (1 - self.effective(sw))**2

    def capillary_pressure(self, sw):
        """Bounded water-wet constitutive curve, Po - Pw [Pa]."""
        return self.pc_scale * (1 - self.effective(sw))**2

    def mobility(self, sw):
        x = self.effective(sw)
        w = (self.krw_end / self.mu_w) * x**2
        o = (self.kro_end / self.mu_o) * (1 - x)**2
        return w + o, w / (w + o)

    def fw(self, sw):
        return self.mobility(sw)[1]

    def dfw(self, sw):
        x = self.effective(sw)
        a, b = self.krw_end / self.mu_w, self.kro_end / self.mu_o
        return 2*a*b*x*(1-x) / (self.span * (a*x*x + b*(1-x)**2)**2)

    @property
    def slope_bound(self):
        # x(1-x) <= 1/4 and a x² + b(1-x)² >= ab/(a+b).
        a, b = self.krw_end / self.mu_w, self.kro_end / self.mu_o
        return (a+b)**2 / (2*a*b*self.span)


class WelgeSolution(NamedTuple):
    swf: float
    v_shock: float
    sw: np.ndarray


def solve_buckley_leverett_analytical(x, t, darcy_velocity, porosity, rock=Corey()):
    """Pure water at x=0, initial Swc, no gravity or Pc. Inputs m, s, m/s, fraction."""
    x = np.asarray(x, float)
    if t < 0 or darcy_velocity <= 0 or not 0 < porosity <= 1 or np.any(x < 0):
        raise ValueError("Expected nonnegative x,t and positive flow and porosity")
    # Welge tangent f'(Sf)=(f(Sf)-f(Swc))/(Sf-Swc) reduces to (a+b) Xf²=b.
    ratio = rock.krw_end * rock.mu_o / (rock.kro_end * rock.mu_w)
    front = rock.swc + rock.span / np.sqrt(1 + ratio)
    speed = darcy_velocity / porosity * rock.dfw(front)
    if t == 0:
        return WelgeSolution(front, speed, np.full_like(x, rock.swc))
    xi = x * porosity / (darcy_velocity * t)
    lo, hi = np.full_like(x, front), np.full_like(x, 1-rock.sor)
    for _ in range(55):
        mid = (lo+hi)/2
        left = rock.dfw(mid) > xi  # decreasing branch inside the fan
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return WelgeSolution(front, speed, np.where(x <= speed*t, hi, rock.swc))
