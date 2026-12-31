"""Software tests without a simulation: the options merged into one version act where they should and
nowhere else. Run with ``python tests/test_merge.py``; the two libraries must be found (README)."""
import math
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fem"))

import run_bursting  # noqa: E402
import run_handover  # noqa: E402
from bursting_fem.driver import BurstingDriver, BurstingSettings  # noqa: E402
from bursting_fem.parameters import Physics  # noqa: E402
from gravity_collapse.driver import CollapseDriver  # noqa: E402
from run_handover import HandoverDriver  # noqa: E402


def bare(cls, **attributes):
    """A driver without a problem: only the attributes a method reads."""
    d = object.__new__(cls)
    for k, v in attributes.items():
        setattr(d, k, v)
    return d


def test_step_limit_tension():
    w = lambda **k: Physics(ohnesorge=0.03, **k).weber
    assert w() == 1.0 and w(sigma=0.0) == 1.0 and w(sigma=0.5) == 1.0
    assert w(sigma=4.0) == 0.25 and w(sigma_step=4.0) == 0.25 and w(sigma=2.0, sigma_step=4.0) == 0.25
    # the gas-free runs keep the limit of the units at every tension
    assert w(sigma=100.0, step_tension=1.0) == 1.0 and w(sigma=0.0, step_tension=1.0) == 1.0


def test_gas_free_runner_sets_the_step_tension():
    assert "step_tension=1.0" in Path(run_bursting.__file__).read_text()


def test_narrow_join_is_off_unless_asked():
    calls = []
    old = CollapseDriver._merge

    def refused(self, m):
        calls.append(1); self._fold_refusal = self.FOLD_AT_END
        return None
    CollapseDriver._merge = refused
    try:
        d = bare(BurstingDriver, s=types.SimpleNamespace(fold_narrow_join=False), _fold_refusal=None)
        assert d._merge({}) is None and len(calls) == 1      # {} has no fold: a second attempt would fail
        d.s.fold_narrow_join = True
        try:
            d._merge({})
        except KeyError:
            pass
        else:
            raise AssertionError("the second attempt was not made")
    finally:
        CollapseDriver._merge = old
    assert BurstingSettings.__dataclass_fields__["fold_narrow_join"].default is False
    assert "fold_narrow_join=True" in Path(run_handover.__file__).read_text()


def test_wanted_times():
    d = bare(BurstingDriver, s=types.SimpleNamespace(snapshot_tau=()),
             state=types.SimpleNamespace(phase="post", t_cut=1.0))
    assert d._to_wanted_time(0.3, 1.0) == 0.3
    d.s.snapshot_tau = (0.1, 0.5)
    assert math.isclose(d._to_wanted_time(0.3, 1.0), 0.1)
    assert math.isclose(d._to_wanted_time(0.06, 1.0), 0.05)
    assert d._to_wanted_time(0.01, 1.0) == 0.01
    d.state.phase = "pre"
    assert d._to_wanted_time(0.3, 1.0) == 0.3


def test_landing_on_a_radius():
    old = BurstingDriver._step_size
    BurstingDriver._step_size = lambda self, m, t: 0.1
    try:
        d = bare(HandoverDriver)
        assert d._step_size({}, 0.0) == 0.1                  # nothing asked for: nothing changed
        d.land, d._land_rows = (2.0,), ((0.0, 1.0), (1.0, 1.95))
        assert math.isclose(d._step_size({}, 1.0), 0.05 / 0.95)
        d._land_rows = ((0.0, 1.0), (1.0, 1.85))
        assert math.isclose(d._step_size({}, 1.0), 0.15 / 0.85 / 2)
        d._land_rows = ((0.0, 1.0), (1.0, 1.5))
        assert d._step_size({}, 1.0) == 0.1
    finally:
        BurstingDriver._step_size = old


def test_pocket_limit():
    d = bare(HandoverDriver, s=types.SimpleNamespace(capillary=0.25, courant=0.4),
             pb=types.SimpleNamespace(phys=Physics(ohnesorge=0.03)))
    m = {"pocket": {"neck_r": 1e-3, "neck_ur": 0.0}}
    a = d._pocket_limit(m)
    assert math.isclose(a, 0.25 * 1e-3 ** 1.5)
    d.pocket_step_sigma = 4.0
    assert math.isclose(d._pocket_limit(m), a / 2)
    d.pocket_step_sigma = 0.0
    assert d._pocket_limit(m) == math.inf


def test_restart_states_by_wall_clock():
    d = bare(HandoverDriver)
    assert not d._state_due() and not d._state_due()         # default: never
    d.state_wall_s = 0.0
    assert d._state_due()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test(); print("passed", name)
