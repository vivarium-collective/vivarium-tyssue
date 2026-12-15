"""Butyrate regulation of the crypt Gillespie (Darrigade et al. 2022, Table 11)."""
import copy
from types import SimpleNamespace

import pandas as pd
import pytest

from vivarium_tyssue.models.crypt_gillespie import jump_rates as jr
from vivarium_tyssue.processes.gillespie import Gillespie, reg_pol


def _faces(zs):
    return pd.DataFrame({"unique_id": range(len(zs)), "z": zs, "area": [1.0] * len(zs)})


def test_gradient_runs_opposite_to_wnt():
    face_df = _faces([0.0, jr.CRYPT_HEIGHT])
    assert jr.cell_to_butyrate(face_df, 0) == pytest.approx(1.0)
    assert jr.cell_to_butyrate(face_df, 1) == pytest.approx(5.0)


def test_dysbiotic_lumen_scales_the_whole_profile():
    # Sect. 6.1: c_b,lum 0.5 mM keeps the healthy 1:5 base-to-top ratio
    face_df = _faces([0.0, jr.CRYPT_HEIGHT])
    assert jr.cell_to_butyrate(face_df, 0, lumen=0.5) == pytest.approx(0.1)
    assert jr.cell_to_butyrate(face_df, 1, lumen=0.5) == pytest.approx(0.5)


def test_paper_regulation_value_in_the_niche():
    # R(1 mM; K=2, k=5): stem division at the base is scaled by 1 - R ~ 0.648
    assert reg_pol(1.0, jr.K["sc"]["sc_butyrate"], jr.k["sc"]["sc_butyrate"]) == pytest.approx(0.352)


def test_baseline_crypt_has_no_butyrate_regulation():
    assert all("butyrate" not in regs
               for jumps in jr.regulations.values() for regs in jumps.values())


def _gillespie_with_butyrate(regulation_args=None):
    regulations = copy.deepcopy(jr.regulations)
    for ct, jumps in jr.butyrate_regulations.items():
        for jump, sign in jumps.items():
            regulations[ct].setdefault(jump, {})["butyrate"] = sign
    rates_max = copy.deepcopy(jr.rates_max)
    for ct, overrides in jr.butyrate_rates_max.items():
        rates_max[ct].update(overrides)
    # only the attributes f_rate reads; Wnt dropped to isolate butyrate
    for jumps in regulations.values():
        for regs in jumps.values():
            regs.pop("wnt", None)
            regs.pop("density", None)
    return SimpleNamespace(
        rates_max=rates_max, regulations=regulations, michaelis_constants=jr.K,
        transition_lengths=jr.k, regulation_loc=jr.regulation_loc,
        regulation_args=regulation_args or {},
    )


def test_butyrate_inhibits_stem_division_and_promotes_differentiation():
    g = _gillespie_with_butyrate()
    face_df = _faces([0.0, 40.0])
    sc_base = Gillespie.f_rate(g, face_df, 0, "sc", "sc")
    sc_top = Gillespie.f_rate(g, face_df, 1, "sc", "sc")
    ent_base = Gillespie.f_rate(g, face_df, 0, "pc", "ent")
    ent_top = Gillespie.f_rate(g, face_df, 1, "pc", "ent")
    assert sc_top < sc_base
    assert ent_top > ent_base
    assert sc_base == pytest.approx(0.15 * (1 - 0.352))


def test_regulation_args_reach_the_value_function():
    face_df = _faces([0.0])
    healthy = Gillespie.f_rate(_gillespie_with_butyrate(), face_df, 0, "pc", "ent")
    dysbiotic = Gillespie.f_rate(
        _gillespie_with_butyrate({"butyrate": {"lumen": 0.5}}), face_df, 0, "pc", "ent")
    assert dysbiotic < healthy  # less butyrate, less differentiation
