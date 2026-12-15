"""A subcellular SBML model running inside every cell of the vertex model.

:class:`SBMLCellCycle` compiles a single-cell SBML ODE model once
(:class:`vivarium_tyssue.sbml.VectorizedSBML`) and integrates one copy of it per
living face, all cells at once. Its only coupling to the tissue is the one every
other regulation process uses: it reads ``datasets`` and writes ``behaviors``. The
EulerSolver is untouched.

Coupling, mesh -> model
    Any constant of the SBML model can be driven per cell from a ``face_df``
    column, or from the ratio of two (``"area/prefered_area"``, a cell's areal
    strain). ``input_columns`` names the column, ``input_functions`` picks a
    transform from :data:`~vivarium_tyssue.processes.regulations.GRADIENT_MAP`
    (linear / exponential / hill), and ``input_args`` supplies its arguments. For
    example ``GF <- hill(area / prefered_area)`` gives stretched cells growth
    factor and starves relaxed or compressed ones, so density-dependent arrest
    emerges from the mechanics. Strain rather than raw area matters: a growing
    cell has an inflated ``prefered_area``, so it does not read its own growth as
    stretch.

Coupling, model -> mesh
    Each step every cell is assigned a cell-cycle phase from its own state by
    ``phases``: rules ``"NAME: cond & cond & ..."``, each condition a comparison
    of a state variable -- or of its current rate of change, ``d_<species>``,
    from the model's own right-hand side -- with a number. Rules are read one of
    two ways:
      * first match (default): checked in order, first match wins, otherwise
        ``default_phase``. The phase is a function of the current state.
      * ordered progression (``phase_order`` set, e.g. ``["G1", "S", "G2",
        "M"]``): each rule is the *entry event* of its phase. A cell stays in
        its phase until the rule of the next phase in ``phase_order`` matches,
        then moves on (cyclically). Phases never skip or reverse, so each
        transition happens once per cycle, and a phase can be entered and left
        at different levels (hysteresis). Every phase in the order, the default
        one included, needs a rule.
    Then
      * cells in a ``growth_phases`` phase grow their target area (and, with
        ``scale_perimeter``, their target perimeter as its square root) at
        ``growth_rate`` -- the ``grow_cells`` behavior;
      * a cell that has just entered ``division_phase`` is divided at once -- the
        ``split_cells`` behavior; both halves restart from ``birth_area``. With
        ``division_exit_to`` set, a cell divides instead when it *leaves*
        ``division_phase`` for one of those phases (e.g. M -> G1 or G0 at
        mitotic exit, when cyclin B has been destroyed).
    Cells in the other phases keep their target shape. Cells seeded from the limit
    cycle (``initial_state="limit_cycle"``) also start at the target size they
    would have reached by their phase: a cell seeded late in G2 has already grown
    for most of its G1 + G2 time, so it does not enter M (and split) at birth size.
    The default growth phases are G1 and G2 and the default division phase is M,
    entered; ``Experiments/sbml_cell_cycle`` grows cells through G1, S and G2 and
    divides them on leaving M.

Per-cell state and inheritance
    The process owns the authoritative per-cell state, keyed by ``unique_id``.
    Every update it also writes each state variable to a ``face_df`` column
    ``<record_prefix><species>`` through the ``apply_gradient`` behavior. Those
    columns land in the solver's History. The mother keeps its ``unique_id``, so a
    uid that appears after the first update is a daughter:
      * born by ``split_cells``, it carries ``mother_uid`` and starts from the
        mother's own state, phase and division time;
      * born any other way (e.g. ``grow_divide``), it starts from the state
        columns tyssue's ``cell_division`` copied from the mother's face row. Those
        can be a step old: the EventManager shuffles queued behaviors, so the split
        may run before that step's ``apply_gradient``.
    The columns must be declared in the EulerSolver ``parameters['face_df']`` or
    the History won't record them.
    ``<record_prefix>phase`` holds the phase as an index into :attr:`phase_names`
    and ``<record_prefix>last_division`` the sim time of the cell's latest
    division, for quiescence read-outs.

Time
    ``time_scale`` is model time units per sim time unit. With the Gérard &
    Goldbeter skeleton (period ~23.6 model units), ``time_scale=2.36`` gives a
    ~10 sim-time-unit cycle.
"""
from __future__ import annotations

import operator
import re
import warnings

import numpy as np
import pandas as pd
from process_bigraph import Process

from vivarium_tyssue.processes.regulations import GRADIENT_MAP
from vivarium_tyssue.sbml import VectorizedSBML

# One phase-rule condition: a state variable, a comparison, a number. Rules are
# parsed against this, never evaluated as Python, so a rule can only compare.
_CONDITION = re.compile(
    r"\s*([A-Za-z_]\w*)\s*(<=|>=|==|!=|<|>)\s*"
    r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*")
_COMPARISONS = {"<": operator.lt, "<=": operator.le, ">": operator.gt,
                ">=": operator.ge, "==": operator.eq, "!=": operator.ne}


class SBMLCellCycle(Process):
    """Per-cell SBML ODE model whose cell-cycle phase decides growth and division."""

    config_schema = {
        "model_source": "string",                 # path to the SBML file
        "time_scale": {"_type": "float", "_default": 1.0},   # model time per sim time
        "max_step": {"_type": "float", "_default": 0.01},    # Euler substep (model time)
        # Constant overrides of SBML constants, applied to every cell.
        "parameters": "map[float]",
        # Per-cell inputs: SBML constant -> face_df column (or "col_a/col_b" ratio),
        # transform, transform args. With no function the column value is used as is.
        "input_columns": "map[string]",
        "input_functions": "map[string]",
        "input_args": "map[map[float]]",
        # SBML constant -> coefficient of variation of a per-cell lognormal factor
        # (mean 1). Drawn when a uid is first seen, so daughters get fresh draws.
        "parameter_noise": "map[float]",
        # Phase rules "NAME: cond & cond", each cond a comparison of a state
        # variable, or of its rate of change d_<species>, with a number. Without
        # phase_order: checked in order, first match wins, no match ->
        # default_phase. With phase_order: each rule is its phase's entry event.
        "phases": {"_type": "list[string]", "_default": []},
        "default_phase": {"_type": "string", "_default": "G1"},
        # Non-empty: ordered progression through these phases (cyclic). A cell
        # leaves its phase only for the next one, when that phase's rule matches.
        # Must name every phase once; the default phase needs a rule too.
        "phase_order": {"_type": "list[string]", "_default": []},
        # Phases in which cells grow (grow_cells; empty -> G1 and G2), and the
        # phase whose entry divides a cell (split_cells). The default is applied in
        # initialize: a non-empty list "_default" is concatenated with the
        # configured list, not replaced by it.
        "growth_phases": {"_type": "list[string]", "_default": []},
        "division_phase": {"_type": "string", "_default": "M"},
        # Non-empty: divide on leaving division_phase for one of these phases rather
        # than on entering it, e.g. ["G1", "G0"] for division at mitotic exit. A
        # cell that drops back out of M to an earlier phase is not divided.
        "division_exit_to": {"_type": "list[string]", "_default": []},
        "growth_rate": {"_type": "float", "_default": 0.1},   # per unit sim time
        "scale_perimeter": {"_type": "boolean", "_default": True},
        "birth_area": {"_type": "float", "_default": 1.0},    # target area of each half
        # Cells whose prefered_area has reached this stop growing (0: no cap). A
        # guard against a cell stuck in a growth phase, e.g. the skeleton model's
        # runaway cyclin E state, which never leaves S.
        "max_prefered_area": {"_type": "float", "_default": 0.0},
        # A cell that divided less than this long ago (sim time) is not divided
        # again (0: no limit). A guard against a phase rule whose variable grazes
        # its threshold: the cell, and its daughter with the same state, would
        # flip out of the division phase and back in and split again at once.
        "min_division_interval": {"_type": "float", "_default": 0.0},
        # Cell types that neither grow nor divide (the model still runs), e.g. a
        # fixed frame of cells anchoring a pinned border.
        "no_division_types": {"_type": "list[string]", "_default": []},
        "geom": {"_type": "string", "_default": "SheetGeometry"},
        # "limit_cycle": random phases along a burnt-in single-cell trajectory, each
        # cell's target area scaled to the growth its phase implies;
        # "sbml": every cell starts at the SBML initial values and its own targets.
        "initial_state": {"_type": "string", "_default": "limit_cycle"},
        # 0: seeded cells get their phase's target size at once. > 0 (sim time):
        # they grow to it by catch-up growth at rate ln 2 / initial_growth_time
        # (on top of their phase's own growth), so a cell seeded at twice the
        # birth size reaches it after initial_growth_time. Avoids a step change of
        # the targets of a whole uniform sheet at t = 0.
        "initial_growth_time": {"_type": "float", "_default": 0.0},
        "burn_in": {"_type": "float", "_default": 200.0},
        "sample_window": {"_type": "float", "_default": 100.0},
        "record_prefix": {"_type": "string", "_default": "cc_"},
    }

    def initialize(self, config):
        self.model = VectorizedSBML(config["model_source"])
        self.time_scale = float(config["time_scale"])
        self.max_step = float(config["max_step"])
        self.base_params = self.model.params(config.get("parameters") or {})

        self.input_columns = dict(config.get("input_columns") or {})
        self.input_functions = dict(config.get("input_functions") or {})
        self.input_args = {k: dict(v) for k, v in (config.get("input_args") or {}).items()}
        for name in self.input_columns:
            if name not in self.base_params:
                raise KeyError(f"input {name!r} is not a constant of the SBML model")
        for name, func in self.input_functions.items():
            if name not in self.input_columns:
                raise KeyError(f"input_functions[{name!r}] has no input_columns entry")
            if func not in GRADIENT_MAP:
                raise KeyError(f"unknown input function {func!r}; expected one of {sorted(GRADIENT_MAP)}")

        self.noise = dict(config.get("parameter_noise") or {})
        for name in self.noise:
            if name not in self.base_params:
                raise KeyError(f"parameter_noise {name!r} is not a constant of the SBML model")

        phase_order = list(config.get("phase_order") or [])
        self.phase_names, self._phase_rules = self._compile_phases(
            config.get("phases") or [], config.get("default_phase", "G1"),
            allow_default_rule=bool(phase_order))
        self._needs_rhs = any(deriv for _, conds in self._phase_rules
                              for _, deriv, _, _ in conds)
        division_phase = config.get("division_phase", "M")
        growth_phases = list(config.get("growth_phases") or ["G1", "G2"])
        exit_to = list(config.get("division_exit_to") or [])
        for name in [division_phase, *growth_phases, *exit_to]:
            if name not in self.phase_names:
                raise ValueError(f"phase {name!r} is not one of {self.phase_names}")
        self.division_code = self.phase_names.index(division_phase)
        self.growth_codes = [self.phase_names.index(n) for n in growth_phases]
        if division_phase in exit_to:
            raise ValueError("division_exit_to must not contain division_phase")
        self.exit_codes = [self.phase_names.index(n) for n in exit_to]
        # Ordered progression: code -> code of the next phase (None: first match).
        self._next = None
        if phase_order:
            if sorted(phase_order) != sorted(self.phase_names):
                raise ValueError(f"phase_order {phase_order} must name every phase "
                                 f"{self.phase_names} exactly once")
            ruled = {code for code, _ in self._phase_rules}
            missing = [n for n in phase_order if self.phase_names.index(n) not in ruled]
            if missing:
                raise ValueError(f"phase_order: phases {missing} have no entry rule")
            codes = [self.phase_names.index(n) for n in phase_order]
            self._next = np.empty(len(self.phase_names), dtype=np.int64)
            self._next[codes] = np.roll(codes, -1)
        self.growth_rate = float(config.get("growth_rate", 0.1))
        self.scale_perimeter = bool(config.get("scale_perimeter", True))
        self.birth_area = float(config.get("birth_area", 1.0))
        self.max_prefered_area = float(config.get("max_prefered_area") or 0.0)
        self.min_division_interval = float(config.get("min_division_interval") or 0.0)
        self.geom = config.get("geom") or "SheetGeometry"

        self.initial_mode = config["initial_state"]
        if self.initial_mode not in ("limit_cycle", "sbml"):
            raise ValueError("initial_state must be 'limit_cycle' or 'sbml'")
        self.skip_types = {"dividing", "extruding", *(config.get("no_division_types") or [])}
        self.prefix = config["record_prefix"]
        self.columns = [self.prefix + sid for sid in self.model.state_ids]
        self.phase_column = self.prefix + "phase"
        self.division_column = self.prefix + "last_division"

        # Per-cell state, aligned by position with self.uids.
        self.uids = np.empty(0, dtype=np.int64)
        self.Y = np.empty((self.model.n_state, 0))
        self.phase = np.empty(0, dtype=np.int64)
        self.last_division = np.empty(0)
        self.factors = {name: np.empty(0) for name in self.noise}
        # uid -> target-area factor still to apply to a freshly seeded cell.
        self._initial_size = {}
        self.initial_growth_time = float(config.get("initial_growth_time") or 0.0)
        # uid -> log target-size factor still to grow by catch-up growth.
        self._catch_up = {}
        self._started = False
        self._warned_orphans = False
        self.n_divisions = 0
        self.n_skipped = 0
        self.n_refractory = 0
        self._start_time = None

    def inputs(self):
        return {
            "global_time": "float",
            "datasets": {"_type": "tyssue_data"},
        }

    def outputs(self):
        return {"behaviors": "list[node]"}

    # ------------------------------------------------------------------ phases
    def _compile_phases(self, rules, default, allow_default_rule=False):
        """``"NAME: cond & cond"`` rules -> (phase names, [(code, conditions), ...]),
        each condition a ``(state row, is_rate, comparison, number)`` tuple. Only
        ``variable <op> number`` conditions joined by ``&`` are accepted; a
        variable is a state ID, or ``d_<state ID>`` for its rate of change. A rule
        for ``default`` itself is allowed only with ``allow_default_rule``
        (ordered progression, where it is the default phase's entry event)."""
        names, compiled, ruled = [default], [], set()
        for rule in rules:
            name, sep, expr = rule.partition(":")
            name = name.strip()
            if not sep or not name or not expr.strip():
                raise ValueError(f"phase rule {rule!r} is not 'NAME: condition'")
            if name in ruled or (name == default and not allow_default_rule):
                raise ValueError(f"phase {name!r} is defined twice")
            conds = []
            for cond in expr.split("&"):
                match = _CONDITION.fullmatch(cond)
                if match is None:
                    raise ValueError(f"phase {name!r}: condition {cond.strip()!r} is not "
                                     f"'variable <op> number' (<, <=, >, >=, ==, !=)")
                conds.append(match.groups())
            states = set(self.model.state_ids)
            parsed = []
            for var, op, value in conds:
                if var in states:
                    parsed.append((self.model.index(var), False, _COMPARISONS[op], float(value)))
                elif var.startswith("d_") and var[2:] in states:
                    parsed.append((self.model.index(var[2:]), True, _COMPARISONS[op], float(value)))
                else:
                    raise KeyError(f"phase {name!r} uses {var!r}, which is not a state "
                                   f"variable (or d_<state variable>) of the SBML model")
            if name != default:
                names.append(name)
            ruled.add(name)
            compiled.append((names.index(name), parsed))
        return names, compiled

    @staticmethod
    def _as_columns(Y):
        Y = np.asarray(Y, dtype=float)
        return Y[:, None] if Y.ndim == 1 else Y

    def _hits(self, Y, P=None):
        """``{code: mask}``: the cells (columns of ``Y``) each phase rule matches.
        Rates of change come from the model's right-hand side at parameters ``P``
        (default: the base parameters)."""
        D = None
        if self._needs_rhs:
            D = self.model.rhs(Y, self.base_params if P is None else P)
        hits = {}
        for code, conditions in self._phase_rules:
            hit = np.ones(Y.shape[1], dtype=bool)
            for row, is_rate, compare, value in conditions:
                hit &= compare((D if is_rate else Y)[row], value)
            hits[code] = hit
        return hits

    def classify(self, Y, P=None):
        """Phase index (into :attr:`phase_names`) of each column of ``Y`` by first
        match. With ``phase_order`` this reads the entry rules as plain rules, a
        guess from the state alone; :meth:`advance` is the ordered update."""
        Y = self._as_columns(Y)
        phase = np.zeros(Y.shape[1], dtype=np.int64)
        undecided = np.ones(Y.shape[1], dtype=bool)
        for code, hit in self._hits(Y, P).items():
            hit = hit & undecided
            phase[hit] = code
            undecided &= ~hit
        return phase

    def advance(self, previous, Y, P=None):
        """Phases after one step: with ``phase_order``, each cell moves from
        ``previous`` to the next phase if that phase's entry rule matches, else
        stays; without it, plain :meth:`classify`."""
        Y = self._as_columns(Y)
        if self._next is None:
            return self.classify(Y, P)
        previous = np.asarray(previous, dtype=np.int64)
        hits = self._hits(Y, P)
        nxt = self._next[previous]
        move = np.zeros(len(previous), dtype=bool)
        for code, hit in hits.items():
            move |= (nxt == code) & hit
        return np.where(move, nxt, previous)

    def phase_sequence(self, states, P=None, start=None):
        """Phases along one trajectory (``states`` shape ``(n_state, n_steps)``):
        ordered progression from ``start`` (default: the default phase), or first
        match at every point without ``phase_order``."""
        states = self._as_columns(states)
        if self._next is None:
            return self.classify(states, P)
        hits = self._hits(states, P)
        out = np.empty(states.shape[1], dtype=np.int64)
        cur = 0 if start is None else int(start)
        for k in range(states.shape[1]):
            nxt = self._next[cur]
            if hits[nxt][k]:
                cur = nxt
            out[k] = cur
        return out

    # ------------------------------------------------------------- per-cell setup
    def _divides(self, previous, current):
        """Cells whose phase change ``previous -> current`` is a division: entering
        ``division_phase``, or with ``division_exit_to`` leaving it for one of those."""
        previous, current = np.asarray(previous), np.asarray(current)
        if self.exit_codes:
            return (previous == self.division_code) & np.isin(current, self.exit_codes)
        return (current == self.division_code) & (previous != self.division_code)

    def _draw_factors(self, n):
        out = {}
        for name, cv in self.noise.items():
            if cv <= 0:
                out[name] = np.ones(n)
                continue
            sigma2 = np.log1p(cv ** 2)
            out[name] = np.random.lognormal(-0.5 * sigma2, np.sqrt(sigma2), size=n)
        return out

    def _fresh_states(self, n, faces_rows, factors):
        """States for ``n`` cells with no inherited state, their phases, and the
        factor by which each cell's target area has grown since its last division."""
        if self.initial_mode == "sbml":
            Y = np.tile(self.model.initial_state()[:, None], (1, n))
            return Y, self.classify(Y), np.ones(n)
        # One reference trajectory at the new cells' mean inputs (not one per cell).
        P = self._params(faces_rows, factors) if n else self.base_params
        P_ref = {k: (float(np.mean(v)) if np.ndim(v) else v) for k, v in P.items()}
        y = self.model.integrate(self.model.initial_state().reshape(-1, 1), P_ref,
                                 self.config["burn_in"], self.max_step)[:, 0]
        t, states = self.model.trajectory(y, P_ref, self.config["sample_window"], self.max_step)
        # Model time spent in growth phases since the last division, at every point
        # of the trajectory (NaN before the first division). With phase_order the
        # progression starts in the default phase wherever the trajectory starts,
        # so phases before the first division may be off; they are dropped.
        phase = self.phase_sequence(states.T, P_ref)
        h = t[1] - t[0]
        grown = np.full(len(t), np.nan)
        g = np.nan
        for k in range(len(t)):
            # (A trajectory that starts inside an entry-mode division phase counts
            # as just divided, as before division_exit_to existed.)
            if (self._divides(phase[k - 1], phase[k]) if k > 0
                    else not self.exit_codes and phase[0] == self.division_code):
                g = 0.0
            elif phase[k] in self.growth_codes and not np.isnan(g):
                g += h
            grown[k] = g
        valid = np.flatnonzero(~np.isnan(grown))
        if len(valid) == 0:          # no division in the window: a resting cell
            valid, grown = np.arange(len(t)), np.zeros(len(t))
        # Draw from numpy's global stream so np.random.seed makes runs reproducible.
        rng = np.random.default_rng(np.random.randint(2**31 - 1))
        picks = valid[rng.integers(0, len(valid), size=n)]
        size = np.exp(self.growth_rate * grown[picks] / self.time_scale)
        return states[picks].T.copy(), phase[picks], size

    def _inherited_states(self, rows):
        """State columns copied onto daughters from their mothers, or None where the
        face row carries no usable state (columns missing or never written)."""
        if not all(c in rows.columns for c in self.columns):
            return None, np.zeros(len(rows), dtype=bool)
        Y = rows[self.columns].to_numpy(dtype=float).T
        ok = np.all(np.isfinite(Y), axis=0) & (np.abs(Y).sum(axis=0) > 0)
        return Y, ok

    def _sync(self, faces, time):
        """Align internal per-cell state with the living faces (in face order)."""
        uids = faces["unique_id"].to_numpy(dtype=np.int64)
        pos = pd.Index(self.uids).get_indexer(uids)
        known = pos >= 0
        n_new = int((~known).sum())

        Y = np.empty((self.model.n_state, len(uids)))
        phase = np.zeros(len(uids), dtype=np.int64)
        last_division = np.empty(len(uids))
        factors = {k: np.empty(len(uids)) for k in self.noise}
        Y[:, known] = self.Y[:, pos[known]]
        phase[known] = self.phase[pos[known]]
        last_division[known] = self.last_division[pos[known]]
        for k in self.noise:
            factors[k][known] = self.factors[k][pos[known]]

        if n_new:
            new = ~known
            rows = faces.loc[new]
            new_factors = self._draw_factors(n_new)
            for k in self.noise:
                factors[k][new] = new_factors[k]
            fresh = np.ones(n_new, dtype=bool)
            Y_new = np.empty((self.model.n_state, n_new))
            div_new = np.full(n_new, time)
            # Phase of each new cell; -1: work it out from its state.
            phase_new = np.full(n_new, -1, dtype=np.int64)
            if self._started:
                inherited, ok = self._inherited_states(rows)
                if inherited is not None:
                    Y_new[:, ok] = inherited[:, ok]
                    fresh = ~ok
                    if self.division_column in rows.columns:
                        div_new[ok] = rows[self.division_column].to_numpy(dtype=float)[ok]
                    # Ordered phases can't be read off the state: take the copied
                    # phase column too where there is one.
                    if self._next is not None and self.phase_column in rows.columns:
                        col = rows[self.phase_column].to_numpy(dtype=float)
                        good = ok & np.isfinite(col) & (col >= 0) & (col < len(self.phase_names))
                        phase_new[good] = col[good].astype(np.int64)
                # A daughter of split_cells takes its mother's live state instead.
                if "mother_uid" in rows.columns:
                    mpos = pd.Index(self.uids).get_indexer(
                        rows["mother_uid"].fillna(-1).to_numpy(dtype=np.int64))
                    born = mpos >= 0
                    Y_new[:, born] = self.Y[:, mpos[born]]
                    div_new[born] = self.last_division[mpos[born]]
                    phase_new = np.where(born, self.phase[np.maximum(mpos, 0)], phase_new)
                    fresh &= ~born
                if fresh.any() and not self._warned_orphans:
                    warnings.warn(
                        f"SBMLCellCycle: {int(fresh.sum())} new cell(s) carry no inherited "
                        f"state; declare {self.columns} in the EulerSolver face_df "
                        "parameters. Seeding them from the limit cycle.",
                        stacklevel=2,
                    )
                    self._warned_orphans = True
            if fresh.any():
                sub = {k: v[fresh] for k, v in new_factors.items()}
                Y_new[:, fresh], phase_new[fresh], size = self._fresh_states(
                    int(fresh.sum()), rows.loc[fresh], sub)
                uid_new = uids[new][fresh]
                self._initial_size.update(zip(uid_new.tolist(), size.tolist()))
            Y[:, new] = Y_new
            last_division[new] = div_new
            # A new cell starts in the phase its state is in (a split_cells daughter
            # in its mother's, a seeded cell in its trajectory's), so a daughter
            # born in the division phase is not divided again on its first step.
            unknown = phase_new < 0
            if unknown.any():
                P_new = self._params(rows.loc[unknown], {k: v[unknown] for k, v in new_factors.items()})
                phase_new[unknown] = self.classify(Y_new[:, unknown], P_new)
            phase[new] = phase_new

        self.uids, self.Y, self.phase, self.last_division, self.factors = (
            uids, Y, phase, last_division, factors,
        )
        self._started = True

    @staticmethod
    def _column(faces, column):
        """A face_df column, or the ratio of two (``"area/prefered_area"``)."""
        if "/" in column:
            num, den = (c.strip() for c in column.split("/", 1))
            return faces[num].to_numpy(dtype=float) / faces[den].to_numpy(dtype=float)
        return faces[column].to_numpy(dtype=float)

    def _params(self, faces, factors):
        P = dict(self.base_params)
        for name, column in self.input_columns.items():
            x = self._column(faces, column)
            func = self.input_functions.get(name)
            P[name] = GRADIENT_MAP[func](x, **self.input_args.get(name, {})) if func else x
        for name, f in factors.items():
            P[name] = P[name] * f
        return P

    def _size_updates(self, faces, updates):
        """Scale freshly seeded cells' targets to the growth their phase implies."""
        size = {u: f for u, f in self._initial_size.items() if f != 1.0}
        self._initial_size = {}
        if not size or "prefered_area" not in faces.columns:
            return
        rows = faces[faces["unique_id"].isin(size)]
        f = rows["unique_id"].map(size).to_numpy(dtype=float)
        uid = rows["unique_id"].tolist()
        updates["prefered_area"] = {
            "dataframe": "face",
            "update": dict(zip(uid, (rows["prefered_area"].to_numpy(dtype=float) * f).tolist())),
        }
        if self.scale_perimeter and "prefered_perimeter" in faces.columns:
            perim = rows["prefered_perimeter"].to_numpy(dtype=float) * np.sqrt(f)
            updates["prefered_perimeter"] = {"dataframe": "face",
                                             "update": dict(zip(uid, perim.tolist()))}

    def _catch_up_growth(self, interval, divided):
        """``grow_cells`` for seeded cells still short of their phase's target size
        (``initial_growth_time`` > 0), or None. Cells that divide or vanish drop out."""
        self._catch_up.update({u: np.log(f) for u, f in self._initial_size.items() if f > 1.0})
        self._initial_size = {}
        if not self._catch_up:
            return None
        rate = np.log(2.0) / self.initial_growth_time
        step = np.log1p(rate * interval)
        alive = set(self.uids[~divided].tolist())
        uids = [u for u in self._catch_up if u in alive]
        self._catch_up = {u: self._catch_up[u] - step for u in uids
                          if self._catch_up[u] - step > 0}
        if not uids:
            return None
        return {"func": "grow_cells", "cell_uids": uids, "growth_rate": rate,
                "dt": interval, "scale_perimeter": self.scale_perimeter}

    # ------------------------------------------------------------------- update
    def update(self, inputs, interval):
        faces = inputs["datasets"]["face_df"]
        if len(faces) == 0:
            return {"behaviors": []}
        if "is_alive" in faces.columns:
            faces = faces[faces["is_alive"] > 0]
        time = float(inputs.get("global_time", 0.0) or 0.0)
        if self._start_time is None:
            self._start_time = time

        self._sync(faces, time)
        P = self._params(faces, self.factors)
        self.Y = self.model.integrate(self.Y, P, interval * self.time_scale, self.max_step)

        phase = self.advance(self.phase, self.Y, P)
        entered = self._divides(self.phase, phase)
        if self.min_division_interval > 0:
            # Founding cells carry the start time as last_division; they never divided.
            recent = ((self.last_division > self._start_time)
                      & (time - self.last_division < self.min_division_interval))
            self.n_refractory += int((entered & recent).sum())
            entered &= ~recent
        growing = np.isin(phase, self.growth_codes)
        self.phase = phase

        if "cell_type" in faces.columns:
            blocked = faces["cell_type"].isin(self.skip_types).to_numpy()
        else:
            blocked = np.zeros(len(faces), dtype=bool)
        divide = entered & ~blocked
        growing &= ~blocked
        if self.max_prefered_area > 0 and "prefered_area" in faces.columns:
            growing &= faces["prefered_area"].to_numpy(dtype=float) < self.max_prefered_area
        self.n_skipped += int((entered & blocked).sum())
        self.n_divisions += int(divide.sum())
        self.last_division[divide] = time + interval

        behaviors = []
        if growing.any():
            behaviors.append({
                "func": "grow_cells",
                "cell_uids": self.uids[growing].tolist(),
                "growth_rate": self.growth_rate,
                "dt": interval,
                "scale_perimeter": self.scale_perimeter,
            })
        if self.initial_growth_time > 0:
            catch_up = self._catch_up_growth(interval, divide)
            if catch_up is not None:
                behaviors.append(catch_up)
        if divide.any():
            behaviors.append({
                "func": "split_cells",
                "geom": self.geom,
                "cell_uids": self.uids[divide].tolist(),
                "prefered_area": self.birth_area,
            })

        uids = self.uids.tolist()
        updates = {
            col: {"dataframe": "face", "update": dict(zip(uids, self.Y[j].tolist()))}
            for j, col in enumerate(self.columns)
        }
        updates[self.phase_column] = {
            "dataframe": "face", "update": dict(zip(uids, self.phase.astype(float).tolist())),
        }
        updates[self.division_column] = {
            "dataframe": "face", "update": dict(zip(uids, self.last_division.tolist())),
        }
        self._size_updates(faces, updates)
        behaviors.append({"func": "apply_gradient", "parameter_updates": updates})
        return {"behaviors": behaviors}
