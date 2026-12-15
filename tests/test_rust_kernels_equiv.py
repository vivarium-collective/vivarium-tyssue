"""Numeric-equivalence gate for the Phase-A Rust backend (``tyssue_kernels``).

This is the correctness contract the Rust hot-kernel crate must satisfy: every
kernel must reproduce the Python/tyssue reference to floating-point identity
(``atol=1e-12``) on the *actual* demo meshes. The composite run-one-step tests
in ``test_composites.py`` are the behavioral backstop on top of this.

The Rust module is optional — skipped cleanly if ``tyssue_kernels`` isn't built
(see ``rust-kernels/README.md`` for ``maturin develop``). Nothing here imports
the module at collection time so CI without Rust stays green.

As new kernels land (``update_geometry``, ``assemble_gradient``), add an
equivalence test here BEFORE wiring them into ``EulerSolver``.
"""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

# (mesh file, tissue_type, geometry) triples mirroring the shipped composites so
# the kernels are exercised on every geometry a demo actually uses.
MESHES = [
    ("test_square.hf5", "Sheet", "SheetGeometry"),        # flat sheet (2D-in-3D)
    ("test_cylinder.hf5", "Sheet", "VesselGeometry"),     # vessel / cylinder
    ("monolayer_box.hf5", "Monolayer", "MonolayerGeometry"),  # 3D monolayer
]

# The full-geometry kernel implements the SheetGeometry formula, which
# VesselGeometry inherits unchanged. MonolayerGeometry (a BulkGeometry) redefines
# centroid/area/normals, so it needs its own kernel — excluded here on purpose.
SHEET_MESHES = [m for m in MESHES if m[2] in ("SheetGeometry", "VesselGeometry")]


def _load_eptm(mesh, tissue, geom_key):
    """Build + update a demo epithelium exactly as ``EulerSolver.initialize`` does."""
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import sys

    sys.path.insert(0, str(ROOT))
    from tyssue.io.hdf5 import load_datasets
    from vivarium_tyssue.maps import GEOMETRY_MAP, TISSUE_MAP

    path = ROOT / "workspace" / "datasets" / mesh
    if not path.exists():
        pytest.skip(f"mesh fixture missing: {mesh}")
    eptm = TISSUE_MAP[tissue]("e", load_datasets(str(path)))
    geom = GEOMETRY_MAP[geom_key]
    geom.update_all(eptm)
    return eptm


def _positional_edges(eptm):
    """Return (pos, srce, trgt) as contiguous arrays with 0-based vertex indices.

    tyssue's ``srce``/``trgt`` reference the vert_df *index* values, which need
    not be a 0..Nv-1 range; the kernels take positional indices, so remap once.
    """
    coords = eptm.coords
    pos = np.ascontiguousarray(eptm.vert_df[coords].values, dtype=np.float64)
    vmap = {v: i for i, v in enumerate(eptm.vert_df.index)}
    srce = np.ascontiguousarray(eptm.edge_df["srce"].map(vmap).values, dtype=np.uint32)
    trgt = np.ascontiguousarray(eptm.edge_df["trgt"].map(vmap).values, dtype=np.uint32)
    return pos, srce, trgt, len(coords)


@pytest.mark.parametrize("mesh,tissue,geom", MESHES, ids=lambda x: x if isinstance(x, str) else "")
def test_edge_lengths_match_tyssue(mesh, tissue, geom):
    """Rust ``edge_lengths`` == tyssue's own ``edge_df['length']``, bit-for-bit."""
    k = pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    eptm = _load_eptm(mesh, tissue, geom)
    pos, srce, trgt, _ = _positional_edges(eptm)

    ref = eptm.edge_df["length"].values.astype(np.float64)
    got = np.asarray(k.edge_lengths(pos, srce, trgt))

    assert got.shape == ref.shape
    assert np.allclose(got, ref, atol=1e-12, rtol=0.0), (
        f"{mesh}: max|Δ|={np.max(np.abs(got - ref)):.3e}"
    )


@pytest.mark.parametrize("mesh,tissue,geom", MESHES, ids=lambda x: x if isinstance(x, str) else "")
def test_scatter_add_matches_numpy(mesh, tissue, geom):
    """Rust ``scatter_add`` == ``np.add.at`` — the edge->vertex gradient assembly."""
    k = pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    eptm = _load_eptm(mesh, tissue, geom)
    pos, srce, trgt, dim = _positional_edges(eptm)

    rng = np.random.default_rng(0)
    vals = np.ascontiguousarray(rng.standard_normal((eptm.Ne, dim)), dtype=np.float64)
    ref = np.zeros((eptm.Nv, dim))
    np.add.at(ref, srce.astype(np.int64), vals)
    got = np.asarray(k.scatter_add(vals, srce, eptm.Nv)).reshape(eptm.Nv, dim)

    assert np.allclose(got, ref, atol=1e-12, rtol=0.0), (
        f"{mesh}: max|Δ|={np.max(np.abs(got - ref)):.3e}"
    )


@pytest.mark.parametrize("mesh,tissue,geom", SHEET_MESHES, ids=lambda x: x if isinstance(x, str) else "")
def test_update_geometry_matches_tyssue(mesh, tissue, geom):
    """Rust ``update_geometry`` == ``SheetGeometry.update_all`` output columns.

    Compares every derived quantity (edge vectors, lengths, face centroids,
    r-vectors, edge normals, sub-areas, face areas, perimeters) against the
    values tyssue itself wrote into edge_df/face_df. atol=1e-10 is comfortably
    above the observed ~1e-15 to absorb platform FP variance.
    """
    k = pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    eptm = _load_eptm(mesh, tissue, geom)
    coords = eptm.coords
    dim = len(coords)
    pos, srce, trgt, _ = _positional_edges(eptm)
    fmap = {v: i for i, v in enumerate(eptm.face_df.index)}
    face = np.ascontiguousarray(eptm.edge_df["face"].map(fmap).values, dtype=np.uint32)

    g = k.update_geometry(pos, srce, trgt, face, eptm.Nf)

    def close(name, got, ref):
        got = np.asarray(got).ravel()
        ref = np.asarray(ref, dtype=np.float64).ravel()
        assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
        assert np.allclose(got, ref, atol=1e-10, rtol=0.0), (
            f"{mesh} {name}: max|Δ|={np.max(np.abs(got - ref)):.3e}"
        )

    close("length", g["length"], eptm.edge_df["length"].values)
    close("sub_area", g["sub_area"], eptm.edge_df["sub_area"].values)
    close("area", g["area"], eptm.face_df["area"].values)
    close("perimeter", g["perimeter"], eptm.face_df["perimeter"].values)
    close("dcoords", g["dcoords"], eptm.edge_df[["d" + c for c in coords]].values)
    close("rcoords", g["rcoords"], eptm.edge_df[["r" + c for c in coords]].values)
    close("normals", g["normals"], eptm.edge_df[eptm.ncoords].values)
    close("centroid", g["centroid"], eptm.face_df[coords].values)


# The fused gradient kernel targets the standard 3-effector sheet model
# (LineTension + PerimeterElasticity + FaceAreaElasticity). model_factory_bound
# additionally zeros the gradient at boundary vertices; model_factory does not —
# the caller supplies the boundary mask accordingly (as the EulerSolver wiring
# will). base_solver adds VesselSurfaceElasticity, so it's out of scope here.
GRADIENT_COMPOSITES = ["stochastic", "anisotropic"]


def _build_model_eptm(composite):
    """Build eptm + geometry + model from a composite spec, as EulerSolver does."""
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import sys

    import yaml

    sys.path.insert(0, str(ROOT))
    from tyssue.io.hdf5 import load_datasets
    from vivarium_tyssue.maps import (
        EFFECTORS_MAP,
        FACTORY_MAP,
        GEOMETRY_MAP,
        TISSUE_MAP,
    )

    spec = yaml.safe_load(
        (ROOT / "vivarium_tyssue" / "composites" / f"{composite}.composite.yaml").read_text(encoding="utf-8")
    )
    cfg = spec["state"]["Tyssue"]["config"]
    path = ROOT / cfg["eptm"]
    if not path.exists():
        pytest.skip(f"mesh fixture missing: {cfg['eptm']}")
    eptm = TISSUE_MAP[cfg["tissue_type"]]("e", load_datasets(str(path)))
    geom = GEOMETRY_MAP[cfg["geom"]]
    effs = [EFFECTORS_MAP[e] for e in cfg["effectors"]]
    model = FACTORY_MAP[cfg["factory"]](effs, EFFECTORS_MAP[cfg["ref_effector"]])
    eptm.update_specs(model.specs, reset=True)
    # a non-uniform line tension makes the gradient non-trivial (as a behavior would)
    eptm.edge_df["line_tension"] = np.random.default_rng(1).uniform(0.5, 1.5, eptm.Ne)
    geom.update_all(eptm)
    is_bound = cfg["factory"] == "model_factory_bound"
    return eptm, model, is_bound


@pytest.mark.parametrize("composite", GRADIENT_COMPOSITES)
def test_sheet_gradient_matches_compute_gradient(composite):
    """The shared ``rust_sheet_gradient`` helper (used by EulerSolver) ==
    tyssue ``model.compute_gradient``, bit-for-bit. Testing the helper rather
    than the raw kernel keeps this in lockstep with what the process runs."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    import sys

    sys.path.insert(0, str(ROOT))
    from vivarium_tyssue.processes.utils import rust_sheet_gradient

    eptm, model, is_bound = _build_model_eptm(composite)
    got = rust_sheet_gradient(eptm, is_bound)
    ref = np.asarray(model.compute_gradient(eptm)).astype(np.float64)
    assert np.allclose(got, ref, atol=1e-10, rtol=0.0), (
        f"{composite} ({'bound' if is_bound else 'plain'}): max|Δ|={np.max(np.abs(got - ref)):.3e}"
    )


@pytest.mark.parametrize("mesh,tissue,geom", SHEET_MESHES,  # SheetGeometry + VesselGeometry
                         ids=lambda x: x if isinstance(x, str) else "")
def test_rust_geometry_update_matches_update_all(mesh, tissue, geom):
    """rust_geometry_update writes the SAME edge/face/vert columns as
    geom.update_all (bit-for-bit) — a drop-in per-step geometry replacement for
    both SheetGeometry and VesselGeometry."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    import sys

    sys.path.insert(0, str(ROOT))
    from vivarium_tyssue.maps import GEOMETRY_MAP
    from vivarium_tyssue.processes.utils import rust_geometry_update

    geom_cls = GEOMETRY_MAP[geom]
    a = _load_eptm(mesh, tissue, geom)  # deterministic loads -> two identical meshes
    b = _load_eptm(mesh, tissue, geom)
    delta = np.random.default_rng(0).normal(0, 0.02, (a.Nv, len(a.coords)))
    a.vert_df[a.coords] += delta
    b.vert_df[b.coords] += delta

    geom_cls.update_all(a)  # python reference

    vmap = {v: i for i, v in enumerate(b.vert_df.index)}
    fmap = {v: i for i, v in enumerate(b.face_df.index)}
    srce = np.ascontiguousarray(b.edge_df["srce"].map(vmap).values, np.uint32)
    trgt = np.ascontiguousarray(b.edge_df["trgt"].map(vmap).values, np.uint32)
    face = np.ascontiguousarray(b.edge_df["face"].map(fmap).values, np.uint32)
    geom_cls.update_boundary_index(b)  # boundary set once (topology-invariant)
    rust_geometry_update(b, geom_cls, srce, trgt, face)

    for df in ("edge_df", "face_df", "vert_df"):
        da, db = getattr(a, df), getattr(b, df)
        for col in da.columns:
            if da[col].dtype.kind not in "fi":
                continue
            assert col in db.columns, f"rust path missing column {df}.{col}"
            va, vb = da[col].values.astype(float), db[col].values.astype(float)
            # equal_nan: unset parameter columns (e.g. line_tension) are NaN in
            # both and untouched by update_all — that's a match, not a diff.
            assert np.allclose(va, vb, atol=1e-9, rtol=0.0, equal_nan=True), (
                f"{df}.{col}: max|Δ|={np.nanmax(np.abs(va - vb)):.3e}"
            )


def test_vessel_gradient_matches_compute_gradient():
    """rust_sheet_gradient(with_vessel=True) == tyssue compute_gradient for the
    4-effector vessel model (base_solver). Built via the composite so the vessel
    parameters (vessel_elasticity, prefered_radius) are actually set."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import sys

    sys.path.insert(0, str(ROOT))
    from discovery_engine.composite_spec import build_composite_from_spec, load_spec
    from vivarium_tyssue.core import build_core
    from vivarium_tyssue.processes.utils import rust_sheet_gradient

    spec = load_spec(ROOT / "vivarium_tyssue" / "composites" / "base_solver.composite.yaml")
    spec["emitters"] = []
    comp = build_composite_from_spec(spec, overrides={"interval": 0.001}, core=build_core())
    proc = comp.state["Tyssue"]["instance"]
    assert proc._with_vessel, "base_solver should carry VesselSurfaceElasticity"

    proc.eptm.edge_df["line_tension"] = np.random.default_rng(2).uniform(0.5, 1.5, proc.eptm.Ne)
    proc.geom.update_all(proc.eptm)
    ref = np.asarray(proc.model.compute_gradient(proc.eptm)).astype(np.float64)
    got = rust_sheet_gradient(proc.eptm, proc._is_bound, proc._with_vessel)
    assert np.allclose(got, ref, atol=1e-10, rtol=0.0), f"max|Δ|={np.max(np.abs(got - ref)):.3e}"


# ---------------------------------------------------------------------------
# Backend wiring: the `backend: rust` flag on EulerSolver.
# ---------------------------------------------------------------------------
def test_gradient_supported_gating():
    """The rust backend engages only for the standard 3-effector sheet model."""
    import sys

    sys.path.insert(0, str(ROOT))
    from vivarium_tyssue.processes.utils import gradient_supported, rust_kernels_available

    std = ["LineTension", "FaceAreaElasticity", "PerimeterElasticity"]
    if rust_kernels_available():
        assert gradient_supported(std, "model_factory", 3) is True
        assert gradient_supported(list(reversed(std)), "model_factory_bound", 3) is True
        # the vessel 4-effector set is also supported (radial vertex term)
        assert gradient_supported(std + ["VesselSurfaceElasticity"], "model_factory", 3) is True
    # unsupported: an effector not in the kernel, wrong factory, 2D — never engage
    assert gradient_supported(std + ["FaceContractility"], "model_factory", 3) is False
    assert gradient_supported(std, "model_factory_vessel", 3) is False
    assert gradient_supported(std, "model_factory", 2) is False


# ---------------------------------------------------------------------------
# Compositional per-effector rust gradient (kernels.rust_model_gradient) — the
# extensible path. Every effector runs through a rust primitive if registered,
# else its tyssue .gradient. This harness proves each registered effector
# matches compute_gradient, and that mixed (covered + fallback) models match.
# ---------------------------------------------------------------------------
def _sheet_model_eptm(extra_effectors, factory="model_factory", extra_setup=None):
    """Standard 3-effector sheet model on the flat square, plus extra effectors."""
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import sys

    sys.path.insert(0, str(ROOT))
    from tyssue.io.hdf5 import load_datasets
    from vivarium_tyssue.maps import EFFECTORS_MAP, FACTORY_MAP, GEOMETRY_MAP, TISSUE_MAP

    path = ROOT / "tests" / "test_square.hf5"
    if not path.exists():
        pytest.skip("mesh fixture missing: test_square.hf5")
    eptm = TISSUE_MAP["Sheet"]("e", load_datasets(str(path)))
    names = ["LineTension", "FaceAreaElasticity", "PerimeterElasticity"] + list(extra_effectors)
    effectors = [EFFECTORS_MAP[n] for n in names]
    model = FACTORY_MAP[factory](effectors, effectors[-1])
    eptm.update_specs(model.specs, reset=True)
    eptm.edge_df["line_tension"] = np.random.default_rng(1).uniform(0.5, 1.5, eptm.Ne)
    if extra_setup is not None:
        extra_setup(eptm)
    GEOMETRY_MAP["SheetGeometry"].update_all(eptm)
    return eptm, model, effectors, factory


def _need_edge_alive(e):
    e.edge_df["is_alive"] = 1


# each covered sheet-effector, with any extra columns its tyssue gradient needs
COVERED_SHEET = [
    ("FaceContractility", None),
    ("SurfaceTension", None),
    ("LengthElasticity", _need_edge_alive),
    ("BorderElasticity", None),
]


@pytest.mark.parametrize("factory", ["model_factory", "model_factory_bound"])
@pytest.mark.parametrize("extra,setup", COVERED_SHEET, ids=[c[0] for c in COVERED_SHEET])
def test_rust_model_gradient_covered_effector(extra, setup, factory):
    """rust_model_gradient == compute_gradient for STD + one covered effector,
    for both the plain and boundary-clamped factories."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    import sys

    sys.path.insert(0, str(ROOT))
    from vivarium_tyssue.processes.kernels import effector_covered, rust_model_gradient

    eptm, model, effectors, fac = _sheet_model_eptm([extra], factory, setup)
    assert effector_covered(extra), f"{extra} should be registered"
    ref = np.asarray(model.compute_gradient(eptm), dtype=float)
    got = rust_model_gradient(eptm, effectors, fac)
    assert np.allclose(got, ref, atol=1e-9, rtol=0.0), (
        f"{extra}/{factory}: max|Δ|={np.max(np.abs(got - ref)):.3e}"
    )


def test_rust_model_gradient_mixed_covered_and_fallback():
    """A model mixing a covered effector (FaceContractility, rust primitive) and
    an uncovered one (ChiralTorque, python fallback) still matches
    compute_gradient — the per-term fallback composes with the rust primitives."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    import sys

    sys.path.insert(0, str(ROOT))
    from vivarium_tyssue.processes.kernels import effector_covered, rust_model_gradient

    def setup(e):
        e.face_df["torque_coef"] = 0.2

    eptm, model, effectors, fac = _sheet_model_eptm(
        ["FaceContractility", "ChiralTorque"], "model_factory", setup
    )
    assert effector_covered("FaceContractility") and not effector_covered("ChiralTorque")
    ref = np.asarray(model.compute_gradient(eptm), dtype=float)
    got = rust_model_gradient(eptm, effectors, fac)
    assert np.allclose(got, ref, atol=1e-9, rtol=0.0), (
        f"mixed: max|Δ|={np.max(np.abs(got - ref)):.3e}"
    )


def test_update_geometry_planar_matches_tyssue():
    """The 2D ``update_geometry_planar`` kernel reproduces PlanarGeometry.update_all
    (dcoords/length/centroid/rcoords/nz/sub_area/area/perimeter) bit-for-bit, on a
    small hand-built planar mesh — the 2D half of full-geometry coverage."""
    k = pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    from tyssue import Sheet
    from vivarium_tyssue.maps import GEOMETRY_MAP

    sheet = Sheet.planar_sheet_2d("planar", 6, 6, 1, 1)
    sheet.sanitize()
    planar = GEOMETRY_MAP["PlanarGeometry"]
    planar.update_all(sheet)

    coords = sheet.coords  # ["x", "y"]
    pos = np.ascontiguousarray(sheet.vert_df[coords].values, dtype=np.float64)
    vmap = {v: i for i, v in enumerate(sheet.vert_df.index)}
    fmap = {v: i for i, v in enumerate(sheet.face_df.index)}
    srce = np.ascontiguousarray(sheet.edge_df["srce"].map(vmap).values, np.uint32)
    trgt = np.ascontiguousarray(sheet.edge_df["trgt"].map(vmap).values, np.uint32)
    face = np.ascontiguousarray(sheet.edge_df["face"].map(fmap).values, np.uint32)
    g = k.update_geometry_planar(pos, srce, trgt, face, sheet.Nf)

    def close(name, got, ref):
        got = np.asarray(got).ravel()
        ref = np.asarray(ref, dtype=np.float64).ravel()
        assert np.allclose(got, ref, atol=1e-10, rtol=0.0), (
            f"planar {name}: max|Δ|={np.max(np.abs(got - ref)):.3e}"
        )

    close("length", g["length"], sheet.edge_df["length"].values)
    close("nz", g["nz"], sheet.edge_df["nz"].values)
    close("sub_area", g["sub_area"], sheet.edge_df["sub_area"].values)
    close("area", g["area"], sheet.face_df["area"].values)
    close("perimeter", g["perimeter"], sheet.face_df["perimeter"].values)
    close("dcoords", g["dcoords"], sheet.edge_df[["d" + c for c in coords]].values)
    close("rcoords", g["rcoords"], sheet.edge_df[["r" + c for c in coords]].values)
    close("centroid", g["centroid"], sheet.face_df[coords].values)


def test_sheet_compositional_backend_end_to_end():
    """End-to-end: a non-standard **sheet** model (STD + FaceContractility) traces
    the same trajectory on the python and rust backends. This routes rust through
    the compositional path (`_rust_model`, not the fused `_rust_gradient`) with
    lean sheet geometry — exercising the geom-stash branch of `ode_func`."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import copy
    import sys

    sys.path.insert(0, str(ROOT))
    from discovery_engine.composite_spec import build_composite_from_spec, load_spec
    from vivarium_tyssue.core import build_core

    def run(backend):
        spec = load_spec(ROOT / "vivarium_tyssue" / "composites" / "anisotropic.composite.yaml")
        spec = copy.deepcopy(spec)
        spec["emitters"] = []
        cfg = spec["state"]["Tyssue"]["config"]
        cfg["backend"] = backend
        cfg["effectors"] = cfg["effectors"] + ["FaceContractility"]
        cfg["parameters"].setdefault("face_df", {})["contractility"] = 0.1
        comp = build_composite_from_spec(spec, overrides={"interval": 0.001}, core=build_core())
        comp.run(3)
        proc = comp.state["Tyssue"]["instance"]
        return proc.eptm.vert_df[proc.eptm.coords].values.copy(), proc

    py_pos, pp = run("python")
    ru_pos, pr = run("rust")
    assert pr._rust_model is True and pr._rust_gradient is False, "should use compositional path"
    assert pr._rust_geometry is True, "sheet geometry should be rust (lean stash)"
    assert np.allclose(py_pos, ru_pos, atol=1e-8, rtol=0.0), (
        f"sheet compositional backends diverged: max|Δ|={np.max(np.abs(py_pos - ru_pos)):.3e}"
    )


def test_rust_model_gradient_planar_2d():
    """The 2D compositional gradient (area_gradient_2d primitive + unit-edge, 2D
    assembly) == compute_gradient for a planar 3-effector model — proves 2D
    effector coverage."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    import sys

    sys.path.insert(0, str(ROOT))
    from tyssue import Sheet
    from vivarium_tyssue.maps import EFFECTORS_MAP, FACTORY_MAP, GEOMETRY_MAP
    from vivarium_tyssue.processes.kernels import rust_model_gradient

    sheet = Sheet.planar_sheet_2d("planar", 6, 6, 1, 1)
    sheet.sanitize()
    names = ["LineTension", "FaceAreaElasticity", "PerimeterElasticity"]
    effectors = [EFFECTORS_MAP[n] for n in names]
    model = FACTORY_MAP["model_factory"](effectors, effectors[-1])
    sheet.update_specs(model.specs, reset=True)
    sheet.edge_df["line_tension"] = np.random.default_rng(3).uniform(0.5, 1.5, sheet.Ne)
    GEOMETRY_MAP["PlanarGeometry"].update_all(sheet)

    ref = np.asarray(model.compute_gradient(sheet), dtype=float)
    got = rust_model_gradient(sheet, effectors, "model_factory")
    assert got.shape == ref.shape and got.shape[1] == 2
    assert np.allclose(got, ref, atol=1e-9, rtol=0.0), (
        f"planar 2D gradient: max|Δ|={np.max(np.abs(got - ref)):.3e}"
    )


def _run_composite_backend(composite, backend, steps, interval=0.1):
    """Build + run a composite on a given backend; return (final positions, process)."""
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import sys

    sys.path.insert(0, str(ROOT))
    from discovery_engine.composite_spec import build_composite_from_spec, load_spec
    from vivarium_tyssue.core import build_core

    core = build_core()
    spec = load_spec(ROOT / "vivarium_tyssue" / "composites" / f"{composite}.composite.yaml")
    spec["state"]["Tyssue"]["config"]["backend"] = backend
    comp = build_composite_from_spec(spec, overrides={"interval": interval}, core=core)
    comp.run(steps)
    proc = comp.state["Tyssue"]["instance"]
    pos = proc.eptm.vert_df[proc.eptm.coords].values.copy()
    return pos, proc


def test_backend_equivalence_anisotropic():
    """End-to-end: python and rust backends trace the same trajectory.

    anisotropic is the one supported composite with no RNG behavior, so two
    independent runs are directly comparable. Confirms the flag actually routes
    (rust engages, python doesn't) and the trajectories agree after several steps.
    """
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    py_pos, py_proc = _run_composite_backend("anisotropic", "python", steps=5)
    ru_pos, ru_proc = _run_composite_backend("anisotropic", "rust", steps=5)

    assert py_proc._rust_gradient is False
    assert ru_proc._rust_gradient is True
    assert py_pos.shape == ru_pos.shape
    assert np.allclose(py_pos, ru_pos, atol=1e-8, rtol=0.0), (
        f"backends diverged after 5 steps: max|Δ|={np.max(np.abs(py_pos - ru_pos)):.3e}"
    )


@pytest.mark.parametrize("composite", ["stochastic", "anisotropic", "jamming", "gradient", "base_solver"])
def test_supported_composites_run_on_rust(composite):
    """Every rust-supported composite advances a step with the rust backend engaged."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    _, proc = _run_composite_backend(composite, "rust", steps=1, interval=0.001)
    # base_solver (vessel) engages geometry + the vessel gradient; sheets both.
    assert proc._rust_gradient is True, f"{composite} did not engage the rust gradient"
    assert proc._rust_geometry is True, f"{composite} did not engage rust geometry"


def _build_proc(composite, substeps, interval):
    import sys
    sys.path.insert(0, str(ROOT))
    from discovery_engine.composite_spec import build_composite_from_spec, load_spec
    from vivarium_tyssue.core import build_core
    spec = load_spec(ROOT / "vivarium_tyssue" / "composites" / f"{composite}.composite.yaml")
    spec["emitters"] = []
    spec["state"]["Tyssue"]["config"]["backend"] = "rust"
    spec["state"]["Tyssue"]["config"]["substeps"] = substeps
    comp = build_composite_from_spec(spec, overrides={"interval": interval}, core=build_core())
    return comp.state["Tyssue"]["instance"]


def test_native_substeps_match_single_steps():
    """Phase B: N native substeps in one update(interval) == N single-step updates
    at dt=interval/N, sampled at the end — the DataFrames are just materialized
    once instead of per step. Bit-identical (machine eps), not merely close."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import contextlib, io

    N, T = 10, 0.1
    fine = _build_proc("anisotropic", substeps=1, interval=T / N)
    coarse = _build_proc("anisotropic", substeps=N, interval=T)
    assert coarse._native_substeps is True and coarse._substeps == N

    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(N):
            fine.update({"behaviors": [], "global_time": i * T / N}, T / N)
        coarse.update({"behaviors": [], "global_time": 0.0}, T)

    for frame, col in (("vert_df", None), ("face_df", "area"), ("edge_df", "length")):
        a = getattr(fine.eptm, frame)
        b = getattr(coarse.eptm, frame)
        va = a[fine.eptm.coords].values if col is None else a[col].values
        vb = b[coarse.eptm.coords].values if col is None else b[col].values
        assert np.allclose(va, vb, atol=1e-11, rtol=0.0), (
            f"{frame}{'' if col is None else '.'+col} diverged: "
            f"max|Δ|={np.max(np.abs(va - vb)):.3e}"
        )


def test_monolayer_bulk_geometry_rust_matches_python():
    """3D volumetric: the Monolayer/Bulk geometry kernel reproduces
    MonolayerGeometry.update_all — python and rust backends trace the same
    trajectory (incl. cell volumes) on a real monolayer. Gradient stays python
    (monolayer effectors aren't in the kernel); geometry is rust."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    py_pos, pp = _run_composite_backend("monolayer_liftoff", "python", steps=0.06, interval=0.01)
    ru_pos, pr = _run_composite_backend("monolayer_liftoff", "rust", steps=0.06, interval=0.01)
    assert pp._bulk_geometry is True and pp._rust_geometry is False
    assert pr._bulk_geometry is True and pr._rust_geometry is True
    assert np.allclose(py_pos, ru_pos, atol=1e-9, rtol=0.0), (
        f"monolayer backends diverged: max|Δ|={np.max(np.abs(py_pos - ru_pos)):.3e}"
    )
    assert np.allclose(
        pp.eptm.cell_df["vol"].values, pr.eptm.cell_df["vol"].values, atol=1e-9, rtol=0.0
    ), "cell volumes diverged"


def test_to_dataframes_materializes_and_returns_eptm():
    """The public converter returns the epithelium with geometry frames current."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import contextlib, io

    proc = _build_proc("anisotropic", substeps=5, interval=0.05)
    with contextlib.redirect_stdout(io.StringIO()):
        proc.update({"behaviors": [], "global_time": 0.0}, 0.05)
    eptm = proc.to_dataframes()
    assert eptm is proc.eptm
    # face area equals the native stash it was materialized from
    assert np.allclose(eptm.face_df["area"].values, proc._geom_stash["area"], atol=0, rtol=0)


# ---------------------------------------------------------------------------
# vert_df height/rho (SheetGeometry.update_height) — the one step of update_all
# with no kernel equivalent. It was silently omitted from the Rust path, which
# froze rho/height at their load-time values and fed the stale height into the
# derived sub_vol/vol. These pin each link of that chain.
# ---------------------------------------------------------------------------

def _perturbed_pair(mesh, tissue, geom, sigma=0.02):
    """Two copies of a mesh with the same random displacement applied."""
    from vivarium_tyssue.maps import GEOMETRY_MAP

    geom_cls = GEOMETRY_MAP[geom]
    a, b = _load_eptm(mesh, tissue, geom), _load_eptm(mesh, tissue, geom)
    delta = np.random.default_rng(0).normal(0, sigma, (a.Nv, len(a.coords)))
    a.vert_df[a.coords] += delta
    b.vert_df[b.coords] += delta
    vmap = {v: i for i, v in enumerate(b.vert_df.index)}
    fmap = {v: i for i, v in enumerate(b.face_df.index)}
    srce = np.ascontiguousarray(b.edge_df["srce"].map(vmap).values, np.uint32)
    trgt = np.ascontiguousarray(b.edge_df["trgt"].map(vmap).values, np.uint32)
    face = np.ascontiguousarray(b.edge_df["face"].map(fmap).values, np.uint32)
    return geom_cls, a, b, (srce, trgt, face)


@pytest.mark.parametrize("mesh,tissue,geom", SHEET_MESHES,
                         ids=lambda x: x if isinstance(x, str) else "")
@pytest.mark.parametrize("mode", ["flat", "cylindrical", "spherical", "surfacic"])
def test_rust_geometry_update_refreshes_height(mesh, tissue, geom, mode):
    """rho/height track the new positions on the Rust path, for every geometry
    mode — not just the one the fixture meshes happen to declare."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    from vivarium_tyssue.processes.utils import rust_geometry_update

    geom_cls, a, b, (srce, trgt, face) = _perturbed_pair(mesh, tissue, geom)
    a.settings["geometry"] = b.settings["geometry"] = mode
    frozen = b.vert_df["rho"].to_numpy().copy()

    geom_cls.update_all(a)
    geom_cls.update_boundary_index(b)
    rust_geometry_update(b, geom_cls, srce, trgt, face)

    for df, col in (("vert_df", "rho"), ("vert_df", "height"),
                    ("face_df", "rho"), ("face_df", "height"),
                    ("edge_df", "sub_vol"), ("face_df", "vol")):
        va = getattr(a, df)[col].to_numpy(float)
        vb = getattr(b, df)[col].to_numpy(float)
        assert np.allclose(va, vb, atol=1e-9, rtol=0.0, equal_nan=True), (
            f"{df}.{col}: max|Δ|={np.nanmax(np.abs(va - vb)):.3e}")

    # and it is genuinely recomputed, not merely equal by luck on a mesh whose
    # rho happens not to move (the original bug read as "equal" on flat sheets).
    if mode != "surfacic":
        assert not np.allclose(b.vert_df["rho"].to_numpy(), frozen), (
            f"rho unchanged by the update in {mode} mode — stale, not recomputed")


def test_materialize_geometry_refuses_without_geom_cls():
    """Deriving sub_vol/vol needs a refreshed height, so omitting the geometry
    class must fail loudly rather than silently reuse a stale one."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    from vivarium_tyssue.processes.utils import compute_geometry, materialize_geometry

    geom_cls, _, b, (srce, trgt, face) = _perturbed_pair(*SHEET_MESHES[0])
    assert "height" in b.vert_df.columns
    stash = compute_geometry(b, srce, trgt, face,
                             b.vert_df[b.coords].values,
                             b.edge_df["length"].values.copy())
    with pytest.raises(ValueError, match="geom_cls"):
        materialize_geometry(b, stash, which=("edge", "face"), full=False)


def test_native_substeps_refresh_height():
    """The native substep loop materializes once at the end; height must be
    refreshed there too, or sub_vol/vol are derived from a stale height."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    import contextlib, io

    proc = _build_proc("anisotropic", substeps=5, interval=0.05)
    assert proc._native_substeps is True
    eptm = proc.eptm
    # anisotropic is a flat sheet sitting at z = 0, where rho ("flat" mode) is 0
    # both when correct and when stale — the degeneracy that hid this bug. Lift
    # the sheet out of the plane so a frozen rho is distinguishable from a live one.
    eptm.vert_df["z"] += np.random.default_rng(0).normal(0, 0.05, eptm.Nv)
    frozen = eptm.vert_df["rho"].to_numpy().copy()

    with contextlib.redirect_stdout(io.StringIO()):
        proc.update({"behaviors": [], "global_time": 0.0}, 0.05)

    assert not np.allclose(eptm.vert_df["rho"].to_numpy(), frozen), "rho is stale"
    # and it equals the python reference recomputed from the same final positions
    ref = eptm.vert_df["rho"].to_numpy().copy()
    proc.geom.update_all(eptm)
    assert np.allclose(eptm.vert_df["rho"].to_numpy(), ref, atol=1e-12, rtol=0.0)


def test_backend_equivalence_includes_height_columns():
    """End-to-end: python and rust backends agree on the height-derived columns
    after several steps, not just on positions."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    _, pp = _run_composite_backend("anisotropic", "python", steps=0.4, interval=0.1)
    _, pr = _run_composite_backend("anisotropic", "rust", steps=0.4, interval=0.1)
    assert pp._rust_geometry is False and pr._rust_geometry is True
    for df, col in (("vert_df", "rho"), ("vert_df", "height"),
                    ("face_df", "rho"), ("face_df", "height"),
                    ("edge_df", "sub_vol"), ("face_df", "vol")):
        va = getattr(pp.eptm, df)[col].to_numpy(float)
        vb = getattr(pr.eptm, df)[col].to_numpy(float)
        assert np.allclose(va, vb, atol=1e-9, rtol=0.0, equal_nan=True), (
            f"backends diverged on {df}.{col}: max|Δ|={np.nanmax(np.abs(va - vb)):.3e}")


# ---------------------------------------------------------------------------
# Periodic boundaries and walls (tyssue settings["boundaries"] / ["walls"]).
# The rust geometry must unwrap the edges for each cell (face for a sheet),
# wrap / snap the vertices, and the rust gradients must keep wall vertices on
# their wall — all exactly as tyssue's update_all / compute_gradient do.
# ---------------------------------------------------------------------------
def _periodic_tyssue():
    """Skip unless tyssue has periodic boundaries with walls."""
    pytest.importorskip("tyssue.geometry.periodic", reason="tyssue without walls")
    import sys

    sys.path.insert(0, str(ROOT))


def _positional_topology(eptm, cell=False):
    vmap = {v: i for i, v in enumerate(eptm.vert_df.index)}
    fmap = {v: i for i, v in enumerate(eptm.face_df.index)}
    ed = eptm.edge_df
    as_u32 = lambda s: np.ascontiguousarray(s.values, dtype=np.uint32)  # noqa: E731
    srce, trgt = as_u32(ed["srce"].map(vmap)), as_u32(ed["trgt"].map(vmap))
    face = as_u32(ed["face"].map(fmap))
    if not cell:
        return srce, trgt, face
    cmap = {v: i for i, v in enumerate(eptm.cell_df.index)}
    return srce, trgt, face, as_u32(ed["cell"].map(cmap))


def _scramble(eptm, rng, sigma=0.05):
    """Noise, push many elements across the box, move wall vertices off their wall."""
    for u in eptm.coords:
        eptm.vert_df[u] += rng.normal(0, sigma, eptm.Nv)
    for u, (lo, hi) in (eptm.settings.get("boundaries") or {}).items():
        eptm.vert_df[u] += 0.37 * (hi - lo)
    for u in eptm.settings.get("walls") or {}:
        on_wall = eptm.vert_df[f"wall_{u}"].to_numpy() != 0
        eptm.vert_df.loc[on_wall, u] += 0.01


def _periodic_case(kind):
    from tyssue import Epithelium, Monolayer, Sheet, config
    from tyssue.generation import from_periodic_voronoi
    from vivarium_tyssue.maps import GEOMETRY_MAP

    rng = np.random.default_rng(0)
    if kind.startswith("sheet"):
        eptm = Sheet.planar_sheet_3d("s", 8, 8, 1, 1, periodic=kind.split("-")[1])
        eptm.update_specs(config.geometry.flat_sheet(), reset=False)
        geom = GEOMETRY_MAP["SheetGeometry"]
    elif kind == "monolayer-x":
        sheet = Sheet.planar_sheet_3d("s", 8, 8, 1, 1, periodic="x")
        eptm = Monolayer.from_flat_sheet("m", sheet, config.geometry.bulk_spec())
        geom = GEOMETRY_MAP["MonolayerGeometry"]
    else:  # bulk, periodic in x and y, walls in z
        points = rng.uniform(0, 4, (40, 3))
        datasets, specs = from_periodic_voronoi(
            points, {"x": [0, 4], "y": [0, 4], "z": [0, 4]}, periodic="xy"
        )
        eptm = Epithelium("b", datasets, specs)
        geom = GEOMETRY_MAP["RNRGeometry"]
    geom.update_all(eptm)
    _scramble(eptm, rng, 0.01 if kind == "bulk-xy" else 0.05)
    return eptm, geom


PERIODIC_CASES = ["sheet-x", "sheet-y", "sheet-xy", "monolayer-x", "bulk-xy"]


@pytest.mark.parametrize("kind", PERIODIC_CASES)
def test_periodic_rust_geometry_matches_update_all(kind):
    """The rust geometry update of a periodic / walled mesh == tyssue's
    update_all: wrapped and snapped vertices, every unwrapped edge column, face
    and cell centroids, areas, volumes and the at_<u>_boundary flags."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    _periodic_tyssue()
    from vivarium_tyssue.processes.utils import (
        rust_bulk_geometry_update,
        rust_geometry_update,
    )

    eptm, geom = _periodic_case(kind)
    ref, got = eptm.copy(deep_copy=True), eptm.copy(deep_copy=True)
    geom.update_all(ref)
    bulk = "cell" in eptm.datasets
    if bulk:
        rust_bulk_geometry_update(got, *_positional_topology(got, cell=True))
    else:
        rust_geometry_update(got, geom, *_positional_topology(got), full=True)

    c = list(eptm.coords)
    flags = [f"at_{u}_boundary" for u in eptm.settings.get("boundaries", {})]
    prefixes = "stdufrc" if bulk else "stdufr"
    columns = {
        "vert": c,
        "edge": [p + x for p in prefixes for x in c]
        + list(eptm.ncoords) + ["length", "sub_area", "sub_vol"] + flags,
        "face": c + ["area", "perimeter"] + flags,
    }
    if bulk:
        columns["cell"] = c + ["area", "vol"] + flags
    assert flags and all(ref.edge_df[f].any() for f in flags), "nothing crosses the box"
    for frame, cols in columns.items():
        for col in cols:
            if col not in ref.datasets[frame].columns:
                continue
            a = ref.datasets[frame][col].to_numpy(dtype=float)
            b = got.datasets[frame][col].to_numpy(dtype=float)
            assert np.allclose(a, b, atol=1e-12, rtol=0.0), (
                f"{kind} {frame}.{col}: max|Δ|={np.max(np.abs(a - b)):.3e}"
            )


@pytest.mark.parametrize("periodic", ["x", "xy"])
def test_periodic_rust_gradients_match_compute_gradient(periodic):
    """Fused and compositional rust gradients == compute_gradient on a periodic
    sheet, and the wall-normal gradient of wall vertices is zero."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    _periodic_tyssue()
    from tyssue.dynamics import effectors, model_factory
    from vivarium_tyssue.processes.kernels import rust_model_gradient
    from vivarium_tyssue.processes.utils import rust_sheet_gradient

    eptm, geom = _periodic_case(f"sheet-{periodic}")
    effs = [effectors.LineTension, effectors.FaceAreaElasticity, effectors.PerimeterElasticity]
    model = model_factory(effs)
    eptm.update_specs(model.specs, reset=True)
    eptm.edge_df["line_tension"] = np.random.default_rng(1).uniform(0.5, 1.5, eptm.Ne)
    eptm.face_df["prefered_area"] = 0.8
    geom.update_all(eptm)

    ref = np.asarray(model.compute_gradient(eptm), dtype=np.float64)
    for name, got in (
        ("fused", rust_sheet_gradient(eptm, False)),
        ("compositional", rust_model_gradient(eptm, effs, "model_factory")),
    ):
        assert np.allclose(got, ref, atol=1e-12, rtol=0.0), (
            f"{name}: max|Δ|={np.max(np.abs(got - ref)):.3e}"
        )
        for u in eptm.settings.get("walls") or {}:
            on_wall = eptm.vert_df[f"wall_{u}"].to_numpy() != 0
            assert on_wall.any()
            assert np.all(got[on_wall, eptm.coords.index(u)] == 0.0)


def _periodic_solver(tmp_path, backend, substeps=1, effectors=None):
    import tyssue
    from tyssue.io.hdf5 import save_datasets
    from vivarium_tyssue.core import build_core
    from vivarium_tyssue.processes.eulersolver import EulerSolver

    path = tmp_path / "periodic_strip.hf5"
    sheet = tyssue.Sheet.planar_sheet_3d("s", 8, 8, 1, 1, periodic="x", noise=0.2)
    if not path.exists():
        save_datasets(str(path), sheet)
    box = {k: sheet.settings[k] for k in ("boundaries", "walls")}
    cfg = {
        "name": "periodic strip",
        "eptm": str(path),
        "tissue_type": "Sheet",
        "geom": "SheetGeometry",
        "effectors": effectors
        or ["LineTension", "FaceAreaElasticity", "PerimeterElasticity"],
        "ref_effector": "FaceAreaElasticity",
        "factory": "model_factory",
        "parameters": {
            "face_df": {"area_elasticity": 1.0, "prefered_area": 0.6,
                        "perimeter_elasticity": 0.1, "prefered_perimeter": 3.4,
                        "contractility": 0.05},
            "edge_df": {"line_tension": 0.12},
            "vert_df": {"viscosity": 1.0},
        },
        "settings": {**box, "geometry": "flat"},
        "backend": backend,
        "substeps": substeps,
        "record_history": False,
    }
    return EulerSolver(cfg, core=build_core())


def _advance(proc, steps, dt):
    import contextlib, io

    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(steps):
            proc.update({"behaviors": [], "global_time": i * dt}, dt)
    return proc.eptm


def test_periodic_backend_equivalence(tmp_path):
    """End-to-end on an x-periodic strip with walls in y: the fused, native
    sub-step and compositional rust paths trace the python trajectory, keep the
    vertices wrapped in the box and the wall vertices on their walls."""
    pytest.importorskip("tyssue_kernels", reason="Rust kernels not built")
    pytest.importorskip("tables", reason="HDF5 mesh loading needs pytables")
    _periodic_tyssue()
    contractile = ["LineTension", "FaceAreaElasticity", "FaceContractility"]

    start = _periodic_solver(tmp_path, "python").eptm.vert_df[["x", "y", "z"]].to_numpy()
    py = _advance(_periodic_solver(tmp_path, "python"), 20, 0.05)
    fused = _periodic_solver(tmp_path, "rust")
    native = _periodic_solver(tmp_path, "rust", substeps=20)
    compositional = _periodic_solver(tmp_path, "rust", effectors=contractile)
    assert fused._rust_gradient and fused._rust_geometry
    assert native._native_substeps and compositional._rust_model
    py_contractile = _advance(_periodic_solver(tmp_path, "python", effectors=contractile), 20, 0.05)

    c = ["x", "y", "z"]
    assert np.abs(py.vert_df[c].to_numpy() - start).max() > 0.05, "the tissue did not move"
    for name, got, ref in (
        ("fused", _advance(fused, 20, 0.05), py),
        ("native substeps", _advance(native, 1, 1.0), py),
        ("compositional", _advance(compositional, 20, 0.05), py_contractile),
    ):
        for frame, cols in (("vert_df", c), ("face_df", ["area"]), ("edge_df", ["length"])):
            a = getattr(ref, frame)[cols].to_numpy()
            b = getattr(got, frame)[cols].to_numpy()
            assert np.allclose(a, b, atol=1e-10, rtol=0.0), (
                f"{name} {frame} diverged: max|Δ|={np.max(np.abs(a - b)):.3e}"
            )
        lo, hi = got.settings["boundaries"]["x"]
        assert ((got.vert_df["x"] >= lo) & (got.vert_df["x"] < hi)).all(), name
        ylo, yhi = got.settings["walls"]["y"]
        flag = got.vert_df["wall_y"].to_numpy()
        assert np.all(got.vert_df["y"].to_numpy()[flag < 0] == ylo), name
        assert np.all(got.vert_df["y"].to_numpy()[flag > 0] == yhi), name


def test_rust_geometry_skips_geometries_it_does_not_reproduce():
    """The bulk kernel computes RNRGeometry's length-weighted face centroid and no
    lumen volume: BulkGeometry (vertex-mean centroid) and ClosedMonolayerGeometry
    (lumen_vol) must stay on the python geometry."""
    import sys

    sys.path.insert(0, str(ROOT))
    from vivarium_tyssue.processes.utils import geometry_supported, rust_kernels_available

    if not rust_kernels_available():
        pytest.skip("Rust kernels not built")
    assert geometry_supported("MonolayerGeometry", 3)
    assert geometry_supported("RNRGeometry", 3)
    assert not geometry_supported("BulkGeometry", 3)
    assert not geometry_supported("ClosedMonolayerGeometry", 3)
