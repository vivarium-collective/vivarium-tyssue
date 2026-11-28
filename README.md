# vivarium-tyssue

A **process-bigraph vertex-model engine**: a reusable wrapper around the `tyssue`
epithelial vertex-mechanics simulator. Ships the `vivarium_tyssue` Python package
— its Processes/Steps (EulerSolver, cell divisions/deaths, line-tension and
adhesion behaviours, SBML cell-cycle, …), composites, types, and the Rust kernels.

This repo is the **simulator**, meant to be imported lean by downstream models and
composites. It carries no investigation framework in its default install; the
research workspace — studies and investigations built on this engine — lives in
**[vivarium-tyssue-studies](https://github.com/vivarium-collective/vivarium-tyssue-studies)**.

## Install
```bash
# engine only (lean — what downstream repos get)
pip install "vivarium-tyssue @ git+https://github.com/vivarium-collective/vivarium-tyssue.git@0.1.0"

# with the investigation framework (dashboard, report linter, emitters) — for workspace use
pip install "vivarium-tyssue[workspace] @ git+https://github.com/vivarium-collective/vivarium-tyssue.git@0.1.0"
```

`tyssue` resolves to the pandas-3-compatible fork (`vivarium-collective/vivatyssue`)
via `[tool.uv.sources]` — stock PyPI `tyssue` crashes on real topology ops under
pandas-3/numpy-2.

## Related
- **[vivarium-tyssue-studies](https://github.com/vivarium-collective/vivarium-tyssue-studies)** — the research workspace (studies + investigations) that pins and composes this engine.
