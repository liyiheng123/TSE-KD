# Core source export

Source: `solar_kd_clean` research workspace, prepared on 2026-12-13.

## Included

- Complete `src/solar_kd` package, including third-party LMPNet provenance.
- Training and CAM scripts, configurations, tests and shared experiment Python runners.
- Frozen non-smoke experiment protocols used as inherited configuration inputs.
- Installation metadata, README and Git ignore rules for external assets.

## Export adaptations

- Add OpenCV, Pillow and matplotlib as optional visualization dependencies.
- Resolve project paths from both original research workspace roots into this checkout, including the nested `kd_source_protocol` field.
- Use `SOLAR_KD_PYTHON` or `python` in shell launchers instead of a machine-specific Conda interpreter.
- Explicitly skip four real-checkpoint continuation tests when their archived checkpoints are absent; the assertions still run when the checkpoints are supplied.
- Add a regression test for relocation of the export workspace and KD source protocol.

Model architectures, training objectives and frozen protocol contents are copied unchanged. `SOURCE_MANIFEST.json` records original and exported hashes for source files included in the manifest. The manifest excludes itself, this release note, Git metadata and runtime caches.

## Validation

- Python source parsed successfully; JSON inputs parsed successfully.
- No credential patterns found in the source export scan.
- Existing test suite plus the relocation test: **138 passed, 4 skipped**. The skipped tests require real trained continuation checkpoints, which are external assets.
- Test environment: Python 3.10, PyTorch 2.5.0, CPU, with BLAS/OpenMP threads limited to two.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider
```

This export has not been retrained on a new machine. Checkpoints, HDF5 data, target NPZ archives and generated CAM galleries are not included. The original workspace remains separate from this publication checkout.
