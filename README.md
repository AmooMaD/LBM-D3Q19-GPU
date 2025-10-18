# D3Q19 LBM (GPU, PyTorch) — Porous Media + Periodic/Walls + VTK Output

A minimal, fully GPU-vectorized **D3Q19 lattice Boltzmann** solver in Python (PyTorch) for steady/internal flows in porous media. It supports **periodic or no-slip walls**, an optional **10% inlet/outlet slab treatment**, **Guo forcing**, and exports **ParaView-readable VTK** files (density + velocity + solid mask). Written for clarity + speed with zero host↔device ping-pong inside the time loop.

## Key Features
- **D3Q19 BGK** collision with **Guo forcing** (body force in x).
- **Periodic or walls**:
  - `periodic_yz=True` → periodic in Y and Z (porous geometry + x-slabs stay fluid).
  - `periodic_yz=False` → **no-slip walls on all 6 faces** *and* the **10% left/right x-slabs become walls**.
- **Porous geometry**:
  - Uses `porespy.generators.blobs` if available; otherwise falls back to a random blob mask.
- **Strict solid handling (multiphase-safe)**:
  - **No collision** and **no macroscopic fields** computed at solids.
  - Bounce-back only. Solids are exported separately as a mask (1=solid, 0=fluid).
- **VTK writer (legacy STRUCTURED_POINTS)**:
  - Saves `density` (scalar), `velocity` (vectors), and `solid` (scalar mask) so you can threshold/clip in ParaView.
- **GPU-friendly streaming** via `torch.roll` per population; single device residency for all arrays.

## What’s Inside (Algorithm)
1. **Geometry** (CPU) → boolean solid mask; then moved to GPU.
2. **Initialization**: uniform `ρ=1`, `u=0`, `fin=feq(ρ,u)`.
3. **Time step**:
   - Compute `ρ,u` **only on fluid cells** (masked macroscopic).
   - Build `feq` + **Guo forcing** source term `S`.
   - **Collide on fluid only** (masked write); solids unchanged.
   - **Stream** all populations with periodic shifts (walls are enforced via bounce-back).
   - **Bounce-back** at solids (post-stream).
   - Optional: write VTK every `save_every` iterations.

This avoids assigning physical density/velocity at walls (critical for multiphase).

## Parameters (edit in the script)
- Domain: `nx, ny, nz = 180, 80, 80`
- Porous gen: `porosity=0.5`, `blobiness=2`
- Periodicity switch: `periodic_yz = True | False`
- X-slabs: `void_frac=0.10` (10% on each side of x)
  - If `periodic_yz=False`, these slabs are **converted to walls**
  - If `periodic_yz=True`, slabs are **kept fluid**
- LBM: `tau=0.8` (→ `omega=1/tau`), `cs2=1/3`, `maxIter=...`
- Forcing: `Fx=1e-6`
- Output: `save_every=200`, files like `lbm3d_0000200.vtk`

## Outputs (ParaView)
Each VTK file contains:
- `SCALARS solid int` — `1`=solid/wall, `0`=fluid
- `SCALARS density float` — **0 in solids**
- `VECTORS velocity float` — **0 in solids**

Open in ParaView → apply **Threshold** on `solid < 0.5` to view fluid fields only.

## Requirements
- Python 3.9+
- **PyTorch** with CUDA (`torch.cuda.is_available()` should be `True`)
- Optional: `porespy` (for nicer porous geometries); otherwise random fallback is used

```bash
pip install torch numpy porespy scikit-image  # porespy optional
```

## How to Run
```bash
python lbm_d3q19_gpu.py
```
Adjust parameters at the top of the file (domain size, `periodic_yz`, `tau`, `Fx`, `save_every`, …).

## Performance Notes
- Keep everything on the GPU (no `.cpu()` in the loop).  
- Use `float32` unless you need double precision.  
- `torch.roll` per direction/population is efficient on CUDA for these grid sizes.  
- For larger domains, consider fewer VTK writes (I/O bound).

## Why solids are zeroed in VTK
Walls/solids are **not fluid**, so exporting “ρ=1” there is misleading (and breaks multiphase couplings). This solver:
- Collides only on fluid
- Computes macros only on fluid
- Exports **0** for ρ,u at solids + a **solid mask** so you can filter them out cleanly

## Roadmap (easy extensions)
- Pressure/velocity inlet-outlet BCs (non-periodic X without relying on solids)
- Wetting/contact angle (phase-field or pseudopotential wall models)
- Binary `.vti` (XML ImageData) writer for smaller files

