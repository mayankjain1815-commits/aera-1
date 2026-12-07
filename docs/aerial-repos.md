# The Aerial repos — what they are and how they fit

All five are public under the `NVIDIA` GitHub org (no special org membership
needed to clone). They live in `repos/` at pinned shallow clones.

| Repo | Version | Role |
|------|---------|------|
| `aerial-cuda-accelerated-ran` | SDK `26-2-cubb` | The gNB L1/L2 SDK |
| `aerial-framework` | `0.1.0` | Python→GPU real-time pipeline toolchain + runtime |
| `aerial-omniverse-digital-twin` | — | AODT: client + worker + viewer |
| `aerial-isac-sdk` | `v1.1.0` | Integrated sensing & communication SDK |
| `aerial-sample-apps` | — | Reference gNB apps, dApps, O-RAN samples |

## aerial-cuda-accelerated-ran
- `cuPHY/` — CUDA physical layer (LDPC, Polar, MIMO, channel est.)
- `cuMAC/` — GPU scheduler acceleration
- `pyaerial/` — Python bindings for AI/ML (TensorFlow, Sionna)
- `5GModel/` — MATLAB 3GPP waveform + test-vector generation
- `cuPHY-CP/container/` — container recipes + `run_aerial.sh`
- `testBenches/` — build (`phase4_test_scripts/build_aerial_sdk.sh`) + perf
- Docs: https://docs.nvidia.com/aerial/index.html

## aerial-framework
- Developer tools: JAX→TensorRT, Python/JAX/PyTorch/C++ → GPU pipelines
- Runtime: CUDA graphs, pinned high-priority threads, DOCA GPUNetIO / GPUDirect RDMA
- Example AI-native PUSCH pipeline; Jupyter tutorials in a container
- `container/` — `Dockerfile`, `compose.yaml`, `setup_container.sh`
- Docs: https://docs.nvidia.com/aerial/framework/latest/index.html

## aerial-omniverse-digital-twin (AODT)
- `client/` — C++ and Python libraries over gRPC; **macOS supported** (REMOTE, CPU only)
- `deploy/` — Docker Compose worker stack (`build.sh`, `up.sh`, `down.sh`, `ps.sh`)
- `sim/` — ray-tracing EM solver worker
- `gis/` — geospatial worker
- `viewer/` — 3D web viewer
- `resource/` — Tokyo demo map + assets (Git LFS)

## aerial-isac-sdk
- `src/`, `dapps/`, `examples/`, `docs/` — sensing + communication use cases

## aerial-sample-apps
- `asim-ran` / `asim-mc` — simulated gNB apps
- `dapps/` — E3 distributed apps
- `ocudu-aerial` — O-RAN DU integration sample

## Notes
- Aerial repos are **not accepting external contributions**; don't plan on PRs.
- Apache-2.0 (check `ATTRIBUTION.*` for third-party components).
- Always run `git lfs pull` after cloning/pulling — several repos ship binaries
  and images via LFS.
