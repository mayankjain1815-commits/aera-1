# Cloud GPU runbook (NGC / AWS)

Goal: one Linux + NVIDIA GPU machine that runs the Aerial RAN container and the
AODT worker stack, while this Mac runs the AODT client against it.

> Cost warning: data-center GPUs bill by the hour. Stop the instance when idle.

## Option A — NGC compute instance (simplest for Aerial)
1. Sign in to https://console.ngc.nvidia.com with the **program org selected**.
2. Create a GPU instance from an **Ubuntu 24.04 + CUDA** image, A100/H100/L40S class,
   ≥ 100 GB disk (RAN + AODT images are large).
3. Add your SSH key at creation. Note the public IP.
4. On the instance: follow `docs/gpu-host.md` sections 2–5, then
   `docker login nvcr.io` with your NGC API key.
5. Open inbound TCP for the AODT gRPC port and the viewer only from your IP.

## Option B — AWS
Recommended shapes:
- `p5` / `p4d` — H100/A100, best for RAN + digital twin
- `g5` — A10G, fine for Aerial **Framework** development and light AODT
- AMI: "Deep Learning Base OSS Nvidia Driver GPU" (Ubuntu 24.04)
- EBS: gp3, ≥ 200 GB; keep the root volume so images survive stop/start

AODT has an AWS-aware compose path:
```bash
cd aerial-omniverse-digital-twin
git lfs pull
./deploy/build.sh          # builds images
./deploy/up.sh             # auto-detects AWS, uses real S3 + instance profile
./deploy/ps.sh
```
Security group: allow SSH (22) from your IP only; the AODT client needs the sim
worker's gRPC port; the viewer needs its HTTP port. Do not expose them publicly.

## First-boot checklist (either option)
```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
sudo apt-get update && sudo apt-get install -y git git-lfs
git clone https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git
cd aerial-cuda-accelerated-ran && git lfs pull
```

## From this Mac
```bash
cd ~/nvidia-6g && source .venv/bin/activate
# set the worker endpoint per https://docs.nvidia.com/aerial/aodt/verify-installation
python -c "import aodt_client; print(aodt_client.DigitalTwinClient)"
```

## Cost hygiene
- Stop (not just disconnect) the instance when you're not running a test.
- Prefer one GPU for Framework/AODT-client work; scale to multi-GPU only for RAN
  cell tests or multi-cell digital twins.
- Snapshot the disk after images build so you can rebuild cheaply.
