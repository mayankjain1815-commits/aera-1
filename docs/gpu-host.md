# GPU host setup (Ubuntu + NVIDIA) — for RAN, AODT worker, TensorRT

You need this on a **Linux x86_64 (or aarch64) machine with an NVIDIA data-center
GPU**. The Mac in this workspace can build prototypes and run the AODT *client*,
but not CUDA. Options, cheapest first:

1. A lab/server box with an A100 / H100 / L40S and at least one Mellanox NIC.
2. A cloud GPU instance from NGC (see https://catalog.ngc.nvidia.com) — easiest,
   spin up `Ubuntu 24.04 + CUDA` image, install Docker, go.
3. AWS `g5`/`p4d`/`p5` with the AODT `compose.aws.yml` path.

> Aerial Framework **development** only needs any GPU with compute capability ≥ 8
> (e.g. RTX 40-series). Aerial **RAN** and real-time testing need a data-center
> GPU plus a fronthaul NIC.

---

## 1. Base OS + driver + CUDA

Target: **Ubuntu 24.04 LTS**. Verify the GPU is visible before anything else.

```bash
sudo apt-get update && sudo apt-get install -y build-essential dkms linux-headers-$(uname -r)
nvidia-smi                      # if this works you already have a driver
```

Install the driver that matches the CUDA version your container targets. The RAN
container docs reference **CUDA 13.0**, so use the matching production driver
branch and follow NVIDIA's compatibility matrix:
https://docs.nvidia.com/deploy/cuda-compatibility/

```bash
# example: install the CUDA toolkit for the branch you need (see link above)
sudo apt-get install -y cuda-toolkit-13-0
nvcc --version
```

## 2. Docker + NVIDIA Container Toolkit

```bash
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER     # re-login after this

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
```

Verify GPU-in-container:
```bash
docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

## 3. GDRCopy + hugepages (needed by RAN / DOCA paths)

GDRCopy is required for GPU-direct memory access (from the RAN container README):
```bash
wget "https://developer.nvidia.com/w/compute/redist/gdrcopy/CUDA%2013.0/ubuntu24_04/x64/gdrdrv-dkms_2.6-1_amd64.Ubuntu24_04.deb"
sudo dpkg -i gdrdrv-dkms_2.6-1_amd64.Ubuntu24_04.deb
# aarch64: swap x64/amd64 for aarch64/arm64 in the filename
```

1 GB hugepages (persist across reboot):
```bash
echo "vm.nr_hugepages=1024" | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
grep Huge /proc/meminfo
```

Isolated CPU cores improve timing determinism (Aerial Framework runtime schedules
pinned high-priority threads):
```bash
# /etc/default/grub -> add, then update-grub && reboot
GRUB_CMDLINE_LINUX_DEFAULT="... isolcpus=2-15 nohz_full=2-15 rcu_nocbs=2-15"
```

## 4. DOCA (Aerial Framework networking: DPDK, GPUNetIO, GPUDirect RDMA)

Install the **DOCA host packages** for your Ubuntu version from
https://developer.nvidia.com/doca-downloads (choose "Host" + the matching DOCA
version), then verify:
```bash
dpkg -l | grep -i doca
```

## 5. Get the containers

```bash
docker login nvcr.io      # user: $oauthtoken, password: your NGC API key
# tag list:
# https://catalog.ngc.nvidia.com/orgs/nvidia/teams/aerial/containers/aerial-cuda-accelerated-ran
```

Then, inside `repos/aerial-cuda-accelerated-ran` (clone on the GPU host too):
```bash
git lfs pull
./cuPHY-CP/container/run_aerial.sh          # interactive dev container
# inside:
./testBenches/phase4_test_scripts/build_aerial_sdk.sh
```

Or build from the repo's own container recipes:
```bash
cd cuPHY-CP/container
./build_base.sh && ./build_devel.sh
```

## 6. AODT worker stack (digital twin)

```bash
cd repos/aerial-omniverse-digital-twin
git lfs pull
./deploy/build.sh      # builds sim (devel+runtime) + gis images
./deploy/up.sh         # starts sim, gis, ClickHouse, VersityGW, Nessie, Temporal
./deploy/ps.sh         # health check
```

On AWS use `compose.aws.yml` (auto-detected by `up.sh`) and real S3 instead of
Versity/Nessie.

## 7. Point the Mac client at the worker

On this Mac:
```bash
cd ~/nvidia-6g && source .venv/bin/activate
python - <<'PY'
import aodt_client
print(aodt_client.DigitalTwinClient)
PY
```
Then follow https://docs.nvidia.com/aerial/aodt/verify-installation to connect
using the worker's host/IP (REMOTE mode uses gRPC; no CUDA needed locally).

## Verification checklist
- [ ] `nvidia-smi` shows the GPU(s)
- [ ] `nvcc --version` matches the container CUDA
- [ ] `docker run --gpus all ... nvidia-smi` works
- [ ] GDRCopy module loaded (`lsmod | grep gdrdrv`)
- [ ] hugepages allocated
- [ ] `docker login nvcr.io` succeeds
- [ ] `./deploy/ps.sh` shows the AODT stack healthy
