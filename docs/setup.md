# Setup

The project runs in Docker on both machines.

Tested on the laptop on 2026-12-24: build, unit tests, database, price download and a very short
training run. Tested on the training PC on 2026-12-30: CPU and GPU build, GPU access and unit tests.
Not tested yet: the FRED download (needs an API key) and a full training run.

| Machine | Role | Extra requirement |
|---|---|---|
| Laptop: Windows 11, 13 GB RAM, no NVIDIA GPU | Code, unit tests, tiny smoke runs | None |
| Training PC: Linux, 30 GB RAM, RTX 4070 SUPER (12 GB) | Data ingestion, real training | NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |

## 1. Install Docker (once per machine)

The steps below are for Windows. On Linux, install Docker Engine with the Compose plugin. All
`docker compose` commands in this guide are the same on both systems.

1. In PowerShell **as administrator**, then restart Windows:

   ```powershell
   wsl --install --no-distribution
   ```

2. Install Docker Desktop, or use the
   [installer](https://docs.docker.com/desktop/setup/install/windows-install/). Keep the WSL 2
   backend selected:

   ```powershell
   winget install --id Docker.DockerDesktop -e
   ```

3. Start Docker Desktop once and wait until it is running. Then check it in a new terminal:

   ```powershell
   docker compose version
   ```

On the laptop, limit Docker's memory by creating `%UserProfile%\.wslconfig`, then run
`wsl --shutdown`:

```ini
[wsl2]
memory=6GB
```

## 2. Configure the project

```powershell
git clone https://github.com/NicoGutzi/LongTermInvestingModel.git
```

```powershell
cd LongTermInvestingModel
```

```powershell
Copy-Item .env.example .env
```

On Linux, use `cp .env.example .env` instead.

Fill in `.env`. You need a free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html).
On the training PC, also activate the two `COMPOSE_…` lines at the end of `.env`.

## 3. Build and test

```powershell
docker compose build tests
```

```powershell
docker compose run --rm tests
```

This needs neither `.env` nor a database. All services share the image, so one build is enough.

## 4. Load data

```powershell
docker compose up -d
```

```powershell
docker compose run --rm data_ingest
```

`up -d` starts PostgreSQL and pgAdmin only. pgAdmin runs at <http://localhost:8080>; connect it to
host `db`, port `5432`. Both are reachable from this computer only.

## 5. Run

| Purpose | Command |
|---|---|
| Unit tests | `docker compose run --rm tests` |
| Check the database contents | `docker compose run --rm data_checks` |
| Single-asset training | `docker compose run --rm training` |
| Multi-asset training | `docker compose run --rm training python scripts/multi_asset_trading_model.py` |
| Stop, keep the data | `docker compose down` |

`docker compose down -v` also **deletes the database**.

### Debugging

```powershell
docker compose run --rm --service-ports training_debug
```

It waits for a debugger on port 5678. In VS Code, start "Attach to Docker Python".

## When to rebuild

| Change | What to do |
|---|---|
| Python code or config | Nothing. The project folder is mounted into the container. |
| `.env` | Nothing for `run`. For the database services: `docker compose up -d`. |
| `requirements.txt` or `docker/Dockerfile` | `docker compose build tests` |

PostgreSQL reads its user and password only when the database is first created. Changing them in
`.env` later has no effect on an existing database.

## Dependencies

`requirements.in` lists the packages the project uses directly. `requirements.txt` is generated from
it and fixes every version, so that both machines run the same code. PyTorch is installed separately
in `docker/Dockerfile`, because the laptop uses the small CPU build and the training PC the CUDA
build of the same version.

To update, change `requirements.in`, then regenerate the file and run the tests:

```powershell
docker run --rm -v "${PWD}:/app" -w /app python:3.11-slim bash docker/lock-requirements.sh
```

## GPU on the training PC

`docker-compose.gpu.yml` selects the CUDA build of PyTorch and passes the GPU to the container. It is
activated by the two `COMPOSE_…` lines in `.env`, after which all commands stay the same. Check it
with:

```powershell
docker compose run --rm training python -c "import torch; print(torch.cuda.is_available())"
```

This must print `True`. Otherwise training runs on the CPU, and Stable-Baselines3 only mentions it in
its first log line (`Using cpu device`).

The networks in this project are small, so the GPU may not be faster than the CPU. Stable-Baselines3
itself warns that PPO without image input usually runs better on the CPU. Measure both.
