# Setup

The project runs in Docker on both machines.

**Not yet tested:** these steps come from reading the configuration files. When the documentation
was written, the laptop had no Docker. Correct this page after the first run.

| Machine | Role | Extra requirement |
|---|---|---|
| Laptop: Windows 11, 13 GB RAM, no NVIDIA GPU | Code, unit tests, tiny smoke runs | None |
| Training PC: NVIDIA GPU, probably RTX 4070 | Data ingestion, real training | Current NVIDIA driver |

## 1. Install Docker (once per machine)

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

Fill in `.env`. You need a free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html).

## 3. Build and load data

```powershell
docker compose build
```

```powershell
docker compose up -d db pgadmin
```

```powershell
docker compose run --rm data_ingest
```

pgAdmin runs at <http://localhost:8080>. Connect it to host `db`, port `5432`.

The image includes PyTorch and is several GB in size.

## 4. Run

| Purpose | Command |
|---|---|
| Tests | `docker compose run --rm training pytest -q` |
| Single-asset training | `docker compose run --rm training python scripts/single_asset_trading_model.py` |
| Multi-asset training | `docker compose run --rm training python scripts/multi_asset_trading_model.py` |
| Stop, keep the data | `docker compose down` |

`docker compose down -v` also **deletes the database**.

### Debugging

`docker compose up training` waits for a debugger on port 5678. In VS Code, start
"Attach to Docker Python".

## Pitfalls

- **Rebuild after every change** to the code or `.env`. Both are copied into the image.
- `.env` inside the image means the image contains your secrets. Never push it to a registry.
- `FRED_API_KEY` reaches the container only through that copied file, not through
  `docker-compose.yml`.
- Keep `POSTGRES_PORT=5432`. The same value is used inside the Docker network.
- Trained models are written inside the container and are lost with `--rm`.

## GPU on the training PC

`docker-compose.yml` does not pass the GPU to the container yet, so training would run on the CPU
without an error. The `training` service needs this addition (milestone 0), based on the
[Docker documentation](https://docs.docker.com/compose/how-tos/gpu-support/):

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

It belongs in a separate override file, because the laptop has no NVIDIA GPU. To check it:

```powershell
docker compose run --rm training python -c "import torch; print(torch.cuda.is_available())"
```

The networks in this project are small, so the GPU may not be faster than the CPU. Measure both.
