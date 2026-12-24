FROM python:3.11-slim
WORKDIR /app

# PyTorch comes from its own index: small CPU build by default, CUDA build on the
# training PC (see docker-compose.gpu.yml). Keep the version in sync with stable_baselines3.
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "scripts/single_asset_trading_model.py"]
