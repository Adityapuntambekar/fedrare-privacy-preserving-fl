# FedRare hospital client image.
#
# Runs hospital_node/client_app.py as a standalone Flower client process. The
# WITH-SECRET-KEY CKKS context is mounted read-only into each hospital
# container at runtime (see docker-compose.yml) so every hospital can encrypt
# its own updates and decrypt the aggregated global model. Each hospital's
# own patient data partition is ALSO mounted read-only and never leaves this
# container in plaintext.

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY hospital_node/ /app/hospital_node/
COPY server/crypto_utils.py /app/server/crypto_utils.py
COPY server/__init__.py /app/server/__init__.py

# NOTE: data/partitions/hospital_N and keys/ckks_context_secret.bin are
# mounted read-only at runtime by docker-compose.yml (per-hospital), NOT
# baked into this shared image, so the same image serves every hospital.

ENTRYPOINT ["python", "hospital_node/client_app.py"]
