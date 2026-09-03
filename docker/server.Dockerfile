# FedRare FL server image.
#
# Runs server/server_app.py as a standalone Flower server process, using the
# HomomorphicFedAvg strategy. Only the PUBLIC CKKS context (no secret key) is
# copied into this image -- the server structurally cannot decrypt anything.

FROM python:3.11-slim

WORKDIR /app

# System deps needed to build tenseal's native extension.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (better layer caching).
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy only what the server needs.
COPY server/ /app/server/
COPY hospital_node/model.py /app/hospital_node/model.py
COPY hospital_node/__init__.py /app/hospital_node/__init__.py

# NOTE: the PUBLIC CKKS context (keys/ckks_context_public.bin) is mounted as
# a read-only volume at runtime by docker-compose.yml, rather than baked into
# the image, so it can be regenerated/rotated without rebuilding the image.

EXPOSE 8080

ENTRYPOINT ["python", "server/server_app.py"]
CMD ["--rounds", "10", "--server-address", "0.0.0.0:8080", "--min-clients", "4"]
