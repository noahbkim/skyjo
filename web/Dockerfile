FROM python:3.12-slim-bookworm AS native
RUN apt-get update && apt-get install -y --no-install-recommends g++ libopenblas-pthread-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pybind11==2.13.6 numpy==2.1.3
WORKDIR /build
COPY native_backend/poc/ native_backend/poc/
RUN c++ -std=c++17 -O3 -ffp-contract=off -fPIC -fvisibility=hidden -shared \
    $(python -m pybind11 --includes) -I"$(python -c 'import numpy; print(numpy.get_include())')" \
    -DSKYJO_SOURCE_DIGEST=\"$(python -c 'from native_backend.poc.build_info import source_digest; print(source_digest())')\" \
    native_backend/poc/native.cpp -lopenblas -o /tmp/_native.so

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONPATH=/app/web:/app/src:/app PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libopenblas0-pthread && rm -rf /var/lib/apt/lists/*
COPY web/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && useradd --no-create-home --uid 14567 skyjo && install -d -o skyjo /data
WORKDIR /app
COPY native_backend/poc/ native_backend/poc/
COPY --from=native /tmp/_native.so native_backend/poc/_native.so
COPY src/skyjo/ src/skyjo/
COPY web/skyjo_web/ web/skyjo_web/
COPY web/model/cp13.npz web/model/cp13.npz
USER 14567
EXPOSE 8080
CMD ["python","-m","skyjo_web.server"]
