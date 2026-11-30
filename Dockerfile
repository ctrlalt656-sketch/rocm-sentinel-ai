FROM rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_2.3.0

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .

EXPOSE 8000

ENV HSA_OVERRIDE_GFX_VERSION=10.3.0
ENV PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:512

CMD ["rocm-sentinel", "serve", "--host", "0.0.0.0", "--port", "8000"]
