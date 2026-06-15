# Dockerfile for building the NLP image.

# The base image, an example deep learning VM.
# For a full list, see https://us-docker.pkg.dev/deeplearning-platform-release/gcr.io/
# For info, see https://cloud.google.com/deep-learning-vm/docs/images#supported-frameworks
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

# Configures settings for the image.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_ROOT_USER_ACTION=ignore
# torch 2.10 image ships a Debian system Python (PEP 668 externally-managed);
# we own the whole container, so allow pip to install into it.
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV HF_HOME=/workspace/.cache/huggingface
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Run the server in offline mode at runtime — set here so it's part of the
# image env (CMD switches to exec form below so a shell-form `VAR=val cmd`
# wouldn't work anyway).
ENV HF_HUB_OFFLINE=1
WORKDIR /workspace

# Installs your dependencies.
RUN pip install -U pip
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# First, ONLY copy the download script.
# This ensures that editing other python files won't invalidate the massive model download cache!
COPY scripts/download_models.py .

# Pre-download all AI models so they're available offline during evaluation.
# NOTE: HF_HUB_OFFLINE is overridden to 0 here so the build can hit the Hub.
RUN HF_HUB_OFFLINE=0 python download_models.py

# NOW copy the rest of your changing source files
COPY src .

# Removes the download script so it doesn't cause import issues.
RUN rm download_models.py

# Copies pre-processed data (FAISS index, chunk metadata)
COPY data data/

# Start the server. Exec form so SIGTERM reaches uvicorn directly and the
# container shuts down cleanly instead of being SIGKILL'd after a grace period.
CMD ["uvicorn", "nlp_server:app", "--port", "5004", "--host", "0.0.0.0"]
