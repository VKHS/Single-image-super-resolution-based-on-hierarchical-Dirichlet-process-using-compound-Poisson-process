# Everything that the published numbers need: Python 3.13, the pinned packages and a C compiler.
#
#     docker build -t hdpcpp .
#     docker run --rm hdpcpp                                                    # recompute and compare, quick level
#     docker run --rm -v "$PWD/reproduced:/repo/reproduced" hdpcpp python reproduce.py --level standard
#     docker run --rm -v "$PWD:/data" hdpcpp python -m dwt_hdpcpp upscale /data/photo.jpg
FROM python:3.13-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
COPY requirements-lock.txt ./
RUN python -m pip install --no-cache-dir -r requirements-lock.txt
COPY . .
ENV PYTHONPATH=/repo/python
CMD ["python", "reproduce.py"]
