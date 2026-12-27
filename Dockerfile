# HoloSeg (ICRA 2022): headless check of the released Cityscapes weights.
#
# Build:  docker build -t holoseg:demo .
# Run:    docker run --init --rm --network none holoseg:demo
# GPU:    add  --gpus all  (adds the GPU speed and a GPU/CPU comparison)
# Own image (upstream predict.py, blended result written to the current folder):
#   docker run --init --rm --network none --user "$(id -u):$(id -g)" -v "$PWD:/data" holoseg:demo \
#     python docker/predict_headless.py --cpu --image /data/image.png --save_path /data/pred.png
FROM python:3.9-slim-bookworm

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu113 \
      torch==1.11.0+cu113 torchvision==0.12.0+cu113 numpy==1.22.4 einops==0.4.1 \
      ptflops==0.6.9 pyyaml==6.0.1 opencv-python-headless==4.5.5.64 albumentations==1.1.0

WORKDIR /holoseg
COPY . .
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/holoseg
RUN useradd -m -u 1000 demo
USER demo
CMD ["python", "docker/run_demo.py"]
