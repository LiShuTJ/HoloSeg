---
venue: ICRA
year: 2022
repo: LiShuTJ__HoloSeg
url: https://github.com/LiShuTJ/HoloSeg
commit: 8aec8dc
paper: "HoloSeg: An Efficient Holographic Segmentation Network for Real-time Scene Parsing"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/predict_headless.py
base_image: python:3.9-slim-bookworm
gpu_required: optional
data: "bundled: trained Cityscapes weights (67 MB), 3 sample images, 2 result figures; Cityscapes itself needs an account and was not used"
demo: loads the released weights, runs upstream predict.py on the 3 images, compares with the authors' 2 figures, counts parameters and MACs, measures speed
run_command: docker build -t osrr/lishutj__holoseg:demo . && docker run --init --rm --network none --gpus all osrr/lishutj__holoseg:demo
result: partial
result_detail: "Released weights reproduce the authors' two result figures exactly (0 of 524288 pixels differ in each); 16.62 M parameters, 17.36 GMac at 512x1024; the paper's 76.24 % mIoU was not measured (Cityscapes needs an account) and its 231 FPS not compared (29.6 FPS on a Quadro P3000). [demo] RESULT: FAIL on one of four checks: the weight file holds one extra tensor, the class weights of the training loss"
fixes: "window calls of predict.py replaced by a wrapper; --cpu needed because the GPU path of predict.py crashes; package versions pinned (upstream pins none)"
image_size: 4.1 GB
build_minutes: 5
work_minutes: 13
date: "2026-12-26"
---

## Summary

HoloSeg is a real-time segmentation network. The repository holds the network, a prediction script, trained Cityscapes
weights, three sample images and two result figures. With the released weights we obtain the authors' two figures
**pixel for pixel**. The accuracy claim (76.24 % mIoU) was **not tested**: the Cityscapes labels need an account, and we
did not register or use mirrors. The speed claim (231 FPS) was not compared, because the GPU differs.

## Repository

- `libs/model/icra.py` (network), `predict.py`, `config/holoseg_cityscapes.yaml` (19 classes, 512x1024),
  `weights/holoseg_cityscapes.pth`, `images/`, `figures/`.
- The README lists the training code and the TensorRT version as not done. There is no evaluation script.

## Steps

1. **Paper.** It is closed access (OpenAlex) and we found no arXiv version. We read only the abstract: "76.24% mIoU at 231
   FPS" on Cityscapes. The abstract does not give the split, input size, GPU, parameters or MACs. One open paper that
   cites it (PMC12431489) sits behind a browser check, so we did not read it.
2. **Criterion**, written before the first run. PASS needs all four: C1 the key set and shapes of the weight file equal those
   of the network; C2 upstream `predict.py` runs on the three images; C3 our labels equal those decoded from each
   authors' figure on at least 99 % of the pixels; C4 `DToS(SToD(x)) == x` exactly (the "lossless" sample pair).
   Parameters, MACs and speed are only reported. Without mIoU the label is at most `partial`.
3. **Build.** Python 3.9 (the repository tracks `cpython-39` files) with PyTorch 1.11 cu113. It worked the first time.
4. **`predict.py` problems.** It opens a window, so `docker/predict_headless.py` replaces the three window calls and runs
   the unchanged script. Without `--cpu` it stops at line 97: `AttributeError: 'numpy.ndarray' object has no attribute
   'cuda'`. The README option `--image_path` is really `--image`, and `requirement.txt` is `requirements.txt`.
5. **Figures.** They are 50/50 blends of image and palette colour, so `2 * figure - image` gives the labels back.
   `figures/example0.png` shows `images/example2.png` and `figures/example1.png` shows `images/example0.png`.
   `images/example1.png` has no figure.
6. After the first run we added one explanatory line for C1 and a longer GPU warm-up. The checks did not change.

## Result

| Quantity | Paper (abstract) | Ours |
| --- | --- | --- |
| Cityscapes mIoU | 76.24 % | not measured (account needed) |
| Speed | 231 FPS (setting not stated in the abstract) | 29.6 FPS at 512x1024, 15.5 FPS at 1024x2048; Quadro P3000, PyTorch float32, batch 1 |
| Parameters | not in the abstract | 16.62 M |
| Multiply-accumulates, 512x1024 | not in the abstract | 17.36 GMac (ptflops), 17.29 GMac (own count, convolutions only) |
| Multiply-accumulates, 1024x2048 | not in the abstract | 69.43 GMac (ptflops), 69.15 GMac (own count) |

| Check | Outcome |
| --- | --- |
| C1 identical key sets | **FAIL**: all 217 network tensors are present with the right shape, but the file has one more, `loss.criterion.weight` (19 class weights of the training loss) |
| C2 `predict.py` on 3 images | ok (CPU) |
| C3 authors' figures | ok: 0 of 524288 pixels differ in each figure, and the blended images are identical |
| C4 lossless pair | ok |

```
[C1] 218 tensors in the file, 217 in the network; missing [], unexpected ['loss.criterion.weight'], wrong shape []
[C3]   against our prediction of image 2: label agreement 100.0000% (0 of 524288 pixels differ), mIoU to the figure 1.0000; blend files: mean |diff| 0.000, max 0
[C3]   against our prediction of image 0: label agreement 100.0000% (0 of 524288 pixels differ), mIoU to the figure 1.0000; blend files: mean |diff| 0.000, max 0
[demo] C1=FAIL C2=ok C3=ok C4=ok
[demo] RESULT: FAIL
```

The C1 failure comes from our strict criterion, not from a fault in the weights: upstream `load_weights()` drops the
extra tensor and the network is complete. We kept the criterion as written. GPU and CPU labels are equal on all three images.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/LiShuTJ__HoloSeg.git
cd LiShuTJ__HoloSeg
docker build -t osrr/lishutj__holoseg:demo .
docker run --init --rm --network none osrr/lishutj__holoseg:demo              # CPU
docker run --init --rm --network none --gpus all osrr/lishutj__holoseg:demo   # with GPU speed
```

In that branch the command ends with exit code 1 because of C1. The demo of this pull request prints the same four criteria,
but its exit code follows C2 to C4 and the completeness of the network (`-e STRICT=1` includes C1).

## Limitations / notes

- Equal figures show that the released weights and code are those behind the figures. They say nothing about the mIoU.
- Speed was measured on a shared machine (load about 4.6 on 8 threads, container limited to 2 CPUs), without TensorRT. Four times the
  pixels took only twice the time; is the small size limited by the CPU? Not confirmed.
- The multi-scale layers of the four DPL blocks hold 1.475 M weights, against 5.898 M for plain 3x3 layers of the same
  width. This follows from the four groups; it is a count, not a test of accuracy.
- Training was not run and has no released code. The ablations and comparisons of the paper were not checked.

## Reviewer note (2026-12-26)

The unchanged `predict.py` was run again with separate code; its output images equal `figures/example0.png` and `figures/example1.png` in every pixel. The crash without `--cpu` is confirmed in the source.

## Test of this branch

27 December 2026, on a second computer (RTX 3090 shared with other work, 2 CPU cores, 24 GB memory limit), upstream commit
8aec8dc, image built again from the start.

- **CPU, original demo**: all numbers equal those above. 0 of 524288 pixels differ in each of the two figures; C1 not met,
  C2 to C4 met.
- **Demo of this branch**: same checks and limits. Only the last lines and the exit code changed: each criterion is printed,
  `PASS` stands for C2 to C4 and a complete network, and a separate line says that the four criteria as first written are not
  all met. `-e STRICT=1` gives the old exit code.
- **Own image**: the command in the head of the `Dockerfile`, with `images/example0.png` as input, writes a file that is
  byte for byte equal to `figures/example1.png`.
- **Current package versions** (`requirements.txt` without pins, headless OpenCV, CPU version of PyTorch): Python 3.12, PyTorch
  2.16.0, NumPy 2.5.5, OpenCV 5.1.0, albumentations 2.0.8. `predict.py` on `images/example2.png` gives 0 pixels of
  difference to `figures/example0.png`. The missing pins are no problem today.
- **`predict.py` without `--cpu`** stops at line 97 as described. With only `img = img.cuda()` there, it stops at line 107
  (`can't convert cuda:0 device type tensor to numpy`). With `.cpu().numpy()` in line 107 as well, it runs on the RTX 3090. The
  results differ from the CPU in 22, 27 and 31 of 524288 pixels for the three images, so they equal the figures except for 22
  and 31 pixels. With `--cpu` the changed script gives the same output as before. The changes were made in a temporary copy.
- **README names**: `--image_path` gives `unrecognized arguments`, and `pip install -r requirement.txt` finds no file.
- **Not repeated**: the GPU part of the demo (speed). The GPU was busy with other work, so the only speed is that of the
  Quadro P3000 above.
