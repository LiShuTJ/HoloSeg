"""Check the released HoloSeg weights against what the authors published.

C1 identical key sets, C2 upstream predict.py, C3 agreement with the authors' figures,
C4 lossless sampling pair. Also reports parameters, MACs and speed.
The mIoU of the paper is not measured: Cityscapes needs an account.
C1 is stricter than upstream: the weight file has one tensor of the training loss that
upstream load_weights() drops. The exit code is 0 if C2-C4 hold and the network is
complete; with STRICT=1 it needs C1 as well.
"""
import os
import subprocess
import sys
import tempfile
import time

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from ptflops import get_model_complexity_info

from libs.model.icra import DPL, DToS, HoloSeg, SToD

WEIGHTS = "weights/holoseg_cityscapes.pth"
SIZE = (512, 1024)  # TEST.IMAGE_SIZE of config/holoseg_cityscapes.yaml
MIN_AGREEMENT = 0.99
PALETTE = np.array([  # RGB, copied from predict.py
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100),
    (0, 80, 100), (0, 0, 230), (119, 11, 32)], dtype=np.float32)
NAMES = ("road sidewalk building wall fence pole light sign vegetation terrain sky person "
         "rider car truck bus train motorcycle bicycle").split()


def count_macs(model, size):
    """Own count: multiply-accumulates of the convolutions only."""
    total = [0]

    def hook(mod, _inp, out):
        kernel = mod.kernel_size[0] * mod.kernel_size[1]
        total[0] += out.numel() * kernel * mod.in_channels // mod.groups

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, torch.nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(1, 3, *size))
    for item in hooks:
        item.remove()
    return total[0]


def small(path):
    return cv2.resize(cv2.imread(path), (SIZE[1], SIZE[0])).astype(np.float32)


def decode(blend, image):
    """Labels and colour distance from a 50/50 blend of image and palette colour."""
    colour = (2 * blend.astype(np.float32) - image)[:, :, ::-1]
    dist = np.stack([np.abs(colour - c).max(2) for c in PALETTE])
    return dist.argmin(0), dist.min(0)


def speed(model, size, runs=100):
    x = torch.randn(1, 3, *size).cuda()
    with torch.no_grad():
        for _ in range(150):  # long enough to raise the GPU clocks
            model(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        torch.cuda.synchronize()
    return runs / (time.perf_counter() - start)


def main():
    torch.set_num_threads(2)
    out = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
    checks = {}

    state = torch.load(WEIGHTS, map_location="cpu")
    state = {k.replace("model.", ""): v for k, v in state.items()}
    model = HoloSeg(19).eval()
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    extra = sorted(set(state) - set(own))
    shapes = [k for k in own if k in state and own[k].shape != state[k].shape]
    print(f"[C1] {len(state)} tensors in the file, {len(own)} in the network; missing {missing}, "
          f"unexpected {extra}, wrong shape {shapes}")
    checks["C1"] = not (missing or extra or shapes)
    complete = not missing and not shapes
    if complete and extra:
        print("[C1] every tensor of the network is in the file. The extra one belongs to the training "
              "loss and upstream load_weights() drops it; our criterion asked for identical key sets")
    model.load_state_dict(state, strict=checks["C1"])

    params = sum(p.numel() for p in model.parameters())
    print(f"[info] parameters {params / 1e6:.3f} M")
    for size in (SIZE, (1024, 2048)):
        with torch.no_grad():
            macs, _ = get_model_complexity_info(
                model, (3, *size), as_strings=False, print_per_layer_stat=False, verbose=False)
        print(f"[info] {size[0]}x{size[1]}: ptflops {macs / 1e9:.2f} GMac, "
              f"own count (convolutions) {count_macs(model, size) / 1e9:.2f} GMac")
    dpl = sum(p.numel() for m in model.modules() if isinstance(m, DPL)
              for p in m.group1.parameters())
    print(f"[info] multi-scale layers of the 4 DPL blocks: {4 * dpl / 1e6:.3f} M weights; "
          f"plain 3x3 layers of the same width: {16 * dpl / 1e6:.3f} M")

    transform = A.Compose([
        A.Resize(*SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()])
    labels, inputs, written = [], [], []
    for i in range(3):
        path = f"images/example{i}.png"
        x = transform(image=cv2.imread(path)[:, :, ::-1])["image"].unsqueeze(0)
        inputs.append(x)
        with torch.no_grad():
            y = F.interpolate(model(x), size=SIZE, mode="bilinear", align_corners=False)
        labels.append(y.argmax(1)[0].numpy())
        target = os.path.join(out, f"pred{i}.png")
        subprocess.run([sys.executable, "docker/predict_headless.py", "--cpu", "--image", path,
                        "--save_path", target], check=True, stdout=subprocess.DEVNULL)
        lab, _ = decode(cv2.imread(target), small(path))
        same = float((lab == labels[i]).mean())
        written.append(same)
        share = np.bincount(labels[i].ravel(), minlength=19) / labels[i].size
        top = ", ".join(f"{NAMES[c]} {share[c]:.1%}" for c in share.argsort()[::-1][:5])
        print(f"[C2] predict.py on {path}: decoded blend = our labels on {same:.3%}; {top}")
    checks["C2"] = min(written) >= MIN_AGREEMENT

    results = []
    for j in range(2):
        figure = cv2.imread(f"figures/example{j}.png")
        fits = [float((decode(figure, small(f"images/example{i}.png"))[1] <= 6).mean())
                for i in range(3)]
        i = int(np.argmax(fits))
        lab, _ = decode(figure, small(f"images/example{i}.png"))
        same = lab == labels[i]
        mine = cv2.imread(os.path.join(out, f"pred{i}.png")).astype(int)
        diff = np.abs(mine - figure.astype(int))
        print(f"[C3] figures/example{j}.png: share of pixels that decode to a palette colour with "
              f"images 0,1,2: {', '.join(f'{f:.1%}' for f in fits)}")
        if fits[i] < 0.9:
            print("[C3]   shows none of the bundled images: not comparable")
            continue
        ious = [((lab == c) & (labels[i] == c)).sum() / ((lab == c) | (labels[i] == c)).sum()
                for c in np.union1d(lab, labels[i])]
        print(f"[C3]   against our prediction of image {i}: label agreement {same.mean():.4%} "
              f"({(~same).sum()} of {same.size} pixels differ), mIoU to the figure "
              f"{np.mean(ious):.4f}; blend files: mean |diff| {diff.mean():.3f}, max {diff.max()}")
        results.append(float(same.mean()))
    checks["C3"] = bool(results) and min(results) >= MIN_AGREEMENT

    x = torch.randn(2, 8, 64, 128)
    checks["C4"] = bool(torch.equal(DToS(2)(SToD(2)(x)), x))
    print(f"[C4] DToS(SToD(x)) == x: {checks['C4']}")

    if torch.cuda.is_available():
        gpu = model.cuda()
        for i in range(3):
            with torch.no_grad():
                y = F.interpolate(gpu(inputs[i].cuda()), size=SIZE, mode="bilinear",
                                  align_corners=False)
            same = (y.argmax(1)[0].cpu().numpy() == labels[i]).mean()
            print(f"[info] image {i}: GPU labels = CPU labels on {same:.4%}")
        name = torch.cuda.get_device_name(0)
        for size in (SIZE, (1024, 2048)):
            fps = ", ".join(f"{speed(gpu, size):.1f}" for _ in range(3))
            print(f"[info] {name}, batch 1, float32, {size[0]}x{size[1]}: "
                  f"{fps} FPS in three runs (paper: 231 FPS, setting unknown)")
    else:
        print("[info] no GPU: speed not measured")

    print("[demo] mIoU 76.24 % of the paper: NOT measured (Cityscapes needs an account)")
    met = {k: "met" if v else "not met" for k, v in checks.items()}
    working = complete and checks["C2"] and checks["C3"] and checks["C4"]
    print(f"[demo] C1 file and network have identical key sets: {met['C1']}"
          + (f" (network complete, extra in the file: {', '.join(extra)})" if complete and extra else ""))
    print(f"[demo] C2 predict.py on the three images: {met['C2']}")
    print(f"[demo] C3 authors' figures, at least {MIN_AGREEMENT:.0%} of the pixels: {met['C3']}")
    print(f"[demo] C4 lossless sampling pair: {met['C4']}")
    print(f"[demo] RESULT weights, prediction and figures: {'PASS' if working else 'FAIL'}")
    print(f"[demo] all four criteria as written before the first run: "
          f"{'met' if all(checks.values()) else 'not met'}")
    strict = os.environ.get("STRICT") == "1"
    return 0 if (all(checks.values()) if strict else working) else 1


if __name__ == "__main__":
    sys.exit(main())
