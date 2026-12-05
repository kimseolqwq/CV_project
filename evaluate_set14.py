"""Score Set14 x4 on Y, after shaving four HR pixels from each edge.

Run with Python, NumPy, Pillow and SciPy:
    python evaluate_set14.py ../data/Set14/image_SRF_4
Optionally pass --predictions DIR with img_001_SRF_4_SR.png through
img_014_SRF_4_SR.png. The default uses Pillow bicubic on the supplied LR.
Dataset: https://github.com/jbhuang0604/SelfExSR/tree/8f6dd8c1d20cb7e8792a7177b4f6fd677633f598/data/Set14/image_SRF_4
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def luminance(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    return 16.0 + rgb @ (np.array([65.481, 128.553, 24.966]) / 255.0)


def metrics(reference, prediction):
    if reference.size != prediction.size:
        raise ValueError(f"Prediction is {prediction.size}, expected {reference.size}")
    ref = luminance(reference)[4:-4, 4:-4]
    pred = luminance(prediction)[4:-4, 4:-4]
    mse = np.mean((ref - pred) ** 2)
    psnr = 10 * np.log10(255.0**2 / mse) if mse else np.inf

    # Mean SSIM over valid 11x11 Gaussian windows.
    def smooth(arr):
        return gaussian_filter(arr, sigma=1.5, truncate=5/1.5)[5:-5, 5:-5]

    a, b = smooth(ref), smooth(pred)
    va = smooth(ref * ref) - a * a
    vb = smooth(pred * pred) - b * b
    cov = smooth(ref * pred) - a * b
    c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
    ssim = ((2*a*b + c1) * (2*cov + c2)) / ((a*a + b*b + c1) * (va + vb + c2))
    return psnr, ssim.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    scores = []
    for index in range(1, 15):
        stem = f"img_{index:03}_SRF_4"
        with Image.open(args.pairs / f"{stem}_HR.png") as hr, Image.open(args.pairs / f"{stem}_LR.png") as lr:
            if hr.size != (lr.width * 4, lr.height * 4):
                raise ValueError(f"{stem}: unexpected HR/LR sizes {hr.size}, {lr.size}")
            if args.predictions is None:
                pred = lr.convert("RGB").resize(hr.size, Image.Resampling.BICUBIC)
                scores.append(metrics(hr, pred))
            else:
                with Image.open(args.predictions / f"{stem}_SR.png") as pred:
                    scores.append(metrics(hr, pred))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["image", "psnr_y_db", "ssim_y"])
    for index, (psnr, ssim) in enumerate(scores, 1):
        writer.writerow([f"img_{index:03}", f"{psnr:.6f}", f"{ssim:.6f}"])
    psnr, ssim = np.mean(scores, axis=0)
    writer.writerow(["mean", f"{psnr:.6f}", f"{ssim:.6f}"])


if __name__ == "__main__":
    main()
