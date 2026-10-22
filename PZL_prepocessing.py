# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 11:02:09 2026

@author: yong
"""

import os
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ------------------------- Geometry -------------------------

NumberofViews    = 1160
NumberofDetector = 672
MaxAngle = 0.3360
MinAngle = -0.3360
point = 400000
num   = 8

Angles = np.linspace(0, 2 * np.pi, NumberofViews, endpoint=False)
gama = (MaxAngle - MinAngle) / NumberofDetector

# ------------------------- Coordinate Mapping -------------------------

def build_mapping():
    ax = np.zeros((NumberofViews, NumberofDetector), dtype=int)
    ay = np.zeros((NumberofViews, NumberofDetector), dtype=int)

    for i in range(NumberofViews):
        for j in range(NumberofDetector):
            beta = (j + 0.5) * gama - MaxAngle
            alpha = Angles[i] + np.pi + 2 * beta
            if alpha > 2 * np.pi:
                alpha -= 2 * np.pi
            i1 = int(round(alpha * NumberofViews / (2 * np.pi))) % NumberofViews
            j1 = NumberofDetector - j - 1
            ax[i, j] = i1
            ay[i, j] = j1

    X, Y = np.meshgrid(np.arange(NumberofViews), np.arange(NumberofDetector))
    all_coords = np.stack([X.flatten(), Y.flatten()], axis=1)
    return ax, ay, all_coords

# ------------------------- Process -------------------------

def process_folder(folder, outfolder, batch_size, num_epochs, ax, ay, all_coords):
    file_list = [f for f in os.listdir(folder) if f.endswith('.npy')]

    for file_name in tqdm(file_list):
        file_path = os.path.join(folder, file_name)

        sino = np.load(file_path).astype(np.float32)
        if sino.shape != (NumberofDetector, NumberofViews):
            raise ValueError(
                f'{file_name} 形状为 {sino.shape}，'
                f'期望 ({NumberofDetector}, {NumberofViews})'
            )

        PIDproj = np.zeros((num, NumberofDetector, NumberofViews), dtype=np.float32)
        PIDproj[0, :, :] = sino

        rng = np.random.default_rng()
        for iii in range(1, num):
            copy = np.copy(sino)
            idx = rng.choice(len(all_coords), size=point, replace=False)
            coords = all_coords[idx]
            for k in range(point):
                i0, j0 = coords[k]
                i1 = ax[i0, j0]
                j1 = ay[i0, j0]
                copy[j0, i0] = sino[j1, i1]
            PIDproj[iii, :, :] = copy

        np.save(os.path.join(outfolder, file_name), PIDproj)

# ------------------------- Run -------------------------

if __name__ == "__main__":
    folder = sys.argv[1] + '/'
    outfolder = sys.argv[2] + '/'
    Path(outfolder).mkdir(parents=True, exist_ok=True)

    ax, ay, all_coords = build_mapping()
    process_folder(folder, outfolder, batch_size=4, num_epochs=2000, ax=ax, ay=ay, all_coords=all_coords)