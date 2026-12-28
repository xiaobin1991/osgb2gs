#!/usr/bin/env python3
"""把高斯 PLY 渲染成预览 PNG（俯视正射 + 斜视），用于核对转换效果。

用法: python preview_ply.py input.ply [output_prefix]
只依赖 numpy + Pillow。按深度排序后逐点泼溅小圆盘，颜色取 f_dc 还原的 RGB。
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SH_C0 = 0.28209479177387814
FIELDS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
          "opacity", "scale_0", "scale_1", "scale_2",
          "rot_0", "rot_1", "rot_2", "rot_3"]


def load_ply(path: Path):
    with open(path, "rb") as fh:
        header = b""
        while b"end_header" not in header:
            header += fh.readline()
        count = None
        props = []
        for line in header.decode("ascii", "ignore").splitlines():
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
            elif line.startswith("property float"):
                props.append(line.split()[-1])
        # 按表头实际字段顺序解析（不同工具写出的字段序/集合不同）
        rec = np.fromfile(fh, dtype=np.dtype([(f, "<f4") for f in props]),
                          count=count)
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64)
    rgb = np.stack([rec["f_dc_0"], rec["f_dc_1"], rec["f_dc_2"]], axis=1) \
        * SH_C0 + 0.5
    return xyz, np.clip(rgb, 0, 1)


def render(xyz, rgb, azimuth_deg, elevation_deg, size=1400, radius=2,
           bg=(24, 26, 30)):
    """正射投影泼溅渲染。azimuth/elevation 定义观察方向（Z-up 世界）。"""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    # 相机坐标系：right / up / view（view 指向相机）
    view = np.array([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az),
                     np.sin(el)])
    right = np.cross(view, [0, 0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, view)
    center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    p = xyz - center
    u, v, depth = p @ right, p @ up, p @ view
    span = max(u.max() - u.min(), v.max() - v.min())
    scale = (size * 0.94) / span
    px = ((u - (u.min() + u.max()) / 2) * scale + size / 2).astype(np.int64)
    py = (size / 2 - (v - (v.min() + v.max()) / 2) * scale).astype(np.int64)
    order = np.argsort(depth)  # 远 -> 近，后画覆盖先画
    px, py = px[order], py[order]
    col = (rgb[order] * 255).astype(np.uint8)
    img = np.tile(np.array(bg, dtype=np.uint8), (size, size, 1))
    offsets = [(dx, dy) for dx in range(-radius, radius + 1)
               for dy in range(-radius, radius + 1)
               if dx * dx + dy * dy <= radius * radius + 1]
    for dx, dy in offsets:
        x, y = px + dx, py + dy
        ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
        img[y[ok], x[ok]] = col[ok]
    return Image.fromarray(img)


def main():
    ply = Path(sys.argv[1])
    prefix = sys.argv[2] if len(sys.argv) > 2 else str(ply.with_suffix(""))
    xyz, rgb = load_ply(ply)
    print(f"{ply}: {len(xyz):,} 高斯, 包围盒 "
          f"{xyz.min(axis=0).round(1)} .. {xyz.max(axis=0).round(1)}")
    top = render(xyz, rgb, azimuth_deg=0, elevation_deg=89.9, radius=2)
    top.save(f"{prefix}_top.png")
    print(f"俯视: {prefix}_top.png")
    oblique = render(xyz, rgb, azimuth_deg=35, elevation_deg=38, radius=2)
    oblique.save(f"{prefix}_oblique.png")
    print(f"斜视: {prefix}_oblique.png")


if __name__ == "__main__":
    main()
