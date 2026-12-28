#!/usr/bin/env python3
"""校验 osgb2gs 输出的 PLY：头、字段、包围盒、颜色、scale/opacity/四元数合理性。"""
import sys
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
FIELDS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
          "opacity", "scale_0", "scale_1", "scale_2",
          "rot_0", "rot_1", "rot_2", "rot_3"]


def read_ply(path: Path):
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii")
    count = None
    props = []
    for line in header.splitlines():
        if line.startswith("element vertex"):
            count = int(line.split()[-1])
        elif line.startswith("property"):
            props.append(line.split()[-1])
    assert props == FIELDS, f"字段不符: {props}"
    dtype = np.dtype([(n, "<f4") for n in FIELDS])
    rec = np.frombuffer(data[end:], dtype=dtype)
    assert len(rec) == count, f"记录数 {len(rec)} != 头声明 {count}"
    assert end + count * dtype.itemsize == len(data), "文件大小与头不一致"
    return header, rec


def main(path: str) -> int:
    header, rec = read_ply(Path(path))
    print(header)
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1)
    rgb = np.stack([rec["f_dc_0"], rec["f_dc_1"], rec["f_dc_2"]], axis=1) * SH_C0 + 0.5
    scales = np.exp(np.stack([rec["scale_0"], rec["scale_1"], rec["scale_2"]], axis=1))
    opacity = 1 / (1 + np.exp(-rec["opacity"]))
    quat = np.stack([rec["rot_0"], rec["rot_1"], rec["rot_2"], rec["rot_3"]], axis=1)
    qnorm = np.linalg.norm(quat, axis=1)
    nrm = np.stack([rec["nx"], rec["ny"], rec["nz"]], axis=1)
    nnorm = np.linalg.norm(nrm, axis=1)

    print(f"高斯数: {len(rec):,}")
    print(f"包围盒 min {xyz.min(axis=0)}  max {xyz.max(axis=0)}")
    print(f"RGB 范围 min {rgb.min(axis=0)} max {rgb.max(axis=0)} 均值 {rgb.mean(axis=0)}")
    print(f"scale 范围 min {scales.min(axis=0)} max {scales.max(axis=0)}")
    print(f"opacity 范围 [{opacity.min():.4f}, {opacity.max():.4f}]")
    print(f"四元数模长 [{qnorm.min():.6f}, {qnorm.max():.6f}]，法线模长 [{nnorm.min():.6f}, {nnorm.max():.6f}]")
    assert np.all(np.isfinite(xyz)) and np.all(np.isfinite(rgb))
    assert rgb.min() >= -0.01 and rgb.max() <= 1.01
    assert np.allclose(qnorm, 1, atol=1e-4) and np.allclose(nnorm, 1, atol=1e-4)
    assert np.all(scales > 0) and scales.max() < 1.0

    # 已知主色命中率（合成场景）：绿/橙/蓝/红
    targets = {"绿(地面)": (40, 160, 60), "橙(墙)": (220, 120, 40),
               "蓝(屋顶)": (40, 80, 200), "红(山墙)": (200, 30, 30)}
    for name, c in targets.items():
        t = np.array(c) / 255.0
        dist = np.linalg.norm(rgb - t, axis=1)
        print(f"  接近{name} {c} 的高斯占比: {(dist < 0.15).mean() * 100:.1f}%")
    # 地面点应为绿色系：z<0.1 的点 G 通道最高
    ground = rgb[xyz[:, 2] < 0.1]
    if len(ground):
        frac = (np.argmax(ground, axis=1) == 1).mean()
        print(f"  地面点(z<0.1) 中绿色占优比例: {frac * 100:.1f}% (n={len(ground):,})")
    print("PLY 校验通过 ✔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
