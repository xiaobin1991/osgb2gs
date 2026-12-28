#!/usr/bin/env python3
"""生成合成测试场景：地面 + 建筑（墙/屋顶/山墙），Z-up，带已知颜色纹理图集。

图集 512x512，分四个区域（UV 空间，v=0 在底部）：
  左下 (u 0-0.5, v 0-0.5): 绿色棋盘（地面）
  右下 (u 0.5-1, v 0-0.5): 橙白砖纹（墙面）
  左上 (u 0-0.5, v 0.5-1): 蓝色条纹（屋顶）
  右上 (u 0.5-1, v 0.5-1): 红底白字招牌区（山墙，纯红便于校验）
已知主色: 绿 (40,160,60) / 橙 (220,120,40) / 蓝 (40,80,200) / 红 (200,30,30)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent.parent / "test-output" / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)

# ---- 纹理图集 ----
S = 512
img = Image.new("RGB", (S, S), (255, 255, 255))
d = ImageDraw.Draw(img)
# 注意 PIL 坐标 y 向下：UV v=0 对应图像底部 (y=S)
# 地面绿棋盘: u[0,.5] v[0,.5] -> x[0,256] y[256,512]
for i in range(8):
    for j in range(8):
        c = (40, 160, 60) if (i + j) % 2 == 0 else (30, 120, 45)
        d.rectangle([i * 32, 256 + j * 32, i * 32 + 31, 256 + j * 32 + 31], fill=c)
# 墙面橙砖: u[.5,1] v[0,.5] -> x[256,512] y[256,512]
d.rectangle([256, 256, 511, 511], fill=(220, 120, 40))
for row in range(8):
    y = 256 + row * 32
    d.line([256, y, 511, y], fill=(240, 235, 220), width=3)
    offset = 32 if row % 2 else 0
    for col in range(5):
        x = 256 + offset + col * 64
        if x < 512:
            d.line([x, y, x, y + 31], fill=(240, 235, 220), width=3)
# 屋顶蓝条纹: u[0,.5] v[.5,1] -> x[0,256] y[0,256]
for i in range(8):
    c = (40, 80, 200) if i % 2 == 0 else (30, 60, 160)
    d.rectangle([i * 32, 0, i * 32 + 31, 255], fill=c)
# 山墙红: u[.5,1] v[.5,1] -> x[256,512] y[0,256]
d.rectangle([256, 0, 511, 255], fill=(200, 30, 30))
d.rectangle([300, 90, 468, 166], fill=(245, 245, 245))
img.save(OUT / "atlas.png")

# ---- 几何 (Z-up) ----
# 地面 20x20 (z=0)，建筑 x[-3,3] y[-2,2] 墙高 4，屋脊沿 x 方向 z=6
verts: list[tuple[float, float, float]] = []
uvs: list[tuple[float, float]] = []
normals: list[tuple[float, float, float]] = []
faces: list[tuple[list[int], list[int], list[int]]] = []  # v, vt, vn 下标(1-based)


def add_quad(p, uv_region):
    """p: 4 个角点(逆时针看向外法线)，uv_region: (u0,v0,u1,v1)"""
    p = [np.array(x, dtype=float) for x in p]
    n = np.cross(p[1] - p[0], p[2] - p[0])
    n = n / np.linalg.norm(n)
    u0, v0, u1, v1 = uv_region
    quad_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    vi, ti, ni = [], [], []
    for pt, t in zip(p, quad_uv):
        verts.append(tuple(pt)); vi.append(len(verts))
        uvs.append(t); ti.append(len(uvs))
        normals.append(tuple(n)); ni.append(len(normals))
    faces.append((vi, ti, ni))


def add_tri(p, uv_region):
    p = [np.array(x, dtype=float) for x in p]
    n = np.cross(p[1] - p[0], p[2] - p[0])
    n = n / np.linalg.norm(n)
    u0, v0, u1, v1 = uv_region
    tri_uv = [(u0, v0), (u1, v0), ((u0 + u1) / 2, v1)]
    vi, ti, ni = [], [], []
    for pt, t in zip(p, tri_uv):
        verts.append(tuple(pt)); vi.append(len(verts))
        uvs.append(t); ti.append(len(uvs))
        normals.append(tuple(n)); ni.append(len(normals))
    faces.append((vi, ti, ni))


GROUND = (0.02, 0.02, 0.48, 0.48)
WALL = (0.52, 0.02, 0.98, 0.48)
ROOF = (0.02, 0.52, 0.48, 0.98)
GABLE = (0.52, 0.52, 0.98, 0.98)

add_quad([(-10, -10, 0), (10, -10, 0), (10, 10, 0), (-10, 10, 0)], GROUND)
# 四面墙 (外法线朝外)
add_quad([(-3, -2, 0), (3, -2, 0), (3, -2, 4), (-3, -2, 4)], WALL)      # 南
add_quad([(3, 2, 0), (-3, 2, 0), (-3, 2, 4), (3, 2, 4)], WALL)          # 北
add_quad([(3, -2, 0), (3, 2, 0), (3, 2, 4), (3, -2, 4)], WALL)          # 东
add_quad([(-3, 2, 0), (-3, -2, 0), (-3, -2, 4), (-3, 2, 4)], WALL)      # 西
# 屋顶两坡
add_quad([(-3, -2, 4), (3, -2, 4), (3, 0, 6), (-3, 0, 6)], ROOF)        # 南坡
add_quad([(3, 2, 4), (-3, 2, 4), (-3, 0, 6), (3, 0, 6)], ROOF)          # 北坡
# 山墙三角
add_tri([(3, -2, 4), (3, 2, 4), (3, 0, 6)], GABLE)                      # 东
add_tri([(-3, 2, 4), (-3, -2, 4), (-3, 0, 6)], GABLE)                   # 西

with open(OUT / "building.obj", "w", encoding="utf-8") as f:
    f.write("mtllib building.mtl\n")
    for v in verts:
        f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
    for t in uvs:
        f.write(f"vt {t[0]:.4f} {t[1]:.4f}\n")
    for n in normals:
        f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
    f.write("usemtl atlas\n")
    for vi, ti, ni in faces:
        f.write("f " + " ".join(f"{a}/{b}/{c}" for a, b, c in zip(vi, ti, ni)) + "\n")

(OUT / "building.mtl").write_text(
    "newmtl atlas\nKd 1 1 1\nmap_Kd atlas.png\n", encoding="utf-8")
print(f"合成场景已生成: {OUT}  面数={len(faces)}")
