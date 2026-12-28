#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
osgb2gs.py —— OSGB 无人机航测（倾斜摄影）模型 → 3D 高斯泼溅 .ply / .sog

管线：
    OSGB 数据集 (PagedLOD 瓦片树)
      → 只取最细层 (leaf) 瓦片，避免多层 LOD 重复表面
      → 纯 Python 解析 OSGB（默认，osgb_reader.py；osgconv 为可选回退）
      → 表面面积加权分层采样，纹理颜色双线性采样
      → 标准 3DGS 二进制 .ply
      → (可选) @playcanvas/splat-transform 转 .sog

也可以直接输入带纹理的 .obj（测试 / 中间格式）。

依赖：Python 3.10+、numpy、Pillow。OSGB 默认纯 Python 解析，无需 osgconv；
--backend osgconv 回退时才需要 OpenSceneGraph 的 osgconv；
.sog 输出另需 Node + @playcanvas/splat-transform（本目录 npm install 后自动找到，
否则回退 npx）。

坐标约定：默认保持源坐标（航测通常 Z-up），仅减去 metadata.xml 的
SRSOrigin 以保证 float32 精度，偏移量写进 PLY 头注释和 sidecar JSON，
真实坐标 = PLY 坐标 + offset。--y-up 时做 (x,y,z)->(x,z,-y) 旋转。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

SH_C0 = 0.28209479177387814
PLY_FIELDS = [
    "x", "y", "z", "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
]
RECORD_DTYPE = np.dtype([(name, "<f4") for name in PLY_FIELDS])


LOG_HOOK = None  # GUI 可设置回调接收日志；None 时打印到 stdout


def log(msg: str) -> None:
    if LOG_HOOK is not None:
        LOG_HOOK(msg)
    else:
        print(msg, flush=True)


# --------------------------------------------------------------------------
# metadata.xml / OSGB 瓦片扫描
# --------------------------------------------------------------------------

@dataclass
class DatasetInfo:
    root: Path
    metadata_path: Path | None = None
    srs: str | None = None
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    all_osgb: list[Path] = field(default_factory=list)
    leaf_osgb: list[Path] = field(default_factory=list)
    references: dict[str, list[str]] = field(default_factory=dict)


def parse_metadata(path: Path) -> tuple[str | None, np.ndarray]:
    """解析 ContextCapture / Smart3D 的 metadata.xml，取 SRS 与 SRSOrigin。"""
    srs: str | None = None
    origin = np.zeros(3, dtype=np.float64)
    try:
        tree = ET.parse(path)
    except Exception as e:  # noqa: BLE001
        log(f"[警告] metadata.xml 解析失败 ({e})，origin 按 0 处理。")
        return srs, origin
    for el in tree.iter():
        tag = el.tag.rsplit("}", 1)[-1].lower()
        text = (el.text or "").strip()
        if tag == "srs" and text:
            srs = text
        elif tag == "srsorigin" and text:
            parts = re.split(r"[,\s]+", text.strip())
            try:
                vals = [float(p) for p in parts if p != ""]
                if len(vals) >= 3:
                    origin = np.array(vals[:3], dtype=np.float64)
                elif len(vals) == 2:
                    origin = np.array([vals[0], vals[1], 0.0], dtype=np.float64)
            except ValueError:
                log(f"[警告] SRSOrigin 无法解析: {text!r}，origin 按 0 处理。")
    return srs, origin


_OSGB_NAME_RE = re.compile(rb"[A-Za-z0-9_+\-\.]+\.osgb", re.IGNORECASE)


def scan_osgb_dataset(input_path: Path) -> DatasetInfo:
    """
    扫描 OSGB 数据集，构建 PagedLOD 引用图并找出最细层 (leaf) 文件。

    原理：每个 .osgb 内嵌了它引用的更细层子文件的文件名字符串
    （PagedLOD 的 FileNameList）。引用了其它 .osgb 的是中间层；
    不引用任何其它 .osgb 的就是最细层。只采样最细层，
    否则同一表面会被每个 LOD 层级重复采样一遍。
    """
    if input_path.is_file() and input_path.suffix.lower() == ".osgb":
        root = input_path.parent
        # 单个文件：向上找 metadata.xml（Tile -> Data -> Production 根目录）
        meta = _find_metadata_upwards(root)
        info = DatasetInfo(root=root, all_osgb=[input_path], leaf_osgb=[input_path])
        if meta:
            info.metadata_path = meta
            info.srs, info.origin = parse_metadata(meta)
        return info

    if input_path.is_file() and input_path.name.lower() == "metadata.xml":
        # 选 metadata.xml 本身：数据集根目录就是它所在目录（含 Data/）
        root = input_path.parent
        meta: Path | None = input_path
    elif input_path.is_dir():
        root, meta = _resolve_dataset_root(input_path)
    else:
        raise FileNotFoundError(f"输入不存在或类型不支持: {input_path}")

    all_osgb = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".osgb")
    if not all_osgb:
        raise FileNotFoundError(
            f"在 {root} 下没有找到任何 .osgb 文件。请确认选择的是数据集根目录"
            "（含 metadata.xml 与 Data/ 子目录），或直接选择单个 .osgb / .obj。"
        )

    by_name: dict[str, list[Path]] = {}
    for p in all_osgb:
        by_name.setdefault(p.name.lower(), []).append(p)

    references: dict[str, list[str]] = {}
    leaves: list[Path] = []
    for p in all_osgb:
        try:
            data = p.read_bytes()
        except OSError as e:
            log(f"[警告] 无法读取 {p}: {e}")
            data = b""
        refs: set[str] = set()
        for m in _OSGB_NAME_RE.finditer(data):
            name = m.group(0).decode("ascii", "ignore")
            base = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
            if base == p.name.lower():
                continue  # 自引用不算子节点
            if base in by_name:
                refs.add(base)
        references[str(p.relative_to(root))] = sorted(refs)
        if not refs:
            leaves.append(p)

    if not leaves:
        # 引用图成环或命名异常时的兜底：全部当作最细层并明确警告
        log("[警告] 未能通过引用关系区分 LOD 层级（每个文件都引用了其它文件），"
            "将处理全部 .osgb，可能出现重复表面。")
        leaves = list(all_osgb)

    info = DatasetInfo(root=root, metadata_path=meta, all_osgb=all_osgb,
                       leaf_osgb=sorted(leaves), references=references)
    if meta:
        info.srs, info.origin = parse_metadata(meta)
    return info


def _find_metadata(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    direct = root / "metadata.xml"
    if direct.is_file():
        return direct
    # 浅层递归找（数据集根目录选错一层时也能容错），取路径最短的
    cands = [p for p in root.rglob("metadata.xml") if p.is_file()]
    if cands:
        return min(cands, key=lambda p: len(p.parts))
    return None


def _find_metadata_upwards(start: Path, levels: int = 4) -> Path | None:
    """从 start 逐级向上找 metadata.xml（Tile/Data 目录选入时用）。"""
    cur = start
    for _ in range(levels + 1):
        cand = cur / "metadata.xml"
        if cand.is_file():
            return cand
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _resolve_dataset_root(input_dir: Path) -> tuple[Path, Path | None]:
    """
    自动识别 ContextCapture 数据集层级，返回 (扫描根目录, metadata.xml)。

    支持用户选任意一层：
      Production_X/            <- 含 metadata.xml + Data/，直接选它最省事
        metadata.xml
        Data/                  <- 选 Data 也行，metadata 向上一级找
          Tile_+000_+000/      <- 选单个 Tile 也行，只转这个瓦片，
            *.osgb                metadata 向上一/二级找
    若选的是 Production 的上一层目录，则向下找到 metadata.xml 并以
    其所在目录为数据集根（避免把多个 Production 混在一起扫）。
    """
    input_dir = input_dir.resolve()
    # 1) 本目录就有 metadata.xml：Production 根目录
    direct = input_dir / "metadata.xml"
    if direct.is_file():
        return input_dir, direct
    # 2) 本目录是 Data/ 或 Tile_*/：metadata 在上层，只扫本目录子树
    upwards = _find_metadata_upwards(input_dir.parent)
    if upwards is not None:
        return input_dir, upwards
    # 3) 选了更上层：向下找 metadata.xml，以其所在目录为根
    found = _find_metadata(input_dir)
    if found is not None:
        return found.parent, found
    # 4) 没有 metadata.xml：就扫所选目录（origin 按 0，日志会提示）
    return input_dir, None


def find_osgconv(explicit: str | None) -> str | None:
    """查找 osgconv：显式路径 > 程序目录 bin/ > PATH。"""
    if explicit:
        return explicit if Path(explicit).is_file() or shutil.which(explicit) else None
    here = Path(__file__).resolve().parent
    # PyInstaller 打包后 __file__ 在临时目录，exe 所在目录看 sys.executable
    bases = [here, Path(sys.executable).resolve().parent]
    for base in bases:
        for cand in (base / "bin" / "osgconv.exe", base / "bin" / "osgconv",
                     base / "osgconv.exe", base / "osgconv"):
            if cand.is_file():
                return str(cand)
    return shutil.which("osgconv") or shutil.which("osgconv.exe")


OSGCONV_MISSING_MSG = """[错误] 已选择 --backend osgconv 回退，但找不到 osgconv。
默认后端是纯 Python 解析（--backend pure），不需要 osgconv；只有纯解析
不支持某个文件时才需要 osgconv 回退。
解决办法（任选其一）：
  1. 安装 OpenSceneGraph（Windows 可用 vcpkg: vcpkg install openscenegraph，
     或 OSG 官网的预编译包），确保 osgconv(.exe) 在 PATH 中；
  2. 把 osgconv.exe 及其依赖 DLL 放到本工具目录的 bin/ 文件夹下；
  3. 命令行用 --osgconv <路径> 指定，或在 GUI 里填写 osgconv.exe 路径。
瓦片扫描结果已写入 sidecar JSON，可先用 --scan-only 查看最细层瓦片清单。"""


_IMG_NAME_RE = re.compile(rb"[A-Za-z0-9_+\-\.]+\.(?:jpg|jpeg|png)", re.IGNORECASE)


def _extract_image_streams(data: bytes) -> list[tuple[int, bytes]]:
    """从 .osgb 二进制里按顺序提取内嵌 JPEG/PNG 图像流。

    ContextCapture 把纹理 JPEG 内嵌在 .osgb 里，osgconv 转 OBJ 时只在
    .mtl 里写纹理文件名、并不把图像文件写出来（真实样例验证确认），
    所以必须自己把内嵌图像抠出来补到 OBJ 旁边，否则颜色全丢。
    JPEG 按标记段解析找 EOI，避免熵编码数据里的假 FFD9 误判。
    """
    streams: list[tuple[int, bytes]] = []
    i = 0
    n = len(data)
    while i < n - 4:
        if data[i:i + 3] == b"\xff\xd8\xff":  # JPEG SOI
            j = i + 2
            end = None
            while j < n - 1:
                if data[j] != 0xFF:
                    j += 1
                    continue
                marker = data[j + 1]
                if marker == 0xD9:  # EOI
                    end = j + 2
                    break
                if marker == 0xDA:  # SOS：后面是熵编码数据，扫描找 EOI
                    seg_len = int.from_bytes(data[j + 2:j + 4], "big")
                    k = j + 2 + seg_len
                    while k < n - 1:
                        if data[k] == 0xFF and data[k + 1] not in (0x00,) \
                                and not (0xD0 <= data[k + 1] <= 0xD7):
                            break
                        k += 1
                    j = k
                    continue
                if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                    j += 2
                    continue
                seg_len = int.from_bytes(data[j + 2:j + 4], "big")
                if seg_len < 2:
                    break
                j += 2 + seg_len
            if end is not None and end - i > 100:
                streams.append((i, data[i:end]))
                i = end
                continue
            i += 2
        elif data[i:i + 8] == b"\x89PNG\r\n\x1a\n":
            idx = data.find(b"IEND", i)
            if idx != -1:
                end = idx + 8  # IEND + CRC
                streams.append((i, data[i:end]))
                i = end
                continue
            i += 8
        else:
            i += 1
    return streams


def extract_embedded_textures(osgb_path: Path, workdir: Path,
                              wanted: list[str]) -> list[str]:
    """把 .osgb 内嵌纹理提取到 workdir，文件名与 .mtl 引用一致。返回已补齐的文件名。"""
    missing = [w for w in wanted if not (workdir / Path(w).name).is_file()]
    if not missing:
        return []
    try:
        data = osgb_path.read_bytes()
    except OSError:
        return []
    # 内嵌图像的文件名字符串按出现顺序与图像流一一对应
    names: list[str] = []
    for m in _IMG_NAME_RE.finditer(data):
        name = m.group(0).decode("ascii", "ignore")
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        if base not in names:
            names.append(base)
    streams = _extract_image_streams(data)
    if not streams:
        return []
    by_name: dict[str, bytes] = {}
    for idx, (_off, blob) in enumerate(streams):
        if idx < len(names):
            by_name[names[idx].lower()] = blob
    done: list[str] = []
    for w in missing:
        base = Path(w.replace("\\", "/")).name
        blob = by_name.get(base.lower())
        if blob is None and len(streams) == len(missing):
            blob = streams[len(done)][1]  # 名字对不上时按顺序兜底
        if blob is None:
            continue
        # 写盘前用 PIL 验证是可解码图像，避免把坏数据当纹理
        try:
            import io
            with Image.open(io.BytesIO(blob)) as im:
                im.verify()
        except Exception:  # noqa: BLE001
            continue
        (workdir / base).write_bytes(blob)
        done.append(base)
    return done


def _mtl_texture_names(obj_path: Path) -> list[str]:
    """读 OBJ 引用的 .mtl，返回 map_Kd 纹理文件名清单。"""
    names: list[str] = []
    try:
        obj_text = obj_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return names
    for line in obj_text.splitlines():
        parts = line.strip().split()
        if parts and parts[0].lower() == "mtllib" and len(parts) > 1:
            mtl = obj_path.parent / Path(" ".join(parts[1:]).strip('"')
                                          .replace("\\", "/")).name
            if not mtl.is_file():
                continue
            for mline in mtl.read_text(encoding="utf-8", errors="ignore").splitlines():
                mp = mline.strip().split()
                if len(mp) > 1 and mp[0].lower() in ("map_kd", "map_ka"):
                    names.append(mp[-1].strip('"'))
    return names


def convert_leaves_with_osgconv(info: DatasetInfo, osgconv: str, workdir: Path) -> list[Path]:
    """逐个把最细层 .osgb 转成 OBJ，并补齐 osgconv 不写出的内嵌纹理。"""
    obj_paths: list[Path] = []
    failures: list[str] = []
    empty = 0
    tex_filled = 0
    for i, leaf in enumerate(info.leaf_osgb):
        out_obj = workdir / f"tile_{i:05d}.obj"
        cmd = [osgconv, str(leaf), str(out_obj)]
        log(f"  osgconv [{i + 1}/{len(info.leaf_osgb)}] {leaf.name}")
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{leaf}: {e}")
            continue
        if r.returncode != 0 or not out_obj.is_file():
            tail = (r.stderr or r.stdout or "").strip()[-500:]
            failures.append(f"{leaf}: osgconv 退出码 {r.returncode} {tail}")
            continue
        # 空瓦片（自适应 LOD 提前终止的分支可能只有几十字节、无几何）跳过
        try:
            has_face = any(line.startswith("f ")
                           for line in out_obj.open(encoding="utf-8", errors="ignore"))
        except OSError:
            has_face = False
        if not has_face:
            empty += 1
            continue
        # osgconv 只写 .mtl 引用、不写内嵌纹理文件：从 .osgb 里抠出来补齐
        wanted = _mtl_texture_names(out_obj)
        filled = extract_embedded_textures(leaf, workdir, wanted)
        tex_filled += len(filled)
        still_missing = [w for w in wanted
                         if not (workdir / Path(w.replace("\\", "/")).name).is_file()]
        if still_missing:
            log(f"[警告] {leaf.name} 的纹理未能补齐: {still_missing}，"
                "该瓦片颜色将退化为材质 Kd。")
        obj_paths.append(out_obj)
    if empty:
        log(f"  跳过 {empty} 个无几何的空瓦片。")
    if tex_filled:
        log(f"  已从 .osgb 内嵌数据补齐 {tex_filled} 张纹理图。")
    if failures:
        log(f"[警告] {len(failures)} 个瓦片转换失败，前几条：")
        for f in failures[:5]:
            log(f"    {f}")
    if not obj_paths:
        raise RuntimeError("所有最细层瓦片都未能用 osgconv 转换，请检查 osgconv 版本与 OSG 插件 (osgdb_osg / osgdb_jpeg 等) 是否齐全。")
    return obj_paths


# --------------------------------------------------------------------------
# OBJ / MTL 解析
# --------------------------------------------------------------------------

@dataclass
class Material:
    name: str
    kd: np.ndarray = field(default_factory=lambda: np.array([0.8, 0.8, 0.8]))
    texture_path: Path | None = None
    texture: np.ndarray | None = None  # HxWx3 float32, 0..1, row0 = 图像顶部


@dataclass
class Mesh:
    positions: np.ndarray          # (V,3) float64
    uvs: np.ndarray | None         # (T,2) float64
    normals: np.ndarray | None     # (N,3) float64
    vertex_colors: np.ndarray | None  # (V,3) float64 或 None
    tri_v: np.ndarray              # (F,3) int64
    tri_vt: np.ndarray             # (F,3) int64, -1 = 无
    tri_vn: np.ndarray             # (F,3) int64, -1 = 无
    tri_mat: np.ndarray            # (F,) int32 材质下标
    materials: list[Material]
    source: str = ""

    @property
    def tri_count(self) -> int:
        return int(self.tri_v.shape[0])


def _load_mtl(mtl_path: Path, materials: dict[str, Material]) -> None:
    current: Material | None = None
    try:
        lines = mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        key = parts[0].lower()
        if key == "newmtl" and len(parts) > 1:
            name = " ".join(parts[1:])
            current = materials.setdefault(name, Material(name=name))
        elif current is None:
            continue
        elif key == "kd" and len(parts) >= 4:
            try:
                current.kd = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError:
                pass
        elif key in ("map_kd", "map_ka") and len(parts) > 1:
            # map_Kd 可能带选项 (-s u v w 等)，取最后一个 token 作文件名
            tex_name = parts[-1].strip('"')
            cand = (mtl_path.parent / tex_name)
            if not cand.is_file():
                cand = mtl_path.parent / Path(tex_name.replace("\\", "/")).name
            if cand.is_file():
                current.texture_path = cand


def _load_texture(mat: Material) -> None:
    if mat.texture is not None or mat.texture_path is None:
        return
    try:
        with Image.open(mat.texture_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        mat.texture = arr
    except Exception as e:  # noqa: BLE001
        log(f"[警告] 纹理加载失败 {mat.texture_path}: {e}，该材质改用 Kd 颜色。")
        mat.texture = None
        mat.texture_path = None


def load_obj(path: Path) -> Mesh:
    positions: list[tuple[float, ...]] = []
    uvs: list[tuple[float, float]] = []
    normals: list[tuple[float, float, float]] = []
    vcolors: list[tuple[float, float, float]] = []
    has_vcolor = False
    tri_v: list[tuple[int, int, int]] = []
    tri_vt: list[tuple[int, int, int]] = []
    tri_vn: list[tuple[int, int, int]] = []
    tri_mat: list[int] = []
    materials: dict[str, Material] = {}
    mat_index: dict[str, int] = {}
    current_mat = -1

    def mat_idx(name: str) -> int:
        if name not in mat_index:
            mat = materials.setdefault(name, Material(name=name))
            mat_index[name] = len(mat_index)
            _ = mat
        return mat_index[name]

    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if not parts:
                continue
            key = parts[0]
            if key == "v" and len(parts) >= 4:
                positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
                if len(parts) >= 7:
                    has_vcolor = True
                    vcolors.append((float(parts[4]), float(parts[5]), float(parts[6])))
                else:
                    vcolors.append((0.8, 0.8, 0.8))
            elif key == "vt" and len(parts) >= 3:
                uvs.append((float(parts[1]), float(parts[2])))
            elif key == "vn" and len(parts) >= 4:
                normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif key == "mtllib" and len(parts) > 1:
                mtl_name = " ".join(parts[1:]).strip('"')
                mtl_path = path.parent / mtl_name
                if not mtl_path.is_file():
                    mtl_path = path.parent / Path(mtl_name.replace("\\", "/")).name
                if mtl_path.is_file():
                    _load_mtl(mtl_path, materials)
            elif key == "usemtl" and len(parts) > 1:
                current_mat = mat_idx(" ".join(parts[1:]))
            elif key == "f" and len(parts) >= 4:
                corners = []
                for tok in parts[1:]:
                    seg = tok.split("/")
                    vi = int(seg[0])
                    vi = vi - 1 if vi > 0 else len(positions) + vi
                    ti = -1
                    ni = -1
                    if len(seg) > 1 and seg[1] != "":
                        ti = int(seg[1])
                        ti = ti - 1 if ti > 0 else len(uvs) + ti
                    if len(seg) > 2 and seg[2] != "":
                        ni = int(seg[2])
                        ni = ni - 1 if ni > 0 else len(normals) + ni
                    corners.append((vi, ti, ni))
                if current_mat < 0:
                    current_mat = mat_idx("__default__")
                # 多边形扇形三角化
                for k in range(1, len(corners) - 1):
                    a, b, c = corners[0], corners[k], corners[k + 1]
                    tri_v.append((a[0], b[0], c[0]))
                    tri_vt.append((a[1], b[1], c[1]))
                    tri_vn.append((a[2], b[2], c[2]))
                    tri_mat.append(current_mat)

    if not positions or not tri_v:
        raise ValueError(f"OBJ 中没有可用几何: {path}")

    # 按 mat_index 顺序整理材质列表
    ordered = [None] * len(mat_index)
    for name, idx in mat_index.items():
        ordered[idx] = materials.get(name, Material(name=name))
    for mat in ordered:
        _load_texture(mat)

    return Mesh(
        positions=np.array(positions, dtype=np.float64),
        uvs=np.array(uvs, dtype=np.float64) if uvs else None,
        normals=np.array(normals, dtype=np.float64) if normals else None,
        vertex_colors=np.array(vcolors, dtype=np.float64) if has_vcolor else None,
        tri_v=np.array(tri_v, dtype=np.int64),
        tri_vt=np.array(tri_vt, dtype=np.int64),
        tri_vn=np.array(tri_vn, dtype=np.int64),
        tri_mat=np.array(tri_mat, dtype=np.int32),
        materials=ordered,  # type: ignore[arg-type]
        source=str(path),
    )


# --------------------------------------------------------------------------
# 纯 Python OSGB 后端（默认）
# --------------------------------------------------------------------------

def load_osgb_pure(path: Path) -> list[Mesh]:
    """用 osgb_reader 纯解析一个 .osgb，返回每个 Geometry 一个 Mesh。

    空瓦片返回空列表。解析失败抛 RuntimeError（中文，含文件名），
    绝不静默产出错误几何；调用方可提示用户改用 --backend osgconv。
    """
    try:
        from osgb_reader import OsgbError, parse_osgb_file
    except ImportError as e:  # 打包漏文件等
        raise RuntimeError(f"纯解析器 osgb_reader.py 不可用: {e}") from e
    try:
        scene = parse_osgb_file(path)
    except OsgbError as e:
        raise RuntimeError(
            f"纯 Python 解析失败: {e}\n"
            "可改用 --backend osgconv 回退（需安装 OpenSceneGraph 的 osgconv），"
            "或把该文件提供给开发者以扩展解析器。") from e
    for warning in scene.warnings:
        log(f"[警告] {path.name}: {warning}")
    meshes: list[Mesh] = []
    for gi, geom in enumerate(scene.geometries):
        if geom.positions is None or geom.triangles is None \
                or len(geom.positions) == 0 or len(geom.triangles) == 0:
            continue
        pos = np.asarray(geom.positions, dtype=np.float64)
        tri = np.asarray(geom.triangles, dtype=np.int64)
        if pos.ndim != 2 or pos.shape[1] != 3 or tri.ndim != 2 or tri.shape[1] != 3:
            raise RuntimeError(f"{path}: Geometry {gi} 顶点/索引形状异常，拒绝采样。")
        if not np.all(np.isfinite(pos)):
            raise RuntimeError(f"{path}: Geometry {gi} 含非有限顶点坐标，拒绝采样。")
        if tri.min() < 0 or tri.max() >= len(pos):
            raise RuntimeError(f"{path}: Geometry {gi} 三角形索引越界，拒绝采样。")
        def _attr(arr, comps, name):
            if arr is None:
                return None
            a = np.asarray(arr, dtype=np.float64)
            if a.shape != (len(pos), comps):
                raise RuntimeError(
                    f"{path}: Geometry {gi} 的 {name} 形状 {a.shape} 与顶点数 "
                    f"{len(pos)} 不一致，拒绝采样以免颜色/法线错位。")
            return a
        uvs = _attr(geom.uvs, 2, "UV")
        normals = _attr(geom.normals, 3, "法线")
        colors = _attr(geom.colors, 3, "顶点色")
        diffuse = np.clip(np.asarray(geom.diffuse, dtype=np.float64), 0.0, 1.0)
        if diffuse.shape != (3,):
            diffuse = np.array([0.8, 0.8, 0.8])
        tex = geom.texture.image if geom.texture is not None else None
        mat = Material(name=f"{path.stem}#{gi}", kd=diffuse, texture=tex)
        meshes.append(Mesh(
            positions=pos, uvs=uvs, normals=normals, vertex_colors=colors,
            tri_v=tri,
            tri_vt=tri.copy() if uvs is not None else np.full(tri.shape, -1, dtype=np.int64),
            tri_vn=tri.copy() if normals is not None else np.full(tri.shape, -1, dtype=np.int64),
            tri_mat=np.zeros(len(tri), dtype=np.int32),
            materials=[mat], source=str(path)))
    return meshes


# --------------------------------------------------------------------------
# 表面采样 → 高斯
# --------------------------------------------------------------------------

def halton(index: np.ndarray, base: int) -> np.ndarray:
    """向量化 Halton 序列（确定性低差异序列，保证采样均匀且可复现）。"""
    result = np.zeros(index.shape, dtype=np.float64)
    f = 1.0 / base
    i = index.astype(np.int64).copy()
    while np.any(i > 0):
        result += f * (i % base)
        i //= base
        f /= base
    return result


def triangle_areas(mesh: Mesh) -> np.ndarray:
    p = mesh.positions[mesh.tri_v]  # (F,3,3)
    e1 = p[:, 1] - p[:, 0]
    e2 = p[:, 2] - p[:, 0]
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def allocate_counts(areas: np.ndarray, total: int) -> np.ndarray:
    """按面积比例分配采样数（最大余数法，总数精确等于 total）。"""
    if total <= 0 or areas.sum() <= 0:
        return np.zeros(areas.shape, dtype=np.int64)
    raw = areas / areas.sum() * total
    counts = np.floor(raw).astype(np.int64)
    remainder = total - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    return counts


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    bad = (n[:, 0] < 1e-12)
    out = v / np.where(n < 1e-12, 1.0, n)
    if np.any(bad):
        if fallback is not None:
            out[bad] = fallback[bad]
        else:
            out[bad] = np.array([0.0, 0.0, 1.0])
    return out


def _sample_texture(tex: np.ndarray, uv: np.ndarray, wrap: str) -> np.ndarray:
    """双线性采样。OBJ 的 v=0 在图像底部，图像数组 row0 在顶部，故 v 翻转。"""
    h, w = tex.shape[0], tex.shape[1]
    u = uv[:, 0].copy()
    v = uv[:, 1].copy()
    if wrap == "repeat":
        u = u - np.floor(u)
        v = v - np.floor(v)
    else:  # clamp：倾斜摄影纹理图集的正确选择，避免跨图集串色
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)
    x = u * (w - 1)
    y = (1.0 - v) * (h - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    c00 = tex[y0, x0].astype(np.float64)
    c10 = tex[y0, x1].astype(np.float64)
    c01 = tex[y1, x0].astype(np.float64)
    c11 = tex[y1, x1].astype(np.float64)
    return (c00 * (1 - fx) * (1 - fy) + c10 * fx * (1 - fy)
            + c01 * (1 - fx) * fy + c11 * fx * fy)


def _quat_from_frames(t: np.ndarray, b: np.ndarray, n: np.ndarray) -> np.ndarray:
    """旋转矩阵（列向量 T,B,N）→ 四元数 (w,x,y,z)，向量化。"""
    m00, m10, m20 = t[:, 0], t[:, 1], t[:, 2]
    m01, m11, m21 = b[:, 0], b[:, 1], b[:, 2]
    m02, m12, m22 = n[:, 0], n[:, 1], n[:, 2]
    trace = m00 + m11 + m22
    q = np.zeros((t.shape[0], 4), dtype=np.float64)
    # 四种情形按最大对角元分支，避免数值不稳定
    conds = [
        trace > 0,
        (trace <= 0) & (m00 >= m11) & (m00 >= m22),
        (trace <= 0) & (m11 > m00) & (m11 >= m22),
        (trace <= 0) & (m22 > m00) & (m22 > m11),
    ]
    idx = np.where(conds[0])[0]
    if len(idx):
        s = np.sqrt(trace[idx] + 1.0) * 2
        q[idx, 0] = 0.25 * s
        q[idx, 1] = (m21[idx] - m12[idx]) / s
        q[idx, 2] = (m02[idx] - m20[idx]) / s
        q[idx, 3] = (m10[idx] - m01[idx]) / s
    idx = np.where(conds[1])[0]
    if len(idx):
        s = np.sqrt(1.0 + m00[idx] - m11[idx] - m22[idx]) * 2
        q[idx, 0] = (m21[idx] - m12[idx]) / s
        q[idx, 1] = 0.25 * s
        q[idx, 2] = (m01[idx] + m10[idx]) / s
        q[idx, 3] = (m02[idx] + m20[idx]) / s
    idx = np.where(conds[2])[0]
    if len(idx):
        s = np.sqrt(1.0 + m11[idx] - m00[idx] - m22[idx]) * 2
        q[idx, 0] = (m02[idx] - m20[idx]) / s
        q[idx, 1] = (m01[idx] + m10[idx]) / s
        q[idx, 2] = 0.25 * s
        q[idx, 3] = (m12[idx] + m21[idx]) / s
    idx = np.where(conds[3])[0]
    if len(idx):
        s = np.sqrt(1.0 + m22[idx] - m00[idx] - m11[idx]) * 2
        q[idx, 0] = (m10[idx] - m01[idx]) / s
        q[idx, 1] = (m02[idx] + m20[idx]) / s
        q[idx, 2] = (m12[idx] + m21[idx]) / s
        q[idx, 3] = 0.25 * s
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


@dataclass
class SampleOptions:
    spacing: float = 0.05          # 目标采样间距（米）
    overlap: float = 0.65          # 切向 sigma = spacing * overlap
    opacity: float = 0.99
    # origin = 输出坐标加回它得到真实世界坐标（写入 PLY 头/sidecar）。
    # 注意 ContextCapture 的 OSGB 几何坐标本身已是相对 SRSOrigin 的本地
    # 坐标（真实样例验证：x≈2300、y≈-4050，而 SRSOrigin 是 58 万/354 万），
    # 不能再减一遍；只有几何存的是绝对坐标时才需要减。subtract_mode:
    #   "auto"  按包围盒量级自动判定（默认）
    #   "force" 强制减 origin（用户手动 --origin 时）
    #   "never" 不减
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    subtract_mode: str = "auto"
    subtract: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # min_z: 丢弃质心 z 低于此值的三角形（本地坐标）。ContextCapture 瓦片
    # 边缘有向下延伸的裙边（skirt，真实样例中垂到地面下约 27 m），
    # 全量数据内部裙边被相邻瓦片遮挡、只有外边界可见；默认 None 不裁，
    # 保持与源模型一致，需要干净底边时按地面高程设此值。
    min_z: float | None = None
    y_up: bool = False
    uv_wrap: str = "clamp"
    seed: int = 0


def _yup(v: np.ndarray) -> np.ndarray:
    """(x,y,z) Z-up → (x,z,-y) Y-up（右手系旋转，行列式 +1）。"""
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


def sample_mesh(mesh: Mesh, counts: np.ndarray, opts: SampleOptions,
                tri_offset: int = 0) -> np.ndarray:
    """按每三角形采样数生成高斯记录（结构化数组，可直接写二进制）。"""
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=RECORD_DTYPE)

    tri_idx = np.repeat(np.arange(mesh.tri_count), counts)
    # 每三角形内的序号，用于 Halton 序列错位（不同三角形不重叠同一组点）
    starts = np.zeros(mesh.tri_count + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    within = np.arange(total, dtype=np.int64) - starts[tri_idx]
    seq = within + 1 + (tri_idx + tri_offset) * 7919 + opts.seed * 104729
    u1 = halton(seq, 2)
    u2 = halton(seq, 3)
    # 均匀三角形采样：sqrt 变换
    su = np.sqrt(u1)
    w0 = 1.0 - su
    w1 = su * (1.0 - u2)
    w2 = su * u2
    bary = np.stack([w0, w1, w2], axis=1)  # (N,3)

    p = mesh.positions[mesh.tri_v[tri_idx]]            # (N,3,3)
    pos = np.einsum("ni,nij->nj", bary, p)
    e1 = p[:, 1] - p[:, 0]
    e2 = p[:, 2] - p[:, 0]
    face_n = _normalize(np.cross(e1, e2))

    # 法线：优先插值顶点法线，否则面法线
    vn_idx = mesh.tri_vn[tri_idx]
    if mesh.normals is not None and np.all(vn_idx >= 0):
        nrm = _normalize(np.einsum("ni,nij->nj", bary, mesh.normals[vn_idx]),
                         fallback=face_n)
    else:
        nrm = face_n

    # UV 与颜色
    vt_idx = mesh.tri_vt[tri_idx]
    has_uv = mesh.uvs is not None and np.all(vt_idx >= 0)
    uv = np.einsum("ni,nij->nj", bary, mesh.uvs[vt_idx]) if has_uv else None

    colors = np.tile(np.array([0.8, 0.8, 0.8]), (total, 1))
    if mesh.vertex_colors is not None:
        colors = np.einsum("ni,nij->nj", bary,
                           mesh.vertex_colors[mesh.tri_v[tri_idx]])
    mat_of_sample = mesh.tri_mat[tri_idx]
    for mi, mat in enumerate(mesh.materials):
        sel = mat_of_sample == mi
        if not np.any(sel):
            continue
        if mat.texture is not None and uv is not None:
            colors[sel] = _sample_texture(mat.texture, uv[sel], opts.uv_wrap)
        elif mesh.vertex_colors is None:
            colors[sel] = mat.kd
    colors = np.clip(colors, 0.0, 1.0)

    # 切向：优先 UV 导数方向（让高斯长轴贴合纹理走向），退化时用几何边
    tangent = None
    if has_uv:
        tuv = mesh.uvs[vt_idx]                          # (N,3,2)
        duv1 = tuv[:, 1] - tuv[:, 0]
        duv2 = tuv[:, 2] - tuv[:, 0]
        det = duv1[:, 0] * duv2[:, 1] - duv2[:, 0] * duv1[:, 1]
        ok = np.abs(det) > 1e-14
        dpdu = np.zeros_like(e1)
        if np.any(ok):
            dpdu[ok] = (e1[ok] * duv2[ok, 1:2] - e2[ok] * duv1[ok, 1:2]) / det[ok, None]
        tangent = dpdu
        tangent[~ok] = e1[~ok]
    else:
        tangent = e1.copy()
    # 投影到切平面并归一化
    tangent = tangent - nrm * np.sum(tangent * nrm, axis=1, keepdims=True)
    # 投影退化（切向与法线平行）时换一条边
    bad = np.linalg.norm(tangent, axis=1) < 1e-12
    if np.any(bad):
        alt = e2[bad] - nrm[bad] * np.sum(e2[bad] * nrm[bad], axis=1, keepdims=True)
        tangent[bad] = alt
    tangent = _normalize(tangent)
    bitangent = np.cross(nrm, tangent)

    # 坐标变换：按判定结果减偏移（见 SampleOptions.origin 说明），可选 Y-up
    pos_out = pos - opts.subtract
    t_out, b_out, n_out = tangent, bitangent, nrm
    if opts.y_up:
        pos_out = _yup(pos_out)
        t_out, b_out, n_out = _yup(tangent), _yup(bitangent), _yup(nrm)

    quat = _quat_from_frames(t_out, b_out, n_out)

    s_tan = opts.spacing * opts.overlap
    s_nor = max(opts.spacing * 0.08, 1e-4)
    opacity_logit = math.log(opts.opacity / (1.0 - opts.opacity))

    rec = np.zeros(total, dtype=RECORD_DTYPE)
    rec["x"], rec["y"], rec["z"] = pos_out[:, 0], pos_out[:, 1], pos_out[:, 2]
    rec["nx"], rec["ny"], rec["nz"] = n_out[:, 0], n_out[:, 1], n_out[:, 2]
    f_dc = (colors - 0.5) / SH_C0
    rec["f_dc_0"], rec["f_dc_1"], rec["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    rec["opacity"] = opacity_logit
    rec["scale_0"] = math.log(s_tan)
    rec["scale_1"] = math.log(s_tan)
    rec["scale_2"] = math.log(s_nor)
    rec["rot_0"], rec["rot_1"], rec["rot_2"], rec["rot_3"] = (
        quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3])
    return rec


# --------------------------------------------------------------------------
# 主转换流程（分块写临时二进制，最后拼 PLY 头，避免全部高斯常驻内存）
# --------------------------------------------------------------------------

@dataclass
class ConvertResult:
    ply_path: Path
    sog_path: Path | None
    sidecar_path: Path
    gaussian_count: int
    effective_spacing: float
    bounds_min: list[float]
    bounds_max: list[float]
    stats: dict


def _filter_min_z(mesh: Mesh, min_z: float | None) -> Mesh:
    """丢弃质心低于 min_z 的三角形（裁瓦片裙边用）。"""
    if min_z is None or mesh.tri_count == 0:
        return mesh
    cz = mesh.positions[mesh.tri_v][:, :, 2].mean(axis=1)
    keep = cz >= min_z
    if keep.all():
        return mesh
    return Mesh(positions=mesh.positions, uvs=mesh.uvs, normals=mesh.normals,
                vertex_colors=mesh.vertex_colors,
                tri_v=mesh.tri_v[keep], tri_vt=mesh.tri_vt[keep],
                tri_vn=mesh.tri_vn[keep], tri_mat=mesh.tri_mat[keep],
                materials=mesh.materials, source=mesh.source)


MeshLoader = Callable[[], "Mesh | list[Mesh] | None"]


def _normalize_mesh_items(items) -> list[tuple[str, MeshLoader]]:
    """统一网格输入：Path（OBJ）或 (名称, loader)；loader 返回 Mesh/列表/None。"""
    out: list[tuple[str, MeshLoader]] = []
    for item in items:
        if isinstance(item, (str, Path)):
            path = Path(item)
            out.append((path.name, lambda path=path: load_obj(path)))
        else:
            name, loader = item
            out.append((str(name), loader))
    return out


def _load_mesh_item(loader: MeshLoader, min_z: float | None) -> list[Mesh]:
    loaded = loader()
    if loaded is None:
        return []
    meshes = loaded if isinstance(loaded, list) else [loaded]
    return [_filter_min_z(m, min_z) for m in meshes
            if m is not None and m.tri_count > 0 and len(m.positions) > 0]


def convert_meshes(mesh_items, out_ply: Path, opts: SampleOptions,
                   max_gaussians: int, meta: dict,
                   progress=None) -> ConvertResult:
    """两遍处理：第一遍统计总面积定采样数，第二遍逐文件采样写临时块。

    mesh_items 每项为 OBJ 路径，或 (名称, loader)；纯 OSGB 后端用 loader
    在两遍中各解析一次，避免全数据集网格常驻内存。空瓦片 loader 返回
    空列表，会被跳过。
    """
    items = _normalize_mesh_items(mesh_items)
    t0 = time.time()
    # 第一遍：面积与源包围盒（逐文件加载后释放，不常驻）
    per_file_area: list[float] = []
    per_file_tris: list[int] = []
    src_min = np.full(3, np.inf)
    src_max = np.full(3, -np.inf)
    empty_items = 0
    for i, (name, loader) in enumerate(items):
        meshes = _load_mesh_item(loader, opts.min_z)
        area = 0.0
        tris = 0
        for mesh in meshes:
            area += float(triangle_areas(mesh).sum())
            tris += mesh.tri_count
            src_min = np.minimum(src_min, mesh.positions.min(axis=0))
            src_max = np.maximum(src_max, mesh.positions.max(axis=0))
        if not meshes:
            empty_items += 1
        per_file_area.append(area)
        per_file_tris.append(tris)
        if progress:
            progress(f"扫描网格 {i + 1}/{len(items)}: {name} "
                     f"({tris} 三角形, 面积 {area:.2f} m²)")
        del meshes
    if empty_items:
        log(f"  跳过 {empty_items} 个无几何的空瓦片/文件。")

    total_area = float(sum(per_file_area))
    if total_area <= 0:
        raise ValueError("网格总面积为 0，无法采样（检查模型单位是否为米、几何是否退化）。")
    desired = int(round(total_area / (opts.spacing ** 2)))
    target = min(desired, max_gaussians) if max_gaussians > 0 else desired
    target = max(target, 1)
    effective_spacing = math.sqrt(total_area / target)
    if target < desired:
        log(f"[提示] 按间距 {opts.spacing} m 需要约 {desired:,} 个高斯，"
            f"超过上限 {max_gaussians:,}，实际间距放宽到 {effective_spacing:.4f} m。"
            "想更接近原模型请调大 --max-gaussians（文件也会变大）。")
    log(f"总表面积 {total_area:.2f} m²，目标高斯数 {target:,}，"
        f"有效间距 {effective_spacing:.4f} m")

    # 按文件面积分配配额
    file_counts = allocate_counts(np.array(per_file_area), target)

    out_ply.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="osgb2gs_", suffix=".bin",
                                        dir=str(out_ply.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    # 坐标原点判定：几何坐标若已是相对 SRSOrigin 的本地坐标（ContextCapture
    # 惯例，量级几千米内）就不能再减 origin，否则整体错位几十万米；
    # 若几何存的是绝对投影坐标（量级几十万米、减 origin 后明显变小）才减。
    center = (src_min + src_max) / 2.0
    if opts.subtract_mode == "force":
        subtract = opts.origin.copy()
    elif opts.subtract_mode == "never" or not np.any(opts.origin):
        subtract = np.zeros(3)
    elif np.max(np.abs(center)) > 20000 and \
            np.max(np.abs(center - opts.origin)) < np.max(np.abs(center)) * 0.5:
        subtract = opts.origin.copy()
    else:
        subtract = np.zeros(3)
    log(f"源坐标包围盒中心 {np.round(center, 1).tolist()}，"
        f"origin_offset {opts.origin.tolist()}，"
        f"{'几何为绝对坐标，采样时减 origin' if np.any(subtract) else '几何已是本地坐标，不减 origin'}；"
        "真实坐标 = PLY 坐标 + origin_offset。")
    sample_opts = SampleOptions(
        spacing=effective_spacing, overlap=opts.overlap, opacity=opts.opacity,
        origin=opts.origin, subtract_mode=opts.subtract_mode, subtract=subtract,
        min_z=opts.min_z,
        y_up=opts.y_up, uv_wrap=opts.uv_wrap, seed=opts.seed)

    written = 0
    out_min = np.full(3, np.inf)
    out_max = np.full(3, -np.inf)
    color_sum = np.zeros(3)
    tri_offset = 0
    try:
        with open(tmp_path, "wb") as tmp:
            for i, (name, loader) in enumerate(items):
                if file_counts[i] == 0:
                    continue
                meshes = _load_mesh_item(loader, opts.min_z)
                mesh_areas = [float(triangle_areas(m).sum()) for m in meshes]
                mesh_counts = allocate_counts(np.array(mesh_areas),
                                              int(file_counts[i]))
                for mesh, mesh_count in zip(meshes, mesh_counts):
                    if mesh_count == 0:
                        tri_offset += mesh.tri_count
                        continue
                    areas = triangle_areas(mesh)
                    counts = allocate_counts(areas, int(mesh_count))
                    # 大网格分块采样，控制单块内存（约 50 万高斯/块）
                    chunk_tris = 200_000
                    for start in range(0, mesh.tri_count, chunk_tris):
                        sub_counts = counts[start:start + chunk_tris]
                        if sub_counts.sum() == 0:
                            continue
                        sub_mesh = Mesh(
                            positions=mesh.positions, uvs=mesh.uvs,
                            normals=mesh.normals, vertex_colors=mesh.vertex_colors,
                            tri_v=mesh.tri_v[start:start + chunk_tris],
                            tri_vt=mesh.tri_vt[start:start + chunk_tris],
                            tri_vn=mesh.tri_vn[start:start + chunk_tris],
                            tri_mat=mesh.tri_mat[start:start + chunk_tris],
                            materials=mesh.materials, source=mesh.source)
                        rec = sample_mesh(sub_mesh, sub_counts, sample_opts,
                                          tri_offset=tri_offset + start)
                        rec.tofile(tmp)
                        written += len(rec)
                        if len(rec):
                            xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1)
                            out_min = np.minimum(out_min, xyz.min(axis=0))
                            out_max = np.maximum(out_max, xyz.max(axis=0))
                            rgb = np.stack([rec["f_dc_0"], rec["f_dc_1"], rec["f_dc_2"]],
                                           axis=1) * SH_C0 + 0.5
                            color_sum += rgb.sum(axis=0)
                    tri_offset += mesh.tri_count
                if progress:
                    progress(f"采样 {i + 1}/{len(items)}: {name}，"
                             f"累计 {written:,} 个高斯")
                del meshes

        # 拼装 PLY：头 + 临时二进制块
        header = build_ply_header(written, opts, meta, effective_spacing)
        with open(out_ply, "wb") as out, open(tmp_path, "rb") as tmp:
            out.write(header.encode("ascii"))
            shutil.copyfileobj(tmp, out, length=8 * 1024 * 1024)
    finally:
        tmp_path.unlink(missing_ok=True)

    stats = {
        "total_area_m2": total_area,
        "desired_gaussians_at_spacing": desired,
        "gaussian_count": written,
        "effective_spacing_m": effective_spacing,
        "source_bounds_min": src_min.tolist(),
        "source_bounds_max": src_max.tolist(),
        "output_bounds_min": out_min.tolist(),
        "output_bounds_max": out_max.tolist(),
        "mean_rgb": (color_sum / max(written, 1)).tolist(),
        "elapsed_sec": round(time.time() - t0, 2),
        "mesh_files": [name for name, _loader in items],
        "mesh_triangles": per_file_tris,
    }
    sidecar = out_ply.with_suffix(".json")
    sidecar_data = {**meta, **stats,
                    "origin_offset": opts.origin.tolist(),
                    "subtracted_from_source": subtract.tolist(),
                    "coordinate_system": "Y-up (x,z,-y) from Z-up source" if opts.y_up
                                         else "Z-up local coordinates; "
                                              "real_world = ply + origin_offset",
                    "ply_file": out_ply.name}
    sidecar.write_text(json.dumps(sidecar_data, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    log(f"已写出 {out_ply}（{written:,} 个高斯，{out_ply.stat().st_size/1e6:.2f} MB）")
    log(f"sidecar: {sidecar}")
    return ConvertResult(ply_path=out_ply, sog_path=None, sidecar_path=sidecar,
                         gaussian_count=written,
                         effective_spacing=effective_spacing,
                         bounds_min=out_min.tolist(), bounds_max=out_max.tolist(),
                         stats=stats)


def build_ply_header(count: int, opts: SampleOptions, meta: dict,
                     effective_spacing: float) -> str:
    origin = opts.origin
    lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment generated by osgb2gs (OSGB textured mesh surface sampling)",
        f"comment coordinate_system {'Y-up' if opts.y_up else 'Z-up'}",
        f"comment origin_offset {origin[0]:.6f} {origin[1]:.6f} {origin[2]:.6f}",
        "comment real_world_coordinate = ply_coordinate + origin_offset"
        + (" (before Y-up rotation)" if opts.y_up else ""),
    ]
    if meta.get("srs"):
        # PLY 注释只写 ASCII，SRS 里的非 ASCII 字符替换掉
        srs_ascii = str(meta["srs"]).encode("ascii", "replace").decode("ascii")
        lines.append(f"comment srs {srs_ascii}")
    lines.append(f"comment sampling_spacing_m {effective_spacing:.6f}")
    lines.append(f"element vertex {count}")
    for name in PLY_FIELDS:
        lines.append(f"property float {name}")
    lines.append("end_header")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# SOG 转换（@playcanvas/splat-transform）
# --------------------------------------------------------------------------

def find_splat_transform() -> list[str] | None:
    here = Path(__file__).resolve().parent
    bases = [here, Path(sys.executable).resolve().parent, Path.cwd()]
    for base in bases:
        # Portable bundle: bundled node.exe + splat-transform CLI entry.
        # This makes .sog work on machines without Node installed.
        node_exe = base / "bin" / "node.exe"
        cli_js = (base / "node_modules" / "@playcanvas" / "splat-transform"
                  / "bin" / "cli.mjs")
        if node_exe.is_file() and cli_js.is_file():
            return [str(node_exe), str(cli_js)]
        # On Windows the extensionless .bin shim is a Unix shell script and
        # cannot be executed directly (WinError 193); prefer the .cmd shim.
        if sys.platform == "win32":
            cands = (base / "node_modules" / ".bin" / "splat-transform.cmd",
                     base / "bin" / "splat-transform.exe")
        else:
            cands = (base / "node_modules" / ".bin" / "splat-transform",
                     base / "bin" / "splat-transform")
        for cand in cands:
            if cand.is_file():
                return [str(cand)]
    exe = shutil.which("splat-transform")
    if exe:
        return [exe]
    npx = shutil.which("npx") or shutil.which("npx.cmd")
    if npx:
        return [npx, "-y", "@playcanvas/splat-transform"]
    return None


def convert_to_sog(ply_path: Path, sog_path: Path) -> Path:
    cmd_base = find_splat_transform()
    if cmd_base is None:
        raise RuntimeError(
            "找不到 splat-transform，也没有 npx。请安装 Node.js 后在本工具目录执行 "
            "`npm install`（会装 @playcanvas/splat-transform），或把打包好的 "
            "splat-transform 可执行文件放到 bin/ 下。PLY 已生成，可先用 PLY 查看。")
    # SOG v2 for compatibility with older viewers (e.g. SplatRoom);
    # v3 is rejected by viewers that only understand meta version <= 2.
    cmd = cmd_base + [str(ply_path), str(sog_path), "-w", "--sog-version", "2"]
    log(f"转换 SOG: {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.stdout.strip():
        log(r.stdout.strip()[-2000:])
    if r.returncode != 0 or not sog_path.is_file():
        tail = (r.stderr or "").strip()[-2000:]
        raise RuntimeError(f"splat-transform 转换 SOG 失败（退出码 {r.returncode}）：{tail}")
    log(f"已写出 {sog_path}（{sog_path.stat().st_size/1e6:.2f} MB）")
    return sog_path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="osgb2gs",
        description="OSGB 无人机航测模型 → 3D 高斯泼溅 .ply / .sog")
    ap.add_argument("input", help="OSGB 数据集文件夹 / metadata.xml / 单个 .osgb / 带纹理 .obj")
    ap.add_argument("-o", "--output", default=None,
                    help="输出 .ply 路径（默认：当前目录下 <输入名>.ply）")
    ap.add_argument("--spacing", type=float, default=0.05,
                    help="采样间距（米），越小越接近原模型、文件越大。默认 0.05")
    ap.add_argument("--max-gaussians", type=int, default=3_000_000,
                    help="最大高斯数上限，超过时自动放宽间距。默认 3000000，0=不限")
    ap.add_argument("--overlap", type=float, default=0.65,
                    help="切向 sigma = 间距 × overlap。默认 0.65")
    ap.add_argument("--opacity", type=float, default=0.99, help="高斯不透明度。默认 0.99")
    ap.add_argument("--y-up", action="store_true",
                    help="输出 Y-up 坐标 (x,z,-y)；默认保持源坐标 Z-up")
    ap.add_argument("--sog", action="store_true", help="同时输出 .sog（需 splat-transform）")
    ap.add_argument("--backend", choices=["pure", "osgconv"], default="pure",
                    help="OSGB 读取后端：pure=纯 Python 解析（默认，无需 osgconv）；"
                         "osgconv=调用 OpenSceneGraph osgconv 回退")
    ap.add_argument("--osgconv", default=None,
                    help="osgconv(.exe) 路径（仅 --backend osgconv 时用）")
    ap.add_argument("--origin", default=None,
                    help="手动指定坐标原点偏移 x,y,z（覆盖 metadata.xml 的 SRSOrigin）")
    ap.add_argument("--uv-wrap", choices=["clamp", "repeat"], default="clamp",
                    help="纹理 UV 越界处理。图集用 clamp（默认），平铺纹理用 repeat")
    ap.add_argument("--scan-only", action="store_true",
                    help="只扫描 OSGB 数据集并报告最细层瓦片，不转换")
    ap.add_argument("--seed", type=int, default=0, help="采样序列种子（默认 0，结果可复现）")
    ap.add_argument("--min-z", type=float, default=None,
                    help="丢弃质心 z 低于此值（本地坐标）的三角形，用于裁掉瓦片边缘"
                         "向下延伸的裙边；默认不裁，保持与源模型一致")
    return ap


def default_output(input_path: Path) -> Path:
    if input_path.is_dir():
        name = input_path.resolve().name or "model"
    elif input_path.name.lower() == "metadata.xml":
        name = input_path.resolve().parent.name or "model"
    else:
        name = input_path.stem
    return Path.cwd() / f"{name}.ply"


def run(args: argparse.Namespace, progress=None) -> ConvertResult | dict:
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"输入不存在: {input_path}")
    if args.spacing <= 0:
        raise ValueError("--spacing 必须为正数（米）。")
    if not (0.0 < args.opacity < 1.0):
        raise ValueError("--opacity 必须在 0 和 1 之间。")

    out_ply = Path(args.output) if args.output else default_output(input_path)
    if out_ply.suffix.lower() != ".ply":
        out_ply = out_ply.with_suffix(".ply")

    is_obj = input_path.is_file() and input_path.suffix.lower() == ".obj"
    meta: dict = {"input": str(input_path), "tool": "osgb2gs 0.1.0"}
    origin = np.zeros(3)

    backend = getattr(args, "backend", "pure") or "pure"
    meta["backend"] = "obj" if is_obj else backend
    if is_obj:
        mesh_items = [input_path]
        meta["input_type"] = "obj"
        if args.scan_only:
            mesh = load_obj(input_path)
            report = {"input_type": "obj", "triangles": mesh.tri_count,
                      "vertices": int(mesh.positions.shape[0]),
                      "area_m2": float(triangle_areas(mesh).sum())}
            log(json.dumps(report, ensure_ascii=False, indent=2))
            return report
        workdir_ctx = None
    else:
        info = scan_osgb_dataset(input_path)
        meta.update({
            "input_type": "osgb",
            "dataset_root": str(info.root),
            "metadata_xml": str(info.metadata_path) if info.metadata_path else None,
            "srs": info.srs,
            "osgb_total_files": len(info.all_osgb),
            "osgb_leaf_files": [str(p) for p in info.leaf_osgb],
        })
        origin = info.origin
        log(f"数据集: {info.root}")
        log(f"  .osgb 文件总数: {len(info.all_osgb)}，最细层 (leaf): {len(info.leaf_osgb)}")
        log(f"  SRS: {info.srs or '(metadata.xml 未提供)'}")
        log(f"  SRSOrigin: {origin.tolist()}")
        if progress:
            progress(f"扫描完成：共 {len(info.all_osgb)} 个 .osgb，"
                     f"最细层 {len(info.leaf_osgb)} 个")
        if args.scan_only:
            report = {**meta, "origin_offset": origin.tolist(),
                      "leaf_count": len(info.leaf_osgb)}
            log(json.dumps(report, ensure_ascii=False, indent=2))
            return report

        if backend == "pure":
            log("后端: 纯 Python 解析（osgb_reader，无需 osgconv）")
            workdir_ctx = None
            mesh_items = [(leaf.name, (lambda leaf=leaf: load_osgb_pure(leaf)))
                          for leaf in info.leaf_osgb]
        else:
            osgconv = find_osgconv(args.osgconv)
            if osgconv is None:
                # 先把扫描结果落盘，方便用户确认 leaf 选择无误
                out_ply.parent.mkdir(parents=True, exist_ok=True)
                scan_json = out_ply.with_suffix(".scan.json")
                scan_json.write_text(json.dumps(
                    {**meta, "origin_offset": origin.tolist()},
                    ensure_ascii=False, indent=2), encoding="utf-8")
                log(f"扫描结果已写入 {scan_json}")
                raise RuntimeError(OSGCONV_MISSING_MSG)
            log(f"后端: osgconv 回退 ({osgconv})")
            workdir_ctx = tempfile.TemporaryDirectory(prefix="osgb2gs_tiles_")
            mesh_items = convert_leaves_with_osgconv(
                info, osgconv, Path(workdir_ctx.name))

    if args.origin:
        parts = [float(p) for p in re.split(r"[,\s]+", args.origin.strip()) if p]
        if len(parts) != 3:
            raise ValueError("--origin 需要 x,y,z 三个数。")
        origin = np.array(parts, dtype=np.float64)
        meta["origin_source"] = "manual --origin"
    elif not is_obj:
        meta["origin_source"] = "metadata.xml SRSOrigin"

    opts = SampleOptions(spacing=args.spacing, overlap=args.overlap,
                         opacity=args.opacity, origin=origin,
                         # 手动指定 --origin 表示几何是绝对坐标、要减；
                         # metadata.xml 的 SRSOrigin 走自动判定（OSGB 几何
                         # 通常已是相对它的本地坐标，不能重复减）
                         subtract_mode="force" if args.origin else "auto", min_z=args.min_z,
                         y_up=args.y_up, uv_wrap=args.uv_wrap, seed=args.seed)
    try:
        result = convert_meshes(mesh_items, out_ply, opts, args.max_gaussians,
                                meta, progress=progress)
    finally:
        if workdir_ctx is not None:
            workdir_ctx.cleanup()

    if args.sog:
        sog_path = out_ply.with_suffix(".sog")
        convert_to_sog(out_ply, sog_path)
        result.sog_path = sog_path
        # 把 sog 信息补进 sidecar
        try:
            data = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
            data["sog_file"] = sog_path.name
            data["sog_size_bytes"] = sog_path.stat().st_size
            result.sidecar_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
