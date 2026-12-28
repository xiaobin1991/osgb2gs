#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
osgb_reader.py —— 纯 Python OSGB（OpenSceneGraph 二进制场景）解析器。

只依赖 numpy + Pillow，不需要 osgconv / OpenSceneGraph 运行时。
面向 ContextCapture / Smart3D / DJI Terra 等倾斜摄影导出的 .osgb 瓦片：
PagedLOD 瓦片树 + Geode/Geometry 网格 + 内嵌 JPEG/PNG 纹理。

实现说明（原创实现，字段顺序参考公开资料与样例实测）：
  - OpenSceneGraph 序列化格式的公开文档与 osgWrappers/serializers/osg/*.cpp
    中各类的字段声明顺序（只参考布局，不复制代码）；
  - docs.3dtiled.iconem.com 的 OSGB 格式说明；
  - 本项目样例（ContextCapture，version 91）逐字节逆向，
    并用 osgconv 写出的 version 161 文件做对照验证。

覆盖范围：
  - 文件头 magic/type/version/attributes/compressor（"0"、zlib，
    个别写入方的 gzip/lzma/bz2 封装按魔数尝试）；
  - binary brackets（attributes bit 4）：未知类按块大小跳过，已知类
    布局不符时也只跳过该对象并警告，不拖垮整文件；无 brackets 时
    遇到不支持的类明确报错，绝不静默产出错误几何；
  - 类：Group、PagedLOD、LOD、Geode、Geometry、MatrixTransform、
    PositionAttitudeTransform、Switch、Billboard、LightSource、Transform、
    Node、StateSet、Material、Texture1D/2D/3D/CubeMap、Image（内嵌
    JPEG/PNG、外部引用自动加载同目录文件、原始像素多格式、DXT1/3/5）、
    TexEnv、CullFace、BlendFunc、ShadeModel、PolygonMode 等常见
    StateAttribute、DefaultUserDataContainer、各类 ValueObject、
    Vertex/ElementBufferObject；
  - version < 112 的内联数组/primitive 特殊格式（id+type code+count+data），
    version >= 112 的普通对象数组（osg::Vec3Array 等）与 primitive 对象；
  - DrawElements UByte/UShort/UInt/UInt64、DrawArrays、DrawArrayLengths，
    GL 三角形/条带/扇形/四边形/四边形条带转索引三角形（点/线丢弃并计数）；
  - 共享对象 id 引用、节点变换矩阵累乘、PagedLOD 子文件引用名；
  - 自适应探测：Image 类名字段、对象列表布局、对象化数组/primitive
    附加字段对齐、内联数组未知 type code（bracket 推导）。

版本差异处理（version 为 OSG SO version：80=3.0，91=3.2，100≈3.4，
131=3.5 开发版，161=3.6）：纹理 swizzle 自 98 起；数组/primitive 对象化
自 112 起；bracket 块大小自 149 起为 int64；Drawable 成为 Node 自 154 起。
真实文件已实测 version 80 / 91 / 100 单瓦片或全量与 161 探针；
112–153 区间（如 DJI Terra 的 version 131）按对象化布局 + brackets
自适应解析，未经真实 DJI 数据验证，见 README 的限制说明。
"""
from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

MAGIC1 = 0x6C910EA1
MAGIC2 = 0x1AFB4545

# GL primitive modes
GL_POINTS = 0x0000
GL_LINES = 0x0001
GL_LINE_LOOP = 0x0002
GL_LINE_STRIP = 0x0003
GL_TRIANGLES = 0x0004
GL_TRIANGLE_STRIP = 0x0005
GL_TRIANGLE_FAN = 0x0006
GL_QUADS = 0x0007
GL_QUAD_STRIP = 0x0008
GL_POLYGON = 0x0009


class OsgbError(Exception):
    """OSGB 解析错误（中文信息，含文件名与偏移）。"""


@dataclass
class TextureImage:
    filename: str = ""
    image: np.ndarray | None = None   # HxWx3 float32 0..1，row0=图像顶部
    embedded_bytes: bytes | None = None
    width: int = 0
    height: int = 0


@dataclass
class GeometryData:
    positions: np.ndarray | None = None      # (V,3) float64，已累乘节点变换
    uvs: np.ndarray | None = None            # (V,2) float64
    normals: np.ndarray | None = None        # (V,3) float64
    colors: np.ndarray | None = None         # (V,3) float64 顶点色
    triangles: np.ndarray | None = None      # (F,3) int64 索引
    texture: TextureImage | None = None
    diffuse: np.ndarray = field(
        default_factory=lambda: np.array([0.8, 0.8, 0.8], dtype=np.float64))
    dropped_primitives: int = 0              # 点/线等被丢弃的 primitive 数


@dataclass
class NodeData:
    class_name: str = ""
    name: str = ""
    children: list = field(default_factory=list)          # NodeData
    geometries: list = field(default_factory=list)        # GeometryData
    paged_files: list = field(default_factory=list)       # PagedLOD 子文件名
    matrix: np.ndarray | None = None                      # 4x4 float64（行向量约定）
    descriptions: list = field(default_factory=list)


@dataclass
class SceneData:
    path: str = ""
    version: int = 0
    attributes: int = 0
    root: NodeData | None = None
    geometries: list = field(default_factory=list)   # 展平的 GeometryData（世界坐标）
    paged_files: list = field(default_factory=list)  # 全部 PagedLOD 子文件引用
    textures: list = field(default_factory=list)     # 全部 TextureImage（去重）
    warnings: list = field(default_factory=list)

    @property
    def vertex_count(self) -> int:
        return sum(int(g.positions.shape[0]) for g in self.geometries
                   if g.positions is not None)

    @property
    def triangle_count(self) -> int:
        return sum(int(g.triangles.shape[0]) for g in self.geometries
                   if g.triangles is not None)


# --------------------------------------------------------------------------
# 数组 type code（version < 112 内联格式）与对象类名 -> numpy dtype/分量数
# type code 取值经样例实测：Vec2Array=15，Vec3Array=16；
# 其余按 OSG Array::Type 枚举顺序推定，未实测的类型会明确报错而非猜测。
# --------------------------------------------------------------------------

_ARRAY_TYPE_CODES = {
    # code: (分量数, numpy 标量 dtype)
    0: (1, np.int8),     # ByteArray
    1: (1, np.uint8),    # UByteArray
    2: (1, np.int16),    # ShortArray
    3: (1, np.uint16),   # UShortArray
    4: (1, np.int32),    # IntArray
    5: (1, np.uint32),   # UIntArray
    6: (1, np.float32),  # FloatArray
    7: (2, np.int8),     # Vec2bArray
    8: (2, np.uint8),    # Vec2ubArray
    9: (2, np.int16),    # Vec2sArray
    10: (2, np.uint16),  # Vec2usArray
    11: (2, np.int32),   # Vec2iArray
    12: (2, np.uint32),  # Vec2uiArray
    13: (2, np.float32),  # Vec2Array（实测为 15，见下修正）
    14: (3, np.float32),
    15: (2, np.float32),  # Vec2Array 实测
    16: (3, np.float32),  # Vec3Array 实测
    17: (4, np.float32),  # Vec4Array 推定
    18: (2, np.float64),  # Vec2dArray 推定
    19: (3, np.float64),  # Vec3dArray 推定
    20: (4, np.float64),  # Vec4dArray 推定
}

_ARRAY_CLASSES = {
    "osg::ByteArray": (1, np.int8), "osg::UByteArray": (1, np.uint8),
    "osg::ShortArray": (1, np.int16), "osg::UShortArray": (1, np.uint16),
    "osg::IntArray": (1, np.int32), "osg::UIntArray": (1, np.uint32),
    "osg::FloatArray": (1, np.float32), "osg::DoubleArray": (1, np.float64),
    "osg::Vec2bArray": (2, np.int8), "osg::Vec2ubArray": (2, np.uint8),
    "osg::Vec2sArray": (2, np.int16), "osg::Vec2usArray": (2, np.uint16),
    "osg::Vec2iArray": (2, np.int32), "osg::Vec2uiArray": (2, np.uint32),
    "osg::Vec2Array": (2, np.float32), "osg::Vec2dArray": (2, np.float64),
    "osg::Vec3bArray": (3, np.int8), "osg::Vec3ubArray": (3, np.uint8),
    "osg::Vec3sArray": (3, np.int16), "osg::Vec3usArray": (3, np.uint16),
    "osg::Vec3iArray": (3, np.int32), "osg::Vec3uiArray": (3, np.uint32),
    "osg::Vec3Array": (3, np.float32), "osg::Vec3dArray": (3, np.float64),
    "osg::Vec4bArray": (4, np.int8), "osg::Vec4ubArray": (4, np.uint8),
    "osg::Vec4sArray": (4, np.int16), "osg::Vec4usArray": (4, np.uint16),
    "osg::Vec4iArray": (4, np.int32), "osg::Vec4uiArray": (4, np.uint32),
    "osg::Vec4Array": (4, np.float32), "osg::Vec4dArray": (4, np.float64),
    "osg::Vec4ubArray": (4, np.uint8),
}

# primitive type code（version < 112）：DrawElementsUInt 实测 54。
# 按 OSG PrimitiveSet::Type 枚举顺序推定其余值。
_PRIM_TYPE_CODES = {
    50: "DrawArrays",
    51: "DrawArrayLengths",
    52: "DrawElementsUByte",
    53: "DrawElementsUShort",
    54: "DrawElementsUInt",   # 实测
    55: "DrawElementsUInt64",
}


class _Reader:
    def __init__(self, data: bytes, path: str):
        self.data = data
        self.pos = 0
        self.path = path
        self.version = 0
        self.attributes = 0
        self.brackets = False
        self.shared: dict[int, object] = {}
        self.shared_arrays: dict[int, np.ndarray] = {}
        # 内联数组/primitive 的 id 是每个 Geometry 内的局部编号
        # （ContextCapture 样例实测：多 Geometry 文件中 id 从 1 重复），
        # 不能用全局共享缓存，否则第二个 Geometry 会错位。
        self.inline_arrays: dict[int, np.ndarray] = {}
        self.inline_primitives: dict[int, tuple] = {}
        self.warnings: list[str] = []
        self.textures: list[TextureImage] = []
        self._texture_ids: set[int] = set()
        self.block_ends: list[int | None] = []

    # -- 基础读取（全部带边界检查） --------------------------------------
    def _need(self, n: int, what: str) -> None:
        if n < 0 or self.pos + n > len(self.data):
            raise OsgbError(
                f"{self.path}: 文件在偏移 {self.pos} 处截断，读取 {what} "
                f"需要 {n} 字节，剩余 {len(self.data) - self.pos} 字节。")

    def read_bytes(self, n: int, what: str = "字节") -> bytes:
        self._need(n, what)
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def skip(self, n: int, what: str = "字段") -> None:
        self._need(n, what)
        self.pos += n

    def u8(self) -> int:
        self._need(1, "uint8")
        v = self.data[self.pos]
        self.pos += 1
        return v

    def bool(self) -> bool:
        return self.u8() != 0

    def i32(self) -> int:
        self._need(4, "int32")
        v = struct.unpack_from("<i", self.data, self.pos)[0]
        self.pos += 4
        return v

    def u32(self) -> int:
        self._need(4, "uint32")
        v = struct.unpack_from("<I", self.data, self.pos)[0]
        self.pos += 4
        return v

    def f32(self) -> float:
        self._need(4, "float32")
        v = struct.unpack_from("<f", self.data, self.pos)[0]
        self.pos += 4
        return v

    def f64(self) -> float:
        self._need(8, "float64")
        v = struct.unpack_from("<d", self.data, self.pos)[0]
        self.pos += 8
        return v

    def string(self) -> str:
        n = self.i32()
        if n < 0 or n > 16 * 1024 * 1024:
            raise OsgbError(
                f"{self.path}: 偏移 {self.pos - 4} 处字符串长度 {n} 不合理，"
                "文件可能已损坏或解析错位。")
        raw = self.read_bytes(n, "字符串")
        return raw.decode("utf-8", "replace")

    def vec(self, count: int, dtype) -> np.ndarray:
        dt = np.dtype(dtype).newbyteorder("<")
        nbytes = count * dt.itemsize
        self._need(nbytes, "数组数据")
        arr = np.frombuffer(self.data, dtype=dt, count=count,
                            offset=self.pos).copy()
        self.pos += nbytes
        return arr

    def block_size(self) -> int:
        """binary bracket 块大小；version>=149 为 int64，否则 int32。
        返回块结束偏移（块大小包含大小字段本身）。"""
        start = self.pos
        if self.version >= 149:
            self._need(8, "bracket 块大小")
            size = struct.unpack_from("<q", self.data, self.pos)[0]
            self.pos += 8
        else:
            size = self.i32()
        if size < 0:
            raise OsgbError(f"{self.path}: 偏移 {start} 处 bracket 块大小为负数 {size}。")
        return start + size

    def bracket_end(self) -> int | None:
        """user/list 字段的 BEGIN_BRACKET：有 brackets 时读块大小。"""
        if self.brackets:
            return self.block_size()
        return None

    def finish_bracket(self, end: int | None, what: str) -> None:
        if end is None:
            return
        if self.pos < end:
            self.warnings.append(
                f"{what} 有 {end - self.pos} 字节未知字段，已按 bracket 跳过")
            self.pos = end
        elif self.pos > end:
            raise OsgbError(
                f"{self.path}: {what} 解析越界（偏移 {self.pos} > 块结束 {end}），"
                "字段布局与本解析器预期不一致。")


def _triangulate(mode: int, indices: np.ndarray) -> tuple[np.ndarray, int]:
    """GL primitive 序列 -> 索引三角形。返回 (triangles, 丢弃的 primitive 数)。"""
    idx = np.asarray(indices, dtype=np.int64).ravel()
    n = len(idx)
    if mode == GL_TRIANGLES:
        m = n // 3 * 3
        return idx[:m].reshape(-1, 3), 0
    if mode == GL_TRIANGLE_STRIP:
        if n < 3:
            return np.zeros((0, 3), dtype=np.int64), 0
        a, b, c = idx[:-2], idx[1:-1], idx[2:]
        tris = np.stack([a, b, c], axis=1)
        # 奇数三角形翻转绕向，保持法线一致
        tris[1::2] = tris[1::2][:, [1, 0, 2]]
        return tris, 0
    if mode == GL_TRIANGLE_FAN or mode == GL_POLYGON:
        if n < 3:
            return np.zeros((0, 3), dtype=np.int64), 0
        tris = np.stack([np.full(n - 2, idx[0]),
                         idx[1:-1], idx[2:]], axis=1)
        return tris, 0
    if mode == GL_QUADS:
        m = n // 4 * 4
        q = idx[:m].reshape(-1, 4)
        tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], axis=0)
        return tris, 0
    if mode == GL_QUAD_STRIP:
        if n < 4:
            return np.zeros((0, 3), dtype=np.int64), 0
        m = n // 2 * 2
        q = idx[:m].reshape(-1, 2)
        a, b = q[:-1], q[1:]
        tris = np.concatenate([
            np.stack([a[:, 0], a[:, 1], b[:, 1]], axis=1),
            np.stack([a[:, 0], b[:, 1], b[:, 0]], axis=1)], axis=0)
        return tris, 0
    # 点 / 线：对表面采样无意义，丢弃并计数
    return np.zeros((0, 3), dtype=np.int64), 1


def _infer_array_spec(data_bytes: int, count: int, expected_comps):
    """由数据字节数推导 (分量数, dtype)：优先期望分量数，其次 4/3/2/1。"""
    if count <= 0 or data_bytes % count:
        return None
    per = data_bytes // count
    candidates = [expected_comps] if expected_comps else [4, 3, 2, 1]
    for comps in candidates:
        if comps and per % comps == 0:
            itemsize = per // comps
            dtype = {1: np.uint8, 2: np.float16, 4: np.float32,
                     8: np.float64}.get(itemsize)
            if dtype is not None:
                return comps, dtype
    return None


def _decode_dxt(raw: bytes, width: int, height: int, kind: int) -> np.ndarray:
    """DXT1/DXT3/DXT5 (S3TC/BC1-BC3) 纯 numpy 解码，返回 HxWx3 float32，
    row0=图像顶部（原始数据为 GL 自下而上行序，解码后翻转）。"""
    bw, bh = (width + 3) // 4, (height + 3) // 4
    block_size = 8 if kind == 1 else 16
    need = bw * bh * block_size
    if len(raw) < need:
        raise OsgbError(
            f"DXT{kind} 纹理数据不足（{len(raw)} 字节，{width}x{height} "
            f"需要 {need}）。")
    blocks = np.frombuffer(raw[:need], dtype=np.uint8).reshape(bh, bw, block_size)
    color = blocks[:, :, block_size - 8:]
    c0 = color[:, :, 0].astype(np.uint16) | (color[:, :, 1].astype(np.uint16) << 8)
    c1 = color[:, :, 2].astype(np.uint16) | (color[:, :, 3].astype(np.uint16) << 8)

    def expand(c):
        r = ((c >> 11) & 31).astype(np.float32) / 31.0
        g = ((c >> 5) & 63).astype(np.float32) / 63.0
        b = (c & 31).astype(np.float32) / 31.0
        return np.stack([r, g, b], axis=-1)

    col0, col1 = expand(c0), expand(c1)
    four = (c0 > c1) | (kind != 1)
    col2 = np.where(four[..., None], (2 * col0 + col1) / 3, (col0 + col1) / 2)
    col3 = np.where(four[..., None], (col0 + 2 * col1) / 3, 0.0)
    palette = np.stack([col0, col1, col2, col3], axis=2)  # bh,bw,4,3
    bits = color[:, :, 4:].astype(np.uint32)
    word = (bits[:, :, 0] | (bits[:, :, 1] << 8)
            | (bits[:, :, 2] << 16) | (bits[:, :, 3] << 24))
    idx = (word[:, :, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    pixels = palette[np.arange(bh)[:, None, None], np.arange(bw)[None, :, None],
                     idx]  # bh,bw,16,3
    img = pixels.reshape(bh, bw, 4, 4, 3).transpose(0, 2, 1, 3, 4)
    img = img.reshape(bh * 4, bw * 4, 3)[:height, :width]
    return np.ascontiguousarray(img[::-1].astype(np.float32))


class _Parser:
    def __init__(self, reader: _Reader):
        self.r = reader

    # -- 对象框架 ---------------------------------------------------------
    def read_object(self):
        """读一个对象：类名 + [bracket] + id + 字段。共享 id 直接返回缓存。"""
        r = self.r
        start = r.pos
        class_name = r.string()
        if len(class_name) > 128 or not class_name.isprintable():
            raise OsgbError(
                f"{r.path}: 偏移 {start} 处类名不合理（长度 {len(class_name)}），"
                "解析可能已错位，拒绝产出可能错误的几何。")
        end = r.bracket_end()
        uid = r.u32()
        if uid in r.shared:
            if end is not None:
                r.pos = end
            return r.shared[uid]
        handler = _CLASS_HANDLERS.get(class_name)
        if handler is None:
            if end is not None:
                r.warnings.append(
                    f"不支持的类 {class_name} 已按 bracket 跳过（文件 {r.path}）")
                r.pos = end
                obj = NodeData(class_name=class_name)
                r.shared[uid] = obj
                return obj
            raise OsgbError(
                f"{r.path}: 不支持的类 {class_name}（偏移 {r.pos}，"
                f"version {r.version}，无 binary brackets 无法跳过）。"
                "请用 --backend osgconv 回退，或提供该文件以便扩展解析器。")
        r.block_ends.append(end)
        try:
            obj = handler(self, class_name)
        except OsgbError as e:
            # 有 brackets 时单个对象布局不符不应拖垮整个文件：
            # 按块尾跳过该对象并警告（几何对象被跳过时警告中可见）。
            if end is None or end > len(r.data):
                raise
            r.warnings.append(
                f"类 {class_name} 解析失败已按 bracket 跳过（{e}）")
            r.pos = end
            obj = NodeData(class_name=class_name)
            r.shared[uid] = obj
            return obj
        finally:
            r.block_ends.pop()
        r.shared[uid] = obj
        r.finish_bracket(end, f"类 {class_name}")
        return obj

    def read_object_field(self):
        """object 字段：bool present + 对象。"""
        if self.r.bool():
            return self.read_object()
        return None

    def read_user_list(self, item_reader):
        """user 列表字段：bool + count + [bracket] + items。"""
        r = self.r
        if not r.bool():
            return []
        count = r.u32()
        end = r.bracket_end()
        items = [item_reader() for _ in range(count)]
        r.finish_bracket(end, "user 列表")
        return items

    # -- 基类字段 ---------------------------------------------------------
    def read_object_base(self, obj) -> None:
        r = self.r
        obj.name = r.string()
        r.i32()  # DataVariance
        udc = self.read_object_field()  # UserDataContainer
        if udc is not None and hasattr(obj, "descriptions"):
            obj.descriptions = getattr(udc, "descriptions", []) or []

    def read_node_base(self, node: NodeData) -> None:
        r = self.r
        # InitialBound user: bool + center Vec3d + radius double
        if r.bool():
            end = r.bracket_end()
            r.skip(8 * 4, "InitialBound")
            r.finish_bracket(end, "InitialBound")
        # Update/Event/Cull/ComputeBoundingSphere 回调（object 字段）
        for _ in range(4):
            self.read_object_field()
        r.bool()   # CullingActive
        r.u32()    # NodeMask
        ss = self.read_object_field()  # Node 的 StateSet
        if ss is not None:
            node._stateset = ss  # type: ignore[attr-defined]

    def read_children(self, node: NodeData) -> None:
        # 子节点可能是 Node，也可能是 Geometry（version>=154 Drawable
        # 成为 Node 后 Geometry 直接挂在 Group 下）。
        for child in self.read_user_list(self.read_object):
            if isinstance(child, GeometryData):
                node.geometries.append(child)
            elif isinstance(child, NodeData):
                node.children.append(child)

    def _peek_string(self, pos: int):
        """窥探 pos 处的长度前缀字符串，返回 (字符串, 结束偏移) 或 None。"""
        r = self.r
        if pos + 4 > len(r.data):
            return None
        n = struct.unpack_from("<i", r.data, pos)[0]
        if n < 0 or n > 256 or pos + 4 + n > len(r.data):
            return None
        raw = r.data[pos + 4:pos + 4 + n]
        try:
            return raw.decode("utf-8"), pos + 4 + n
        except UnicodeDecodeError:
            return None

    def read_object_maybe_field(self):
        """自适应读对象：兼容 bool+对象 与 直接对象 两种字段布局。"""
        r = self.r
        peeked = self._peek_string(r.pos)
        if peeked and peeked[0].startswith("osg"):
            return self.read_object()
        if r.pos < len(r.data) and r.data[r.pos] in (0, 1):
            peeked = self._peek_string(r.pos + 1)
            if r.data[r.pos] == 0 or (peeked and peeked[0].startswith("osg")):
                return self.read_object_field()
        return self.read_object()

    def read_object_list_adaptive(self) -> list:
        """自适应读对象列表：兼容 count+对象、bool+count+[bracket]+对象。"""
        r = self.r
        # bool + count 布局：首字节 0/1 且其后 count 合理、再后是类名/bool
        if r.pos + 5 <= len(r.data) and r.data[r.pos] in (0, 1):
            count = struct.unpack_from("<I", r.data, r.pos + 1)[0]
            if count <= 100000:
                after = r.pos + 5
                peeked = self._peek_string(after)
                bracketed = False
                if r.brackets and after + 4 <= len(r.data):
                    size = struct.unpack_from("<i", r.data, after)[0]
                    bracketed = 0 < size <= len(r.data) - after
                if count == 0 or bracketed or (
                        peeked and peeked[0].startswith("osg")) or (
                        after < len(r.data) and r.data[after] in (0, 1)):
                    return self.read_user_list(self.read_object_maybe_field)
        count = r.u32()
        if count > 100000:
            raise OsgbError(
                f"{r.path}: 偏移 {r.pos - 4} 处对象列表 count={count} 不合理，"
                "解析可能已错位。")
        end = r.bracket_end()
        items = [self.read_object_maybe_field() for _ in range(count)]
        r.finish_bracket(end, "对象列表")
        return items

    # -- 具体类 -----------------------------------------------------------
    def cls_node(self, class_name: str) -> NodeData:
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        return node

    def cls_group(self, class_name: str) -> NodeData:
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self.read_children(node)
        return node

    def cls_lod(self, class_name: str) -> NodeData:
        # 独立 LOD 的 wrapper 含 Group（Children 在 LOD 字段之前）
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self.read_children(node)
        self._read_lod_fields(node)
        return node

    def _read_lod_fields(self, node: NodeData) -> None:
        r = self.r
        r.i32()  # CenterMode
        if r.bool():  # UserCenter user: Vec3d + radius（无 bracket，实测）
            r.skip(8 * 4, "UserCenter")
        r.i32()  # RangeMode
        # RangeList user: count + [bracket] + (min,max) float 对
        if r.bool():
            count = r.u32()
            end = r.bracket_end()
            r.skip(count * 8, "RangeList")
            r.finish_bracket(end, "RangeList")

    def cls_pagedlod(self, class_name: str) -> NodeData:
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self._read_lod_fields(node)
        if r.version >= 112:
            r.bool()  # 112+ 新增的默认 true 标志（实测 version 161）
        # DatabasePath user: bool + string
        if r.bool():
            r.string()
        if r.version >= 112:
            r.u32()   # NumChildrenThatCannotBeExpired
            r.bool()  # DisableExternalChildrenPaging
        else:
            r.bool()
            r.bool()
        # RangeDataList user: count + [bracket] + 文件名字符串
        node.paged_files = [s for s in self.read_user_list(r.string) if s]
        # PriorityList: count + [bracket] + (offset,scale) float 对（无 user bool）
        count = r.u32()
        end = r.bracket_end()
        r.skip(count * 8, "PriorityList")
        r.finish_bracket(end, "PriorityList")
        self.read_children(node)
        return node

    def cls_geode(self, class_name: str) -> NodeData:
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        # Drawables user: count + [bracket] + Geometry 对象
        drawables = self.read_user_list(self.read_object)
        for d in drawables:
            if isinstance(d, GeometryData):
                node.geometries.append(d)
            elif isinstance(d, NodeData):
                node.children.append(d)
        return node

    def cls_matrix_transform(self, class_name: str) -> NodeData:
        # wrapper 继承链含 Group：Children 在 Transform/Matrix 字段之前
        # （version 161 探针实测；此前误读导致子节点丢失）。
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self.read_children(node)
        r.i32()  # Transform::ReferenceFrame
        end = r.bracket_end()  # Matrix user 字段的 bracket（无 present bool，实测）
        # Matrix: 16 个 double（行向量约定，OSG Matrixd）。
        # attributes bit 1（UseFloatMatrix）时为 16 个 float。
        if r.attributes & 0x2:
            m = r.vec(16, np.float32).astype(np.float64)
        else:
            m = r.vec(16, np.float64)
        node.matrix = m.reshape(4, 4)
        r.finish_bracket(end, "MatrixTransform.Matrix")
        return node

    def cls_transform(self, class_name: str) -> NodeData:
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self.read_children(node)
        self.r.i32()  # ReferenceFrame
        return node

    def cls_position_attitude_transform(self, class_name: str) -> NodeData:
        # wrapper 含 Group：Children 在前，随后 Position/Attitude/Scale/
        # PivotPoint（Vec3d/Quat/Vec3d/Vec3d）与 ReferenceFrame。
        # 合成文件验证；真实文件若字段顺序不同，有 brackets 时可跳过。
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self.read_children(node)
        position = r.vec(3, np.float64)
        quat = r.vec(4, np.float64)  # x, y, z, w
        scale = r.vec(3, np.float64)
        pivot = r.vec(3, np.float64)
        r.i32()  # ReferenceFrame
        x, y, z, w = quat
        n = np.sqrt(x * x + y * y + z * z + w * w)
        if n > 1e-12:
            x, y, z, w = x / n, y / n, z / n, w / n
        # 列向量约定旋转矩阵，转置为 OSG 行向量约定
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]).T
        m = np.eye(4)
        m[:3, :3] = np.diag(scale) @ rot
        # p' = (p - pivot) * S * R + position（行向量）
        m[3, :3] = position - pivot @ m[:3, :3]
        node.matrix = m
        return node

    def cls_switch(self, class_name: str) -> NodeData:
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self.read_children(node)
        # ValueList user: bool + count + [bracket] + bool 序列
        if r.bool():
            count = r.u32()
            end = r.bracket_end()
            r.skip(count, "Switch ValueList")
            r.finish_bracket(end, "Switch ValueList")
        r.bool()  # NewChildDefaultValue
        return node

    def cls_billboard(self, class_name: str) -> NodeData:
        # Geode 子类：Drawables 在前，随后 Mode/Axis/Normal/PositionList
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        for d in self.read_user_list(self.read_object):
            if isinstance(d, GeometryData):
                node.geometries.append(d)
        r.i32()  # Mode
        r.vec(3, np.float32)  # Axis
        r.vec(3, np.float32)  # Normal
        if r.bool():  # PositionList user
            count = r.u32()
            end = r.bracket_end()
            r.skip(count * 12, "Billboard PositionList")
            r.finish_bracket(end, "Billboard PositionList")
        return node

    def cls_light_source(self, class_name: str) -> NodeData:
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        self.read_node_base(node)
        self.read_children(node)
        self.read_object_field()  # Light
        r.i32()   # ReferenceFrame
        r.bool()  # CullingActive
        return node

    # -- StateSet / 材质 / 纹理 -------------------------------------------
    def cls_stateset(self, class_name: str) -> dict:
        r = self.r
        ss: dict = {"name": "", "material": None, "texture": None}
        holder = NodeData()
        self.read_object_base(holder)
        ss["name"] = holder.name

        def read_mode_list():
            def entry():
                r.u32()  # GL mode
                r.i32()  # value
            self.read_user_list(entry)

        def read_attribute_list():
            def entry():
                obj = self.read_object()
                r.i32()  # Value (ON/OFF/...)
                return obj
            return self.read_user_list(entry)

        def read_texture_mode_list():
            def unit():
                # 每个 texture unit 是 count + [bracket] + entries（无 user bool）
                count = r.u32()
                end = r.bracket_end()
                for _ in range(count):
                    r.u32()  # GL mode
                    r.i32()  # value
                r.finish_bracket(end, "TextureModeList unit")
            self.read_user_list(unit)

        def read_texture_attribute_list():
            def unit():
                count = r.u32()
                end = r.bracket_end()
                objs = []
                for _ in range(count):
                    obj = self.read_object()
                    r.i32()  # Value
                    objs.append(obj)
                r.finish_bracket(end, "TextureAttributeList unit")
                return objs
            return self.read_user_list(unit)

        read_mode_list()
        attrs = read_attribute_list()
        read_texture_mode_list()
        tex_units = read_texture_attribute_list()
        for a in attrs:
            if isinstance(a, dict) and a.get("kind") == "material":
                ss["material"] = a
        for unit in tex_units:
            for a in unit or []:
                if isinstance(a, TextureImage):
                    ss["texture"] = a
        if r.version >= 112:
            # UniformList / DefineList user 字段：靠 bracket 跳过内容
            for _ in range(2):
                if r.bool():
                    end = r.bracket_end()
                    if end is None:
                        raise OsgbError(
                            f"{r.path}: StateSet 含 Uniform/Define 列表且无 "
                            "brackets，纯解析器暂不支持，请用 --backend osgconv。")
                    r.pos = end
            for _ in range(3):
                r.bool()
            r.i32()      # RenderingHint
            r.i32()      # BinNumber
            r.string()   # BinName
            r.bool()     # NestRenderBins
            for _ in range(3):
                self.read_object_field()
        else:
            # version < 112 的 StateSet 在列表后有 3 个标志字节
            # （共享 StateSet 引用时不重复写，实测样例）
            for _ in range(3):
                r.bool()
        return ss

    def _read_state_attribute_base(self) -> None:
        holder = NodeData()
        self.read_object_base(holder)
        # StateAttribute 的 Update/Event 回调
        self.read_object_field()
        self.read_object_field()

    def cls_material(self, class_name: str) -> dict:
        r = self.r
        self._read_state_attribute_base()
        r.i32()  # ColorMode
        colors = {}
        for key in ("ambient", "diffuse", "specular", "emission"):
            if r.bool():  # user（无 bracket，实测）
                r.bool()  # front/back 标志（实测恒为 1）
                front = r.vec(4, np.float32)
                r.vec(4, np.float32)  # back
                colors[key] = front[:3].astype(np.float64)
        if r.bool():  # Shininess user（无 bracket，实测）
            r.bool()
            r.f32()
            r.f32()
        return {"kind": "material",
                "diffuse": colors.get("diffuse",
                                      np.array([0.8, 0.8, 0.8]))}

    def cls_simple_attribute(self, class_name: str) -> dict:
        """TexEnv / CullFace / BlendFunc / ShadeModel 等简单 StateAttribute。"""
        r = self.r
        self._read_state_attribute_base()
        name = class_name.rsplit("::", 1)[-1]
        if name == "TexEnv":
            r.i32()                 # Mode
            r.vec(4, np.float32)    # Color
        elif name == "CullFace":
            r.i32()                 # Mode
        elif name == "ShadeModel":
            r.i32()                 # Mode
        elif name == "BlendFunc":
            r.i32()                 # SourceRGB
            r.i32()                 # DestinationRGB
            r.i32()                 # SourceAlpha
            r.i32()                 # DestinationAlpha
            r.vec(4, np.float32)    # ConstantColor
        elif name == "BlendColor":
            r.vec(4, np.float32)
        elif name == "Depth":
            r.i32()
            r.bool()
            r.f64()
            r.f64()
        elif name == "AlphaFunc":
            r.i32()
            r.f32()
        elif name == "PolygonMode":
            r.i32()  # Face
            r.i32()  # ModeFront
            if r.version >= 112:
                r.i32()  # ModeBack
        elif name in ("LineWidth", "FrontFace", "LogicOp", "BlendEquation"):
            r.i32() if name != "LineWidth" else r.f32()
            if name == "BlendEquation" and r.version >= 112:
                r.i32()  # EquationAlpha
        elif name == "Point":
            r.f32()                 # Size
            r.vec(3, np.float32)    # SizeAttenuation
            r.f32()                 # MinSize
            r.f32()                 # MaxSize
            r.f32()                 # FadeThresholdSize
        elif name == "PolygonOffset":
            r.f32()
            r.f32()
        elif name == "ColorMask":
            for _ in range(4):
                r.bool()
        elif name == "LightModel":
            r.vec(4, np.float32)    # AmbientIntensity
            r.i32()                 # ColorControl
            r.bool()                # LocalViewer
            r.bool()                # TwoSided
        elif name == "Hint":
            r.i32()
            r.i32()
        elif name == "Scissor":
            for _ in range(4):
                r.i32()
        elif name == "Stencil":
            for _ in range(6):
                r.i32()
        elif name == "TexGen":
            r.i32()  # Mode
            for _ in range(4):  # PlaneS/T/R/Q user: bool + Vec4d
                if r.bool():
                    r.vec(4, np.float64)
        elif name == "ClipPlane":
            r.i32()
            r.vec(4, np.float64)
        else:
            raise OsgbError(f"{r.path}: 不支持的 StateAttribute 类 {class_name}。")
        return {"kind": name.lower()}

    def cls_texture2d(self, class_name: str) -> TextureImage:
        r = self.r
        self._read_state_attribute_base()
        # Texture 基类：WrapS/T/R、Min/Mag filter 均为 user bool + GLenum
        for _ in range(5):
            if r.bool():
                r.u32()
        r.f32()   # MaxAnisotropy
        r.bool()  # UseHardwareMipMapGeneration
        r.bool()  # UnRefImageDataAfterApply
        r.bool()  # ClientStorageHint
        r.bool()  # ResizeNonPowerOfTwoHint
        r.vec(4, np.float64)  # BorderColor (Vec4d)
        r.i32()   # BorderWidth
        r.i32()   # InternalFormatMode
        r.bool()
        r.bool()
        r.bool()
        r.bool()  # ShadowComparison
        r.u32()   # ShadowCompareFunc
        r.u32()   # ShadowTextureMode
        r.f32()   # ShadowAmbient
        if 98 <= r.version < 112:
            r.bool()  # version 100 实测的附加标志
        if r.version >= 98:
            # Swizzle user: bool + 字符串（如 "RGBA"）
            if r.bool():
                r.string()
            if r.version >= 112:
                r.u32()  # InternalFormat
                r.f32()  # MinLOD
                r.f32()  # MaxLOD
        # Image 字段：bool + Image（CubeMap 有 6 个面，只取第一个可用面）
        n_images = 6 if class_name.endswith("TextureCubeMap") else 1
        tex = TextureImage()
        for _ in range(n_images):
            if r.bool():
                img = self._read_image()
                if tex.image is None and img.image is not None:
                    tex = img
        # Texture2D 尾部字段（TextureWidth/Height/NumMipmapLevels 等）：
        # version 91 样例实测 34 字节；112+ 长度随字段增减（161 探针实测
        # 8/14 字节），有 brackets 时直接跳到块尾，无 brackets 时明确报错。
        if r.version >= 112 or r.brackets:
            end = r.block_ends[-1] if r.block_ends else None
            if end is None:
                raise OsgbError(
                    f"{r.path}: version {r.version} 的 Texture2D 无 binary "
                    "brackets，尾部字段长度不确定，纯解析器拒绝猜测；"
                    "请用 --backend osgconv 回退。")
            if r.pos > end:
                raise OsgbError(
                    f"{r.path}: Texture2D 解析越界（偏移 {r.pos} > 块结束 {end}）。")
            if r.pos < end:
                r.pos = end
        elif r.version < 91:
            r.skip(8, "Texture2D 尾部字段")
            self.read_object_field()  # UserDataContainer（version 80 实测）
        else:
            r.skip(34, "Texture2D 尾部字段")
        if id(tex) not in r._texture_ids:
            r._texture_ids.add(id(tex))
            r.textures.append(tex)
        return tex

    def _read_image(self) -> TextureImage:
        r = self.r
        # Image 类名字段自适应：version>=112 / brackets 时有，
        # 旧版无；窥探字符串决定，不靠版本猜。
        peeked = self._peek_string(r.pos)
        if peeked and peeked[0] == "osg::Image":
            r.string()
        uid = r.u32()
        if uid in r.shared:
            return r.shared[uid]  # type: ignore[return-value]
        tex = TextureImage()
        self._read_image_body(tex)
        r.shared[uid] = tex
        return tex

    def cls_image(self, class_name: str) -> TextureImage:
        # Image 作为独立对象出现（类名/id 已由 read_object 读掉）
        tex = TextureImage()
        self._read_image_body(tex)
        return tex

    def _read_image_body(self, tex: TextureImage) -> None:
        r = self.r
        tex.filename = r.string()
        r.i32()  # WriteHint
        data_kind = r.i32()  # 0=原始像素 1=内嵌图像文件 2=外部引用
        if data_kind == 1:
            size = r.i32()
            blob = r.read_bytes(size, "内嵌纹理图像")
            tex.embedded_bytes = blob
            self._decode_embedded(tex, blob)
        elif data_kind == 0:
            self._read_raw_image(tex)
        elif data_kind == 2:
            r.i32()  # 外部引用占位
            self._load_external_texture(tex)
        else:
            raise OsgbError(
                f"{r.path}: Image 数据类型 {data_kind} 不支持（文件 {tex.filename!r}）。")

    def _load_external_texture(self, tex: TextureImage) -> None:
        """外部纹理引用：尝试在 .osgb 同目录/相对路径加载真实图片文件。"""
        r = self.r
        candidates = []
        if tex.filename:
            base = Path(r.path).parent
            candidates.append(base / tex.filename)
            candidates.append(base / Path(tex.filename).name)
            candidates.append(base.parent / Path(tex.filename).name)
        for cand in candidates:
            try:
                if cand.is_file():
                    blob = cand.read_bytes()
                    tex.embedded_bytes = blob
                    self._decode_embedded(tex, blob)
                    return
            except Exception:  # noqa: BLE001 - 加载失败退化为材质色并警告
                break
        r.warnings.append(
            f"纹理 {tex.filename!r} 为外部引用且同目录未找到该文件，"
            "颜色将退化为材质色")

    def _decode_embedded(self, tex: TextureImage, blob: bytes) -> None:
        try:
            with Image.open(io.BytesIO(blob)) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            tex.image = arr
            tex.height, tex.width = arr.shape[0], arr.shape[1]
        except Exception as e:  # noqa: BLE001
            raise OsgbError(
                f"{self.r.path}: 内嵌纹理 {tex.filename!r} 解码失败: {e}") from e

    def _read_raw_image(self, tex: TextureImage) -> None:
        r = self.r
        r.i32()  # origin
        s, t, _depth = r.i32(), r.i32(), r.i32()
        internal_format = r.i32()
        pixel_format = r.i32()
        data_type = r.i32()
        packing = r.i32()
        r.i32()  # allocationMode
        size = r.i32()
        raw = r.read_bytes(size, "原始像素数据")
        tex.width, tex.height = s, t
        if s <= 0 or t <= 0:
            raise OsgbError(f"{r.path}: 原始像素纹理尺寸不合理 {s}x{t}。")
        # DXT/S3TC 压缩纹理（internalFormat 或 pixelFormat 标记）
        dxt = {0x83F0: 1, 0x83F1: 1, 0x83F2: 3, 0x83F3: 5}.get(
            internal_format) or {0x83F0: 1, 0x83F1: 1, 0x83F2: 3,
                                 0x83F3: 5}.get(pixel_format)
        if dxt:
            tex.image = _decode_dxt(raw, s, t, dxt)
            return
        # GL 像素格式 -> 通道数；行序为自下而上，需翻转
        channels = {0x1903: 1, 0x1906: 1, 0x8227: 2, 0x1907: 3, 0x1908: 4,
                    0x80E0: 3, 0x80E1: 4, 0x1909: 1, 0x190A: 2}.get(pixel_format)
        dtype = {0x1400: np.int8, 0x1401: np.uint8, 0x1402: np.int16,
                 0x1403: np.uint16, 0x1404: np.int32, 0x1405: np.uint32,
                 0x1406: np.float32, 0x140B: np.float16}.get(data_type)
        if channels is None or dtype is None:
            raise OsgbError(
                f"{r.path}: 原始像素纹理格式不支持（pixelFormat=0x{pixel_format:x}, "
                f"dataType=0x{data_type:x}, {s}x{t}），请用 --backend osgconv。")
        itemsize = np.dtype(dtype).itemsize
        row_bytes = s * channels * itemsize
        align = packing if packing in (1, 2, 4, 8) else 1
        stride = (row_bytes + align - 1) // align * align
        if size < stride * (t - 1) + row_bytes:
            raise OsgbError(
                f"{r.path}: 原始像素数据不足（{size} 字节，{s}x{t} 需要 "
                f"{stride * (t - 1) + row_bytes}）。")
        buf = np.frombuffer(raw, dtype=np.uint8)
        rows = np.lib.stride_tricks.as_strided(
            buf, shape=(t, row_bytes), strides=(stride, 1))
        arr = rows.copy().view(np.dtype(dtype).newbyteorder("<"))
        arr = arr.reshape(t, s, channels).astype(np.float64)
        if np.issubdtype(np.dtype(dtype), np.integer):
            arr /= float(np.iinfo(dtype).max)
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
        arr = arr[::-1]  # GL 原点在左下 -> 图像行序
        if pixel_format in (0x80E0, 0x80E1):  # BGR/BGRA -> RGB
            arr = arr[:, :, [2, 1, 0]]
        elif channels == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif channels == 2:
            arr = np.repeat(arr[:, :, :1], 3, axis=2)
        elif channels == 4:
            arr = arr[:, :, :3]
        tex.image = np.ascontiguousarray(arr)

    # -- 数组 / primitive ---------------------------------------------------
    def _read_inline_array(self, expected_comps: int | None = None) -> np.ndarray:
        """version < 112 内联数组：bool + id + type code + count + data
        + bool + binding。共享 id 直接返回缓存（此时无后续字段）。"""
        r = self.r
        if not r.bool():
            return None  # type: ignore[return-value]
        uid = r.u32()
        if uid in r.inline_arrays:
            return r.inline_arrays[uid]
        type_code = r.i32()
        count = r.u32()
        spec = _ARRAY_TYPE_CODES.get(type_code)
        if spec is None and not r.brackets:
            raise OsgbError(
                f"{r.path}: 不支持的内联数组 type code {type_code}"
                f"（version {r.version}，偏移 {r.pos}）。")
        if r.brackets:
            end = r.bracket_end()  # 数据块 bracket（version 100 实测）
            if spec is None:
                # 未知 type code：用 bracket 数据字节数 + 期望分量数推导
                data_bytes = end - r.pos
                spec = _infer_array_spec(data_bytes, count, expected_comps)
                if spec is None:
                    raise OsgbError(
                        f"{r.path}: 不支持的内联数组 type code {type_code}"
                        f"（version {r.version}，偏移 {r.pos}，"
                        f"数据 {data_bytes} 字节 / {count} 元素无法推导类型）。")
                r.warnings.append(
                    f"内联数组 type code {type_code} 未知，已按 bracket "
                    f"推导为 {spec[0]} 分量 {np.dtype(spec[1]).name}")
        comps, dtype = spec
        data = r.vec(count * comps, dtype).reshape(count, comps)
        r.bool()  # normalize 标志（实测）
        r.i32()   # binding
        r.inline_arrays[uid] = data
        return data

    def _read_array_object(self) -> np.ndarray:
        """version >= 112 数组对象字段：bool + 对象。"""
        obj = self.read_object_field()
        return obj  # type: ignore[return-value]

    def cls_array(self, class_name: str) -> np.ndarray:
        r = self.r
        holder = NodeData()
        self.read_object_base(holder)
        self.read_object_field()  # BufferObject
        r.i32()   # Binding
        r.bool()  # Normalize
        comps, dtype = _ARRAY_CLASSES[class_name]
        # Normalize 后附加标志有无随版本变化（161 实测有）：用 bracket
        # 块尾校验两种对齐，选数据恰好填满块尾的一种；无 bracket 时
        # 按 count 合理性判断。
        end = r.block_ends[-1] if r.block_ends else None
        chosen = None
        for extra in (1, 0):
            if r.pos + extra + 4 > len(r.data):
                continue
            count = struct.unpack_from("<I", r.data, r.pos + extra)[0]
            data_end = r.pos + extra + 4 + count * comps * np.dtype(dtype).itemsize
            if end is not None:
                if data_end == end:
                    chosen = (extra, count)
                    break
            elif count <= 50_000_000 and data_end <= len(r.data):
                chosen = (extra, count)
                break
        if chosen is None:
            # 退回 161 布局，让上层 bracket 校验/报错处理
            chosen = (1, struct.unpack_from("<I", r.data, r.pos + 1)[0])
        extra, count = chosen
        r.skip(extra, "Array 附加标志")
        r.u32()  # count（已窥探校验）
        return r.vec(count * comps, dtype).reshape(count, comps)

    def cls_buffer_object(self, class_name: str) -> dict:
        r = self.r
        holder = NodeData()
        self.read_object_base(holder)
        r.u32()   # Target
        r.u32()   # Usage
        # 尾部附加标志随版本变化：有 bracket 直接跳到块尾
        end = r.block_ends[-1] if r.block_ends else None
        if end is not None and r.pos <= end:
            r.pos = end
        else:
            r.bool()  # 附加标志（实测 version 161）
        return {"kind": "buffer_object"}

    def _read_inline_primitive(self) -> tuple[np.ndarray, int]:
        """version < 112 内联 primitive：bool + bool + id + type code
        + GL mode + count/indices。"""
        r = self.r
        r.bool()
        r.bool()
        uid = r.u32()
        if uid in r.inline_primitives:
            return r.inline_primitives[uid]
        type_code = r.i32()
        mode = r.u32()
        if r.brackets:
            r.u32()  # numInstances（version 100 实测，恒为 0）
        kind = _PRIM_TYPE_CODES.get(type_code)
        if kind is None:
            raise OsgbError(
                f"{r.path}: 不支持的内联 primitive type code {type_code}"
                f"（version {r.version}，偏移 {r.pos}）。")
        result = self._read_primitive_body(kind, mode)
        r.inline_primitives[uid] = result
        return result

    def _read_primitive_body(self, kind: str, mode: int) -> tuple[np.ndarray, int]:
        r = self.r
        if kind == "DrawArrays":
            first = r.i32()
            count = r.i32()
            indices = np.arange(first, first + count, dtype=np.int64)
            return _triangulate(mode, indices)
        if kind == "DrawArrayLengths":
            first = r.i32()
            count = r.u32()
            if r.brackets:
                r.bracket_end()  # 长度数据块 bracket（与 DrawElements 一致）
            lengths = r.vec(count, np.int32)
            tris = []
            dropped = 0
            start = first
            for ln in lengths:
                idx = np.arange(start, start + int(ln), dtype=np.int64)
                t, d = _triangulate(mode, idx)
                tris.append(t)
                dropped += d
                start += int(ln)
            tris = [t for t in tris if len(t)]
            return (np.concatenate(tris, axis=0) if tris
                    else np.zeros((0, 3), dtype=np.int64)), dropped
        dtype = {"DrawElementsUByte": np.uint8,
                 "DrawElementsUShort": np.uint16,
                 "DrawElementsUInt": np.uint32,
                 "DrawElementsUInt64": np.uint64}.get(kind)
        if dtype is None:
            raise OsgbError(f"{r.path}: 不支持的 primitive 类型 {kind}。")
        count = r.u32()
        if r.brackets:
            r.bracket_end()  # 索引数据块 bracket（version 100 实测）
        indices = r.vec(count, dtype).astype(np.int64)
        return _triangulate(mode, indices)

    def cls_primitive(self, class_name: str) -> tuple[np.ndarray, int]:
        r = self.r
        holder = NodeData()
        self.read_object_base(holder)
        self.read_object_field()  # BufferObject
        kind = class_name.rsplit("::", 1)[-1]
        # PrimitiveSet 附加字段（numInstances，161 实测恒 0）有无随版本
        # 变化：用 mode 合法性 + bracket 块尾校验两种对齐。
        end = r.block_ends[-1] if r.block_ends else None
        dtype = {"DrawElementsUByte": np.uint8, "DrawElementsUShort": np.uint16,
                 "DrawElementsUInt": np.uint32,
                 "DrawElementsUInt64": np.uint64}.get(kind)
        chosen = None
        for extra in (4, 0):
            base = r.pos + extra
            if base + 8 > len(r.data):
                continue
            mode = struct.unpack_from("<I", r.data, base)[0]
            if mode > 9:
                continue
            if dtype is not None and end is not None:
                count = struct.unpack_from("<I", r.data, base + 4)[0]
                data_start = base + 8 + (4 if r.brackets else 0)
                if data_start + count * np.dtype(dtype).itemsize == end:
                    chosen = extra
                    break
            elif chosen is None:
                chosen = extra
        if chosen is None:
            chosen = 4
        r.skip(chosen, "PrimitiveSet 附加字段")
        mode = r.u32()
        return self._read_primitive_body(kind, mode)

    # -- Geometry -----------------------------------------------------------
    def cls_geometry(self, class_name: str) -> GeometryData:
        r = self.r
        r.inline_arrays = {}
        r.inline_primitives = {}
        geom = GeometryData()
        holder = NodeData()
        self.read_object_base(holder)
        stateset = None
        if r.version >= 154:
            # Drawable 成为 Node：Node 字段 + StateSet + Drawable 尾部
            node_holder = NodeData()
            self.read_node_base(node_holder)
            stateset = getattr(node_holder, "_stateset", None)
            for _ in range(3):
                self.read_object_field()
            r.bool()
            r.bool()  # UseDisplayList
            r.bool()  # UseVertexBufferObjects
            r.i32()
            r.bool()
        else:
            # Drawable：StateSet object + UseDisplayList/UseVBO + 1 个标志
            stateset = self.read_object_field()
            r.bool()  # UseDisplayList
            r.bool()  # UseVertexBufferObjects
            r.bool()
            if r.version < 91:
                r.skip(25, "Drawable 附加字段（version 80 实测）")
        if stateset is not None:
            if stateset.get("texture") is not None:
                geom.texture = stateset["texture"]
            mat = stateset.get("material")
            if mat is not None:
                geom.diffuse = mat["diffuse"]

        if r.version < 112:
            self._read_geometry_inline(geom)
        else:
            self._read_geometry_objects(geom)
        return geom

    def _read_geometry_inline(self, geom: GeometryData) -> None:
        r = self.r
        # PrimitiveSetList user: count + 内联 primitive
        tris_list = []
        dropped = 0
        if r.bool():
            count = r.u32()
            end = None if r.brackets else r.bracket_end()
            for _ in range(count):
                tris, d = self._read_inline_primitive()
                tris_list.append(tris)
                dropped += d
            r.finish_bracket(end, "PrimitiveSetList")
        geom.dropped_primitives = dropped
        geom.triangles = (np.concatenate([t for t in tris_list if len(t)], axis=0)
                          if any(len(t) for t in tris_list)
                          else np.zeros((0, 3), dtype=np.int64))

        def array_field(expected_comps=None):
            # ArrayData user: bool + 内联数组（bool+id+...）
            if not r.bool():
                return None
            if r.brackets:
                r.bracket_end()  # ArrayData bracket（version 100 实测）
            return self._read_inline_array(expected_comps)

        geom.positions = _as_float64(array_field(3), 3)
        geom.normals = _as_float64(array_field(3), 3)
        geom.colors = _as_color(array_field())
        array_field()  # SecondaryColorArray
        array_field()  # FogCoordArray
        r.skip(4, "Geometry 保留字段")
        # TexCoordArrayList user: count + 内联数组
        texcoords = []
        if r.bool():
            count = r.u32()
            end = None if r.brackets else r.bracket_end()
            if r.brackets:
                r.bracket_end()
            for _ in range(count):
                if r.brackets:
                    r.bracket_end()  # 每项 bracket（version 100 实测）
                texcoords.append(self._read_inline_array(2))
            r.finish_bracket(end, "TexCoordArrayList")
        if texcoords and texcoords[0] is not None:
            geom.uvs = _as_float64(texcoords[0], 2)
        # VertexAttribArrayList user + 尾部标志
        if r.bool():
            count = r.u32()
            end = None if r.brackets else r.bracket_end()
            if r.brackets:
                r.bracket_end()
            for _ in range(count):
                if r.brackets:
                    r.bracket_end()
                self._read_inline_array()
            r.finish_bracket(end, "VertexAttribArrayList")
        r.skip(5, "Geometry 尾部字段")

    def _read_geometry_objects(self, geom: GeometryData) -> None:
        r = self.r
        # PrimitiveSetList: primitive 对象列表（布局自适应）
        tris_list = []
        dropped = 0
        for item in self.read_object_list_adaptive():
            if item is None:
                continue
            tris, d = item
            tris_list.append(tris)
            dropped += d
        geom.dropped_primitives = dropped
        geom.triangles = (np.concatenate([t for t in tris_list if len(t)], axis=0)
                          if any(len(t) for t in tris_list)
                          else np.zeros((0, 3), dtype=np.int64))
        geom.positions = _as_float64(self._read_array_object(), 3)
        geom.normals = _as_float64(self._read_array_object(), 3)
        geom.colors = _as_color(self._read_array_object())
        self._read_array_object()  # SecondaryColorArray
        self._read_array_object()  # FogCoordArray
        # TexCoordArrayList / VertexAttribArrayList: 数组对象列表（自适应）
        texcoords = self.read_object_list_adaptive()
        if texcoords and texcoords[0] is not None:
            geom.uvs = _as_float64(texcoords[0], 2)
        self.read_object_list_adaptive()

    # -- 其它类 -------------------------------------------------------------
    def cls_user_data_container(self, class_name: str) -> NodeData:
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        # UDC_UserData user: bool + [bracket] + 对象序列（靠 bracket 定界）
        if r.bool():
            end = r.bracket_end()
            if end is None:
                # 无 brackets 时尝试 count + 对象序列布局
                count = r.u32()
                if count > 10000:
                    raise OsgbError(
                        f"{r.path}: DefaultUserDataContainer 含 UserData 且无 "
                        "brackets，纯解析器暂不支持，请用 --backend osgconv。")
                for _ in range(count):
                    self.read_object()
            else:
                while r.pos < end:
                    self.read_object()
                r.finish_bracket(end, "UDC_UserData")
        # UDC_Descriptions user: bool + count + [bracket] + 字符串
        node.descriptions = self.read_user_list(r.string)
        r.bool()  # 尾部标志（实测 version 161）
        return node

    def cls_value_object(self, class_name: str) -> NodeData:
        r = self.r
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        name = class_name.rsplit("::", 1)[-1].removesuffix("ValueObject")
        if name == "String":
            r.string()
            return node
        sizes = {"Bool": 1, "Char": 1, "UChar": 1, "Short": 2, "UShort": 2,
                 "Int": 4, "UInt": 4, "Float": 4, "Double": 8,
                 "Vec2f": 8, "Vec3f": 12, "Vec4f": 16, "Quat": 16,
                 "Plane": 16, "Vec2d": 16, "Vec3d": 24, "Vec4d": 32,
                 "Vec2i": 8, "Vec3i": 12, "Vec4i": 16,
                 "Vec2ui": 8, "Vec3ui": 12, "Vec4ui": 16,
                 "Vec2s": 4, "Vec3s": 6, "Vec4s": 8,
                 "Vec2us": 4, "Vec3us": 6, "Vec4us": 8,
                 "Vec2b": 2, "Vec3b": 3, "Vec4b": 4,
                 "Vec2ub": 2, "Vec3ub": 3, "Vec4ub": 4,
                 "Matrixf": 64, "Matrixd": 128, "BoundingBoxf": 24,
                 "BoundingBoxd": 48, "BoundingSpheref": 16,
                 "BoundingSphered": 32}
        if name not in sizes:
            # 有 brackets 时由 read_object 按块尾跳过
            raise OsgbError(f"{r.path}: 不支持的 ValueObject 类 {class_name}。")
        r.skip(sizes[name], "ValueObject 值")
        return node

    def cls_object_only(self, class_name: str) -> NodeData:
        """只有 Object 基类字段的类（如回调基类、Shape 基类）。"""
        node = NodeData(class_name=class_name)
        self.read_object_base(node)
        return node


def _as_float64(arr, comps: int):
    if arr is None:
        return None
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, comps)
    if arr.shape[1] > comps:
        arr = arr[:, :comps]
    return arr


def _as_color(arr):
    if arr is None:
        return None
    arr = np.asarray(arr)
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float64) / float(np.iinfo(arr.dtype).max)
    else:
        arr = arr.astype(np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 3)
    return arr[:, :3]


_CLASS_HANDLERS = {
    "osg::Object": _Parser.cls_object_only,
    "osg::NodeCallback": _Parser.cls_object_only,
    "osg::StateAttributeCallback": _Parser.cls_object_only,
    "osg::Drawable::DrawCallback": _Parser.cls_object_only,
    "osg::Drawable::CullCallback": _Parser.cls_object_only,
    "osg::Referenced": _Parser.cls_object_only,
    "osg::Node": _Parser.cls_node,
    "osg::Group": _Parser.cls_group,
    "osg::LOD": _Parser.cls_lod,
    "osg::PagedLOD": _Parser.cls_pagedlod,
    "osg::Geode": _Parser.cls_geode,
    "osg::MatrixTransform": _Parser.cls_matrix_transform,
    "osg::PositionAttitudeTransform": _Parser.cls_position_attitude_transform,
    "osg::Transform": _Parser.cls_transform,
    "osg::Switch": _Parser.cls_switch,
    "osg::Billboard": _Parser.cls_billboard,
    "osg::LightSource": _Parser.cls_light_source,
    "osg::Geometry": _Parser.cls_geometry,
    "osg::StateSet": _Parser.cls_stateset,
    "osg::Material": _Parser.cls_material,
    "osg::Texture2D": _Parser.cls_texture2d,
    "osg::Texture1D": _Parser.cls_texture2d,
    "osg::Texture3D": _Parser.cls_texture2d,
    "osg::TextureCubeMap": _Parser.cls_texture2d,
    "osg::Image": _Parser.cls_image,
    "osg::TexEnv": _Parser.cls_simple_attribute,
    "osg::CullFace": _Parser.cls_simple_attribute,
    "osg::BlendFunc": _Parser.cls_simple_attribute,
    "osg::BlendColor": _Parser.cls_simple_attribute,
    "osg::ShadeModel": _Parser.cls_simple_attribute,
    "osg::Depth": _Parser.cls_simple_attribute,
    "osg::AlphaFunc": _Parser.cls_simple_attribute,
    "osg::PolygonMode": _Parser.cls_simple_attribute,
    "osg::LineWidth": _Parser.cls_simple_attribute,
    "osg::Point": _Parser.cls_simple_attribute,
    "osg::FrontFace": _Parser.cls_simple_attribute,
    "osg::PolygonOffset": _Parser.cls_simple_attribute,
    "osg::ColorMask": _Parser.cls_simple_attribute,
    "osg::LogicOp": _Parser.cls_simple_attribute,
    "osg::LightModel": _Parser.cls_simple_attribute,
    "osg::Hint": _Parser.cls_simple_attribute,
    "osg::Scissor": _Parser.cls_simple_attribute,
    "osg::Stencil": _Parser.cls_simple_attribute,
    "osg::TexGen": _Parser.cls_simple_attribute,
    "osg::ClipPlane": _Parser.cls_simple_attribute,
    "osg::BlendEquation": _Parser.cls_simple_attribute,
    "osg::DefaultUserDataContainer": _Parser.cls_user_data_container,
    "osg::VertexBufferObject": _Parser.cls_buffer_object,
    "osg::ElementBufferObject": _Parser.cls_buffer_object,
    "osg::DrawArrays": _Parser.cls_primitive,
    "osg::DrawArrayLengths": _Parser.cls_primitive,
    "osg::DrawElementsUByte": _Parser.cls_primitive,
    "osg::DrawElementsUShort": _Parser.cls_primitive,
    "osg::DrawElementsUInt": _Parser.cls_primitive,
    "osg::DrawElementsUInt64": _Parser.cls_primitive,
}
for _cls in _ARRAY_CLASSES:
    _CLASS_HANDLERS[_cls] = _Parser.cls_array
for _cls in ("String", "Bool", "Char", "UChar", "Short", "UShort", "Int",
             "UInt", "Float", "Double", "Vec2f", "Vec3f", "Vec4f", "Vec2d",
             "Vec3d", "Vec4d", "Vec2i", "Vec3i", "Vec4i", "Vec2ui", "Vec3ui",
             "Vec4ui", "Vec2s", "Vec3s", "Vec4s", "Vec2us", "Vec3us",
             "Vec4us", "Vec2b", "Vec3b", "Vec4b", "Vec2ub", "Vec3ub",
             "Vec4ub", "Quat", "Plane", "Matrixf", "Matrixd",
             "BoundingBoxf", "BoundingBoxd", "BoundingSpheref",
             "BoundingSphered"):
    _CLASS_HANDLERS[f"osg::{_cls}ValueObject"] = _Parser.cls_value_object


def parse_osgb_bytes(data: bytes, path: str = "<bytes>") -> SceneData:
    """解析一个 .osgb 文件的字节内容，返回场景（几何已累乘节点变换）。"""
    if len(data) < 25:
        raise OsgbError(f"{path}: 文件太小（{len(data)} 字节），不是有效的 OSGB。")
    magic1, magic2, ftype, version, attributes = struct.unpack_from("<5I", data, 0)
    if magic1 != MAGIC1 or magic2 != MAGIC2:
        raise OsgbError(
            f"{path}: 文件头 magic 不符（0x{magic1:08x}, 0x{magic2:08x}），"
            "不是 OSGB 二进制文件。")
    if ftype != 1:
        raise OsgbError(f"{path}: OSGB type={ftype}，只支持场景文件（type=1）。")
    reader = _Reader(data, path)
    reader.version = version
    reader.attributes = attributes
    reader.brackets = bool(attributes & 0x4)
    reader.pos = 20
    compressor = reader.string()
    if compressor not in ("0", ""):
        body = data[reader.pos:]
        decompressed = None
        # 标准为 zlib；个别写入方用 gzip/lzma/bz2 封装，按魔数逐个尝试
        import bz2
        import gzip
        import lzma
        for decompress in (zlib.decompress, gzip.decompress,
                           lzma.decompress, bz2.decompress):
            try:
                decompressed = decompress(body)
                break
            except Exception:  # noqa: BLE001
                continue
        if decompressed is None:
            raise OsgbError(
                f"{path}: 不支持的 OSGB 压缩方式 {compressor!r}，"
                "只支持无压缩与 zlib/gzip/lzma/bz2。")
        reader.data = data[:reader.pos] + decompressed

    parser = _Parser(reader)
    root = parser.read_object()
    if reader.pos != len(reader.data):
        raise OsgbError(
            f"{path}: 解析结束偏移 {reader.pos} 与文件长度 {len(reader.data)} "
            f"不一致（version {version}），字段布局可能与预期不同，"
            "拒绝产出可能错误的几何。")

    scene = SceneData(path=path, version=version, attributes=attributes,
                      warnings=reader.warnings, textures=reader.textures)
    if isinstance(root, NodeData):
        scene.root = root
    elif isinstance(root, GeometryData):
        scene.root = NodeData(class_name="osg::Geode", geometries=[root])
    else:
        scene.root = NodeData(class_name=type(root).__name__)
    _collect(scene, scene.root, np.eye(4))
    return scene


def _collect(scene: SceneData, node: NodeData, parent_matrix: np.ndarray) -> None:
    """深度优先收集几何，累乘 MatrixTransform（行向量约定：p' = p * M）。"""
    matrix = parent_matrix
    if node.matrix is not None:
        matrix = node.matrix @ parent_matrix
    scene.paged_files.extend(node.paged_files)
    for geom in node.geometries:
        if geom.positions is not None and not np.allclose(matrix, np.eye(4)):
            pos = np.concatenate(
                [geom.positions, np.ones((len(geom.positions), 1))], axis=1)
            geom = GeometryData(
                positions=(pos @ matrix)[:, :3],
                uvs=geom.uvs, normals=_transform_normals(geom.normals, matrix),
                colors=geom.colors, triangles=geom.triangles,
                texture=geom.texture, diffuse=geom.diffuse,
                dropped_primitives=geom.dropped_primitives)
        scene.geometries.append(geom)
    for child in node.children:
        if isinstance(child, NodeData):
            _collect(scene, child, matrix)


def _transform_normals(normals, matrix: np.ndarray):
    if normals is None:
        return None
    linear = matrix[:3, :3]
    try:
        inv_t = np.linalg.inv(linear).T
    except np.linalg.LinAlgError:
        return normals
    out = normals @ inv_t.T
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n < 1e-12, 1.0, n)


def parse_osgb_file(path: str | Path) -> SceneData:
    p = Path(path)
    return parse_osgb_bytes(p.read_bytes(), str(p))
