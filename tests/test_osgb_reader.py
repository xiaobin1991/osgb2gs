#!/usr/bin/env python3
"""osgb_reader 基础回归：文件头、zlib、未知类报错、primitive 三角化。

真实样例全量回归（163 文件、与 osgconv 逐 leaf 对比）不在此文件内，
因为样例数据不随工具分发；结果记录在 README。
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from osgb_reader import (OsgbError, TextureImage, _Parser, _Reader,  # noqa: E402
                         _decode_dxt, _triangulate, parse_osgb_bytes,
                         parse_osgb_file)


def _string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<i", len(raw)) + raw


def _empty_group_body() -> bytes:
    # osg::Group, version 91, attributes 0（无 brackets）
    body = _string("osg::Group")
    body += struct.pack("<I", 1)          # UniqueID
    body += _string("")                   # Name
    body += struct.pack("<i", 2)          # DataVariance
    body += b"\x00"                       # UserDataContainer
    body += b"\x00" * 5                   # InitialBound + 4 callbacks
    body += b"\x01"                       # CullingActive
    body += struct.pack("<I", 0xFFFFFFFF)  # NodeMask
    body += b"\x00"                       # StateSet
    body += b"\x00"                       # Children (empty)
    return body


def _osgb(body: bytes, compressor: str = "0", version: int = 91,
          attributes: int = 0) -> bytes:
    header = struct.pack("<5I", 0x6C910EA1, 0x1AFB4545, 1, version, attributes)
    header += _string(compressor)
    if compressor == "zlib":
        body = zlib.compress(body)
    return header + body


def test_empty_group() -> None:
    scene = parse_osgb_bytes(_osgb(_empty_group_body()), "empty.osgb")
    assert scene.version == 91
    assert scene.vertex_count == 0 and scene.triangle_count == 0


def test_zlib_body() -> None:
    scene = parse_osgb_bytes(_osgb(_empty_group_body(), "zlib"), "zlib.osgb")
    assert scene.root is not None and scene.root.class_name == "osg::Group"


def test_unknown_class_without_brackets_errors() -> None:
    body = _string("osg::NoSuchClass") + struct.pack("<I", 1)
    try:
        parse_osgb_bytes(_osgb(body), "unknown.osgb")
    except OsgbError as e:
        assert "osg::NoSuchClass" in str(e) and "unknown.osgb" in str(e)
    else:
        raise AssertionError("未知类应明确报错")


def test_bad_magic_errors() -> None:
    try:
        parse_osgb_bytes(b"\x00" * 32, "bad.osgb")
    except OsgbError as e:
        assert "magic" in str(e)
    else:
        raise AssertionError("坏 magic 应报错")


def test_triangulate_modes() -> None:
    strip, dropped = _triangulate(0x0005, np.array([0, 1, 2, 3, 4]))
    assert dropped == 0 and strip.tolist() == [[0, 1, 2], [2, 1, 3], [2, 3, 4]]
    fan, _ = _triangulate(0x0006, np.array([0, 1, 2, 3]))
    assert fan.tolist() == [[0, 1, 2], [0, 2, 3]]
    quads, _ = _triangulate(0x0007, np.array([0, 1, 2, 3]))
    assert quads.tolist() == [[0, 1, 2], [0, 2, 3]]
    qstrip, _ = _triangulate(0x0008, np.array([0, 1, 2, 3, 4, 5]))
    assert qstrip.tolist() == [[0, 1, 3], [2, 3, 5], [0, 3, 2], [2, 5, 4]]
    points, dropped = _triangulate(0x0000, np.array([0, 1]))
    assert len(points) == 0 and dropped == 1



# ---------------------------------------------------------------------------
# 合成字节流：覆盖无真实样例的布局变体（version/类/primitive/纹理）
# ---------------------------------------------------------------------------

def _node_base() -> bytes:
    return (b"\x00" * 5 + b"\x01" + struct.pack("<I", 0xFFFFFFFF) + b"\x00")


def _object_base() -> bytes:
    return _string("") + struct.pack("<i", 2) + b"\x00"


def _inline_array(uid: int, type_code: int, data: bytes, count: int) -> bytes:
    return (b"\x01" + struct.pack("<I", uid) + struct.pack("<i", type_code)
            + struct.pack("<I", count) + data + b"\x00" + struct.pack("<i", 0))


def _geometry(prim: bytes, positions=((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)),
              uid: int = 2) -> bytes:
    body = _string("osg::Geometry") + struct.pack("<I", uid) + _object_base()
    body += b"\x00" + b"\x00\x00\x00"  # StateSet + Drawable 标志
    body += b"\x01" + struct.pack("<I", 1) + prim  # PrimitiveSetList
    flat = [c for v in positions for c in v]
    body += b"\x01" + _inline_array(1, 16, struct.pack("<%df" % len(flat), *flat),
                                     len(positions))
    body += b"\x00\x00\x00\x00"  # normals/colors/secondary/fog
    body += struct.pack("<i", 0)        # 保留字段
    body += b"\x00\x00"               # TexCoord / VertexAttrib 列表
    body += b"\x00" * 5                # 尾部
    return body


def _geode(geom: bytes) -> bytes:
    return (_string("osg::Geode") + struct.pack("<I", 1) + _object_base()
            + _node_base() + b"\x01" + struct.pack("<I", 1) + geom)


def _prim_elements(type_code: int, fmt: str, indices, mode: int = 4) -> bytes:
    return (b"\x00\x00" + struct.pack("<I", 1) + struct.pack("<i", type_code)
            + struct.pack("<I", mode) + struct.pack("<I", len(indices))
            + struct.pack("<%d%s" % (len(indices), fmt), *indices))


def test_inline_primitive_variants() -> None:
    cases = [
        _prim_elements(52, "B", [0, 1, 2]),          # DrawElementsUByte
        _prim_elements(53, "H", [0, 1, 2]),          # DrawElementsUShort
        _prim_elements(55, "Q", [0, 1, 2]),          # DrawElementsUInt64
        # DrawArrays 三角条带
        b"\x00\x00" + struct.pack("<I", 1) + struct.pack("<i", 50)
        + struct.pack("<I", 5) + struct.pack("<ii", 0, 4),
        # DrawArrayLengths
        b"\x00\x00" + struct.pack("<I", 1) + struct.pack("<i", 51)
        + struct.pack("<I", 4) + struct.pack("<iI", 0, 1)
        + struct.pack("<i", 3),
    ]
    for prim in cases:
        scene = parse_osgb_bytes(_osgb(_geode(_geometry(prim))), "prim.osgb")
        assert scene.vertex_count == 4, prim
        assert scene.triangle_count >= 1, prim


def test_group_geometry_child() -> None:
    body = (_string("osg::Group") + struct.pack("<I", 1) + _object_base()
            + _node_base() + b"\x01" + struct.pack("<I", 1)
            + _geometry(_prim_elements(54, "I", [0, 1, 2])))
    scene = parse_osgb_bytes(_osgb(body), "group-geom.osgb")
    assert scene.vertex_count == 4 and scene.triangle_count == 1


def test_position_attitude_transform() -> None:
    geom = _geode(_geometry(_prim_elements(54, "I", [0, 1, 2])))
    body = (_string("osg::PositionAttitudeTransform") + struct.pack("<I", 9)
            + _object_base() + _node_base()
            + b"\x01" + struct.pack("<I", 1) + geom
            + struct.pack("<3d", 10, 0, 0)          # Position
            + struct.pack("<4d", 0, 0, 0, 1)        # Attitude
            + struct.pack("<3d", 2, 2, 2)           # Scale
            + struct.pack("<3d", 0, 0, 0)           # PivotPoint
            + struct.pack("<i", 0))                 # ReferenceFrame
    scene = parse_osgb_bytes(_osgb(body), "pat.osgb")
    pos = scene.geometries[0].positions
    assert pos[0].tolist() == [10, 0, 0] and pos[1].tolist() == [12, 0, 0]


def test_switch_node() -> None:
    geom = _geode(_geometry(_prim_elements(54, "I", [0, 1, 2])))
    body = (_string("osg::Switch") + struct.pack("<I", 9) + _object_base()
            + _node_base() + b"\x01" + struct.pack("<I", 1) + geom
            + b"\x01" + struct.pack("<I", 1) + b"\x01" + b"\x01")
    scene = parse_osgb_bytes(_osgb(body), "switch.osgb")
    assert scene.triangle_count == 1


def test_dxt1_decode() -> None:
    # 单个 4x4 块：c0=纯红(0xF800) c1=纯蓝(0x001F)，索引全 0
    block = struct.pack("<HHI", 0xF800, 0x001F, 0)
    img = _decode_dxt(block, 4, 4, 1)
    assert img.shape == (4, 4, 3)
    assert img[0, 0].tolist() == [1.0, 0.0, 0.0]


def test_image_class_name_adaptive() -> None:
    tail = (struct.pack("<I", 7) + _string("tex.jpg")
            + struct.pack("<ii", 0, 2) + struct.pack("<i", 0))
    for data in (tail, _string("osg::Image") + tail):
        reader = _Reader(data, "img.osgb")
        reader.version = 91
        tex = _Parser(reader)._read_image()
        assert tex.filename == "tex.jpg"
        assert reader.pos == len(data)


def test_external_texture_load(tmp_path=None) -> None:
    import tempfile
    from PIL import Image as PILImage
    with tempfile.TemporaryDirectory() as td:
        PILImage.new("RGB", (2, 2), (255, 0, 0)).save(f"{td}/tex.png")
        reader = _Reader(b"", f"{td}/tile.osgb")
        tex = TextureImage(filename="tex.png")
        _Parser(reader)._load_external_texture(tex)
        assert tex.image is not None and tex.width == 2
        assert tex.image[0, 0].tolist() == [1.0, 0.0, 0.0]


def _bracketed_object(class_name: str, uid: int, payload: bytes) -> bytes:
    # 类名 + bracket(块大小含自身) + uid + payload
    size = 4 + 4 + len(payload)
    return (_string(class_name) + struct.pack("<i", size)
            + struct.pack("<I", uid) + payload)


def test_array_object_alignment_adaptive() -> None:
    data = struct.pack("<9f", *range(9))
    for extra in (b"\x00", b""):
        payload = (_object_base() + b"\x00" + struct.pack("<i", 0) + b"\x00"
                   + extra + struct.pack("<I", 3) + data)
        body = _bracketed_object("osg::Vec3Array", 5, payload)
        reader = _Reader(body, "arr.osgb")
        reader.version = 131
        reader.brackets = True
        arr = _Parser(reader).read_object()
        assert arr.shape == (3, 3) and arr[2].tolist() == [6, 7, 8]
        assert reader.pos == len(body)


def test_primitive_object_alignment_adaptive() -> None:
    indices = struct.pack("<3H", 0, 1, 2)
    bracket = struct.pack("<i", 4 + len(indices)) + indices
    for extra in (struct.pack("<i", 0), b""):
        payload = (_object_base() + b"\x00" + extra + struct.pack("<I", 4)
                   + struct.pack("<I", 3) + bracket)
        body = _bracketed_object("osg::DrawElementsUShort", 6, payload)
        reader = _Reader(body, "prim-obj.osgb")
        reader.version = 131
        reader.brackets = True
        tris, dropped = _Parser(reader).read_object()
        assert tris.tolist() == [[0, 1, 2]] and dropped == 0
        assert reader.pos == len(body)


def test_unknown_inline_array_code_inferred() -> None:
    def bracket(payload: bytes) -> bytes:
        return struct.pack("<i", 4 + len(payload)) + payload
    indices = struct.pack("<3I", 0, 1, 2)
    prim = (b"\x00\x00" + struct.pack("<I", 1) + struct.pack("<i", 54)
            + struct.pack("<I", 4) + struct.pack("<I", 0)  # mode+numInstances
            + struct.pack("<I", 3) + bracket(indices))
    pos_data = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    array = (b"\x01" + struct.pack("<I", 1) + struct.pack("<i", 99)
             + struct.pack("<I", 3) + bracket(pos_data)
             + b"\x00" + struct.pack("<i", 0))
    geom = (_string("osg::Geometry") + struct.pack("<I", 2) + _object_base()
            + b"\x00\x00\x00\x00"
            + b"\x01" + struct.pack("<I", 1) + prim
            + b"\x01" + bracket(array)
            + b"\x00\x00\x00\x00" + struct.pack("<i", 0)
            + b"\x00\x00" + b"\x00" * 5)
    # Geode 带 bracket（attributes bit2）
    # Geometry 对象本身在 brackets 模式下有块大小，手工组装：
    geom_obj = (_string("osg::Geometry")
                + struct.pack("<i", 4 + len(geom) - len(_string("osg::Geometry")))
                + geom[len(_string("osg::Geometry")):])
    geode_body = (_object_base() + _node_base()
                  + b"\x01" + struct.pack("<I", 1) + bracket(geom_obj))
    geode = _bracketed_object("osg::Geode", 1, geode_body)
    scene = parse_osgb_bytes(
        _osgb(geode, version=100, attributes=4), "unknown-code.osgb")
    assert scene.vertex_count == 3 and scene.triangle_count == 1


def test_geometry_objects_layout() -> None:
    # version 131 风格：对象化数组/primitive + bool 列表布局（合成）
    def bracket(payload: bytes) -> bytes:
        return struct.pack("<i", 4 + len(payload)) + payload
    indices = struct.pack("<3I", 0, 1, 2)
    prim_payload = (_object_base() + b"\x00" + struct.pack("<i", 0)
                    + struct.pack("<I", 4) + struct.pack("<I", 3)
                    + bracket(indices))
    prim_obj = _bracketed_object("osg::DrawElementsUInt", 6, prim_payload)
    pos_data = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    arr_payload = (_object_base() + b"\x00" + struct.pack("<i", 0) + b"\x00"
                   + b"\x00" + struct.pack("<I", 3) + pos_data)
    arr_obj = _bracketed_object("osg::Vec3Array", 5, arr_payload)
    geom_payload = (_object_base() + b"\x00\x00\x00\x00"
                    + b"\x01" + struct.pack("<I", 1) + bracket(b"\x01" + prim_obj)
                    + b"\x01" + arr_obj
                    + b"\x00\x00\x00\x00" + struct.pack("<II", 0, 0))
    geom_obj = _bracketed_object("osg::Geometry", 2, geom_payload)
    geode_body = (_object_base() + _node_base()
                  + b"\x01" + struct.pack("<I", 1) + bracket(geom_obj))
    geode = _bracketed_object("osg::Geode", 1, geode_body)
    scene = parse_osgb_bytes(_osgb(geode, version=131, attributes=4), "g131.osgb")
    assert scene.vertex_count == 3 and scene.triangle_count == 1, scene.warnings


def test_gzip_body() -> None:
    import gzip
    header = struct.pack("<5I", 0x6C910EA1, 0x1AFB4545, 1, 91, 0)
    header += _string("zlib")
    scene = parse_osgb_bytes(header + gzip.compress(_empty_group_body()),
                             "gzip.osgb")
    assert scene.root is not None and scene.root.class_name == "osg::Group"


def test_dxt5_and_raw_packing() -> None:
    # DXT5: alpha 块 + 颜色块（红），索引全 0
    block = bytes([255, 0]) + b"\x00" * 6 + struct.pack("<HHI", 0xF800, 0x001F, 0)
    img = _decode_dxt(block, 4, 4, 5)
    assert img[0, 0].tolist() == [1.0, 0.0, 0.0]
    # 原始像素：2x2 RGB ubyte，packing=4 行对齐（每行 6 字节补到 8）
    rows = bytes([255, 0, 0, 0, 255, 0, 0, 0,
                  0, 0, 255, 255, 255, 255, 0, 0])
    fields = struct.pack("<9i", 0, 2, 2, 1, 0x1907, 0x1907, 0x1401, 4, 0)
    data = fields + struct.pack("<i", len(rows)) + rows
    reader = _Reader(data, "raw.osgb")
    tex = TextureImage()
    _Parser(reader)._read_raw_image(tex)
    # GL 自下而上：翻转后首行应为蓝/白
    assert tex.image[0, 0].tolist() == [0.0, 0.0, 1.0]
    assert tex.image[1, 0].tolist() == [1.0, 0.0, 0.0]

if __name__ == "__main__":
    test_empty_group()
    test_zlib_body()
    test_unknown_class_without_brackets_errors()
    test_bad_magic_errors()
    test_triangulate_modes()
    test_inline_primitive_variants()
    test_group_geometry_child()
    test_position_attitude_transform()
    test_switch_node()
    test_dxt1_decode()
    test_image_class_name_adaptive()
    test_external_texture_load()
    test_array_object_alignment_adaptive()
    test_primitive_object_alignment_adaptive()
    test_unknown_inline_array_code_inferred()
    test_geometry_objects_layout()
    test_gzip_body()
    test_dxt5_and_raw_packing()
    print("osgb_reader 基础回归通过 ✔")
