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
from osgb_reader import OsgbError, _triangulate, parse_osgb_bytes  # noqa: E402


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


if __name__ == "__main__":
    test_empty_group()
    test_zlib_body()
    test_unknown_class_without_brackets_errors()
    test_bad_magic_errors()
    test_triangulate_modes()
    print("osgb_reader 基础回归通过 ✔")
