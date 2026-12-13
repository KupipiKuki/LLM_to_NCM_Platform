"""CPU-first Procedural PBR Texture Bundle Generator and Editable GLB Binder.

Pure Python (stdlib only: struct, zlib, json, math, hashlib).
Produces deterministic, tileable RGB PNG PBR maps (albedo, normal, roughness/metallic)
and embeds them into a spec-compliant glTF 2.0 binary (.glb) with finite geometry,
UV coordinates, and zero external URIs.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from typing import Any, Dict, List, Mapping, Tuple
import zlib


WORKER_VERSION = "1.0.0"

_PRESET_PALETTES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int], float, float]] = {
    # preset: (base_rgb, accent_rgb, base_roughness, base_metallic)
    "brushed_steel": ((178, 184, 192), (146, 152, 160), 0.35, 0.85),
    "terracotta_tile": ((186, 102, 74), (154, 78, 56), 0.72, 0.05),
    "slate_stone": ((92, 98, 108), (74, 80, 90), 0.80, 0.02),
    "oxidized_copper": ((88, 146, 132), (124, 96, 72), 0.55, 0.65),
}


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rgb_rows: List[bytes]) -> bytes:
    """Encode 8-bit RGB scanlines into a deterministic PNG file."""
    if width <= 0 or height <= 0 or len(rgb_rows) != height:
        raise ValueError("Invalid PNG dimensions or row count")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = bytearray()
    for row in rgb_rows:
        if len(row) != width * 3:
            raise ValueError("Invalid RGB row byte length")
        raw.append(0)  # Filter type 0 (None)
        raw.extend(row)
    idat = zlib.compress(bytes(raw), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def generate_procedural_pbr_maps(
    *,
    seed: int = 42,
    width: int = 32,
    height: int = 32,
    material_preset: str = "brushed_steel",
) -> Dict[str, Any]:
    """Generate deterministic, tileable procedural PBR maps (albedo, normal, roughness)."""
    if not (8 <= width <= 512 and 8 <= height <= 512):
        raise ValueError(f"Resolution must be between 8 and 512; got {width}x{height}")
    if material_preset not in _PRESET_PALETTES:
        raise ValueError(f"Unknown material_preset: {material_preset!r}")

    base_rgb, accent_rgb, base_rough, base_metal = _PRESET_PALETTES[material_preset]
    phase_x = ((seed * 2654435761) & 0xFFFF) / 65535.0 * 2.0 * math.pi
    phase_y = ((seed * 2246822519) & 0xFFFF) / 65535.0 * 2.0 * math.pi

    # Periodic height field guarantees seamless tiling across edges (sin/cos on 2*pi*u, 2*pi*v)
    height_grid: List[List[float]] = []
    for y in range(height):
        v = 2.0 * math.pi * (y / float(height))
        row_h: List[float] = []
        for x in range(width):
            u = 2.0 * math.pi * (x / float(width))
            h = (
                0.50
                + 0.22 * math.sin(u * 2.0 + phase_x) * math.cos(v * 2.0 + phase_y)
                + 0.14 * math.cos(u * 3.0 - v * 2.0 + phase_x)
                + 0.08 * math.sin((u + v) * 4.0 + phase_y)
            )
            row_h.append(max(0.0, min(1.0, h)))
        height_grid.append(row_h)

    albedo_rows: List[bytes] = []
    normal_rows: List[bytes] = []
    rough_rows: List[bytes] = []

    for y in range(height):
        a_row = bytearray(width * 3)
        n_row = bytearray(width * 3)
        r_row = bytearray(width * 3)
        y_prev = (y - 1) % height
        y_next = (y + 1) % height
        for x in range(width):
            x_prev = (x - 1) % width
            x_next = (x + 1) % width
            h = height_grid[y][x]
            # Albedo blend (sRGB)
            for c in range(3):
                a_row[x * 3 + c] = _clamp_u8(base_rgb[c] * (1.0 - h) + accent_rgb[c] * h)
            # Tangent-space OpenGL Y-up normal map (linear)
            dx = (height_grid[y][x_next] - height_grid[y][x_prev]) * 1.5
            dy = (height_grid[y_next][x] - height_grid[y_prev][x]) * 1.5
            nx, ny, nz = -dx, -dy, 1.0
            inv_len = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx * inv_len, ny * inv_len, nz * inv_len
            n_row[x * 3 + 0] = _clamp_u8((nx * 0.5 + 0.5) * 255.0)
            n_row[x * 3 + 1] = _clamp_u8((ny * 0.5 + 0.5) * 255.0)
            n_row[x * 3 + 2] = _clamp_u8((nz * 0.5 + 0.5) * 255.0)
            # glTF metallicRoughnessTexture: R=unused(255), G=roughness, B=metallic (linear)
            rough_val = max(0.05, min(0.98, base_rough + (h - 0.5) * 0.25))
            metal_val = max(0.0, min(1.0, base_metal))
            r_row[x * 3 + 0] = 255
            r_row[x * 3 + 1] = _clamp_u8(rough_val * 255.0)
            r_row[x * 3 + 2] = _clamp_u8(metal_val * 255.0)

        albedo_rows.append(bytes(a_row))
        normal_rows.append(bytes(n_row))
        rough_rows.append(bytes(r_row))

    albedo_png = encode_rgb_png(width, height, albedo_rows)
    normal_png = encode_rgb_png(width, height, normal_rows)
    rough_png = encode_rgb_png(width, height, rough_rows)

    bundle_meta = {
        "schema_version": 1,
        "worker_version": WORKER_VERSION,
        "seed": seed,
        "material_preset": material_preset,
        "width": width,
        "height": height,
        "normal_convention": "opengl_y_up",
        "uv_set": "TEXCOORD_0",
        "maps": {
            "albedo": {
                "filename": "albedo.png",
                "media_type": "image/png",
                "color_space": "sRGB",
                "channels": 3,
                "byte_count": len(albedo_png),
                "sha256": hashlib.sha256(albedo_png).hexdigest(),
            },
            "normal": {
                "filename": "normal.png",
                "media_type": "image/png",
                "color_space": "linear",
                "channels": 3,
                "byte_count": len(normal_png),
                "sha256": hashlib.sha256(normal_png).hexdigest(),
            },
            "roughness": {
                "filename": "roughness.png",
                "media_type": "image/png",
                "color_space": "linear",
                "channels": 3,
                "byte_count": len(rough_png),
                "sha256": hashlib.sha256(rough_png).hexdigest(),
            },
        },
    }
    return {
        "bundle_meta": bundle_meta,
        "files": {
            "albedo": albedo_png,
            "normal": normal_png,
            "roughness": rough_png,
        },
    }


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(bytes([pad_byte]) * (4 - rem))


def build_editable_pbr_glb(
    *,
    albedo_png: bytes,
    normal_png: bytes,
    roughness_png: bytes,
    mesh_preset: str = "unit_quad",
    material_name: str = "procedural_pbr_material",
) -> bytes:
    """Bind verified PBR PNG maps onto an editable glTF 2.0 binary (.glb) mesh."""
    if mesh_preset == "unit_quad":
        positions = [
            (-0.5, -0.5, 0.0),
            (0.5, -0.5, 0.0),
            (0.5, 0.5, 0.0),
            (-0.5, 0.5, 0.0),
        ]
        normals = [(0.0, 0.0, 1.0)] * 4
        uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        indices = [0, 1, 2, 0, 2, 3]
    elif mesh_preset == "unit_cube":
        # 6 faces x 4 vertices = 24 vertices, 12 triangles, clean per-face normals & UVs
        faces = [
            ((0.0, 0.0, 1.0), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
            ((0.0, 0.0, -1.0), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
            ((1.0, 0.0, 0.0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
            ((-1.0, 0.0, 0.0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
            ((0.0, 1.0, 0.0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
            ((0.0, -1.0, 0.0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
        ]
        positions, normals, uvs, indices = [], [], [], []
        for f_idx, (nrm, verts) in enumerate(faces):
            base = f_idx * 4
            positions.extend(verts)
            normals.extend([nrm] * 4)
            uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    else:
        raise ValueError(f"Unsupported mesh_preset: {mesh_preset!r}")

    bin_buf = bytearray()
    buffer_views: List[Dict[str, Any]] = []

    def append_bv(raw_bytes: bytes, target: int | None = None) -> int:
        _pad4(bin_buf, 0)
        off = len(bin_buf)
        bin_buf.extend(raw_bytes)
        bv: Dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    pos_bytes = b"".join(struct.pack("<3f", *p) for p in positions)
    nrm_bytes = b"".join(struct.pack("<3f", *n) for n in normals)
    uv_bytes = b"".join(struct.pack("<2f", *uv) for uv in uvs)
    idx_bytes = b"".join(struct.pack("<H", i) for i in indices)

    bv_pos = append_bv(pos_bytes, target=34962)
    bv_nrm = append_bv(nrm_bytes, target=34962)
    bv_uv = append_bv(uv_bytes, target=34962)
    bv_idx = append_bv(idx_bytes, target=34963)
    bv_albedo = append_bv(albedo_png)
    bv_normal = append_bv(normal_png)
    bv_rough = append_bv(roughness_png)
    _pad4(bin_buf, 0)

    pos_min = [min(p[i] for p in positions) for i in range(3)]
    pos_max = [max(p[i] for p in positions) for i in range(3)]

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": f"ncm-visual-cpu-pilot/{WORKER_VERSION}",
        },
        "scene": 0,
        "scenes": [{"name": "pbr_pilot_scene", "nodes": [0]}],
        "nodes": [{"name": f"editable_{mesh_preset}", "mesh": 0}],
        "meshes": [
            {
                "name": f"mesh_{mesh_preset}",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                        },
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": material_name,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                },
                "normalTexture": {"index": 1},
            }
        ],
        "samplers": [
            {
                "magFilter": 9729,
                "minFilter": 9987,
                "wrapS": 10497,
                "wrapT": 10497,
            }
        ],
        "textures": [
            {"sampler": 0, "source": 0, "name": "albedo_tex"},
            {"sampler": 0, "source": 1, "name": "normal_tex"},
            {"sampler": 0, "source": 2, "name": "roughness_tex"},
        ],
        "images": [
            {"name": "albedo", "bufferView": bv_albedo, "mimeType": "image/png"},
            {"name": "normal", "bufferView": bv_normal, "mimeType": "image/png"},
            {"name": "roughness", "bufferView": bv_rough, "mimeType": "image/png"},
        ],
        "accessors": [
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": bv_nrm,
                "componentType": 5126,
                "count": len(normals),
                "type": "VEC3",
            },
            {
                "bufferView": bv_uv,
                "componentType": 5126,
                "count": len(uvs),
                "type": "VEC2",
            },
            {
                "bufferView": bv_idx,
                "componentType": 5123,
                "count": len(indices),
                "type": "SCALAR",
            },
        ],
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_bytes = bytearray(json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
    _pad4(json_bytes, 0x20)

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + bytes(json_bytes)
    chunk1 = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    return header + chunk0 + chunk1
