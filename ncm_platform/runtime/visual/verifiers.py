"""Independent PNG PBR and glTF 2.0 GLB structural verifier.

Pure Python (stdlib only). Does not share encoding helpers with the generator worker.
Enforces container validity, CRC/zlib integrity, bounded decoding, zero external URIs,
finite geometry, accessor/bufferView bounds, and embedded PBR texture verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
import zlib


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GLB_MAGIC = b"glTF"
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942

_MAX_PNG_DIMENSION = 4096
_MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024  # 64 MiB decompression guard
_MAX_GLB_BYTES = 64 * 1024 * 1024

_COLOR_TYPE_CHANNELS = {0: 1, 2: 3, 6: 4}
_ACCESSOR_TYPE_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}
_COMPONENT_STRUCT = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}


def _reconstruct_scanlines(raw: bytes, width: int, height: int, channels: int) -> List[bytes]:
    stride = width * channels
    expected = height * (1 + stride)
    if len(raw) != expected:
        raise ValueError(f"Unexpected decompressed PNG size: got {len(raw)}, expected {expected}")
    rows: List[bytes] = []
    prev = bytes(stride)
    pos = 0
    for _ in range(height):
        ftype = raw[pos]
        pos += 1
        line = raw[pos : pos + stride]
        pos += stride
        if ftype == 0:
            recon = line
        elif ftype == 1:
            buf = bytearray(stride)
            for i in range(stride):
                left = buf[i - channels] if i >= channels else 0
                buf[i] = (line[i] + left) & 0xFF
            recon = bytes(buf)
        elif ftype == 2:
            recon = bytes((line[i] + prev[i]) & 0xFF for i in range(stride))
        elif ftype == 3:
            buf = bytearray(stride)
            for i in range(stride):
                left = buf[i - channels] if i >= channels else 0
                buf[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
            recon = bytes(buf)
        elif ftype == 4:
            buf = bytearray(stride)
            for i in range(stride):
                a = buf[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                buf[i] = (line[i] + pr) & 0xFF
            recon = bytes(buf)
        else:
            raise ValueError(f"Unsupported PNG filter type: {ftype}")
        rows.append(recon)
        prev = recon
    return rows


def verify_png_bytes(
    data: bytes,
    *,
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    expected_channels: Optional[int] = None,
    check_tile_seam: bool = False,
    max_seam_delta: float = 64.0,
) -> Dict[str, Any]:
    """Independently verify PNG container, CRCs, dimensions, pixel data, and optional tile seams."""
    errors: List[str] = []
    if not isinstance(data, (bytes, bytearray)) or len(data) < 33:
        return {"ok": False, "errors": ["PNG payload too small or invalid type"]}
    if data[:8] != PNG_SIGNATURE:
        return {"ok": False, "errors": ["Invalid PNG signature"]}

    offset = 8
    width = height = bit_depth = color_type = 0
    seen_ihdr = False
    seen_iend = False
    idat_parts: List[bytes] = []

    while offset < len(data):
        if offset + 12 > len(data):
            errors.append("Truncated PNG chunk header")
            break
        length, ctype = struct.unpack(">I4s", data[offset : offset + 8])
        offset += 8
        if offset + length + 4 > len(data):
            errors.append(f"Truncated PNG chunk body for {ctype!r}")
            break
        cdata = data[offset : offset + length]
        offset += length
        (stored_crc,) = struct.unpack(">I", data[offset : offset + 4])
        offset += 4
        calc_crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            errors.append(f"CRC mismatch in chunk {ctype.decode('latin1', errors='replace')}")
            break
        if ctype == b"IHDR":
            if seen_ihdr or length != 13:
                errors.append("Malformed or duplicate IHDR chunk")
                break
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", cdata)
            if comp != 0 or filt != 0 or interlace != 0:
                errors.append("Unsupported PNG compression/filter/interlace mode")
            seen_ihdr = True
        elif ctype == b"IDAT":
            if not seen_ihdr:
                errors.append("IDAT encountered before IHDR")
                break
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            if length != 0:
                errors.append("Non-empty IEND chunk")
            seen_iend = True
            break

    if not seen_ihdr:
        errors.append("Missing IHDR chunk")
    if not seen_iend:
        errors.append("Missing IEND chunk")
    if offset != len(data):
        errors.append("Trailing bytes after PNG IEND chunk")
    if bit_depth != 8:
        errors.append(f"Unsupported PNG bit depth: {bit_depth}")
    channels = _COLOR_TYPE_CHANNELS.get(color_type, 0)
    if channels == 0:
        errors.append(f"Unsupported PNG color type: {color_type}")
    if width <= 0 or height <= 0 or width > _MAX_PNG_DIMENSION or height > _MAX_PNG_DIMENSION:
        errors.append(f"Invalid PNG dimensions: {width}x{height}")
    if expected_width is not None and width != expected_width:
        errors.append(f"Width mismatch: got {width}, expected {expected_width}")
    if expected_height is not None and height != expected_height:
        errors.append(f"Height mismatch: got {height}, expected {expected_height}")
    if expected_channels is not None and channels != expected_channels:
        errors.append(f"Channel mismatch: got {channels}, expected {expected_channels}")

    if errors:
        return {"ok": False, "errors": errors, "width": width, "height": height, "channels": channels}

    try:
        decomp = zlib.decompressobj()
        raw = decomp.decompress(b"".join(idat_parts), _MAX_DECOMPRESSED_BYTES + 1)
        if len(raw) > _MAX_DECOMPRESSED_BYTES:
            return {"ok": False, "errors": ["PNG decompressed payload exceeds safety bound"]}
        rows = _reconstruct_scanlines(raw, width, height, channels)
    except Exception as exc:
        return {"ok": False, "errors": [f"PNG decode failed: {exc}"]}

    seam_h = 0.0
    seam_v = 0.0
    if check_tile_seam and width >= 2 and height >= 2:
        top, bot = rows[0], rows[-1]
        seam_h = sum(abs(top[i] - bot[i]) for i in range(len(top))) / max(1, len(top))
        v_diffs: List[int] = []
        for r in rows:
            for c in range(channels):
                v_diffs.append(abs(r[c] - r[(width - 1) * channels + c]))
        seam_v = sum(v_diffs) / max(1, len(v_diffs))
        if seam_h > max_seam_delta or seam_v > max_seam_delta:
            errors.append(f"Tile seam delta exceeded bound: h={seam_h:.2f}, v={seam_v:.2f} > {max_seam_delta}")

    mean_channels = [0.0] * channels
    total_px = width * height
    for r in rows:
        for c in range(channels):
            mean_channels[c] += sum(r[c::channels])
    mean_channels = [round(v / max(1, total_px), 3) for v in mean_channels]

    return {
        "ok": len(errors) == 0,
        "outcome_code": "ok" if len(errors) == 0 else "verification_failed",
        "errors": errors,
        "width": width,
        "height": height,
        "channels": channels,
        "sha256": hashlib.sha256(data).hexdigest(),
        "mean_channels": mean_channels,
        "seam_delta_h": round(seam_h, 3),
        "seam_delta_v": round(seam_v, 3),
    }


def verify_pbr_bundle(
    bundle_meta: Mapping[str, Any],
    resolve_map_bytes: Callable[[str], bytes],
) -> Dict[str, Any]:
    """Verify a procedural PBR texture bundle manifest and its constituent PNG maps."""
    errors: List[str] = []
    maps = bundle_meta.get("maps")
    if not isinstance(maps, Mapping):
        return {"ok": False, "errors": ["Missing or invalid 'maps' section in PBR bundle"]}

    expected_specs = {
        "albedo": {"color_space": "sRGB", "channels": 3},
        "normal": {"color_space": "linear", "channels": 3},
        "roughness": {"color_space": "linear", "channels": 3},
    }
    if bundle_meta.get("normal_convention") != "opengl_y_up":
        errors.append(f"Unexpected normal_convention: {bundle_meta.get('normal_convention')!r}")

    width = bundle_meta.get("width")
    height = bundle_meta.get("height")
    map_reports: Dict[str, Any] = {}
    has_digest_mismatch = False

    for map_name, spec in expected_specs.items():
        entry = maps.get(map_name)
        if not isinstance(entry, Mapping):
            errors.append(f"Missing required PBR map: {map_name}")
            continue
        if entry.get("media_type") != "image/png":
            errors.append(f"Disallowed media_type for {map_name}: {entry.get('media_type')!r}")
            continue
        if entry.get("color_space") != spec["color_space"]:
            errors.append(
                f"Color space mismatch for {map_name}: got {entry.get('color_space')!r}, expected {spec['color_space']!r}"
            )
        try:
            raw = resolve_map_bytes(map_name)
        except Exception as exc:
            errors.append(f"Failed to read {map_name} bytes: {exc}")
            continue
        actual_sha = hashlib.sha256(raw).hexdigest()
        if entry.get("sha256") and actual_sha != entry.get("sha256"):
            has_digest_mismatch = True
            errors.append(f"Digest mismatch for {map_name}: expected {entry.get('sha256')}, got {actual_sha}")
            continue
        png_res = verify_png_bytes(
            raw,
            expected_width=width if isinstance(width, int) else None,
            expected_height=height if isinstance(height, int) else None,
            expected_channels=spec["channels"],
            check_tile_seam=True,
        )
        map_reports[map_name] = png_res
        if not png_res["ok"]:
            errors.extend(f"{map_name}: {e}" for e in png_res["errors"])
        elif map_name == "normal":
            mean_z = png_res["mean_channels"][2]
            if mean_z <= 128.0:
                errors.append(f"normal map mean Z ({mean_z}) is not positive tangent-space hemisphere (>128)")

    outcome_code = "ok" if not errors else ("digest_mismatch" if has_digest_mismatch else "verification_failed")
    return {
        "ok": len(errors) == 0,
        "outcome_code": outcome_code,
        "errors": errors,
        "map_reports": map_reports,
        "width": width,
        "height": height,
    }


def _scan_disallowed_uris(obj: Any, path: str = "$") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}"
            if k == "uri":
                bad.append(f"Disallowed external/embedded URI at {cur}: {v!r}")
            else:
                bad.extend(_scan_disallowed_uris(v, cur))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            bad.extend(_scan_disallowed_uris(item, f"{path}[{idx}]"))
    return bad


def verify_glb_bytes(
    data: bytes,
    *,
    max_triangles: int = 100_000,
    expected_textures: int = 3,
) -> Dict[str, Any]:
    """Independently verify a glTF 2.0 binary (.glb) container, geometry, accessors, and embedded PNGs."""
    errors: List[str] = []
    if not isinstance(data, (bytes, bytearray)) or len(data) < 20:
        return {"ok": False, "errors": ["GLB payload too small or invalid type"]}
    if len(data) > _MAX_GLB_BYTES:
        return {"ok": False, "errors": ["GLB payload exceeds safety bound"]}

    magic, version, total_length = struct.unpack("<4sII", data[:12])
    if magic != GLB_MAGIC:
        return {"ok": False, "errors": [f"Invalid GLB magic: {magic!r}"]}
    if version != 2:
        return {"ok": False, "errors": [f"Unsupported GLB version: {version}"]}
    if total_length != len(data):
        return {"ok": False, "errors": [f"GLB header length {total_length} != actual {len(data)}"]}

    offset = 12
    json_chunk: Optional[bytes] = None
    bin_chunk: Optional[bytes] = None
    chunk_idx = 0
    while offset < total_length:
        if offset + 8 > total_length:
            errors.append("Truncated GLB chunk header")
            break
        clen, ctype = struct.unpack("<II", data[offset : offset + 8])
        offset += 8
        if clen % 4 != 0:
            errors.append(f"GLB chunk {chunk_idx} length {clen} is not 4-byte aligned")
        if offset + clen > total_length:
            errors.append(f"GLB chunk {chunk_idx} overflows container")
            break
        cdata = data[offset : offset + clen]
        offset += clen
        if chunk_idx == 0:
            if ctype != GLB_CHUNK_JSON:
                errors.append("First GLB chunk must be JSON")
            else:
                json_chunk = cdata
        elif ctype == GLB_CHUNK_BIN and bin_chunk is None:
            bin_chunk = cdata
        chunk_idx += 1

    if json_chunk is None:
        return {"ok": False, "errors": errors or ["Missing JSON chunk"]}
    if bin_chunk is None:
        return {"ok": False, "errors": errors + ["Missing BIN chunk"]}

    try:
        gltf = json.loads(json_chunk.decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "errors": [f"Invalid GLB JSON chunk: {exc}"]}

    if not isinstance(gltf, dict):
        return {"ok": False, "errors": ["GLB JSON root must be an object"]}
    if gltf.get("asset", {}).get("version") != "2.0":
        errors.append(f"Unsupported glTF asset version: {gltf.get('asset', {}).get('version')!r}")

    # Strict URI containment: editable GLB must be self-contained with zero external URIs
    errors.extend(_scan_disallowed_uris(gltf))

    buffers = gltf.get("buffers", [])
    if not isinstance(buffers, list) or len(buffers) != 1:
        errors.append("GLB must declare exactly 1 embedded buffer")
    elif buffers[0].get("byteLength", 0) > len(bin_chunk):
        errors.append("Declared buffer byteLength exceeds BIN chunk length")

    buffer_views = gltf.get("bufferViews", [])
    for idx, bv in enumerate(buffer_views):
        b_off = int(bv.get("byteOffset", 0))
        b_len = int(bv.get("byteLength", 0))
        if b_off < 0 or b_len <= 0 or b_off + b_len > len(bin_chunk):
            errors.append(f"bufferView[{idx}] out of BIN bounds ({b_off}+{b_len} > {len(bin_chunk)})")

    accessors = gltf.get("accessors", [])
    accessor_values: Dict[int, List[Tuple[Any, ...]]] = {}
    for idx, acc in enumerate(accessors):
        bv_idx = acc.get("bufferView")
        comp_type = acc.get("componentType")
        acc_type = acc.get("type")
        count = int(acc.get("count", 0))
        acc_off = int(acc.get("byteOffset", 0))
        if bv_idx is None or not (0 <= bv_idx < len(buffer_views)):
            errors.append(f"accessor[{idx}] references invalid bufferView {bv_idx}")
            continue
        if comp_type not in _COMPONENT_STRUCT or acc_type not in _ACCESSOR_TYPE_COMPONENTS:
            errors.append(f"accessor[{idx}] has unsupported componentType/type")
            continue
        fmt_char, comp_size = _COMPONENT_STRUCT[comp_type]
        ncomp = _ACCESSOR_TYPE_COMPONENTS[acc_type]
        bv = buffer_views[bv_idx]
        stride = int(bv.get("byteStride") or (comp_size * ncomp))
        start = int(bv.get("byteOffset", 0)) + acc_off
        end = start + (count - 1) * stride + comp_size * ncomp if count > 0 else start
        if count <= 0 or end > int(bv.get("byteOffset", 0)) + int(bv.get("byteLength", 0)):
            errors.append(f"accessor[{idx}] exceeds bufferView[{bv_idx}] bounds")
            continue
        vals: List[Tuple[Any, ...]] = []
        struct_fmt = f"<{ncomp}{fmt_char}"
        for elem_i in range(count):
            pos = start + elem_i * stride
            tup = struct.unpack(struct_fmt, bin_chunk[pos : pos + comp_size * ncomp])
            if fmt_char == "f" and any(not math.isfinite(v) for v in tup):
                errors.append(f"accessor[{idx}] contains non-finite float at element {elem_i}")
                break
            vals.append(tup)
        accessor_values[idx] = vals
        if "min" in acc and "max" in acc and vals:
            decl_min = acc["min"]
            decl_max = acc["max"]
            for c_i in range(ncomp):
                actual_min = min(v[c_i] for v in vals)
                actual_max = max(v[c_i] for v in vals)
                if abs(actual_min - decl_min[c_i]) > 1e-4 or abs(actual_max - decl_max[c_i]) > 1e-4:
                    errors.append(f"accessor[{idx}] min/max mismatch on component {c_i}")
                    break

    # Mesh topology, UV presence, index bounds, triangle budget
    meshes = gltf.get("meshes", [])
    total_triangles = 0
    total_vertices = 0
    if not meshes:
        errors.append("GLB contains no meshes")
    for m_idx, mesh in enumerate(meshes):
        for p_idx, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            for req_attr in ("POSITION", "NORMAL", "TEXCOORD_0"):
                if req_attr not in attrs:
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}] missing required attribute {req_attr}")
            pos_acc = attrs.get("POSITION")
            vert_count = len(accessor_values.get(pos_acc, []))
            total_vertices += vert_count
            idx_acc = prim.get("indices")
            if idx_acc is None or idx_acc not in accessor_values:
                errors.append(f"mesh[{m_idx}].primitive[{p_idx}] missing valid indices accessor")
            else:
                flat_indices = [v[0] for v in accessor_values[idx_acc]]
                if len(flat_indices) < 3 or len(flat_indices) % 3 != 0:
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}] index count {len(flat_indices)} not divisible by 3")
                elif any(i < 0 or i >= vert_count for i in flat_indices):
                    errors.append(f"mesh[{m_idx}].primitive[{p_idx}] has out-of-range vertex index")
                total_triangles += len(flat_indices) // 3

    if total_triangles < 1 or total_triangles > max_triangles:
        errors.append(f"Triangle count {total_triangles} outside allowed range [1, {max_triangles}]")

    # Material PBR binding & embedded PNG image verification
    materials = gltf.get("materials", [])
    if not materials:
        errors.append("GLB contains no materials")
    else:
        pbr = materials[0].get("pbrMetallicRoughness", {})
        if "baseColorTexture" not in pbr:
            errors.append("Material missing pbrMetallicRoughness.baseColorTexture")
        if "metallicRoughnessTexture" not in pbr:
            errors.append("Material missing pbrMetallicRoughness.metallicRoughnessTexture")
        if "normalTexture" not in materials[0]:
            errors.append("Material missing normalTexture")

    images = gltf.get("images", [])
    if len(images) < expected_textures:
        errors.append(f"Expected at least {expected_textures} embedded images, found {len(images)}")
    embedded_image_reports: List[Dict[str, Any]] = []
    for img_idx, img in enumerate(images):
        if img.get("mimeType") != "image/png":
            errors.append(f"image[{img_idx}] has unsupported mimeType: {img.get('mimeType')!r}")
            continue
        bv_idx = img.get("bufferView")
        if bv_idx is None or not (0 <= bv_idx < len(buffer_views)):
            errors.append(f"image[{img_idx}] missing valid bufferView")
            continue
        bv = buffer_views[bv_idx]
        b_off = int(bv.get("byteOffset", 0))
        b_len = int(bv.get("byteLength", 0))
        img_bytes = bin_chunk[b_off : b_off + b_len]
        rep = verify_png_bytes(img_bytes)
        embedded_image_reports.append(rep)
        if not rep["ok"]:
            errors.extend(f"embedded image[{img_idx}]: {e}" for e in rep["errors"])

    return {
        "ok": len(errors) == 0,
        "outcome_code": "ok" if len(errors) == 0 else "verification_failed",
        "errors": errors,
        "byte_count": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "mesh_count": len(meshes),
        "vertex_count": total_vertices,
        "triangle_count": total_triangles,
        "material_count": len(materials),
        "embedded_image_count": len(images),
        "embedded_image_reports": embedded_image_reports,
    }
