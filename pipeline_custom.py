#!/usr/bin/env python3
"""
Custom Python 3D Mesh Optimization Pipeline
══════════════════════════════════════════════════════════════════
Step 1 → Load original OBJ + UV coords. Generate dummy texture if none.
Step 2 → Decimate using fast-simplification.
Step 3 → UV unwrap using xatlas.
Step 4 → Bake texture from original UV space → new UV space.
Step 5 → Export optimised GLB (geometry + baked texture).
Step 6 → Export original preview GLB for comparison.

Run:
  python3 pipeline_custom.py
  python3 pipeline_custom.py --faces 2500 --tex-size 2048
══════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from PIL import Image
import trimesh
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation, uniform_filter

try:
    import fast_simplification as fs
    import xatlas
except ImportError:
    print("Error: Missing required packages.")
    print("Please run: pip install --break-system-packages xatlas fast-simplification scipy pillow trimesh numpy")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

ORIGINAL_OBJ     = os.path.join(ASSETS_DIR, "original.obj")
ORIGINAL_TEXTURE = os.path.join(ASSETS_DIR, "texture_original.png")

def find_texture_from_mtl(obj_path):
    """Parse the .mtl file referenced by the OBJ and return the map_Kd texture path, or None."""
    mtl_name = None
    with open(obj_path) as fh:
        for line in fh:
            if line.startswith("mtllib "):
                mtl_name = line.split()[1]
                break
    if not mtl_name:
        return None
    mtl_path = os.path.join(os.path.dirname(obj_path), mtl_name)
    if not os.path.exists(mtl_path):
        return None
    with open(mtl_path) as fh:
        for line in fh:
            if line.strip().lower().startswith("map_kd"):
                tex_name = line.split()[-1]
                tex_path = os.path.join(os.path.dirname(obj_path), tex_name)
                if os.path.exists(tex_path):
                    return tex_path
    return None

# ── Logging ────────────────────────────────────────────────────────────────────
def log(step, msg, progress=None):
    payload = {"step": step, "msg": msg}
    if progress is not None:
        payload["progress"] = progress
    print(json.dumps(payload), flush=True)


# ══════════════════════════════════════════════════════════════════
# Step 1 — Load original OBJ (geometry + UV coords) & Generate Texture
# ══════════════════════════════════════════════════════════════════

def load_obj_with_uvs(obj_path):
    log(1, f"Loading original OBJ: {os.path.basename(obj_path)}")

    positions, texcoords = [], []
    face_v_idx, face_vt_idx = [], []

    with open(obj_path, "r") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            tok = parts[0]
            if tok == "v":
                positions.append([float(x) for x in parts[1:4]])
            elif tok == "vt":
                texcoords.append([float(x) for x in parts[1:3]])
            elif tok == "f":
                vi, vti = [], []
                for token in parts[1:]:
                    idxs = token.split("/")
                    vi.append(int(idxs[0]) - 1)
                    vti.append(int(idxs[1]) - 1 if len(idxs) > 1 and idxs[1] else 0)
                # Triangulate fan
                for k in range(1, len(vi) - 1):
                    face_v_idx.append([vi[0],  vi[k],  vi[k + 1]])
                    face_vt_idx.append([vti[0], vti[k], vti[k + 1]])

    if not texcoords:
        raise RuntimeError(f"No UV coordinates (vt lines) found in {obj_path}")

    positions  = np.array(positions,  dtype=np.float32)
    texcoords  = np.array(texcoords,  dtype=np.float32)
    face_v_idx = np.array(face_v_idx,  dtype=np.int32)
    face_vt_idx= np.array(face_vt_idx, dtype=np.int32)

    key_to_row = {}
    exp_verts, exp_uvs, exp_faces = [], [], []
    for fv, fvt in zip(face_v_idx, face_vt_idx):
        tri = []
        for vi, vti in zip(fv, fvt):
            key = (int(vi), int(vti))
            if key not in key_to_row:
                key_to_row[key] = len(exp_verts)
                exp_verts.append(positions[vi])
                exp_uvs.append(texcoords[vti])
            tri.append(key_to_row[key])
        exp_faces.append(tri)

    exp_verts = np.array(exp_verts, dtype=np.float32)
    exp_uvs   = np.array(exp_uvs,   dtype=np.float32)
    exp_faces = np.array(exp_faces,  dtype=np.int32)

    mesh = trimesh.Trimesh(vertices=exp_verts, faces=exp_faces, process=False)
    log(1,
        f"Loaded — {len(exp_verts):,} vertices · {len(exp_faces):,} faces · "
        f"{len(texcoords):,} UV coords",
        progress=100)
    return mesh, exp_uvs


def _hsv_to_rgb(h, s, v):
    """Vectorised HSV→RGB. All arrays shape (N,), output (N, 3) float32 in [0,1]."""
    hi = (h * 6).astype(np.int32) % 6
    f  = h * 6 - np.floor(h * 6)
    p  = v * (1.0 - s)
    q  = v * (1.0 - f * s)
    t  = v * (1.0 - (1.0 - f) * s)
    rgb = np.zeros((len(h), 3), dtype=np.float32)
    for i, (c0, c1, c2) in enumerate([(v,t,p),(q,v,p),(p,v,t),(p,q,v),(t,p,v),(v,p,q)]):
        m = hi == i
        rgb[m] = np.stack([c0[m], c1[m], c2[m]], axis=-1)
    return rgb


def generate_position_texture(orig_mesh, orig_uvs, size=2048):
    """
    Rasterise the original UV layout and colour each texel by the 3-D surface
    position of the corresponding mesh point (angle around Y → hue, height → value).
    The result is saved as assets/texture_original.png and used as the source
    texture for baking.
    """
    log(1, f"Generating {size}×{size} position-based UV texture from OBJ geometry…")
    vertices = orig_mesh.vertices.astype(np.float32)
    faces    = orig_mesh.faces

    y_min, y_max = vertices[:, 1].min(), vertices[:, 1].max()
    y_range = max(y_max - y_min, 1e-8)

    img  = np.full((size, size, 3), 30, dtype=np.uint8)   # dark background
    mask = np.zeros((size, size), dtype=bool)

    all_py, all_px, all_p3d = [], [], []

    for face in faces:
        uv0, uv1, uv2 = orig_uvs[face[0]], orig_uvs[face[1]], orig_uvs[face[2]]
        p0,  p1,  p2  = vertices[face[0]], vertices[face[1]], vertices[face[2]]

        # Bounding box in image space (OBJ V=0=bottom → image py=(1-v)*size)
        u_min = min(uv0[0], uv1[0], uv2[0]); u_max = max(uv0[0], uv1[0], uv2[0])
        v_min = min(uv0[1], uv1[1], uv2[1]); v_max = max(uv0[1], uv1[1], uv2[1])
        px0 = max(0,        int(np.floor(u_min * size)))
        px1 = min(size - 1, int(np.ceil (u_max * size)))
        py0 = max(0,        int(np.floor((1.0 - v_max) * size)))
        py1 = min(size - 1, int(np.ceil ((1.0 - v_min) * size)))

        if px0 > px1 or py0 > py1:
            continue

        gx = np.arange(px0, px1 + 1, dtype=np.int32)
        gy = np.arange(py0, py1 + 1, dtype=np.int32)
        gx, gy = np.meshgrid(gx, gy)
        gx = gx.ravel(); gy = gy.ravel()

        # Convert image coords → OBJ UV (flip V: image row 0 = UV V=1)
        u = (gx + 0.5) / size
        v = 1.0 - (gy + 0.5) / size

        bary = _sample_barycentric(u, v, uv0, uv1, uv2)
        if bary is None:
            continue
        r, s, t = bary
        inside = (r >= -1e-5) & (s >= -1e-5) & (t >= -1e-5)
        if not np.any(inside):
            continue

        p3d = (r[inside, None] * p0 + s[inside, None] * p1 + t[inside, None] * p2)
        all_p3d.append(p3d)
        all_px.append(gx[inside])
        all_py.append(gy[inside])

    if not all_p3d:
        log(1, "WARNING: no pixels rasterised — returning blank texture")
        return Image.fromarray(img)

    all_p3d = np.vstack(all_p3d)
    all_px  = np.concatenate(all_px)
    all_py  = np.concatenate(all_py)

    # Colour: hue = angle around Y axis, value = normalised height
    hue = (np.arctan2(all_p3d[:, 2], all_p3d[:, 0]) / (2.0 * np.pi)) % 1.0
    val = 0.35 + 0.65 * np.clip((all_p3d[:, 1] - y_min) / y_range, 0.0, 1.0)
    sat = np.full(len(hue), 0.82, dtype=np.float32)

    rgb = (_hsv_to_rgb(hue.astype(np.float32), sat, val.astype(np.float32)) * 255).clip(0, 255).astype(np.uint8)
    img[all_py, all_px] = rgb

    log(1, f"Position texture generated ({len(all_px):,} texels filled)", progress=100)
    return Image.fromarray(img)


# ══════════════════════════════════════════════════════════════════
# Step 2 — Decimation & UV Unwrap via Python (fast-simplification & xatlas)
# ══════════════════════════════════════════════════════════════════

def decimate_and_unwrap_python(orig_mesh, target_faces):
    log(2, f"Decimating mesh to ~{target_faces:,} faces using fast-simplification...")
    
    verts = orig_mesh.vertices
    faces = orig_mesh.faces
    
    # fast-simplification requires simple manifold-like arrays
    # Decimation
    try:
        new_verts, new_faces = fs.simplify(verts, faces, target_count=target_faces)
        log(2, f"Decimated to {len(new_faces)} faces")
    except Exception as e:
        log(2, f"Target count failed: {e}. Trying target_reduction...")
        fraction = min(1.0, target_faces / float(len(faces)))
        reduction = max(0.0, 1.0 - fraction)
        new_verts, new_faces = fs.simplify(verts, faces, target_reduction=reduction)
        log(2, f"Decimated to {len(new_faces)} faces using target_reduction {reduction:.3f}")
    
    log(2, f"Unwrapping using xatlas...")
    atlas = xatlas.Atlas()
    atlas.add_mesh(new_verts.astype(np.float32), new_faces.astype(np.uint32))

    chart_opts = xatlas.ChartOptions()
    pack_opts  = xatlas.PackOptions()
    pack_opts.rotate_charts = False  # keep islands axis-aligned, no arbitrary rotations
    pack_opts.padding = 2            # 2-texel gutter to avoid bleed at seams
    atlas.generate(chart_opts, pack_opts)

    # get_mesh returns (vmapping_flat, indices_Nx3, uvs_Nx2) — all normalized [0,1]
    vmapping, indices, uvs = atlas.get_mesh(0)
    vmapping = vmapping.astype(np.int32)
    indices  = indices.astype(np.int32)
    uvs      = uvs.astype(np.float32)

    uv_mesh_verts = new_verts[vmapping]
    uv_mesh = trimesh.Trimesh(vertices=uv_mesh_verts, faces=indices, process=False)
    log(2, f"XAtlas Done → {len(uv_mesh_verts):,} UV-vertices", progress=100)
    
    return uv_mesh, uvs


# ══════════════════════════════════════════════════════════════════
# Step 3 — Texture baking  (original UV space → new UV space)
# ══════════════════════════════════════════════════════════════════

def _sample_barycentric(pts_u, pts_v, uv0, uv1, uv2):
    v0    = uv1 - uv0
    v1    = uv2 - uv0
    denom = v0[0] * v1[1] - v0[1] * v1[0]
    if abs(denom) < 1e-12:
        return None
    du = pts_u - uv0[0]
    dv = pts_v - uv0[1]
    s  = (du * v1[1] - dv * v1[0]) / denom
    t  = (v0[0] * dv - v0[1] * du) / denom
    r  = 1.0 - s - t
    return r, s, t


def _dilate_seams(img, mask, iterations=8):
    result       = img.copy().astype(np.float32)
    current_mask = mask.copy()
    for _ in range(iterations):
        dilated = binary_dilation(current_mask)
        new_px  = dilated & ~current_mask
        if not np.any(new_px):
            break
        for c in range(3):
            blurred = uniform_filter(result[:, :, c], size=3)
            result[:, :, c] = np.where(new_px, blurred, result[:, :, c])
        current_mask = dilated
    return result.astype(np.uint8)


def bake(exp_orig_mesh, exp_uvs, uv_mesh, new_uvs, texture_path,
         tex_size=2048, batch_size=50_000, dilate_iterations=8):
    log(3, f"Baking texture {tex_size}×{tex_size} …")

    tex_w, tex_h = tex_size, tex_size
    if texture_path and os.path.exists(texture_path):
        orig_tex     = np.array(Image.open(texture_path).convert("RGB"))
        tex_h, tex_w = orig_tex.shape[:2]
    else:
        orig_tex = None

    new_verts   = uv_mesh.vertices
    new_faces   = uv_mesh.faces

    baked = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    mask  = np.zeros((tex_size, tex_size),    dtype=bool)

    log(3, "  Rasterising UV triangles …", progress=10)
    all_p3d, all_px, all_py = [], [], []

    for face in new_faces:
        uv0, uv1, uv2 = new_uvs[face[0]], new_uvs[face[1]], new_uvs[face[2]]
        p0,  p1,  p2  = new_verts[face[0]], new_verts[face[1]], new_verts[face[2]]

        px0 = max(0,          int(np.floor(min(uv0[0], uv1[0], uv2[0]) * tex_size)))
        px1 = min(tex_size-1, int(np.ceil (max(uv0[0], uv1[0], uv2[0]) * tex_size)))
        py0 = max(0,          int(np.floor(min(uv0[1], uv1[1], uv2[1]) * tex_size)))
        py1 = min(tex_size-1, int(np.ceil (max(uv0[1], uv1[1], uv2[1]) * tex_size)))

        if px0 > px1 or py0 > py1:
            continue

        gx = np.arange(px0, px1 + 1, dtype=np.int32)
        gy = np.arange(py0, py1 + 1, dtype=np.int32)
        gx, gy = np.meshgrid(gx, gy)
        gx = gx.ravel()
        gy = gy.ravel()
        u  = (gx + 0.5) / tex_size
        v  = (gy + 0.5) / tex_size

        result = _sample_barycentric(u, v, uv0, uv1, uv2)
        if result is None:
            continue
        r, s, t = result
        inside = (r >= -1e-5) & (s >= -1e-5) & (t >= -1e-5)
        if not np.any(inside):
            continue

        r, s, t = r[inside], s[inside], t[inside]
        p3d = r[:, None] * p0 + s[:, None] * p1 + t[:, None] * p2
        all_p3d.append(p3d)
        all_px.append(gx[inside])
        all_py.append(gy[inside])

    if not all_p3d:
        log(3, "WARNING: no pixels rasterised — returning blank texture")
        return Image.fromarray(baked)

    all_p3d = np.vstack(all_p3d)
    all_px  = np.concatenate(all_px)
    all_py  = np.concatenate(all_py)
    n_pts   = len(all_p3d)
    log(3, f"  {n_pts:,} pixel samples collected", progress=30)

    log(3, "  Building proximity query on original mesh …", progress=35)
    prox_query = trimesh.proximity.ProximityQuery(exp_orig_mesh)
    colors_out = np.zeros((n_pts, 3), dtype=np.uint8)

    for start in range(0, n_pts, batch_size):
        end     = min(start + batch_size, n_pts)
        chunk   = all_p3d[start:end]
        pct     = int(35 + 55 * end / n_pts)

        closest_pts, _dist, triangle_ids = prox_query.on_surface(chunk)
        valid = triangle_ids >= 0

        if np.any(valid):
            face_ids   = triangle_ids[valid]
            hit_points = closest_pts[valid]

            orig_tri = exp_orig_mesh.vertices[exp_orig_mesh.faces[face_ids]]
            bary     = trimesh.triangles.points_to_barycentric(orig_tri, hit_points)
            bary     = np.clip(bary, 0, 1)
            bary    /= bary.sum(axis=1, keepdims=True).clip(1e-12, None)

            if exp_uvs is not None and orig_tex is not None:
                o_uvs = exp_uvs[exp_orig_mesh.faces[face_ids]]
                iuv   = (bary[:, :, None] * o_uvs).sum(axis=1)

                fx = np.clip(iuv[:, 0] * tex_w - 0.5, 0.0, tex_w - 1.0)
                # OBJ UV V=0 is at the bottom; image row 0 is the top — flip V
                fy = np.clip((1.0 - iuv[:, 1]) * tex_h - 0.5, 0.0, tex_h - 1.0)
                x0 = np.floor(fx).astype(np.int32)
                y0 = np.floor(fy).astype(np.int32)
                x1 = np.clip(x0 + 1, 0, tex_w - 1)
                y1 = np.clip(y0 + 1, 0, tex_h - 1)
                wx = (fx - x0)[:, None]
                wy = (fy - y0)[:, None]
                sampled = (
                    (1.0 - wy) * ((1.0 - wx) * orig_tex[y0, x0].astype(np.float32)
                                   +      wx  * orig_tex[y0, x1].astype(np.float32))
                    +      wy  * ((1.0 - wx) * orig_tex[y1, x0].astype(np.float32)
                                   +      wx  * orig_tex[y1, x1].astype(np.float32))
                ).astype(np.uint8)
            else:
                sampled = np.full((len(face_ids), 3), 200, dtype=np.uint8)

            colors_chunk = colors_out[start:end]
            colors_chunk[valid] = sampled
            colors_out[start:end] = colors_chunk

        log(3, f"  Baking … {end:,}/{n_pts:,}", progress=pct)

    # xatlas V=0 is at the bottom but image row 0 is the top.
    # Trimesh flips V when writing GLTF (OpenGL→GLTF convention), so the
    # baked image must be stored flipped so both flips cancel out correctly.
    flipped_py = tex_size - 1 - all_py
    baked[flipped_py, all_px] = colors_out
    mask[flipped_py,  all_px] = True

    if dilate_iterations > 0:
        log(3, f"  Filling UV seams (iters={dilate_iterations}) …", progress=92)
        baked = _dilate_seams(baked, mask, iterations=dilate_iterations)

    log(3, "Texture bake complete", progress=100)
    return Image.fromarray(baked)


# ══════════════════════════════════════════════════════════════════
# Step 4 — Export GLB
# ══════════════════════════════════════════════════════════════════

def export_glb(uv_mesh, new_uvs, texture_img, path):
    log(4, f"Exporting optimised GLB → {os.path.basename(path)} …")
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=texture_img,
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicFactor=0.0,
        roughnessFactor=1.0,
    )
    out_uvs = new_uvs.copy()
    uv_mesh.visual = trimesh.visual.TextureVisuals(uv=out_uvs, material=material)
    uv_mesh.export(path)
    log(4, f"GLB saved — {os.path.getsize(path) // 1024} KB", progress=100)


def export_original_preview(orig_mesh, orig_uvs, texture_path, path):
    log(4, "Exporting original preview GLB …")
    try:
        preview = trimesh.Trimesh(
            vertices=orig_mesh.vertices.copy(),
            faces=orig_mesh.faces.copy(),
            process=False,
        )
        
        if texture_path and os.path.exists(texture_path) and orig_uvs is not None:
            tex = Image.open(texture_path).convert("RGB")
            mat = trimesh.visual.material.PBRMaterial(
                baseColorTexture=tex,
                baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
                metallicFactor=0.0,
                roughnessFactor=1.0,
            )
            preview.visual = trimesh.visual.TextureVisuals(uv=orig_uvs.copy(), material=mat)
        else:
            preview.visual = orig_mesh.visual

        preview.export(path)
        log(4, f"Original preview saved — {os.path.getsize(path) // 1024} KB")
    except Exception as e:
        log(4, f"Original preview skipped: {e}")


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="3D Mesh Optimization Pipeline (Python xatlas edition)"
    )
    parser.add_argument("--faces",        type=int, default=2500,
                        help="Target face count for optimised mesh (default 2500)")
    parser.add_argument("--tex-size",     type=int, default=2048,
                        help="Baked texture resolution in pixels (default 2048)")
    parser.add_argument("--dilate-iters", type=int, default=8,
                        help="UV-seam dilation iterations (default 8; 0 disables)")
    parser.add_argument("--obj",     default=ORIGINAL_OBJ,
                        help=f"Input OBJ path (default: assets/original.obj)")
    parser.add_argument("--texture", default=None,
                        help=f"Input texture PNG")
    parser.add_argument("--out",     default=OUTPUT_DIR,
                        help=f"Output directory (default: output/)")

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    if not os.path.exists(args.obj):
        raise FileNotFoundError(
            f"OBJ not found: {args.obj}\n"
            f"Place your mesh at: {ORIGINAL_OBJ}"
        )

    try:
        orig_mesh, orig_uvs = load_obj_with_uvs(args.obj)
    except RuntimeError:
        log(1, f"No UVs in {args.obj}. Mesh must contain UV coordinates (vt lines).")
        sys.exit(1)

    # ── Resolve source texture (priority order) ──────────────────────────────
    # 1. Explicit --texture arg
    # 2. assets/texture_original.png (previously generated or provided)
    # 3. assets/original.png (legacy name)
    # 4. Texture referenced by the .mtl file
    # 5. Generate from OBJ UV+geometry and save as assets/texture_original.png
    if args.texture is None and os.path.exists(ORIGINAL_TEXTURE):
        args.texture = ORIGINAL_TEXTURE
    if args.texture is None:
        fallback = os.path.join(ASSETS_DIR, "original.png")
        if os.path.exists(fallback):
            args.texture = fallback
    if args.texture is None:
        args.texture = find_texture_from_mtl(args.obj)
    if args.texture is None or not os.path.exists(args.texture):
        log(1, "No source texture found — generating position-based UV texture from OBJ geometry…")
        tx_img = generate_position_texture(orig_mesh, orig_uvs, size=args.tex_size)
        tx_img.save(ORIGINAL_TEXTURE)
        args.texture = ORIGINAL_TEXTURE
        log(1, f"Saved generated texture → assets/texture_original.png")

    # 2. Decimate and UV Unwrap natively
    uv_mesh, new_uvs = decimate_and_unwrap_python(orig_mesh, args.faces)

    # 3. Bake original mapped texture into new UV layout
    baked_img = bake(
        orig_mesh, orig_uvs,  # our original mesh with its UVs
        uv_mesh, new_uvs,     # our new xatlas unwrapped mesh
        args.texture,
        tex_size=args.tex_size,
        dilate_iterations=args.dilate_iters,
    )

    # 4. Save Baked Texture
    tex_out = os.path.join(args.out, "baked_texture.png")
    baked_img.save(tex_out)
    log(3, f"Texture saved → {os.path.basename(tex_out)}")

    # 5. Export
    glb_path = os.path.join(args.out, "optimized.glb")
    export_glb(uv_mesh, new_uvs, baked_img, glb_path)

    orig_glb = os.path.join(args.out, "original_preview.glb")
    export_original_preview(orig_mesh, orig_uvs, args.texture, orig_glb)

    stats = {
        "original":  {"vertices": len(orig_mesh.vertices), "faces": len(orig_mesh.faces)},
        "optimized": {"vertices": len(uv_mesh.vertices),   "faces": len(uv_mesh.faces)},
        "reduction": round(100 * (1 - len(uv_mesh.faces) / len(orig_mesh.faces)), 1),
        "texture":   f"{args.tex_size}×{args.tex_size}",
        "time_sec":  round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    log(4, json.dumps({"COMPLETE": True, "stats": stats}), progress=100)
    print("\n✓ Done. Output files:")
    print(f"  {glb_path}")
    print(f"  {tex_out}")
    print(f"  {orig_glb}")

if __name__ == "__main__":
    main()
