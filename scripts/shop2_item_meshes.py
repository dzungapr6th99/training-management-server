"""Export the 8 shop2 item models (robot-resource/grocery_props/<item>.usdc) as coloured meshes for FoundationPose.

Each item is written in its own root frame (the frame shop2_sim.py reports in obj_pose_robot: origin at the base),
in metres, as PLY with per-vertex colour: the mesh is subdivided until edges are under --edge m and the label
texture is sampled at each vertex, so a renderer without UV support still shows the label.

  E:\\AI-20K\\envs\\perception\\Scripts\\python.exe shop2_item_meshes.py --out E:\\AI-20K\\models\\foundationpose\\meshes
"""

import argparse
from pathlib import Path
from mhh_paths import ROOT as STUDIO_ROOT

import numpy as np
import trimesh
from PIL import Image
from pxr import Usd, UsdGeom, UsdShade

PROPS = STUDIO_ROOT / "robot-resource" / "grocery_props"
ITEMS = ("coca_cola", "pepsi", "lime_soda", "snack_box", "milk_carton", "water_bottle", "brown_coffee", "yakult")


def material_colour(prim, props):
    """(texture image or None, base RGB 0..1) of the mesh's bound material."""
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    tex, base = None, np.array([0.7, 0.7, 0.7])
    if not mat:
        return tex, base
    for p in Usd.PrimRange(mat.GetPrim()):
        if not p.IsA(UsdShade.Shader):
            continue
        sh = UsdShade.Shader(p)
        c = sh.GetInput("diffuseColor")
        if c and c.Get() is not None:
            base = np.array(c.Get(), float)
        f = sh.GetInput("file")
        if f and f.Get() is not None:
            tex = np.asarray(Image.open(props / f.Get().path.lstrip("./")).convert("RGB"), np.float32) / 255.0
    return tex, base


def mesh_parts(stage, props):
    root = stage.GetDefaultPrim() or next(iter(stage.GetPseudoRoot().GetChildren()))
    root_inv = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(prim)
        pts = np.array(m.GetPointsAttr().Get(), float)
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * root_inv
        M = np.array(xf, float)  # row-vector convention: p' = p @ M
        pts = (np.c_[pts, np.ones(len(pts))] @ M)[:, :3] * scale
        counts = np.array(m.GetFaceVertexCountsAttr().Get())
        idx = np.array(m.GetFaceVertexIndicesAttr().Get())
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        uv, interp = (np.array(st.Get(), float), st.GetInterpolation()) if st and st.Get() is not None else (None, None)
        if uv is not None and st.IsIndexed():
            uv = uv[np.array(st.GetIndices())]
        # fan-triangulate; every triangle corner gets its own vertex (UVs are per face-vertex)
        tri_corner, tri_face = [], []
        start = 0
        for fi, c in enumerate(counts):
            for k in range(1, c - 1):
                tri_corner.append((start, start + k, start + k + 1))
                tri_face.append(fi)
            start += c
        tri_corner, tri_face = np.array(tri_corner), np.array(tri_face)
        V = pts[idx[tri_corner.ravel()]]
        if uv is None:
            UV = np.zeros((len(V), 2))
        elif interp == "faceVarying":
            UV = uv[tri_corner.ravel()]
        else:  # vertex / varying
            UV = uv[idx[tri_corner.ravel()]]
        # material per face: GeomSubsets (e.g. the printed label band of a can) override the mesh binding
        face_mat = np.full(len(counts), -1)
        groups = [prim]
        for sub in UsdGeom.Subset.GetGeomSubsets(UsdGeom.Imageable(prim)):
            face_mat[np.array(sub.GetIndicesAttr().Get(), int)] = len(groups)
            groups.append(sub.GetPrim())
        face_mat[face_mat < 0] = 0
        for g, gprim in enumerate(groups):
            tris = np.nonzero(face_mat[tri_face] == g)[0]
            if not len(tris):
                continue
            corners = (tris[:, None] * 3 + np.arange(3)).ravel()
            tex, base = material_colour(gprim, props)
            yield V[corners], np.arange(len(corners)).reshape(-1, 3), UV[corners], tex, base


def colour(uv, tex, base):
    if tex is None:
        return np.tile(base, (len(uv), 1))
    h, w = tex.shape[:2]
    u = np.mod(uv[:, 0], 1.0) * (w - 1)
    v = (1.0 - np.mod(uv[:, 1], 1.0)) * (h - 1)
    return tex[np.rint(v).astype(int), np.rint(u).astype(int)]


def export(item, out, edge):
    stage = Usd.Stage.Open(str(PROPS / f"{item}.usdc"))
    parts = []
    for V, F, UV, tex, base in mesh_parts(stage, PROPS):
        for _ in range(10):  # split only the long faces (T-junctions are fine for rendering)
            e = np.max([np.linalg.norm(V[F[:, i]] - V[F[:, (i + 1) % 3]], axis=1) for i in range(3)], axis=0)
            long = np.nonzero(e > edge)[0]
            if not len(long):
                break
            V, F, attr = trimesh.remesh.subdivide(V, F, face_index=long, vertex_attributes={"uv": UV})
            UV = attr["uv"]
        rgb = np.clip(colour(UV, tex, base) * 255, 0, 255).astype(np.uint8)
        parts.append(trimesh.Trimesh(V, F, vertex_colors=np.c_[rgb, np.full(len(rgb), 255, np.uint8)], process=False))
    mesh = trimesh.util.concatenate(parts)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    path = out / f"{item}.ply"
    mesh.export(path)
    lo, hi = mesh.bounds
    print(f"{item}: {len(mesh.vertices)} vertices, size {np.round(hi - lo, 3)} m, z {lo[2]:.3f}..{hi[2]:.3f} -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="E:/AI-20K/models/foundationpose/meshes")
    ap.add_argument("--edge", type=float, default=0.006, help="subdivide until edges are shorter than this (m)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in ITEMS:
        export(item, out, args.edge)


if __name__ == "__main__":
    main()
