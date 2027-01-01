import numpy as np


def signed_mesh_volume(verts, faces):
    if len(faces) == 0:
        return 0.0
    tris = verts[faces]
    return float(np.sum(np.cross(tris[:, 0], tris[:, 1]) * tris[:, 2]) / 6.0)


def safe_mesh_cleanup(mesh, check_winding=True, use_fix_normals=False):
    mesh.merge_vertices()
    non_deg = mesh.nondegenerate_faces()
    if not np.any(non_deg):
        raise ValueError("Geçerli üçgen yüzeyi kalmadı.")
    if not np.all(non_deg):
        mesh.update_faces(non_deg)
    if hasattr(mesh, "remove_unreferenced_vertices"):
        mesh.remove_unreferenced_vertices()
    if check_winding and len(mesh.faces) > 0:
        vol = signed_mesh_volume(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int64),
        )
        if vol < 0.0:
            mesh.invert()
    if use_fix_normals:
        try:
            mesh.fix_normals()
        except Exception:
            pass
    return mesh


def largest_polygon(geom):
    if geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0]
        if polys:
            return max(polys, key=lambda g: g.area)
    return None


def extract_x_intervals(geom):
    raw = []
    if geom.is_empty:
        return []
    if geom.geom_type in ("LineString", "LinearRing"):
        xs = [c[0] for c in geom.coords]
        if len(xs) >= 2:
            raw.append((min(xs), max(xs)))
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            raw.extend(extract_x_intervals(g))
    if not raw:
        return []
    raw.sort(key=lambda p: p[0])
    merged = [raw[0]]
    for x0, x1 in raw[1:]:
        px0, px1 = merged[-1]
        if x0 <= px1 + 0.5:
            merged[-1] = (px0, max(px1, x1))
        else:
            merged.append((x0, x1))
    return [(x0, x1) for x0, x1 in merged if (x1 - x0) >= 0.5]


def extract_longest_true_run(mask_bool, pts):
    n = len(mask_bool)
    if n == 0 or not np.any(mask_bool) or np.all(mask_bool):
        return None
    false_idxs = np.where(~mask_bool)[0]
    shift = int(false_idxs[0])
    rot_m = np.roll(mask_bool, -shift)
    rot_p = np.roll(pts, -shift, axis=0)
    best_s = -1
    best_e = -1
    cur_s = -1
    for i, val in enumerate(rot_m):
        if val and cur_s == -1:
            cur_s = i
        elif not val and cur_s != -1:
            if (i - cur_s) > (best_e - best_s):
                best_s, best_e = cur_s, i
            cur_s = -1
    if cur_s != -1 and (n - cur_s) > (best_e - best_s):
        best_s, best_e = cur_s, n
    if best_e - best_s < 3:
        return None
    return rot_p[best_s:best_e].copy()


def resample_polyline(pts, num_pts):
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return np.repeat(pts[:1], num_pts, axis=0)
    diffs = np.diff(pts, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(dists)])
    total = cum[-1]
    if total < 1e-6:
        return np.repeat(pts[:1], num_pts, axis=0)
    targets = np.linspace(0.0, total, num_pts)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.column_stack([xs, ys])


def resample_closed_loop(pts, step=2.5):
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return pts
    closed = np.vstack([pts, pts[0]])
    diffs = np.diff(closed, axis=0)
    perim = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    n_pts = int(np.clip(perim / max(step, 0.5), 120, 600))
    return resample_polyline(closed, n_pts)[:-1]


def smooth_curve(arr, passes=3, pin_ends=True):
    out = np.asarray(arr, dtype=np.float64).copy()
    if len(out) < 3:
        return out
    for _ in range(passes):
        nxt = out.copy()
        nxt[1:-1] = 0.25 * out[:-2] + 0.50 * out[1:-1] + 0.25 * out[2:]
        if not pin_ends:
            nxt[0] = 0.70 * out[0] + 0.30 * out[1]
            nxt[-1] = 0.70 * out[-1] + 0.30 * out[-2]
        out = nxt
    return out


def x_span_of_geom(geom):
    xs = []
    if geom.is_empty:
        return None
    if geom.geom_type == "Point":
        xs.append(geom.x)
    elif geom.geom_type in ("LineString", "LinearRing"):
        xs.extend([c[0] for c in geom.coords])
    elif geom.geom_type == "Polygon":
        xs.extend([c[0] for c in geom.exterior.coords])
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            span = x_span_of_geom(g)
            if span is not None:
                xs.extend(span)
    if not xs:
        return None
    return min(xs), max(xs)
