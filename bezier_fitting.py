import cv2
import numpy as np


def eval_cubic_bezier(ctrl, num=20):
    t = np.linspace(0.0, 1.0, num)[:, None]
    b0 = (1.0 - t) ** 3
    b1 = 3.0 * ((1.0 - t) ** 2) * t
    b2 = 3.0 * (1.0 - t) * (t ** 2)
    b3 = t ** 3
    return b0 * ctrl[0] + b1 * ctrl[1] + b2 * ctrl[2] + b3 * ctrl[3]


def fit_cubic_bezier_ls(seg):
    p0 = seg[0]
    p3 = seg[-1]
    if len(seg) <= 3:
        return np.array([
            p0,
            p0 + (p3 - p0) / 3.0,
            p0 + 2.0 * (p3 - p0) / 3.0,
            p3,
        ], dtype=np.float64)

    diffs = np.diff(seg, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(dists)])
    total = cum[-1]
    if total < 1e-6:
        return np.array([p0, p0, p3, p3], dtype=np.float64)

    t = cum / total
    b0 = (1.0 - t) ** 3
    b1 = 3.0 * ((1.0 - t) ** 2) * t
    b2 = 3.0 * (1.0 - t) * (t ** 2)
    b3 = t ** 3

    a_mat = np.column_stack([b1, b2])
    rhs = seg - (b0[:, None] * p0 + b3[:, None] * p3)
    try:
        sol, _, rank, _ = np.linalg.lstsq(a_mat, rhs, rcond=None)
        if rank < 2:
            raise np.linalg.LinAlgError
        p1, p2 = sol[0], sol[1]
        if np.linalg.norm(p1 - p0) > 2.0 * total or np.linalg.norm(p2 - p3) > 2.0 * total:
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        p1 = p0 + (p3 - p0) / 3.0
        p2 = p0 + 2.0 * (p3 - p0) / 3.0

    return np.array([p0, p1, p2, p3], dtype=np.float64)


def max_curve_error_and_idx(seg, ctrl):
    curve_pts = eval_cubic_bezier(ctrl, num=max(25, min(65, len(seg))))
    max_err = -1.0
    worst_idx = len(seg) // 2
    for start in range(0, len(seg), 256):
        chunk = seg[start:start + 256]
        d2 = ((chunk[:, None, :] - curve_pts[None, :, :]) ** 2).sum(axis=2)
        min_d2 = d2.min(axis=1)
        loc_i = int(np.argmax(min_d2))
        loc_err = float(np.sqrt(min_d2[loc_i]))
        if loc_err > max_err:
            max_err = loc_err
            worst_idx = start + loc_i
    return max_err, worst_idx


def adaptive_fit_segment(seg, err_tol, depth=0, max_depth=5):
    ctrl = fit_cubic_bezier_ls(seg)
    if depth >= max_depth or len(seg) < 8:
        return [ctrl]

    err, worst_idx = max_curve_error_and_idx(seg, ctrl)
    if err <= err_tol:
        return [ctrl]

    if worst_idx < 2 or worst_idx > len(seg) - 3:
        worst_idx = len(seg) // 2

    left = adaptive_fit_segment(seg[:worst_idx + 1], err_tol, depth + 1, max_depth)
    right = adaptive_fit_segment(seg[worst_idx:], err_tol, depth + 1, max_depth)
    return left + right


def contour_to_beziers(contour, img_shape):
    h, w = img_shape
    perimeter = cv2.arcLength(contour.astype(np.float32), True)
    init_eps = float(np.clip(0.015 * perimeter, 2.5, 16.0))
    err_tol = max(1.3, 0.0035 * max(h, w))

    approx = cv2.approxPolyDP(contour.reshape(-1, 1, 2).astype(np.float32), init_eps, closed=True)
    corners = approx[:, 0, :].astype(np.float64)

    indices = []
    for c in corners:
        d = np.hypot(contour[:, 0] - c[0], contour[:, 1] - c[1])
        indices.append(int(np.argmin(d)))
    indices = sorted(set(indices))

    if len(indices) < 3:
        n_pick = min(4, len(contour))
        indices = np.linspace(0, len(contour) - 1, n_pick, endpoint=False, dtype=int).tolist()

    segments = []
    for k in range(len(indices)):
        i0 = indices[k]
        i1 = indices[(k + 1) % len(indices)]
        if i1 > i0:
            seg = contour[i0:i1 + 1]
        else:
            seg = np.vstack([contour[i0:], contour[:i1 + 1]])
        if len(seg) < 2:
            continue
        segments.extend(adaptive_fit_segment(seg, err_tol=err_tol, depth=0, max_depth=5))

    sampled_list = [eval_cubic_bezier(ctrl, num=20)[:-1] for ctrl in segments]
    sampled_curve = np.vstack(sampled_list)
    unique_ctrl_count = len(segments) * 3
    return segments, sampled_curve, unique_ctrl_count
