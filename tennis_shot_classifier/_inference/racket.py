"""Racket head fitting and optical flow for the released segmentation tracker."""
import cv2
import numpy as np


def ellipse_from_mask(mask, origin):
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    radius = distance.max()
    if radius < 2:
        return None
    weights = distance.astype(np.float64) ** 3
    y, x = np.indices(mask.shape)
    center = np.array([(x * weights).sum(), (y * weights).sum()]) / weights.sum()
    core = (distance > .35 * radius).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    if count < 2:
        return None
    core_points = np.argwhere(labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))[:, ::-1]
    # Measure the wide head along its principal axis and discard the thin shaft.
    centered = core_points - core_points.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    axis = axes[:, -1]
    extent = np.percentile(abs((core_points - center) @ axis), 98)
    half = max(extent + .7 * radius, 1.3 * radius)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=cv2.contourArea).reshape(-1, 2)
    points = points[abs((points - center) @ axis) < half]
    if len(points) < 10:
        return None
    fit, (width, height), degrees = cv2.fitEllipse(points.astype(np.float32))
    if not np.isfinite([*fit, width, height, degrees]).all() or min(width, height) < 5 or max(width, height) > 500:
        return None
    if np.linalg.norm(fit - center) < .25 * max(width, height):
        center = np.array(fit)
    center += origin
    radians = np.deg2rad(degrees)
    direction = np.array([np.cos(radians), np.sin(radians)])
    major = direction * width / 2
    minor = np.array([-direction[1], direction[0]]) * height / 2
    if width < height:
        major, minor = minor, major
    return {"center_xy": center, "major_endpoints": np.stack([center-major, center+major]),
            "minor_endpoints": np.stack([center-minor, center+minor])}


def flow_predict(gray, source, target, head, ellipse):
    # Flow operates on the half-resolution views kept by the video pipeline.
    center = head / 2
    major = np.diff(ellipse["major_endpoints"], axis=0)[0]
    a = np.linalg.norm(major) / 4
    b = np.linalg.norm(np.diff(ellipse["minor_endpoints"], axis=0)) / 4
    if a < 3 or b < 1:
        return None
    mask = np.zeros(gray[source].shape, np.uint8)
    cv2.ellipse(mask, tuple(np.rint(center).astype(int)), (max(2, int(a)), max(2, int(b))),
                np.rad2deg(np.arctan2(major[1], major[0])), 0, 360, 255, 5)
    points = cv2.goodFeaturesToTrack(gray[source], 60, .008, 3, mask=mask)
    if points is None or len(points) < 5:
        return None
    options = dict(winSize=(25, 25), maxLevel=3)
    forward, ok, error = cv2.calcOpticalFlowPyrLK(gray[source], gray[target], points, None,
                                                 criteria=(3, 25, .01), **options)
    backward, returned, _ = cv2.calcOpticalFlowPyrLK(gray[target], gray[source], forward, None, **options)
    good = (ok.ravel() > 0) & (returned.ravel() > 0) & (error.ravel() < 35)
    good &= np.linalg.norm(backward - points, axis=2).ravel() < 1.5
    if good.sum() < 5:
        return None
    fit, inliers = cv2.estimateAffinePartial2D(points[good], forward[good], method=cv2.RANSAC,
                                               ransacReprojThreshold=1.7, maxIters=150)
    if fit is None or inliers.sum() < 5 or inliers.mean() < .5:
        return None
    scale = np.hypot(fit[0, 0], fit[1, 0])
    if not .8 < scale < 1.25 or abs(np.arctan2(fit[1, 0], fit[0, 0])) > .55:
        return None
    tracked = {key: np.asarray(coords) @ fit[:, :2].T + 2 * fit[:, 2] for key, coords in ellipse.items()}
    if np.linalg.norm(tracked["center_xy"] - head) > 150:
        return None
    return tracked["center_xy"], tracked, float(inliers.mean())
