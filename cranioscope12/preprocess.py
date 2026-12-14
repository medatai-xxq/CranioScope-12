"""Preserve the trained grid: cubic native resampling, ZYX, end-pad, center-crop."""
import numpy as np


def grid_plan(shape_xyz, roi=(96, 256, 384)):
    if len(shape_xyz) != 3 or min(shape_xyz) < 1:
        raise ValueError("A nonempty three-dimensional CT is required")
    original = tuple(int(x) for x in shape_xyz[::-1])
    padded = tuple(max(n, r) for n, r in zip(original, roi))
    # MONAI CenterSpatialCrop uses floor(center)-floor(roi/2), not floor((n-r)/2).
    start = tuple(n // 2 - r // 2 for n, r in zip(padded, roi))
    return dict(original_zyx=original, padded_zyx=padded, start_zyx=start, roi_zyx=tuple(roi))


def model_grid(array_xyz, roi=(96, 256, 384)):
    array = np.asarray(array_xyz, dtype=np.float32)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError("Finite 3D HU array required")
    plan = grid_plan(array.shape, roi)
    out = np.zeros(roi, dtype=np.float32)
    valid = np.zeros(roi, dtype=bool)
    ends = [min(s + r, n) for s, r, n in zip(plan["start_zyx"], roi, plan["original_zyx"])]
    lengths = [max(0, e - s) for s, e in zip(plan["start_zyx"], ends)]
    if min(lengths) == 0:
        raise ValueError("Model crop contains no source voxels")
    source = tuple(slice(s, e) for s, e in zip(plan["start_zyx"], ends))
    dest = tuple(slice(0, n) for n in lengths)
    image = array.transpose(2, 1, 0)[source]
    # Float32 before normalization matches MONAI LoadImaged(dtype=float32).
    out[dest] = (np.clip(image, -20., 100.) + np.float32(20.)) / np.float32(120.)
    valid[dest] = True
    # Only synthetic voxels are zeroed: real 0 HU remains 1/6.
    plan["valid_voxels"] = int(valid.sum())
    plan["retained_source_fraction"] = float(np.prod(lengths) / array.size)
    return out[None], valid[None], plan


def load_image(path, contract, input_space):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    if input_space not in ("native", "resampled"):
        raise ValueError("Select native or resampled explicitly")
    img = nib.load(str(path))
    if len(img.shape) != 3 or min(img.shape) < 1:
        raise ValueError("Only a single 3D CT volume is supported")
    spacing = np.array(img.header.get_zooms()[:3], dtype=float)
    if not np.isfinite(img.affine).all() or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("Invalid CT geometry")
    directions = img.affine[:3, :3] / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-3):
        raise ValueError("Sheared/inconsistent affine requires explicit upstream conversion")
    data = img.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all() or float(data.max()) == float(data.min()):
        raise ValueError("Nonfinite or constant CT")
    if data.min() >= 0 and data.max() <= 1:
        raise ValueError("Looks normalized to 0..1; supply HU CT, not a windowed screenshot")
    target = np.asarray(contract["spacing_xyz_mm"], dtype=float)
    warnings = []
    axes = nib.aff2axcodes(img.affine)
    if axes[0] not in ("L", "R") or axes[1] not in ("A", "P") or axes[2] not in ("S", "I"):
        warnings.append("nonstandard_axis_order_requires_review")
    extent = (np.array(img.shape) - 1) * spacing
    if extent[2] > 350:
        warnings.append("long_scan_extent_requires_brain_coverage_review")
    if max(extent[:2]) > 350:
        warnings.append("wide_field_of_view")
    original = dict(shape_xyz=list(img.shape), spacing_xyz_mm=spacing.tolist(), axis_codes=list(axes))
    if input_space == "native":
        shape = tuple(max(1, int(round(n * s / t))) for n, s, t in zip(img.shape, spacing, target))
        if np.prod(shape) > 512 * 512 * 1500:
            raise ValueError("Excessive resampling allocation; select/convert the brain series first")
        affine = np.eye(4)
        affine[:3, :3] = directions * target
        affine[:3, 3] = img.affine[:3, 3]
        # This is order=3 in historical process_volumes.py, despite its old 'trilinear' comment.
        img = resample_from_to(img, (shape, affine), order=3, mode="constant", cval=-1024)
        # Historical process_volumes.py saves floating interpolation output as clipped
        # int16 (truncation toward zero). Retain this serialization step in native mode.
        # Integer interpolation output is already integer and must not be rounded again.
        data = np.asanyarray(img.dataobj)
        if data.dtype.kind == "f":
            data = np.clip(data, -32768, 32767).astype(np.int16)
        data = np.asarray(data, dtype=np.float32)
    elif not np.allclose(spacing, target, atol=1e-4, rtol=0):
        raise ValueError("Resampled spacing differs from frozen model; use native for original HU data")
    tensor, valid, plan = model_grid(data, tuple(contract["roi_zyx"]))
    if plan["retained_source_fraction"] < .5:
        warnings.append("large_source_fraction_cropped_requires_review")
    return tensor, dict(input_space=input_space, original=original, model_grid=plan,
                        warnings=warnings, brain_coverage_confirmed=False,
                        note="Geometry screening only; no clinical brain/lesion coverage guarantee")
