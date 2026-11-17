"""Geometric multi-view stereo fusion for depth renders and camera poses.

The input ``transforms.json`` follows the renderer format: each frame stores a
camera-to-world matrix plus relative RGB and depth file paths.  A reference
pixel is retained only when nearby source views reproject to the same surface
in both image position and depth.  The retained source observations are then
averaged in world coordinates and written to a binary PLY point cloud.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    """One calibrated RGB-D view in the reconstruction sequence."""

    index: int
    image_path: Path
    depth_path: Path
    c2w: np.ndarray


def read_pfm(path: Path) -> np.ndarray:
    """Read a grayscale or RGB PFM file as a floating-point array."""
    with path.open("rb") as stream:
        header = stream.readline().decode("ascii").rstrip()
        if header not in {"PF", "Pf"}:
            raise ValueError(f"Not a PFM file: {path}")
        dimensions = stream.readline().decode("ascii")
        while dimensions.startswith("#"):
            dimensions = stream.readline().decode("ascii")
        width, height = map(int, dimensions.split())
        scale = float(stream.readline().decode("ascii"))
        dtype = "<f4" if scale < 0 else ">f4"
        channels = 3 if header == "PF" else 1
        data = np.fromfile(stream, dtype=dtype)
    expected = width * height * channels
    if data.size != expected:
        raise ValueError(f"Malformed PFM data in {path}: expected {expected} values")
    shape = (height, width, channels) if channels == 3 else (height, width)
    return np.flipud(data.reshape(shape)).astype(np.float32, copy=False)


def read_depth(path: Path) -> np.ndarray:
    """Read a single-channel metric depth map from NPY, PFM, TIFF, or PNG."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        depth = np.load(path, allow_pickle=False)
        if not np.issubdtype(depth.dtype, np.floating):
            raise ValueError(f"NPY depth must be floating-point metres: {path}")
    elif suffix == ".pfm":
        depth = read_pfm(path)
    else:
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        depth = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Unable to decode depth image: {path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    return np.asarray(depth, dtype=np.float32)


def read_rgb(path: Path) -> np.ndarray:
    """Read an RGB image, preserving its original 8-bit colors."""
    image = cv2.imdecode(
        np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if image is None:
        raise ValueError(f"Unable to decode RGB image: {path}")
    return image[..., ::-1]


def resolve_frame_path(
    transforms_dir: Path,
    relative_path: str | None,
    override_dir: Path | None,
    fallback_stem: str,
    extensions: tuple[str, ...],
) -> Path:
    """Resolve a path stored in transforms, optionally using a CLI override."""
    candidates: list[Path] = []
    if relative_path:
        stored = Path(relative_path)
        candidates.append(stored if stored.is_absolute() else transforms_dir / stored)
    if override_dir is not None:
        if relative_path:
            candidates.append(override_dir / Path(relative_path).name)
        candidates.extend(override_dir / f"{fallback_stem}{extension}" for extension in extensions)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    attempted = ", ".join(str(path) for path in candidates) or "no paths"
    raise FileNotFoundError(f"Unable to find frame data; tried: {attempted}")


def load_scene(
    transforms_path: Path,
    image_dir: Path | None,
    depth_dir: Path | None,
) -> tuple[np.ndarray, list[Frame]]:
    """Load intrinsics and calibrated frame metadata from ``transforms.json``."""
    with transforms_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    try:
        intrinsics = np.array(
            [
                [float(metadata["fl_x"]), 0.0, float(metadata["cx"])],
                [0.0, float(metadata["fl_y"]), float(metadata["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    except KeyError as error:
        raise ValueError(f"Missing camera intrinsic field: {error.args[0]}") from error

    transforms_dir = transforms_path.parent
    frames: list[Frame] = []
    for sequence_index, frame in enumerate(metadata.get("frames", [])):
        rgb_relative = frame.get("file_path")
        if not rgb_relative:
            raise ValueError(f"Frame {sequence_index} is missing file_path")
        stem = Path(rgb_relative).stem
        depth_relative = frame.get("depth_path")
        image_path = resolve_frame_path(
            transforms_dir,
            rgb_relative,
            image_dir,
            stem,
            (".png", ".jpg", ".jpeg"),
        )
        depth_path = resolve_frame_path(
            transforms_dir,
            depth_relative,
            depth_dir,
            stem,
            (".npy", ".pfm", ".tiff", ".tif", ".png"),
        )
        c2w = np.asarray(frame.get("transform_matrix"), dtype=np.float64)
        if c2w.shape == (3, 4):
            c2w = np.vstack((c2w, (0.0, 0.0, 0.0, 1.0)))
        if c2w.shape != (4, 4):
            raise ValueError(f"Frame {sequence_index} transform_matrix must be 3x4 or 4x4")
        frames.append(
            Frame(
                index=int(frame.get("frame_index", sequence_index)),
                image_path=image_path,
                depth_path=depth_path,
                c2w=c2w,
            )
        )
    if not frames:
        raise ValueError(f"No frames found in {transforms_path}")
    return intrinsics, frames


def project(points_camera: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project camera-space 3D points to pixels and return their Z depth."""
    z = points_camera[:, 2]
    pixels = np.empty((len(points_camera), 2), dtype=np.float64)
    pixels[:, 0] = intrinsics[0, 0] * points_camera[:, 0] / z + intrinsics[0, 2]
    pixels[:, 1] = intrinsics[1, 1] * points_camera[:, 1] / z + intrinsics[1, 2]
    return pixels[:, 0], pixels[:, 1], z


def backproject(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Back-project image coordinates with Z-depth into camera coordinates."""
    return np.column_stack(
        (
            (u - intrinsics[0, 2]) * depth / intrinsics[0, 0],
            (v - intrinsics[1, 2]) * depth / intrinsics[1, 1],
            depth,
        )
    )


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a homogeneous 4x4 transform to an ``N x 3`` point array."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def bilinear_sample_depth(
    depth: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a depth map bilinearly and return values plus in-bounds validity."""
    height, width = depth.shape
    valid = (u >= 0.0) & (u < width - 1) & (v >= 0.0) & (v < height - 1)
    sampled = np.full(len(u), np.nan, dtype=np.float64)
    if not valid.any():
        return sampled, valid

    indices = np.flatnonzero(valid)
    x0 = np.floor(u[indices]).astype(np.int64)
    y0 = np.floor(v[indices]).astype(np.int64)
    dx = u[indices] - x0
    dy = v[indices] - y0
    d00 = depth[y0, x0]
    d01 = depth[y0, x0 + 1]
    d10 = depth[y0 + 1, x0]
    d11 = depth[y0 + 1, x0 + 1]
    neighbourhood_valid = (
        np.isfinite(d00)
        & np.isfinite(d01)
        & np.isfinite(d10)
        & np.isfinite(d11)
        & (d00 > 0)
        & (d01 > 0)
        & (d10 > 0)
        & (d11 > 0)
    )
    valid[indices] &= neighbourhood_valid
    good = indices[neighbourhood_valid]
    sampled[good] = (
        d00[neighbourhood_valid] * (1.0 - dx[neighbourhood_valid]) * (1.0 - dy[neighbourhood_valid])
        + d01[neighbourhood_valid] * dx[neighbourhood_valid] * (1.0 - dy[neighbourhood_valid])
        + d10[neighbourhood_valid] * (1.0 - dx[neighbourhood_valid]) * dy[neighbourhood_valid]
        + d11[neighbourhood_valid] * dx[neighbourhood_valid] * dy[neighbourhood_valid]
    )
    return sampled, valid


def geometric_consistency(
    ref_u: np.ndarray,
    ref_v: np.ndarray,
    ref_depth: np.ndarray,
    ref_c2w: np.ndarray,
    src_depth: np.ndarray,
    src_c2w: np.ndarray,
    intrinsics: np.ndarray,
    pixel_threshold: float,
    relative_depth_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Check ref/source geometric consistency and return source world points.

    A reference point is projected into the source, sampled from the source
    depth, and projected back into the reference.  Both round-trip pixel error
    and relative Z-depth error must pass.
    """
    ref_camera = backproject(ref_u, ref_v, ref_depth, intrinsics)
    world_points = transform_points(ref_camera, ref_c2w)
    src_w2c = np.linalg.inv(src_c2w)
    src_camera = transform_points(world_points, src_w2c)
    forward_u, forward_v, forward_z = project(src_camera, intrinsics)
    sampled_depth, valid = bilinear_sample_depth(src_depth, forward_u, forward_v)
    valid &= np.isfinite(forward_z) & (forward_z > 0.0)
    if not valid.any():
        return valid, np.full_like(world_points, np.nan)

    source_surface = backproject(forward_u, forward_v, sampled_depth, intrinsics)
    source_world = transform_points(source_surface, src_c2w)
    ref_w2c = np.linalg.inv(ref_c2w)
    reprojected_ref = transform_points(source_world, ref_w2c)
    backward_u, backward_v, backward_z = project(reprojected_ref, intrinsics)

    pixel_error = np.hypot(backward_u - ref_u, backward_v - ref_v)
    relative_depth_error = np.abs(backward_z - ref_depth) / np.maximum(ref_depth, 1e-6)
    valid &= (
        np.isfinite(pixel_error)
        & np.isfinite(relative_depth_error)
        & (pixel_error <= pixel_threshold)
        & (relative_depth_error <= relative_depth_threshold)
    )
    return valid, source_world


def select_source_indices(reference_index: int, count: int, num_sources: int) -> list[int]:
    """Choose temporally nearest source views, alternating backward/forward."""
    candidates = [
        index
        for offset in range(1, count)
        for index in (reference_index - offset, reference_index + offset)
        if 0 <= index < count
    ]
    return candidates[:num_sources]


def make_reference_samples(depth: np.ndarray, min_depth: float, max_depth: float, pixel_stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return valid reference pixel coordinates and their Z-depth samples."""
    height, width = depth.shape
    v, u = np.mgrid[0:height:pixel_stride, 0:width:pixel_stride]
    u = u.reshape(-1).astype(np.float64)
    v = v.reshape(-1).astype(np.float64)
    sampled_depth = depth[v.astype(np.int64), u.astype(np.int64)].astype(np.float64)
    valid = (
        np.isfinite(sampled_depth)
        & (sampled_depth >= min_depth)
        & (sampled_depth <= max_depth)
    )
    return u[valid], v[valid], sampled_depth[valid]


def write_binary_ply(path: Path, chunk_paths: list[Path]) -> int:
    """Concatenate float32 XYZ + uint8 RGB chunks into a binary little-endian PLY."""
    count = sum(np.load(chunk_path, mmap_mode="r").shape[0] for chunk_path in chunk_paths)
    header = "".join(
        (
            "ply\n",
            "format binary_little_endian 1.0\n",
            f"element vertex {count}\n",
            "property float x\nproperty float y\nproperty float z\n",
            "property uchar red\nproperty uchar green\nproperty uchar blue\n",
            "end_header\n",
        )
    ).encode("ascii")
    packed_type = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ]
    )
    with path.open("wb") as stream:
        stream.write(header)
        for chunk_path in chunk_paths:
            chunk = np.load(chunk_path)
            packed = np.empty(len(chunk), dtype=packed_type)
            packed["x"], packed["y"], packed["z"] = chunk[:, :3].T
            packed["red"], packed["green"], packed["blue"] = chunk[:, 3:].T
            packed.tofile(stream)
    return count


def fuse(args: argparse.Namespace) -> dict[str, object]:
    """Run streaming multi-view fusion and return reconstruction statistics."""
    transforms_path = Path(args.transforms_path).resolve()
    image_dir = Path(args.image_path).resolve() if args.image_path else None
    depth_dir = Path(args.depth_path).resolve() if args.depth_path else None
    output_dir = Path(args.save_path).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "fused_mvs.ply"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {output_path}; pass --overwrite to replace it")

    intrinsics, frames = load_scene(transforms_path, image_dir, depth_dir)
    selected_indices = list(range(0, len(frames), args.frame_step))
    if args.max_frames is not None:
        selected_indices = selected_indices[:args.max_frames]
    selected_frames = [frames[index] for index in selected_indices]
    if len(selected_frames) <= args.min_consistent:
        raise ValueError("Not enough selected frames for the requested consistency threshold")

    chunk_paths: list[Path] = []
    support_counts: list[int] = []
    with tempfile.TemporaryDirectory(prefix="mvs_chunks_", dir=output_dir) as temp_dir:
        temp_dir = Path(temp_dir)
        for reference_position, reference in enumerate(selected_frames):
            ref_depth = read_depth(reference.depth_path)
            ref_rgb = read_rgb(reference.image_path)
            if ref_depth.shape != ref_rgb.shape[:2]:
                raise ValueError(
                    f"Image/depth size mismatch for frame {reference.index}: "
                    f"{ref_rgb.shape[:2]} vs {ref_depth.shape}"
                )
            ref_u, ref_v, ref_z = make_reference_samples(
                ref_depth, args.min_depth, args.max_depth, args.pixel_stride
            )
            if not len(ref_z):
                continue
            ref_world = transform_points(
                backproject(ref_u, ref_v, ref_z, intrinsics), reference.c2w
            )
            world_sum = ref_world.copy()
            observation_count = np.ones(len(ref_z), dtype=np.int32)
            support_count = np.zeros(len(ref_z), dtype=np.int32)

            for source_position in select_source_indices(
                reference_position, len(selected_frames), args.num_src_views
            ):
                source = selected_frames[source_position]
                source_depth = read_depth(source.depth_path)
                if source_depth.shape != ref_depth.shape:
                    raise ValueError(
                        f"Depth size mismatch between frame {reference.index} and {source.index}"
                    )
                consistent, source_world = geometric_consistency(
                    ref_u,
                    ref_v,
                    ref_z,
                    reference.c2w,
                    source_depth,
                    source.c2w,
                    intrinsics,
                    args.pixel_threshold,
                    args.relative_depth_threshold,
                )
                if consistent.any():
                    world_sum[consistent] += source_world[consistent]
                    observation_count[consistent] += 1
                    support_count[consistent] += 1

            keep = support_count >= args.min_consistent
            if keep.any():
                colors = ref_rgb[ref_v[keep].astype(np.int64), ref_u[keep].astype(np.int64)]
                points = world_sum[keep] / observation_count[keep, None]
                chunk = np.column_stack((points.astype(np.float32), colors.astype(np.uint8)))
                chunk_path = temp_dir / f"frame_{reference.index:06d}.npy"
                np.save(chunk_path, chunk)
                chunk_paths.append(chunk_path)
                support_counts.append(int(keep.sum()))
            print(
                f"[{reference_position + 1}/{len(selected_frames)}] frame {reference.index}: "
                f"{int(keep.sum())}/{len(ref_z)} points kept"
            )

        if not chunk_paths:
            raise RuntimeError("No MVS-consistent points were found; relax thresholds or verify poses/depth scales")
        if output_path.exists():
            output_path.unlink()
        point_count = write_binary_ply(output_path, chunk_paths)

    summary = {
        "transforms_path": str(transforms_path),
        "point_cloud": str(output_path),
        "reference_frames": len(selected_frames),
        "point_count": point_count,
        "mean_points_per_reference": float(np.mean(support_counts)),
        "pixel_stride": args.pixel_stride,
        "num_src_views": args.num_src_views,
        "min_consistent": args.min_consistent,
        "pixel_threshold": args.pixel_threshold,
        "relative_depth_threshold": args.relative_depth_threshold,
    }
    (output_dir / "fusion_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse calibrated RGB-D renders into an MVS-consistent point cloud."
    )
    parser.add_argument("--transforms-path", "--transforms_path", required=True)
    parser.add_argument(
        "--depth-path", "--depth_path", help="directory overriding frame depth_path entries"
    )
    parser.add_argument(
        "--image-path", "--image_path", help="directory overriding frame file_path entries"
    )
    parser.add_argument("--save-path", "--save_path", required=True)
    parser.add_argument("--num-src-views", type=int, default=4)
    parser.add_argument("--min-consistent", "--num_consist", type=int, default=2)
    parser.add_argument("--pixel-threshold", type=float, default=1.0)
    parser.add_argument("--relative-depth-threshold", type=float, default=0.01)
    parser.add_argument("--min-depth", type=float, default=0.1)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument(
        "--pixel-stride",
        type=int,
        default=4,
        help="reference-pixel sampling interval (use 2 for denser, slower fusion)",
    )
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.num_src_views < 1:
        parser.error("--num-src-views must be positive")
    if args.min_consistent < 1:
        parser.error("--min-consistent must be positive")
    if args.pixel_threshold <= 0 or args.relative_depth_threshold <= 0:
        parser.error("consistency thresholds must be positive")
    if args.min_depth <= 0 or args.max_depth <= args.min_depth:
        parser.error("depth range must satisfy 0 < min-depth < max-depth")
    if args.pixel_stride < 1 or args.frame_step < 1:
        parser.error("pixel-stride and frame-step must be positive")
    return args


def main() -> None:
    args = parse_args()
    summary = fuse(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
