#!/usr/bin/env python3
"""
Convert a Roboflow-style COCO export into the layout expected by train.py:
  <out>/train2017/          (images)
  <out>/val2017/            (images)
  <out>/annotations/instances_train2017.json
  <out>/annotations/instances_val2017.json

Default source: <repo_root>/dataset  (YOLOv5-PyTorch's parent ../dataset).
Default destination: sibling of source folder named dataset_coco.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Optional


def _default_source() -> Path:
    repo_root = Path(__file__).resolve().parent.parent.parent
    return repo_root / "dataset"


def _anno_in_split(split_dir: Path) -> Optional[Path]:
    cand = split_dir / "_annotations.coco.json"
    if cand.is_file():
        return cand
    for p in sorted(split_dir.glob("*.json")):
        if p.is_file():
            return p
    return None


def _find_split_dirs(source: Path) -> tuple[Path, Path]:
    train_names = ("train", "training")
    val_names = ("valid", "val", "validation", "dev")
    train_dir = None
    for name in train_names:
        d = source / name
        if d.is_dir():
            train_dir = d
            break
    if train_dir is None:
        raise FileNotFoundError(
            f"No train split folder under {source}. Expected one of: {train_names}"
        )
    val_dir = None
    for name in val_names:
        d = source / name
        if d.is_dir():
            val_dir = d
            break
    if val_dir is None:
        raise FileNotFoundError(
            f"No validation split folder under {source}. Expected one of: {val_names}"
        )
    return train_dir, val_dir


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _link_or_copy(src: Path, dst: Path, *, use_symlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlink:
        os.symlink(src.resolve(), dst, target_is_directory=False)
    else:
        shutil.copy2(src, dst)


def prepare(
    source: Path,
    dest: Path,
    *,
    use_symlink: bool,
    overwrite: bool,
) -> None:
    source = source.resolve()
    train_src, val_src = _find_split_dirs(source)

    anno_train = _anno_in_split(train_src)
    anno_val = _anno_in_split(val_src)
    if anno_train is None:
        raise FileNotFoundError(f"No COCO JSON in {train_src} (_annotations.coco.json or *.json)")
    if anno_val is None:
        raise FileNotFoundError(f"No COCO JSON in {val_src}")

    train_dst = dest / "train2017"
    val_dst = dest / "val2017"
    ann_dst = dest / "annotations"

    if dest.exists():
        if any(dest.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"{dest} exists and is not empty; pass --overwrite to replace."
                )
            shutil.rmtree(dest)
        else:
            dest.rmdir()

    train_dst.mkdir(parents=True)
    val_dst.mkdir(parents=True)
    ann_dst.mkdir(parents=True)

    def sync_images(folder: Path, out_folder: Path) -> int:
        n = 0
        for p in sorted(folder.iterdir()):
            if not p.is_file() or not _is_image(p):
                continue
            _link_or_copy(p, out_folder / p.name, use_symlink=use_symlink)
            n += 1
        return n

    nt = sync_images(train_src, train_dst)
    nv = sync_images(val_src, val_dst)
    if nt == 0:
        raise RuntimeError(f"No images found under {train_src}")
    if nv == 0:
        raise RuntimeError(f"No images found under {val_src}")

    shutil.copy2(anno_train, ann_dst / "instances_train2017.json")
    shutil.copy2(anno_val, ann_dst / "instances_val2017.json")

    # Sanity: every file_name in JSON exists in dest image folder.
    def check_json(images_root: Path, json_path: Path) -> None:
        data = json.loads(json_path.read_text())
        missing = []
        for im in data.get("images", []):
            fn = im.get("file_name")
            if not fn:
                continue
            # Some exports use nested paths in file_name — resolve under images_root only.
            name = Path(fn).name
            if not (images_root / name).is_file():
                missing.append(name)
            if len(missing) >= 15:
                break
        if missing:
            raise FileNotFoundError(
                f"{json_path}: {len(missing)} (sample) image(s) listed but not found in "
                f"{images_root}, e.g. {missing[:5]}"
            )

    check_json(train_dst, ann_dst / "instances_train2017.json")
    check_json(val_dst, ann_dst / "instances_val2017.json")

    print(f"Source:      {source}")
    print(f"Destination: {dest.resolve()}")
    print(f"  train2017: {nt} images + instances_train2017.json")
    print(f"  val2017:   {nv} images + instances_val2017.json")
    print(f"  mode:      {'symlink' if use_symlink else 'copy'}")
    print(f"\nTrain with: --data-dir \"{dest.resolve()}\"")


def main() -> None:
    default_src = _default_source()
    default_dest = default_src.parent / "dataset_coco"

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=default_src,
        help=f"Roboflow COCO folder (default: {default_src})",
    )
    p.add_argument(
        "--dest",
        type=Path,
        default=None,
        help=f"Output root (default: <source_parent>/dataset_coco, e.g. {default_dest})",
    )
    p.add_argument(
        "--copy",
        action="store_true",
        help="Copy images instead of symlinking (uses more disk)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing --dest before writing",
    )
    args = p.parse_args()
    dest = args.dest if args.dest is not None else args.source.parent / "dataset_coco"
    prepare(args.source, dest, use_symlink=not args.copy, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
