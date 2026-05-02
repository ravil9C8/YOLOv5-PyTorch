#!/usr/bin/env python3
"""
Batch inference: all images under a folder (skip ``*.json``), side-by-side PNG with GT when
the image exists in the val COCO JSON.

Paths are set as constants below (no CLI). Example output for input folder
``.../dataset/valid`` → ``.../yolov5_ai/valid_inference_results``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import torch
from PIL import Image
from torchvision import transforms

import yolo
from train import resolve_coco_data_paths
from yolo.visualize import factor, xyxy2xywh

# --- configure here (no arguments) ---
CKPT_PATH = "/home/mowito/yolov5_ai/1777666177_latest_giou_ciou_baseline_0.05/checkpoint-200.pth"
IMAGE_FOLDER = "/home/mowito/yolov5_ai/dataset/test"
DATA_DIR = "/home/mowito/yolov5_ai/dataset"
ANN_FILE_OVERRIDE = None  # e.g. path to val JSON; None uses resolve_coco_data_paths
USE_CUDA = True
MODEL_SIZE = "small"
IMG_SIZES = (320, 416)
SCORE_THRESH = 0.25
# ---

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _output_dir_for_image_folder(folder: str) -> str:
    """
    ``.../dataset/valid`` → ``.../yolov5_ai/valid_inference_results``
    (parent of the dataset root + ``<leaf>_inference_results``).
    """
    folder_abs = os.path.abspath(os.path.expanduser(folder))
    leaf = os.path.basename(folder_abs.rstrip(os.sep))
    grandparent = os.path.dirname(os.path.dirname(folder_abs))
    return os.path.join(grandparent, leaf + "_inference_results")


def _list_image_files(folder: str) -> list[str]:
    folder_abs = os.path.abspath(os.path.expanduser(folder))
    if not os.path.isdir(folder_abs):
        raise NotADirectoryError("Not a directory: {!r}".format(folder_abs))

    out = []
    for name in sorted(os.listdir(folder_abs)):
        if name.lower().endswith(".json"):
            continue
        path = os.path.join(folder_abs, name)
        if not os.path.isfile(path):
            continue
        suf = Path(name).suffix.lower()
        if suf not in _IMAGE_EXTS:
            continue
        out.append(path)
    return out


def _find_image_entry_optional(coco, image_path: str, val_images_root: str):
    """Return COCO ``images`` dict or ``None`` if no match."""
    base = Path(image_path).name
    val_root_norm = Path(val_images_root).resolve()
    image_path_res = Path(image_path).resolve()
    cand = []
    for im in coco.dataset.get("images", []):
        fn = im.get("file_name", "")
        if Path(fn).name == base:
            cand.append(im)
            continue
        try:
            if image_path_res == (val_root_norm / fn).resolve():
                cand.append(im)
        except Exception:
            pass

    if not cand:
        return None
    if len(cand) > 1:
        by_path = [
            x for x in cand if str((val_root_norm / x["file_name"]).resolve()) == str(image_path_res)
        ]
        if len(by_path) == 1:
            return by_path[0]
        raise RuntimeError("Multiple matches for basename {!r}: ids {}.".format(base, [x["id"] for x in cand]))
    return cand[0]


def _class_names_ordered(coco):
    return tuple(coco.cats[k]["name"] for k in sorted(coco.cats.keys()))


def _ground_truth_xyxy_dense(coco, img_id):
    cat_ids_ordered = sorted(coco.cats.keys())
    cid_to_dense = {c: i for i, c in enumerate(cat_ids_ordered)}

    ann_ids = coco.getAnnIds(imgIds=int(img_id))
    anns = coco.loadAnns(ann_ids)
    if not anns:
        return {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}

    boxes, labels = [], []
    for a in anns:
        x, y, w, h = a["bbox"]
        boxes.append([x, y, x + w, y + h])
        labels.append(cid_to_dense[a["category_id"]])
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _empty_gt():
    return {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)}


def _load_checkpoint_into_model(model, ckpt_path: str, device: torch.device) -> str:
    path = Path(ckpt_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("{} is not a file".format(path))

    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location=device)
    if isinstance(checkpoint, dict) and checkpoint.get("ema") and checkpoint["ema"][0] is not None:
        state, label = checkpoint["ema"][0], "EMA"
    elif isinstance(checkpoint, dict) and checkpoint.get("model") is not None:
        state, label = checkpoint["model"], "model"
    else:
        state, label = checkpoint, "raw_state_dict"

    bad = model.load_state_dict(state, strict=False)
    if bad.missing_keys or bad.unexpected_keys:
        print(
            "{} load strict=False — missing {}, unexpected {}".format(
                label, len(bad.missing_keys), len(bad.unexpected_keys)
            )
        )
    else:
        print("Loaded {} weights (full match).".format(label))
    return label


def _draw_boxes(ax, image_chw_01: torch.Tensor, target: Optional[dict], classes: tuple, title: str):
    """image CHW float 0–1."""
    hwc = image_chw_01.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    ax.imshow(hwc)
    ax.set_title(title, fontsize=10)
    ax.axis("off")

    if not target or "boxes" not in target or target["boxes"].numel() == 0:
        return

    boxes = xyxy2xywh(target["boxes"]).detach().cpu()
    labels = target.get("labels")
    scores = target.get("scores")
    linestyle = "-" if scores is None else "--"

    for i in range(boxes.shape[0]):
        b = boxes[i]
        if labels is not None:
            li = labels[i].item()
            clr = factor(li % max(len(classes), 1))
            txt = classes[li]
            if scores is not None:
                txt = "{} {:.0f}%".format(txt, 100 * float(scores[i].item()))
        else:
            clr = factor(0)
            txt = "det"

        ax.text(
            b[0],
            b[1],
            txt,
            fontsize=7,
            color=clr,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="square", fc="black", alpha=0.65),
        )
        ax.add_patch(
            patches.Rectangle(
                (float(b[0]), float(b[1])),
                float(b[2]),
                float(b[3]),
                linewidth=2,
                edgecolor=clr,
                facecolor="none",
                linestyle=linestyle,
            )
        )


def main():
    data_dir = os.path.abspath(os.path.expanduser(DATA_DIR))
    image_folder = os.path.abspath(os.path.expanduser(IMAGE_FOLDER))

    file_roots, ann_files, _layout = resolve_coco_data_paths(data_dir)
    val_root = file_roots[1]
    ann_file = ANN_FILE_OVERRIDE or ann_files[1]
    ann_file = os.path.abspath(os.path.expanduser(ann_file))

    out_root = _output_dir_for_image_folder(image_folder)
    os.makedirs(out_root, exist_ok=True)
    print("Output directory: {}".format(out_root))

    paths = _list_image_files(image_folder)
    if not paths:
        raise SystemExit("No image files found under {!r}".format(image_folder))

    device = torch.device("cuda" if torch.cuda.is_available() and USE_CUDA else "cpu")
    ck_tag = Path(CKPT_PATH).stem

    from pycocotools.coco import COCO

    coco = COCO(ann_file)
    classes = _class_names_ordered(coco)

    model_sizes = {"small": (0.33, 0.5), "medium": (0.67, 0.75), "large": (1, 1), "extreme": (1.33, 1.25)}
    score_kw = {} if SCORE_THRESH is None else {"score_thresh": SCORE_THRESH}
    model = yolo.YOLOv5(
        len(classes),
        model_sizes[MODEL_SIZE],
        img_sizes=tuple(IMG_SIZES),
        **score_kw,
    ).to(device)

    _load_checkpoint_into_model(model, CKPT_PATH, device)
    model.eval()
    model.transformer.mosaic = False

    missing_gt = 0
    for image_path in paths:
        img_entry = _find_image_entry_optional(coco, image_path, val_root)
        if img_entry is None:
            gt_target = _empty_gt()
            missing_gt += 1
            print("No COCO row for {}; GT panel empty.".format(Path(image_path).name))
        else:
            gt_target = _ground_truth_xyxy_dense(coco, img_entry["id"])

        pil = Image.open(image_path).convert("RGB")
        x_cpu = transforms.ToTensor()(pil)

        with torch.no_grad():
            results, _ = model([x_cpu.to(device)])

        pred = {
            k: v.detach().cpu() if torch.is_tensor(v) else v
            for k, v in results[0].items()
        }

        stem = Path(image_path).stem
        export = os.path.join(out_root, "verify_{}_{}.png".format(stem, ck_tag))

        h, w = x_cpu.shape[1], x_cpu.shape[2]
        fig_w = max(12.0, 2 * w / 100.0)
        fig_h = max(6.0, h / 100.0)
        fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h))
        _draw_boxes(axes[0], x_cpu, pred, classes, title="Predictions (dashed)")
        _draw_boxes(axes[1], x_cpu, gt_target, classes, title="Ground truth (solid)")
        plt.tight_layout()
        fig.savefig(export, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print("Saved {}".format(export))

    if missing_gt:
        print("Images with no COCO match (empty GT panel): {}".format(missing_gt))


if __name__ == "__main__":
    main()
