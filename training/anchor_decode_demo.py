"""
Anchor decoding demo for this YOLOv5-PyTorch repository.

This script explains, with concrete numbers, how anchors are used to decode
raw head predictions into box centers and sizes.

It mirrors the equations in `yolo/model/head.py`:

Training path (compute_loss):
    xy = 2 * sigmoid(tx_ty) - 0.5 + grid_xy
    wh = 4 * sigmoid(tw_th)^2 * anchor / stride
    box_grid = [cx, cy, w, h] in grid units

Inference path (inference):
    xy = (2 * p_xy - 0.5 + grid_xy) * stride
    wh = 4 * p_wh^2 * anchor
    box = [cx, cy, w, h] in image pixels
"""

import math


def sigmoid(x: float) -> float:
    """Numerically stable enough sigmoid for this small demo."""
    return 1.0 / (1.0 + math.exp(-x))


def cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float):
    """Convert center-size box format to corner format."""
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return x1, y1, x2, y2


def decode_training_style(raw_tx, raw_ty, raw_tw, raw_th, grid_x, grid_y, anchor_w, anchor_h, stride):
    """
    Mirrors the training decode used before GIoU loss in head.compute_loss:
      xy = 2 * sigmoid(raw_xy) - 0.5 + grid
      wh = 4 * sigmoid(raw_wh)^2 * anchor / stride
    Output is in grid units, because training compares in grid space.
    """
    sx = sigmoid(raw_tx)
    sy = sigmoid(raw_ty)
    sw = sigmoid(raw_tw)
    sh = sigmoid(raw_th)

    cx_grid = 2.0 * sx - 0.5 + grid_x
    cy_grid = 2.0 * sy - 0.5 + grid_y

    w_grid = 4.0 * (sw ** 2) * (anchor_w / stride)
    h_grid = 4.0 * (sh ** 2) * (anchor_h / stride)

    return {
        "sigmoid_xywh": (sx, sy, sw, sh),
        "box_grid_cxcywh": (cx_grid, cy_grid, w_grid, h_grid),
    }


def decode_inference_style(prob_x, prob_y, prob_w, prob_h, grid_x, grid_y, anchor_w, anchor_h, stride):
    """
    Mirrors inference decode used in head.inference:
      xy = (2 * p_xy - 0.5 + grid) * stride
      wh = 4 * p_wh^2 * anchor
    Output is in image pixels.
    """
    cx = (2.0 * prob_x - 0.5 + grid_x) * stride
    cy = (2.0 * prob_y - 0.5 + grid_y) * stride

    w = 4.0 * (prob_w ** 2) * anchor_w
    h = 4.0 * (prob_h ** 2) * anchor_h

    return cx, cy, w, h


def main():
    print("=" * 80)
    print("YOLO Anchor Decode Demo (numeric walkthrough)")
    print("=" * 80)

    # Example setup:
    # - Use stride=8 head (first detection scale)
    # - Pick one anchor size (w, h) in pixels
    # - Pick one grid location (x=10, y=20)
    stride = 8
    anchor_w, anchor_h = 20.6, 12.6
    grid_x, grid_y = 10, 20

    print("\n[Setup]")
    print(f"Stride: {stride}")
    print(f"Anchor (w, h): ({anchor_w}, {anchor_h}) pixels")
    print(f"Grid cell index (x, y): ({grid_x}, {grid_y})")
    print("Interpretation: this anchor template lives at this specific grid cell.")

    # Raw logits from network for one anchor at one cell:
    raw_tx, raw_ty = 0.8, -0.4
    raw_tw, raw_th = 0.3, -0.2

    print("\n[Network raw outputs for this anchor/cell]")
    print(f"raw_tx={raw_tx}, raw_ty={raw_ty}, raw_tw={raw_tw}, raw_th={raw_th}")
    print("These are logits before sigmoid.")

    # 1) Training-style decode (grid coordinates).
    train_dec = decode_training_style(
        raw_tx=raw_tx,
        raw_ty=raw_ty,
        raw_tw=raw_tw,
        raw_th=raw_th,
        grid_x=grid_x,
        grid_y=grid_y,
        anchor_w=anchor_w,
        anchor_h=anchor_h,
        stride=stride,
    )
    sx, sy, sw, sh = train_dec["sigmoid_xywh"]
    cx_g, cy_g, w_g, h_g = train_dec["box_grid_cxcywh"]

    print("\n[Step A: Apply sigmoid]")
    print(f"sigmoid(tx)={sx:.6f}, sigmoid(ty)={sy:.6f}")
    print(f"sigmoid(tw)={sw:.6f}, sigmoid(th)={sh:.6f}")

    print("\n[Step B: Decode center in grid coordinates]")
    print("cx_grid = 2*sigmoid(tx) - 0.5 + grid_x")
    print(f"cx_grid = 2*{sx:.6f} - 0.5 + {grid_x} = {cx_g:.6f}")
    print("cy_grid = 2*sigmoid(ty) - 0.5 + grid_y")
    print(f"cy_grid = 2*{sy:.6f} - 0.5 + {grid_y} = {cy_g:.6f}")

    print("\n[Step C: Decode size in grid coordinates]")
    print("w_grid = 4*(sigmoid(tw)^2)*(anchor_w/stride)")
    print(f"w_grid = 4*({sw:.6f}^2)*({anchor_w}/{stride}) = {w_g:.6f}")
    print("h_grid = 4*(sigmoid(th)^2)*(anchor_h/stride)")
    print(f"h_grid = 4*({sh:.6f}^2)*({anchor_h}/{stride}) = {h_g:.6f}")
    print("This training decode is what gets compared against GT in grid units.")

    # Convert same decoded training box to pixel units (for intuition).
    cx_px_from_train = cx_g * stride
    cy_px_from_train = cy_g * stride
    w_px_from_train = w_g * stride
    h_px_from_train = h_g * stride
    x1_t, y1_t, x2_t, y2_t = cxcywh_to_xyxy(cx_px_from_train, cy_px_from_train, w_px_from_train, h_px_from_train)

    print("\n[Optional intuition: convert training decode to pixels]")
    print(f"cx={cx_px_from_train:.3f}, cy={cy_px_from_train:.3f}, w={w_px_from_train:.3f}, h={h_px_from_train:.3f}")
    print(f"xyxy=({x1_t:.3f}, {y1_t:.3f}, {x2_t:.3f}, {y2_t:.3f})")

    # 2) Inference-style decode (exactly how head.inference does it).
    p_x, p_y, p_w, p_h = sx, sy, sw, sh
    cx_i, cy_i, w_i, h_i = decode_inference_style(
        prob_x=p_x,
        prob_y=p_y,
        prob_w=p_w,
        prob_h=p_h,
        grid_x=grid_x,
        grid_y=grid_y,
        anchor_w=anchor_w,
        anchor_h=anchor_h,
        stride=stride,
    )
    x1_i, y1_i, x2_i, y2_i = cxcywh_to_xyxy(cx_i, cy_i, w_i, h_i)

    print("\n[Inference decode using probabilities after sigmoid]")
    print("cx = (2*p_x - 0.5 + grid_x) * stride")
    print(f"cx = (2*{p_x:.6f} - 0.5 + {grid_x}) * {stride} = {cx_i:.6f}")
    print("cy = (2*p_y - 0.5 + grid_y) * stride")
    print(f"cy = (2*{p_y:.6f} - 0.5 + {grid_y}) * {stride} = {cy_i:.6f}")
    print("w = 4*(p_w^2)*anchor_w")
    print(f"w = 4*({p_w:.6f}^2)*{anchor_w} = {w_i:.6f}")
    print("h = 4*(p_h^2)*anchor_h")
    print(f"h = 4*({p_h:.6f}^2)*{anchor_h} = {h_i:.6f}")
    print(f"xyxy=({x1_i:.3f}, {y1_i:.3f}, {x2_i:.3f}, {y2_i:.3f})")

    print("\n[Key takeaway]")
    print("- Anchors are width/height templates (not fixed absolute box coordinates).")
    print("- The model predicts offsets/scales relative to grid + anchor.")
    print("- Different heads use different strides and anchor groups for small/medium/large objects.")
    print("=" * 80)


if __name__ == "__main__":
    main()
