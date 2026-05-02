import sys
sys.path.append('../')

import torch
from yolo.model.yolo import YOLOv5

num_classes = 80 
model = YOLOv5(num_classes, img_sizes=(320, 416))
model.eval()

img = torch.randn(1, 3, 1048, 640)
images = [img[0]]  # model expects a list of CHW images

k = min(320/min(img.shape[2], img.shape[3]), 416/max(img.shape[2], img.shape[3]))

print("scale_factor: ", k)

print("Final Image size:", round(k * img.shape[2]), round(k * img.shape[3]))

with torch.no_grad():
    x, targets, scale_factors, image_shapes = model.transformer(images, None)
    print(x.shape)
    print(targets)
    print(scale_factors)
    print(image_shapes)

    feats = model.backbone(x)
    print("Features shape: ", feats[0].shape, feats[1].shape, feats[2].shape)

    preds = model.head.predictor(feats)
    print("Predictions shape: ", preds[0].shape, preds[1].shape, preds[2].shape)

    # In eval mode with targets=None, losses are intentionally empty.
    results, losses = model(images, targets=None)
    print("Eval losses with targets=None: ", losses)

    # To compute losses in eval mode, enable eval_with_loss and pass targets.
    # Target box format: (xmin, ymin, xmax, ymax) in ORIGINAL image coordinates.
    model.head.eval_with_loss = True
    dummy_targets = [{
        "boxes": torch.tensor([[100.0, 150.0, 300.0, 500.0]], dtype=torch.float32),
        "labels": torch.tensor([0], dtype=torch.int64),  # class index in [0, num_classes-1]
    }]
    _, losses_with_targets = model(images, targets=dummy_targets)
    print("Eval losses with eval_with_loss=True + targets:")
    for name, value in losses_with_targets.items():
        print(f"  {name}: {float(value):.6f}")
