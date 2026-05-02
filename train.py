import argparse
import math
import os
import re
import time

import torch

import yolo

_AUTO_CKPT_SAVE_PATH = object()


def _maybe_barrier(args):
    if getattr(args, "distributed", False) and torch.distributed.is_initialized():
        torch.distributed.barrier()


def _compatible_state_dict(model, pretrained_sd):
    """
    Keep only pretrained tensors that exist on the model with identical shape.
    COCO checkpoints use a wider detection head than custom datasets (e.g. 255 vs 27
    outputs); strict=False alone does not skip shape mismatches.
    """
    msd = model.state_dict()
    filtered = {}
    skipped_shape = []
    for key, tensor in pretrained_sd.items():
        if key not in msd:
            continue
        if msd[key].shape != tensor.shape:
            skipped_shape.append(key)
            continue
        filtered[key] = tensor
    return filtered, skipped_shape


def _load_pretrained_weights(path, device, model_without_ddp, ema_without_ddp, ema):
    """Load Okery / COCO pretrained into backbone + matched layers; refresh head when class count differs."""
    checkpoint = torch.load(path, map_location=device)
    raw = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    state, skipped_shape = _compatible_state_dict(model_without_ddp, raw)
    missing, unexpected = model_without_ddp.load_state_dict(state, strict=False)
    print(
        "Loaded pretrained weights from {}".format(path)
    )
    print(
        "  layers copied: {}; missing: {}; unexpected: {}; skipped (shape mismatch): {}".format(
            len(state),
            len(missing),
            len(unexpected),
            len(skipped_shape),
        )
    )
    if skipped_shape:
        kshow = skipped_shape[:3]
        detail = ", ".join(kshow) + (" ..." if len(skipped_shape) > 3 else "")
        print("  detection head / mismatched layers left at init: {}".format(detail))
    if isinstance(checkpoint, dict) and "ema" in checkpoint and checkpoint["ema"]:
        try:
            ema_raw = checkpoint["ema"][0]
            ema_state, ema_skipped = _compatible_state_dict(ema_without_ddp, ema_raw)
            ema_without_ddp.load_state_dict(ema_state, strict=False)
            ema.updates = checkpoint["ema"][1]
            if ema_skipped:
                print("  EMA: skipped {} keys with shape mismatch (head re-init)".format(len(ema_skipped)))
        except Exception as ex:
            print("Warning: pretrained EMA not applied: {}".format(ex))


def resolve_coco_data_paths(data_dir):
    """
    Return ([train_images_root, val_images_root], [train_ann, val_ann], description).

    Prefer MS COCO 2017-style layout if present; otherwise accept Roboflow-style
    COCO exports (train/valid + _annotations.coco.json under each split folder).
    """
    root = os.path.abspath(os.path.expanduser(data_dir))

    legacy_train_ann = os.path.join(root, "annotations", "instances_train2017.json")
    legacy_val_ann = os.path.join(root, "annotations", "instances_val2017.json")
    legacy_train_img = os.path.join(root, "train2017")
    legacy_val_img = os.path.join(root, "val2017")
    if (
        os.path.isfile(legacy_train_ann)
        and os.path.isfile(legacy_val_ann)
        and os.path.isdir(legacy_train_img)
        and os.path.isdir(legacy_val_img)
    ):
        layout = (
            "MS COCO 2017 layout: train2017/, val2017/, "
            "annotations/instances_train2017.json & instances_val2017.json"
        )
        return [legacy_train_img, legacy_val_img], [legacy_train_ann, legacy_val_ann], layout

    train_names = ("train", "training")
    val_names = ("valid", "val", "validation", "dev")
    train_img = next((os.path.join(root, n) for n in train_names if os.path.isdir(os.path.join(root, n))), None)
    val_img = next((os.path.join(root, n) for n in val_names if os.path.isdir(os.path.join(root, n))), None)

    def ann_in_split(split_dir):
        cand = os.path.join(split_dir, "_annotations.coco.json")
        if os.path.isfile(cand):
            return cand
        if not os.path.isdir(split_dir):
            return None
        for fname in sorted(os.listdir(split_dir)):
            if fname.lower().endswith(".json"):
                p = os.path.join(split_dir, fname)
                if os.path.isfile(p):
                    return p
        return None

    train_ann = ann_in_split(train_img) if train_img else None
    val_ann = ann_in_split(val_img) if val_img else None
    if train_img and val_img and train_ann and val_ann:
        layout = (
            "Roboflow COCO export: train/valid (or val) folders with JSON annotations per split "
            "(e.g. _annotations.coco.json)"
        )
        return [train_img, val_img], [train_ann, val_ann], layout

    hint = (
        "Expected either (1) MS COCO 2017: {root}/train2017, val2017, annotations/instances_*.json "
        "or (2) Roboflow-style: {root}/train, valid, each with images + _annotations.coco.json "
        "(or another .json)."
    ).format(root=root)
    raise RuntimeError("Could not resolve COCO paths under {}\n{}".format(data_dir, hint))


def main(args):
    # Prepare for distributed training
    yolo.init_distributed_mode(args)
    if yolo.get_rank() == 0:
        os.makedirs(args.run_output_dir, exist_ok=True)
    _maybe_barrier(args)
    if yolo.get_rank() == 0:
        print("Saving checkpoints and results under: {}\n".format(args.run_output_dir))

    begin_time = time.time()
    print(time.asctime(time.localtime(begin_time)))
    
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")
    cuda = device.type == "cuda"
    if cuda: yolo.get_gpu_prop(show=True)
    print("\ndevice: {}".format(device))
    
    # Automatic mixed precision
    args.amp = False
    if cuda and torch.__version__ >= "1.6.0":
        capability = torch.cuda.get_device_capability()[0]
        if capability >= 7: # 7 refers to RTX series GPUs, e.g. 2080Ti, 2080, Titan RTX
            args.amp = True
            print("Automatic mixed precision (AMP) is enabled!")
        
    # ---------------------- prepare data loader ------------------------------- #
    
    # NVIDIA DALI, much faster data loader.
    DALI = cuda & yolo.DALI & args.dali & (args.dataset == "coco")
    
    # COCO paths: supports MS COCO 2017 folders or Roboflow COCO exports under --data-dir.
    # If you're using VOC or COCO 2012 datasets, revise the VOC branch below.
    if args.dataset == "coco":
        file_roots, ann_files, layout_desc = resolve_coco_data_paths(args.data_dir)
        if yolo.get_rank() == 0:
            print("COCO data layout: {}\n".format(layout_desc))
    else:
        splits = ("train2017", "val2017")
        file_roots = [os.path.join(args.data_dir, x) for x in splits]
        ann_files = [
            os.path.join(args.data_dir, "annotations/instances_{}.json".format(x)) for x in splits
        ]
    if DALI:
        # Currently only support COCO dataset; support distributed training
        
        # DALICOCODataLoader behaves like PyTorch's DataLoader.
        # It consists of Dataset, DataLoader and DataPrefetcher. Thus it outputs CUDA tensor.
        print("Nvidia DALI is utilized!")
        d_train = yolo.DALICOCODataLoader(
            file_roots[0], ann_files[0], args.batch_size, collate_fn=yolo.collate_wrapper,
            drop_last=True, shuffle=True, device_id=args.gpu, world_size=args.world_size)
        
        d_test = yolo.DALICOCODataLoader(
            file_roots[1], ann_files[1], args.batch_size, collate_fn=yolo.collate_wrapper, 
            device_id=args.gpu, world_size=args.world_size)
    else:
        # transforms = yolo.RandomAffine((0, 0), (0.1, 0.1), (0.9, 1.1), (0, 0, 0, 0))
        dataset_train = yolo.datasets(args.dataset, file_roots[0], ann_files[0], train=True)
        dataset_test = yolo.datasets(args.dataset, file_roots[1], ann_files[1], train=True) # set train=True for eval

        if args.distributed:
            sampler_train = torch.utils.data.distributed.DistributedSampler(dataset_train)
            sampler_test = torch.utils.data.distributed.DistributedSampler(dataset_test)
        else:
            sampler_train = torch.utils.data.RandomSampler(dataset_train)
            sampler_test = torch.utils.data.SequentialSampler(dataset_test)

        batch_sampler_train = yolo.GroupedBatchSampler(
            sampler_train, dataset_train.aspect_ratios, args.batch_size, drop_last=True)
        batch_sampler_test = yolo.GroupedBatchSampler(
            sampler_test, dataset_test.aspect_ratios, args.batch_size)

        args.num_workers = min(os.cpu_count() // 2, 8, args.batch_size if args.batch_size > 1 else 0)
        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, batch_sampler=batch_sampler_train, num_workers=args.num_workers,
            collate_fn=yolo.collate_wrapper, pin_memory=cuda)

        data_loader_test = torch.utils.data.DataLoader(
            dataset_test, batch_sampler=batch_sampler_test, num_workers=args.num_workers,  
            collate_fn=yolo.collate_wrapper, pin_memory=cuda)

        # cuda version of DataLoader, it behaves like DataLoader, but faster
        # DataLoader's pin_memroy should be True
        d_train = yolo.DataPrefetcher(data_loader_train) if cuda else data_loader_train
        d_test = yolo.DataPrefetcher(data_loader_test) if cuda else data_loader_test
        
    args.warmup_iters = max(1000, 3 * len(d_train))

    # Mosaic combines 4 images per tile; transformer requires len(batch) % 4 == 0.
    if args.mosaic and args.batch_size % 4 != 0:
        print(
            "Warning: mosaic needs --batch-size divisible by 4 (got {}). "
            "Disabling mosaic; use BATCH_SIZE=4,8,... or omit --mosaic.".format(args.batch_size)
        )
        args.mosaic = False

    # -------------------------------------------------------------------------- #

    print(args)
    yolo.setup_seed(args.seed)
    # Variable input heights/widths (multi-scale train) makes cuDNN autotune many distinct
    # conv shapes when benchmark=True, which tends to inflate reserved GPU memory over time.
    if cuda and len(set(args.img_sizes)) > 1:
        torch.backends.cudnn.benchmark = False
        if yolo.get_rank() == 0:
            print(
                "Multi-scale (--img-sizes): cudnn.benchmark=False to avoid growing GPU workspaces.\n"
            )

    model_sizes = {"small": (0.33, 0.5), "medium": (0.67, 0.75), "large": (1, 1), "extreme": (1.33, 1.25)}
    num_classes = len(d_train.dataset.classes)
    model = yolo.YOLOv5(num_classes, model_sizes[args.model_size], img_sizes=args.img_sizes).to(device)
    model.transformer.mosaic = args.mosaic
    
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    
    params = {"conv_weights": [], "biases": [], "others": []}
    for n, p in model_without_ddp.named_parameters():
        if p.requires_grad:
            if p.dim() == 4:
                params["conv_weights"].append(p)
            elif ".bias" in n:
                params["biases"].append(p)
            else:
                params["others"].append(p)

    args.accumulate = max(1, round(64 / args.batch_size))
    wd = args.weight_decay * args.batch_size * args.accumulate / 64
    optimizer = torch.optim.SGD(params["biases"], lr=args.lr, momentum=args.momentum, nesterov=True)
    optimizer.add_param_group({"params": params["conv_weights"], "weight_decay": wd})
    optimizer.add_param_group({"params": params["others"]})
    lr_lambda = lambda x: math.cos(math.pi * x / ((x // args.period + 1) * args.period) / 2) ** 2 * 0.9 + 0.1

    print("Optimizer param groups: ", end="")
    print(", ".join("{} {}".format(len(v), k) for k, v in params.items()))
    del params
    if cuda: torch.cuda.empty_cache()
       
    ema = yolo.ModelEMA(model)
    ema_without_ddp = ema.ema.module if args.distributed else ema.ema
    
    start_epoch = 0
    ckpts = yolo.find_ckpts(args.ckpt_path)
    if ckpts:
        checkpoint = torch.load(ckpts[-1], map_location=device) # load last checkpoint in this run's folder
        model_without_ddp.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epochs"]
        ema_without_ddp.load_state_dict(checkpoint["ema"][0])
        ema.updates = checkpoint["ema"][1]
        del checkpoint
        if cuda: torch.cuda.empty_cache()
    elif getattr(args, "pretrained_path", None) and os.path.isfile(args.pretrained_path):
        _load_pretrained_weights(args.pretrained_path, device, model_without_ddp, ema_without_ddp, ema)
        if cuda: torch.cuda.empty_cache()
    elif getattr(args, "pretrained_path", None) and yolo.get_rank() == 0:
        print("Pretrained path not found (skipped): {}\n".format(args.pretrained_path))

    since = time.time()
    print("\nalready trained: {} epochs; to {} epochs".format(start_epoch, args.epochs))
    
    # ------------------------------- train ------------------------------------ #
        
    for epoch in range(start_epoch, args.epochs):
        print("\nepoch: {}".format(epoch + 1))
        
        if not DALI and args.distributed:
            sampler_train.set_epoch(epoch)
            
        A = time.time()
        args.lr_epoch = lr_lambda(epoch) * args.lr
        print("lr_epoch: {:.4f}, factor: {:.4f}".format(args.lr_epoch, lr_lambda(epoch)))
        iter_train = yolo.train_one_epoch(model, optimizer, d_train, device, epoch, args, ema)
        A = time.time() - A
        
        B = time.time()
        eval_output, iter_eval = yolo.evaluate(ema.ema, d_test, device, args)
        B = time.time() - B

        trained_epoch = epoch + 1
        if yolo.get_rank() == 0:
            print("training: {:.2f} s, evaluation: {:.2f} s".format(A, B))
            yolo.collect_gpu_info("yolov5s", [args.batch_size / iter_train, args.batch_size / iter_eval])
            print(eval_output.get_AP())
            
            yolo.save_ckpt(
                model_without_ddp, optimizer, trained_epoch, args.ckpt_path,
                eval_info=str(eval_output), ema=(ema_without_ddp.state_dict(), ema.updates))

            # It will create many checkpoint files during training, so delete some.
            ckpts = yolo.find_ckpts(args.ckpt_path)
            remaining = 60
            if len(ckpts) > remaining:
                for i in range(len(ckpts) - remaining):
                    os.system("rm {}".format(ckpts[i]))
        
    # -------------------------------------------------------------------------- #

    print("\ntotal time of this training: {:.2f} s".format(time.time() - since))
    if start_epoch < args.epochs:
        print("already trained: {} epochs\n".format(trained_epoch))
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-cuda", action="store_true") # whether use the GPU
    
    parser.add_argument("--dataset", default="coco") # style of dataset, choice: ["coco", "voc"]
    parser.add_argument("--data-dir", default="/data/coco2017") # root directory of the dataset
    parser.add_argument("--dali", action="store_true") # NVIDIA's DataLoader, faster but without random affine
    parser.add_argument(
        "--run-output-dir",
        default=None,
        help="Directory for checkpoint-*.pth and results.json. Default: <parent-of-repo>/<unix_timestamp>.",
    )
    parser.add_argument(
        "--pretrained-path",
        default=None,
        help="Initial weights (e.g. Okery yolov5s_coco.pth). Loaded when no checkpoint-*.pth exists yet.",
    )
    parser.add_argument(
        "--ckpt-path",
        default=_AUTO_CKPT_SAVE_PATH,
        help=(
            "Save prefix used by Okery (files become prefix-<epoch>.pth). Default: "
            "<run-output-dir>/checkpoint.pth"
        ),
    )
    parser.add_argument("--results") # path where to save the evaluation results
    
    # you may not train the model for 273 epochs once, and want to split it into several tasks.
    # set epochs={the target epoch of each training task}
    parser.add_argument("--epochs", type=int, default=1)
    
    # total epochs. iterations=500000, true batch size=64, so total epochs=272.93
    parser.add_argument("--period", type=int, default=273) 
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--iters", type=int, default=-1) # max iterations per epoch, -1 denotes an entire epoch
    
    parser.add_argument("--seed", type=int, default=3) # random seed
    parser.add_argument("--model-size", default="small") # choice: ["small", "medium", "large", "extreme"]
    parser.add_argument('--img-sizes', nargs="+", type=int, default=[320, 416]) # range of input images' max_size during training
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    
    parser.add_argument("--mosaic", action="store_true") # mosaic data augmentaion, increasing ~2% AP, a little slow
    parser.add_argument("--print-freq", type=int, default=100) # frequency of printing losses during training
    parser.add_argument("--world-size", type=int, default=1) # total number of processes
    parser.add_argument("--dist-url", default="env://") # distributed initial method
    
    parser.add_argument("--root") # gpu cloud platform special
    args = parser.parse_args()

    repo_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_parent = os.path.dirname(repo_dir)

    begin_time = time.time()
    run_stamp = str(int(begin_time))
    print("{}.txt".format(run_stamp))

    if args.run_output_dir is None:
        args.run_output_dir = os.path.join(workspace_parent, run_stamp)
    args.run_output_dir = os.path.abspath(os.path.expanduser(args.run_output_dir))

    if args.ckpt_path is _AUTO_CKPT_SAVE_PATH:
        args.ckpt_path = os.path.join(args.run_output_dir, "checkpoint.pth")
    else:
        args.ckpt_path = os.path.abspath(os.path.expanduser(args.ckpt_path))

    if args.results is None:
        args.results = os.path.join(args.run_output_dir, "results.json")

    if args.pretrained_path is None:
        args.pretrained_path = os.path.join(repo_dir, "yolov5s_coco.pth")
    elif not os.path.isabs(args.pretrained_path):
        args.pretrained_path = os.path.abspath(os.path.expanduser(args.pretrained_path))

    main(args)
    
    # for gpu rent platform
    if yolo.get_rank() == 0:
        if args.root:
            os.system("mv {}data/logs/log.txt {}data/logs/{}.txt".format(args.root, args.root, int(begin_time)))
            prefix, ext = os.path.splitext(args.ckpt_path)
            os.system("cp {}-{}{} {}data/ckpts/".format(prefix, args.epochs, ext, args.root)) # copy last checkpoint
            #os.system("{}root/shutdown.sh".format(args.root)) # for jikecloud only
    print("All over!")
    
    