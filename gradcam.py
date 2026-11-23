"""Grad-CAM maps for the bi-temporal change-detection models.

Run from the repository root (the folder that holds main.py), for example:

  python gradcam.py --domain LEVIR --num-samples 4 --device cuda:0 \
      --model "U-Net=unet=checkpoints/unet_vgg16bn/best.pt" \
      --model "SegNet=segnet=checkpoints/segnet_unpool/best.pt" \
      --model "VGG-16 + U-Net=vgg16=checkpoints/vgg16/best.pt" \
      --model "ResUNet=resnet50=checkpoints/gradcam_resunet/best.pt" \
      --model "FCN=fcn=checkpoints/gradcam_fcn/best.pt"

Each --model is NAME=BACKBONE=CHECKPOINT. BACKBONE is a --backbone value of
main.py (unet, segnet, vgg16, resnet50, fcn). The model is rebuilt with the
factory defaults (fusion "abs", no CBAM, adapters at every level), which is what
the multi_joint_*.json configs use; the checkpoint is loaded with strict=True,
so any mismatch stops the script instead of producing a wrong map.

Target layer (--layer), the same position in every model:
  bottleneck  the 1x1 conv on the fused deepest features (H/32; H/16 for FCN)
  stage1      the first decoder stage (H/16), where the auxiliary head branches
  last        the last decoder block before the classifier (full resolution)

The score that is differentiated is the sum of the change logits over the
pixels the model predicts as changed (all pixels if it predicts none).

Output, in --out-dir:
  <DOMAIN>_<image>.png            one panel per image: T1 | T2 | GT | one column
                                  per model (top: Grad-CAM on T2, bottom: prediction)
  <model>/<DOMAIN>_<image>_cam.png and _pred.png   the single images
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from src.data.LEVIR_dataset import LEVIRDataset
from src.data.WHU_dataset import WHUDataset
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, get_test_transform
from src.models.factory import build_change_detection_model

BACKBONES = ("unet", "segnet", "vgg16", "resnet50", "fcn")
LAYERS = ("bottleneck", "stage1", "last")


def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM for the change-detection models")
    p.add_argument("--model", action="append", required=True,
                   help="NAME=BACKBONE=CHECKPOINT; repeat once per model.")
    p.add_argument("--domain", choices=["LEVIR", "WHU"], default="LEVIR")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--levir-dir", default="./Data/LEVIR CD")
    p.add_argument("--whu-dir", default="./Data/WHU")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--names", nargs="*", default=None,
                   help="Image file names to use. Default: the first --num-samples "
                        "images of the split with at least --min-change of changed pixels.")
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--min-change", type=float, default=0.05,
                   help="Minimum fraction of changed pixels for an automatically chosen image.")
    p.add_argument("--layer", choices=LAYERS, default="bottleneck")
    p.add_argument("--fusion-type", choices=["abs", "abs_prod"], default="abs")
    p.add_argument("--use-attention", action="store_true")
    p.add_argument("--tile", type=int, default=256, help="Size of each tile in the panel.")
    p.add_argument("--out-dir", default="gradcam_out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def parse_model_spec(spec):
    parts = spec.split("=", 2)
    if len(parts) != 3:
        raise SystemExit(f"--model expects NAME=BACKBONE=CHECKPOINT, got {spec!r}")
    name, backbone, ckpt = (s.strip() for s in parts)
    if backbone not in BACKBONES:
        raise SystemExit(f"{name}: backbone must be one of {BACKBONES}, got {backbone!r}")
    if not os.path.isfile(ckpt):
        raise SystemExit(f"{name}: checkpoint not found: {ckpt}")
    return name, backbone, ckpt


def build_dataset(args):
    tf = get_test_transform(args.image_size)
    if args.domain == "LEVIR":
        return LEVIRDataset(root_dir=args.levir_dir, split=args.split, transform=tf,
                            image_size=args.image_size)
    return WHUDataset(root_dir=args.whu_dir, split=args.split, transform=tf,
                      image_size=args.image_size)


def choose_indices(ds, args):
    if args.names:
        lookup = {n: i for i, n in enumerate(ds.img_names)}
        missing = [n for n in args.names if n not in lookup]
        if missing:
            raise SystemExit(f"not in the {args.domain} {args.split} split: {missing}")
        return [lookup[n] for n in args.names]
    chosen = []
    for i, n in enumerate(ds.img_names):
        m = np.asarray(Image.open(os.path.join(ds.label_dir, n)).convert("L"))
        if (m > 0).mean() >= args.min_change:
            chosen.append(i)
            if len(chosen) == args.num_samples:
                break
    if not chosen:
        raise SystemExit(f"no image in the {args.domain} {args.split} split has at least "
                         f"{args.min_change:.0%} changed pixels; lower --min-change")
    return chosen


def load_model(backbone, ckpt_path, args, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    domains = ckpt.get("domain_list") or ["LEVIR", "WHU"]
    if args.domain not in domains:
        raise SystemExit(f"{ckpt_path} was trained on {domains}, not {args.domain}")
    model = build_change_detection_model(
        domains, device=device, fusion_type=args.fusion_type,
        use_attention=args.use_attention, backbone=backbone,
    )
    model.load_state_dict(ckpt["model"])  # strict: fails on any mismatch
    model.eval()
    return model, ckpt.get("epoch")


def target_module(model, layer):
    dec = model.decoder
    segnet = model.decoder_type == "segnet"
    if layer == "bottleneck":
        return dec.bottleneck
    if layer == "stage1":
        return dec.stages[0][-1] if segnet else dec.up_stages[0]
    return dec.stages[-1][-1] if segnet else dec.up_stages[-1]


def grad_cam(model, module, img1, img2, domain):
    """Return (cam, pred) as HxW numpy arrays; cam is scaled to [0, 1]."""
    store = {}

    def hook(_module, _inputs, out):
        # The encoders are frozen, so the activation may not require grad.
        # Make it a leaf that does; the rest of the forward pass uses it.
        out = out.detach().requires_grad_(True)
        store["act"] = out
        return out

    handle = module.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits, _ = model(img1, img2, domain)
            pred = (torch.sigmoid(logits) > 0.5).float()
            region = pred if pred.sum() > 0 else torch.ones_like(pred)
            score = (logits * region).sum()
            model.zero_grad(set_to_none=True)
            score.backward()
    finally:
        handle.remove()

    act = store["act"]
    weights = act.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=img1.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.detach().cpu().numpy(), pred[0, 0].cpu().numpy()


def to_rgb(t):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    x = (t.cpu() * std + mean).clamp(0, 1)
    return (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def gray_to_rgb(m):
    m = (np.asarray(m) > 0.5).astype(np.uint8) * 255
    return np.stack([m, m, m], axis=-1)


def jet(x):
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay(rgb, cam, alpha=0.5):
    return ((1 - alpha) * rgb + alpha * jet(cam)).astype(np.uint8)


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def make_panel(columns, tile):
    """columns: list of (title, top_rgb, bottom_rgb_or_None)."""
    header = 22
    w, h = tile * len(columns), header + 2 * tile
    panel = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(panel)
    for c, (title, top, bottom) in enumerate(columns):
        x = c * tile
        draw.text((x + 4, 4), title, fill="black")
        panel.paste(Image.fromarray(top).resize((tile, tile), Image.BILINEAR), (x, header))
        if bottom is not None:
            panel.paste(Image.fromarray(bottom).resize((tile, tile), Image.NEAREST),
                        (x, header + tile))
    return panel


def main():
    args = parse_args()
    device = torch.device(args.device)
    specs = [parse_model_spec(s) for s in args.model]

    ds = build_dataset(args)
    indices = choose_indices(ds, args)
    samples = []
    for i in indices:
        img1, img2, mask = ds[i]
        samples.append((ds.img_names[i], img1, img2, mask))
    print(f"[data] {args.domain} {args.split}: {[s[0] for s in samples]}")

    results = {}  # model name -> list of (cam, pred)
    for name, backbone, ckpt_path in specs:
        model, epoch = load_model(backbone, ckpt_path, args, device)
        module = target_module(model, args.layer)
        print(f"[model] {name}: backbone={backbone}, checkpoint={ckpt_path} "
              f"(epoch {epoch}), layer={args.layer}")
        out = []
        for img_name, img1, img2, _ in samples:
            cam, pred = grad_cam(model, module, img1[None].to(device), img2[None].to(device),
                                 args.domain)
            if cam.max() == 0:
                print(f"  [warn] {name} / {img_name}: Grad-CAM is zero everywhere")
            out.append((cam, pred))
        results[name] = out
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(args.out_dir, exist_ok=True)
    for k, (img_name, img1, img2, mask) in enumerate(samples):
        t1, t2 = to_rgb(img1), to_rgb(img2)
        gt = gray_to_rgb(mask[0])
        stem = f"{args.domain}_{os.path.splitext(img_name)[0]}"
        columns = [("T1", t1, None), ("T2", t2, None), ("Ground truth", gt, None)]
        for name, _, _ in specs:
            cam, pred = results[name][k]
            cam_rgb = overlay(t2, cam)
            pred_rgb = gray_to_rgb(pred)
            columns.append((name, cam_rgb, pred_rgb))
            model_dir = os.path.join(args.out_dir, safe(name))
            os.makedirs(model_dir, exist_ok=True)
            Image.fromarray(cam_rgb).save(os.path.join(model_dir, f"{stem}_cam.png"))
            Image.fromarray(pred_rgb).save(os.path.join(model_dir, f"{stem}_pred.png"))
        path = os.path.join(args.out_dir, f"{stem}.png")
        make_panel(columns, args.tile).save(path)
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
