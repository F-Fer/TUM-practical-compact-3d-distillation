"""Our feed-forward models as GLUEMAP backbones (scripts/gluemap_run.py model=dvlt | da3-small): the same start as
GMR (DéjàView K = 12 / DA3-SMALL at their benchmark resolution), refined by GLUEMAP instead of GMR.

GLUEMAP calls its backbone on each local star of images (B, N, 3, H, W) in [0, 1] at longest side 518 (portrait
images padded white to a square) and needs depth (B, N, H, W, 1), depth_conf (B, N, H, W), extrinsics (B, N, 4, 4)
world-to-camera with the first view as identity, intrinsics (B, N, 3, 3) in pixels of that input. The models run
as in our benchmark: resized to longest side 504 with both sides multiples of 14 (antialiased; DéjàView's own
preprocessing center-crops to multiples of 14 instead, which changes at most 13 px), bf16 autocast, DéjàView's
poses from its rays with uniform weights (scripts/baselines.py DVLTBaseline), DA3's from its camera decoder. Depth
and confidence are upsampled back to GLUEMAP's grid and the intrinsics scaled per axis. GLUEMAP's confidence input
is unused by its covisibility check (`lambda_conf`: "reserved").

Registration is a runtime patch of `create_local_inference` in gluemap.controllers.star_inference (which imported it
by name); nothing in third_party is changed. DéjàView needs `accelerate` and `open3d` (imported at module level)
in the GLUEMAP env, DA3's network only `addict` / `einops` (its API with the export code isn't imported).
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {"dvlt": "nvidia/dvlt", "da3-small": "depth-anything/DA3-SMALL"}
RES, PATCH = 504, 14


def load(name):
    """The model as an nn.Module on the GPU (eval mode)."""
    from huggingface_hub import hf_hub_download

    repo = MODELS[name]
    if name == "dvlt":  # as scripts/baselines.py DVLTBaseline
        sys.path.insert(0, os.path.join(REPO, "third_party", "dvlt", "src"))
        from accelerate import PartialState
        from dvlt.model.dvlt.model import DVLT

        PartialState()
        with open(hf_hub_download(repo, "config.json")) as f:
            config = json.load(f)
        config.update(decode_chunk_size=8, inference_steps=12)
        wrapper = DVLT(**config)
        wrapper.load_pretrained(repo, strict=True)
        model = wrapper.model
        assert config["patch_size"] == PATCH
    else:  # DA3's network without its API (DepthAnything3 holds it as .model)
        sys.path.insert(0, os.path.join(REPO, "third_party", "Depth-Anything-3", "src"))
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from safetensors.torch import load_file

        with open(hf_hub_download(repo, "config.json")) as f:
            model = create_object(load_config(MODEL_REGISTRY[json.load(f)["model_name"]]))
        sd = load_file(hf_hub_download(repo, "model.safetensors"))
        # as DepthAnything3.from_pretrained (huggingface_hub, strict=False): the checkpoints have no LayerNorm in the
        # aux head's levels 1-3 (output_conv2_aux.<l>.2), which keep PyTorch's init (weight 1, bias 0); nothing else
        missed, unexpected = model.load_state_dict(
            {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, strict=False)
        assert not unexpected and all(k.startswith("head.scratch.output_conv2_aux.") and ".2." in k for k in missed), \
            (missed, unexpected)
    return model.eval().cuda()


def model_size(H, W):
    s = RES / max(H, W)
    return max(PATCH, round(H * s / PATCH) * PATCH), max(PATCH, round(W * s / PATCH) * PATCH)


@torch.no_grad()
def predict(kind, model, images):
    """images (B, N, 3, H, W) in [0, 1] -> depth (B, N, H, W), conf (B, N, H, W), w2c (B, N, 4, 4), K (B, N, 3, 3)
    on the input grid, poses relative to the first view."""
    B, N, _, H, W = images.shape
    h, w = model_size(H, W)
    x = F.interpolate(images.flatten(0, 1).float(), (h, w), mode="bilinear", align_corners=False, antialias=True)
    x = x.clamp(0, 1).view(B, N, 3, h, w)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if kind == "dvlt":
            from dvlt.common.rays import rays_to_pose

            pred = model({"images": x})
            with torch.autocast("cuda", enabled=False):
                c2w, K = rays_to_pose(pred["rays"], torch.ones_like(pred["depth_conf"]), h, w, PATCH)
            depth, conf, w2c = pred["depth"][..., 0], pred["depth_conf"], torch.linalg.inv(c2w.float())
        else:
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 1, 3, 1, 1)
            out = model((x - mean) / std, None, None, [], False, False, "saddle_balanced")
            depth, conf, w2c, K = out["depth"], out["depth_conf"], out["extrinsics"], out["intrinsics"]
    depth, conf, w2c, K = depth.float().view(B, N, h, w), conf.float().view(B, N, h, w), w2c.float(), K.float()
    if w2c.shape[-2] == 3:
        w2c = torch.cat([w2c, torch.tensor([0, 0, 0, 1.0], device=w2c.device).expand(B, N, 1, 4)], -2)
    w2c = w2c @ torch.linalg.inv(w2c[:, :1])  # first view = world
    up = lambda t: F.interpolate(t.view(B * N, 1, h, w), (H, W), mode="bilinear", align_corners=False).view(B, N, H, W)  # noqa: E731
    S = torch.diag(torch.tensor([W / w, H / h, 1.0], device=K.device))
    return up(depth), up(conf), w2c, S @ K


def install(models, name):
    """Loads model `name` into GLUEMAP's model dict and makes GLUEMAP's star inference use it."""
    from gluemap.controllers import star_inference
    from gluemap.ff_inference.local_inference import LocalInference

    dump = os.environ.get("GLUEMAP_OURS_DUMP")  # debugging: every call's indexes and outputs -> this .pt file
    calls = []

    class OursLocalInference(LocalInference):
        def predict(self, batch):
            depth, conf, w2c, K = predict(name, self.model, batch["images"].to(self.device))
            if dump:
                calls.append({"indexes": batch.get("indexes"), "shape": tuple(batch["images"].shape),
                              "w2c": w2c.cpu(), "K": K.cpu(), "depth": depth[:, :, ::16, ::16].cpu(),
                              "conf": conf[:, :, ::16, ::16].cpu()})
                torch.save(calls, dump)
            return {"depth": depth[..., None], "depth_conf": conf, "extrinsics": w2c, "intrinsics": K}

    original = star_inference.create_local_inference

    def create_local_inference(model, model_type, device="cuda", dtype=torch.bfloat16):
        if model_type == name:
            return OursLocalInference(model, device, dtype)
        return original(model, model_type, device, dtype)

    star_inference.create_local_inference = create_local_inference
    models[name] = load(name)
    return models
