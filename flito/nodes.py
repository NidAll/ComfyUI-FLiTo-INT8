"""ComfyUI V3 nodes: load, encode the image, generate the splat, write the PLY."""

import torch
import torch.nn.functional as F
from typing_extensions import override

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, IO, Types

from .geometry import frame_object, ply_file
from .model import IMAGE_SIZE
from .runtime import FLiToModel

Model = IO.Custom("FLITO_MODEL")
Cond = IO.Custom("FLITO_COND")
CATEGORY = "3d/flito"


class FLiToLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FLiToLoader", display_name="Load FLiTo", category=CATEGORY,
            description="Load a converted FLiTo checkpoint: image encoder, flow transformer and Gaussian decoder in one file.",
            inputs=[
                IO.Combo.Input("model_name", options=folder_paths.get_filename_list("diffusion_models")),
                IO.Combo.Input("attention", options=["auto", "int8", "pytorch"], default="auto", advanced=True,
                               tooltip="auto: INT8 attention when the GPU supports it. pytorch: 16-bit attention, slower and slightly more exact."),
            ],
            outputs=[Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model_name, attention="auto") -> IO.NodeOutput:
        return IO.NodeOutput(FLiToModel(folder_paths.get_full_path_or_raise("diffusion_models", model_name), attention))


class FLiToEncodeImage(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FLiToEncodeImage", display_name="FLiTo Encode Image", category=CATEGORY,
            description="Frame the masked object and encode it. Cached by ComfyUI, so a new seed skips this step.",
            inputs=[
                Model.Input("model"),
                IO.Image.Input("image"),
                IO.Mask.Input("mask", tooltip="White on the object, for example from Remove Background. "
                                              "The mask output of Load Image is inverted: put Invert Mask in between."),
                IO.Boolean.Input("keep_optical_axis", default=True, advanced=True,
                                 tooltip="Keep the middle of the photo in the middle of the crop, as Apple's demo does. "
                                         "Turn off to center the object itself when it sits far from the middle."),
            ],
            outputs=[Cond.Output(display_name="cond"), IO.Image.Output(display_name="framed", tooltip="What the model sees.")],
        )

    @classmethod
    def execute(cls, model, image, mask, keep_optical_axis=True) -> IO.NodeOutput:
        mask = comfy.utils.repeat_to_batch_size(mask, image.shape[0])
        if mask.shape[1:] != image.shape[1:3]:
            mask = F.interpolate(mask[:, None].float(), size=image.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        rgba = torch.stack([frame_object(i, m, IMAGE_SIZE, keep_optical_axis) for i, m in zip(image, mask)])
        with mm.cuda_device_context(model.device):
            cond = model.encode_image(rgba).to(mm.intermediate_device())
        return IO.NodeOutput(cond, rgba[:, :3].movedim(1, -1))


class FLiToGenerate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FLiToGenerate", display_name="FLiTo Generate Splat", category=CATEGORY,
            description="One flow step and one decode: conditioning to a 3D Gaussian splat (64 Gaussians per occupied voxel).",
            inputs=[
                Model.Input("model"),
                Cond.Input("cond"),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Int.Input("sh_degree", default=3, min=0, max=3,
                             tooltip="3 keeps every view-dependent color. 0 keeps the base color only: 77% less data, no reflections."),
                IO.Float.Input("min_opacity", default=0.0, min=0.0, max=0.5, step=0.005, advanced=True,
                               tooltip="Drop Gaussians fainter than this for a lighter file and a faster viewer. 0 keeps all of them."),
            ],
            outputs=[IO.Splat.Output(display_name="splat")],
        )

    @classmethod
    def execute(cls, model, cond, seed, sh_degree=3, min_opacity=0.0) -> IO.NodeOutput:
        progress = comfy.utils.ProgressBar(cond.shape[0] * (len(model.model.flow.blocks) + 1))
        items = []
        with mm.cuda_device_context(model.device):
            for i, tokens in enumerate(cond.split(1)):
                latent = model.generate(tokens, (seed + i) % 2 ** 64, lambda: progress.update(1))
                items.append(model.decode(latent, sh_degree, min_opacity))
                progress.update(1)
        counts = torch.tensor([len(t[0]) for t in items])
        columns = [torch.nn.utils.rnn.pad_sequence(t, batch_first=True) if len(t) > 1 else t[0][None] for t in zip(*items)]
        return IO.NodeOutput(Types.SPLAT(*columns, counts=counts if len(items) > 1 else None))


class FLiToSplatToPLY(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FLiToSplatToPLY", display_name="Splat to PLY (fast)", category=CATEGORY,
            description="Write a splat as a standard 3DGS PLY for Save 3D or Preview 3D. Same file as the core node, written in bulk.",
            inputs=[IO.Splat.Input("splat"), IO.Int.Input("index", default=0, min=0, max=4095, advanced=True, tooltip="Batch item to write.")],
            outputs=[IO.File3DSplatAny.Output(display_name="model_3d")],
        )

    @classmethod
    def execute(cls, splat, index=0) -> IO.NodeOutput:
        if index >= splat.positions.shape[0]:
            raise ValueError(f"index {index} is outside the batch of {splat.positions.shape[0]}")
        n = splat.positions.shape[1] if splat.counts is None else int(splat.counts[index])
        file = ply_file(*(t[index, :n].cpu() for t in (splat.positions, splat.scales, splat.rotations, splat.opacities, splat.sh)))
        return IO.NodeOutput(Types.File3D(file, file_format="ply"))


class FLiToExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [FLiToLoader, FLiToEncodeImage, FLiToGenerate, FLiToSplatToPLY]
