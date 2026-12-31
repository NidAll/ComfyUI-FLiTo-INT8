"""FLiTo for ComfyUI: one image to 3D Gaussians in one step, with INT8 ConvRot weights and INT8 attention."""


async def comfy_entrypoint():
    from .flito.nodes import FLiToExtension
    return FLiToExtension()
