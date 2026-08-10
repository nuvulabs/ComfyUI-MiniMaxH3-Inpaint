"""MiniMax H3 inpaint/insertion latent.

H3's sampler consumes an AV NestedTensor latent (video [B,24,T,H/16,W/16] + audio
[B,32,2,Taudio]) and the stock MiniMaxH3ReferenceToVideo node only ever emits an
EMPTY canvas, so there is no way to seed a plate for inpainting. This node encodes
a plate video into H3's video latent, packs it with an empty audio stream into the
NestedTensor, and attaches a latent-space noise mask so the sampler regenerates
ONLY the masked region (inserting the ref subject) while preserving the plate
elsewhere. ComfyUI's sampler already supports masked inpainting on nested latents.
"""
import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import ComfyExtension, io

FPS = 24
AUDIO_LATENT_FPS = 40


def _align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def _video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def _temporal_shape(length):
    frame_count = _align_frame_count(max(5, length))
    duration = frame_count / FPS
    return frame_count, _video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def _resize(image, width, height, crop="disabled"):
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


class MiniMaxH3InpaintLatent(io.ComfyNode):
    """Plate + mask -> H3 AV latent with a noise mask for insertion/inpainting."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3InpaintLatent",
            display_name="MiniMax H3 Inpaint Latent (plate + mask)",
            category="model/latent/minimax",
            description="Encode a plate into H3's AV latent and attach a mask so the sampler inpaints only the masked region (insert the ref subject). Wire the LATENT into SamplerCustomAdvanced's latent_image, and keep MiniMaxH3ReferenceToVideo for the conditioning.",
            inputs=[
                io.Vae.Input("vae", tooltip="H3 video VAE (minimax_h3_video_vae)"),
                io.Image.Input("plate", tooltip="Plate/background video frames"),
                io.Mask.Input("mask", tooltip="White = region to regenerate/insert; black = keep the plate"),
                io.Int.Input("width", default=1024, min=32, max=8192, step=32),
                io.Int.Input("height", default=1024, min=32, max=8192, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17,
                             tooltip="Frame count @24fps, snapped to the 17k+5 grid"),
                io.Boolean.Input("invert_mask", default=False,
                                 tooltip="Invert the mask if your white/black regions are swapped"),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, vae, plate, mask, width, height, length, invert_mask=False) -> io.NodeOutput:
        frame_count, latent_t, audio_t = _temporal_shape(length)

        # --- plate video -> H3 video latent ---
        frames = _resize(plate, width, height, "disabled")  # [F,H,W,3]
        if frames.shape[0] > frame_count:
            frames = frames[:frame_count]
        elif frames.shape[0] < frame_count:
            pad = frames[-1:].repeat(frame_count - frames.shape[0], 1, 1, 1)
            frames = torch.cat([frames, pad], dim=0)
        video = vae.encode(frames)                       # [B,24,latent_t,H/16,W/16]
        b = video.shape[0]
        dev = comfy.model_management.intermediate_device()
        audio = torch.zeros([b, 32, 2, audio_t], device=dev)
        samples = comfy.nested_tensor.NestedTensor((video.to(dev), audio))

        # --- mask -> video-latent noise mask [B,1,latent_t,H/16,W/16] ---
        m = mask
        if m.ndim == 2:
            m = m.unsqueeze(0)                            # [F,H,W]
        m = m.reshape(m.shape[0], 1, m.shape[-2], m.shape[-1]).float()
        if invert_mask:
            m = 1.0 - m
        lh, lw = video.shape[-2], video.shape[-1]
        m = comfy.utils.common_upscale(m, lw, lh, "nearest-exact", "disabled")  # [F,1,lh,lw]
        # temporal -> latent_t (sample evenly; broadcast a single frame)
        if m.shape[0] != latent_t:
            if m.shape[0] == 1:
                m = m.repeat(latent_t, 1, 1, 1)
            else:
                idx = [min(m.shape[0] - 1, round(i * (m.shape[0] - 1) / max(1, latent_t - 1)))
                       for i in range(latent_t)]
                m = m[idx]
        noise_mask = m.reshape(1, 1, latent_t, lh, lw).to(dev)

        return io.NodeOutput({"samples": samples, "noise_mask": noise_mask})


class MiniMaxH3InpaintExtension(ComfyExtension):
    async def get_node_list(self):
        return [MiniMaxH3InpaintLatent]


async def comfy_entrypoint() -> MiniMaxH3InpaintExtension:
    return MiniMaxH3InpaintExtension()
