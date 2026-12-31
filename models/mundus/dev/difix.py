# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Single-step DiFix and DiFix-Ref. The frozen VAE includes its decoder adapter
and the fixed CLIP embedding for "remove degradation". No diffusion pipeline is needed.
"""
import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
import torch.nn.functional as F
from mmgp import offload, runtime
from shared import attention_kit
from shared.kernels import vae_ops
from shared.utils.phase_progress import check_abort
from shared.utils.lora_mapping import convert_lora_keys

_yaw = ContextVar("mundus_yaw", default=True)


class Conv(nn.Conv2d):
    """Wrap the panorama horizontally. Vertical edges and perspective images use zeros."""
    def __init__(self, source, target, stride=1, asymmetric=False):
        super().__init__(source, target, 3, stride, 0 if asymmetric else 1)
        self.asymmetric = asymmetric

    def forward(self, x):
        if self.asymmetric:
            if _yaw.get():
                x = F.pad(x, (0,1,0,0), mode="circular")
                x = F.pad(x, (0,0,0,1))
            else:
                x = F.pad(x, (0,1,0,1))
        elif _yaw.get():
            # Only the two border columns differ from zero padding. Don't
            # allocate a second panorama just for the wrap.
            out = super().forward(x)
            left = F.conv2d(x[..., -1:], self.weight[..., :1], stride=self.stride, padding=(1,0))
            out[..., :1].add_(left)
            if self.stride[1] == 1 or x.shape[-1] % 2:
                right = F.conv2d(x[..., :1], self.weight[..., -1:], stride=self.stride, padding=(1,0))
                out[..., -1:].add_(right)
            return out
        return super().forward(x)


class Residual(nn.Module):
    def __init__(self, source, target, timed):
        super().__init__()
        eps = 1e-5 if timed else 1e-6
        self.norm1 = nn.GroupNorm(32, source, eps=eps)
        self.conv1 = Conv(source, target)
        self.norm2 = nn.GroupNorm(32, target, eps=eps)
        self.conv2 = Conv(target, target)
        self.conv_shortcut = nn.Conv2d(source, target, 1) if source != target else None
        self.time_emb_proj = nn.Linear(1280, target) if timed else None

    def forward(self, x, time=None):
        check_abort()
        y = self.conv1(F.silu(self.norm1(x), inplace=True))
        if time is not None:
            y.add_(self.time_emb_proj(time)[:, :, None, None])
        y = F.silu(self.norm2(y), inplace=True)
        return self.conv2(y).add_(x if self.conv_shortcut is None else self.conv_shortcut(x))


class Projections(nn.Module):
    def __init__(self, channels, context=None, bias=False):
        super().__init__()
        self.to_q = nn.Linear(channels, channels, bias=bias)
        self.to_k = nn.Linear(context or channels, channels, bias=bias)
        self.to_v = nn.Linear(context or channels, channels, bias=bias)
        self.to_out = nn.Sequential(nn.Linear(channels, channels))

    def forward(self, x, context=None):
        def identity(q, k, group):
            pass
        args = (self.to_q, self.to_k, self.to_v, x.shape[-1] // 64, 64, identity)
        if context is not None:
            return attention_kit.cross_qkv_attention([x], [context], *args, out_proj=self.to_out[0])
        return attention_kit.qkv_attention([x], *args, out_proj=self.to_out[0])


class VaeAttention(Projections):
    def __init__(self):
        super().__init__(512, bias=True)
        self.group_norm = nn.GroupNorm(32, 512, eps=1e-6)

    def forward(self, x):
        h = self.group_norm(x).flatten(2).transpose(1,2)
        q,k,v = (layer(h)[:, None] for layer in (self.to_q, self.to_k, self.to_v))
        attended = vae_ops.attention(q,k,v)
        return self.to_out(attended[:,0]).transpose(1,2).reshape_as(x).add_(x)


class GEGLU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Linear(channels, 8*channels)

    def forward(self, x):
        value, gate = self.proj(x).chunk(2,dim=-1)
        return value * F.gelu(gate)


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(channels) for _ in range(3))
        self.attn1 = Projections(channels)
        self.attn2 = Projections(channels, 1024)
        self.ff = nn.Module()
        self.ff.net = nn.Sequential(GEGLU(channels), nn.Identity(), nn.Linear(4*channels, channels))

    def forward(self, x, prompt):
        # The input and reference share the self-attention sequence.
        x = x + self.attn1(self.norm1(x).flatten(0,1)[None]).view_as(x)
        x = x + self.attn2(self.norm2(x), prompt)
        for part in x.split(4096, dim=1):
            part.add_(self.ff.net(self.norm3(part)))
        return x


class Transformer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels, eps=1e-6)
        self.proj_in = nn.Linear(channels, channels)
        self.transformer_blocks = nn.ModuleList([Block(channels)])
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x, prompt):
        h = self.proj_in(self.norm(x).flatten(2).transpose(1,2))
        h = self.transformer_blocks[0](h, prompt)
        return self.proj_out(h).transpose(1,2).reshape_as(x).add_(x)


class Sampler(nn.Module):
    def __init__(self, channels, down, timed):
        super().__init__()
        self.conv = Conv(channels, channels, stride=2 if down else 1, asymmetric=down and not timed)


class Level(nn.Module):
    def __init__(self, inputs, channels, timed, attention=False, down=None, resize=False):
        super().__init__()
        self.resnets = nn.ModuleList(Residual(n, channels, timed) for n in inputs)
        if attention:
            count = 1 if down is None else len(inputs)
            self.attentions = nn.ModuleList(Transformer(channels) if timed else VaeAttention() for _ in range(count))
        if resize:
            setattr(self, "downsamplers" if down else "upsamplers", nn.ModuleList([Sampler(channels, down, timed)]))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = Conv(4,320)
        self.time_embedding = nn.Module()
        self.time_embedding.linear_1 = nn.Linear(320,1280)
        self.time_embedding.linear_2 = nn.Linear(1280,1280)
        self.down_blocks, self.up_blocks = nn.ModuleList(), nn.ModuleList()
        c = 320
        skips = [c]
        for i, n in enumerate((320,640,1280,1280)):
            self.down_blocks.append(Level([c,n], n, True, i<3, True, i<3))
            skips += [n] * (3 if i<3 else 2)
            c = n
        self.mid_block = Level([1280,1280],1280,True,True)
        for i,n in enumerate((1280,1280,640,320)):
            self.up_blocks.append(Level([c+skips.pop(), n+skips.pop(), n+skips.pop()], n, True, i>0, False, i<3))
            c = n
        self.conv_norm_out = nn.GroupNorm(32,c,eps=1e-5)
        self.conv_out = Conv(c,4)

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def forward(self, x, prompt, timestep):
        theta = torch.arange(160, device=x.device, dtype=torch.float32).mul_(-math.log(10000.) / 160).exp_() * timestep
        time = torch.cat((theta.cos(),theta.sin()))[None].to(x.dtype)
        time = self.time_embedding.linear_2(F.silu(self.time_embedding.linear_1(time)))
        # Every residual block projects the same activated timestep embedding.
        time = F.silu(time)
        x = self.conv_in(x)
        skips = [x]
        for level in self.down_blocks:
            for j, layer in enumerate(level.resnets):
                x = layer(x, time)
                if hasattr(level,"attentions"):
                    x = level.attentions[j](x,prompt)
                skips.append(x)
            if hasattr(level,"downsamplers"):
                x = level.downsamplers[0].conv(x)
                skips.append(x)
        mid = self.mid_block
        x = mid.resnets[1](mid.attentions[0](mid.resnets[0](x,time),prompt),time)
        for level in self.up_blocks:
            for j, layer in enumerate(level.resnets):
                x = layer(torch.cat((x,skips.pop()),dim=1), time)
                if hasattr(level,"attentions"):
                    x = level.attentions[j](x,prompt)
            if hasattr(level,"upsamplers"):
                x = level.upsamplers[0].conv(F.interpolate(x, size=skips[-1].shape[-2:], mode="nearest"))
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("conditioning",torch.empty(1,77,1024))
        enc, dec = nn.Module(), nn.Module()
        self.encoder, self.decoder = enc, dec
        enc.conv_in, dec.conv_in = Conv(3,128), Conv(4,512)
        enc.down_blocks, dec.up_blocks = nn.ModuleList(), nn.ModuleList()
        c = 128
        for i,n in enumerate((128,256,512,512)):
            enc.down_blocks.append(Level([c,n],n,False,down=True,resize=i<3))
            c = n
        for i,(n,skip) in enumerate(zip((512,512,256,128),(512,256,128,128))):
            setattr(dec, f"skip_conv_{i+1}", nn.Conv2d(skip,c,1,bias=False))
            dec.up_blocks.append(Level([c,n,n],n,False,down=False,resize=i<3))
            c = n
        for part, channels, target in ((enc,512,8),(dec,128,3)):
            part.mid_block = Level([512,512],512,False,True)
            part.conv_norm_out = nn.GroupNorm(32,channels,eps=1e-6)
            part.conv_out = Conv(channels,target)
        self.quant_conv = nn.Conv2d(8,8,1)
        self.post_quant_conv = nn.Conv2d(4,4,1)

    @staticmethod
    def _middle(part,x):
        mid = part.mid_block
        return mid.resnets[1](mid.attentions[0](mid.resnets[0](x)))

    def forward(self, x, skips=None, *, save_skips=True):
        enc,dec = self.encoder, self.decoder
        if skips is None:
            skips = []
            x = enc.conv_in(x)
            for level in enc.down_blocks:
                if save_skips:
                    skips.append(x)
                for layer in level.resnets:
                    x = layer(x)
                if hasattr(level,"downsamplers"):
                    x = level.downsamplers[0].conv(x)
            x = self._middle(enc,x)
            stats = self.quant_conv(enc.conv_out(F.silu(enc.conv_norm_out(x))))
            return stats, skips, self.conditioning
        x = self._middle(dec,dec.conv_in(self.post_quant_conv(x)))
        for i,level in enumerate(dec.up_blocks):
            x.add_(getattr(dec, f"skip_conv_{i+1}")(skips.pop()))
            for layer in level.resnets:
                x = layer(x)
            if hasattr(level,"upsamplers"):
                x = level.upsamplers[0].conv(F.interpolate(x, scale_factor=2., mode="nearest"))
        return dec.conv_out(F.silu(dec.conv_norm_out(x)))


def load(module, filename):
    with torch.device("meta"):
        model = module().bfloat16()
    offload.load_model_data(model, filename, default_dtype=None)
    model._convertWeightsFloatTo = None
    return model.eval().requires_grad_(False)


class DifixRefiner:
    def __init__(self, unet, vae, timestep=199):
        self.unet, self.vae, self.timestep = unet, vae, timestep
        beta = torch.linspace(.00085**.5, .012**.5, 1000, device="cpu").square()
        alpha = (1-beta).cumprod(0)[timestep].item()
        self.signal, self.noise = math.sqrt(alpha), math.sqrt(1-alpha)

    @contextmanager
    def perspective(self):
        token = _yaw.set(False)
        try:
            yield
        finally:
            _yaw.reset(token)

    def refine_view(self, image, seed):
        return self.refine_batch(image,None,image.shape[-1],image.shape[-2],[seed])[0]

    def encode_reference(self, refs):
        # Only the generated view is decoded. The reference supplies latents
        # to joint attention and needs no full-resolution skip activations.
        check_abort()
        return self.vae(refs.bfloat16()*2-1, save_skips=False)[0]

    def refine_batch(self, images, refs, width, height, seeds, *, reference_stats=None):
        check_abort()
        if images.shape[-2:] != (height, width):
            images = F.interpolate(images, (height, width), mode="bilinear", align_corners=False)
        if refs is not None and refs.shape[-2:] != (height, width):
            refs = F.interpolate(refs, (height, width), mode="bilinear", align_corners=False)
        if len(images) != 1 or len(seeds) != 1 or (refs is not None and refs.shape != images.shape):
            raise ValueError("Expected one DiFix input with a matching seed and optional reference")
        stats, skips, prompt = self.vae(images.bfloat16()*2-1)
        if refs is not None:
            reference_stats = self.encode_reference(refs)
        if reference_stats is not None:
            stats = torch.cat((stats, reference_stats))
        mean, logvar = stats.chunk(2,dim=1)
        generator = torch.Generator(device="cpu").manual_seed(seeds[0])
        noise = torch.randn(mean.shape, device="cpu", dtype=mean.dtype, generator=generator).to(mean.device)
        latents = (mean + (.5*logvar.clamp(-30,20)).exp()*noise) * .18215
        check_abort()
        prediction = self.unet(latents, prompt.expand(len(latents),-1,-1),self.timestep)
        denoised = (latents[:1] - self.noise * prediction[:1]) / self.signal
        check_abort()
        # A panorama needs a much larger decoder workspace than a sweep view.
        # Let MMGP release the U-Net before upsampling on a constrained card.
        if _yaw.get() and images.is_cuda and runtime.free_vram() < width * height * 2304:
            runtime.unload(self.unet, collect=False)
        output = self.vae(denoised / .18215, skips)
        return (output.float()*.5+.5).clamp_(0,1)
