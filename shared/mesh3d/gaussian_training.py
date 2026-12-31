# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Visible-row Adam, adaptive Gaussian density and per-view colour fitting."""
import math
import torch
from torch.nn import functional as F
from .render import _quaternion_matrices
from .gaussians import backend_for


def photo_loss(image, target):
    # L1 and valid-window SSIM. Evaluate the five moments together.
    l1 = (image - target).abs().mean()
    z = torch.arange(-5, 6, device=image.device, dtype=torch.float32)
    kernel = torch.softmax(-z.square() / 4.5, 0)
    moments = torch.cat((image, target, image.square(), target.square(), image * target), -1)
    if (moments.shape[0] == 1 and moments.shape[-1] == 15 and min(moments.shape[1:3]) >= 11
            and moments.dtype == torch.float32 and moments.is_contiguous() and backend_for(image.device) == "triton"):
        from .gaussian_triton import FilterMoments
        filtered = FilterMoments.apply(moments, kernel).permute(0, 3, 1, 2)
    else:
        filt = kernel.view(1, 1, 1, 11).expand(15, 1, 1, 11)
        moments = F.conv2d(moments.permute(0, 3, 1, 2), filt, groups=15)
        filtered = F.conv2d(moments, filt.transpose(2, 3), groups=15)
    x, y, xx, yy, xy = filtered.chunk(5, dim=1)
    product, sums = 2*x*y, x.square() + y.square()
    score = ((product + .0001) * (2*xy - product + .0009)) / ((sums + .0001) * (xx + yy - sums + .0009))
    return l1 * .8 + (1 - score.mean()) * .2


class ColorGrid:
    def __init__(self, count, device):
        eye = torch.eye(3, 4, device=device).reshape(1, 12, 1, 1, 1)
        self.grid = torch.nn.Parameter(eye.expand(count, 12, 8, 16, 16).clone().contiguous())
        self.optimizer = torch.optim.Adam([self.grid], lr=1e-7, fused=device.type=="cuda")
        self.coords = {}
        self.luma = eye.new_tensor([.299, .587, .114])

    def correct(self, image, index):
        h, w = image.shape[1:3]
        if (h,w) not in self.coords:
            y, x = torch.meshgrid(*(torch.linspace(-1, 1, n, device=image.device) for n in (h,w)), indexing="ij")
            self.coords[h,w] = torch.stack((x,y), -1)[None]
        query = torch.cat((self.coords[h,w], (image @ self.luma * 2 - 1)[..., None]), -1)
        # Interleave the 16 horizontal grid cells so neighbouring CUDA lanes
        # accumulate gradients into different cells. Keep every sample and
        # restore pixel order before applying the colour transform.
        cells = self.grid.shape[-1]
        interleave = image.is_cuda and w >= cells * 16 and w % cells == 0
        if interleave:
            query = query.view(1,h,cells,w//cells,3).transpose(2,3).reshape_as(query)
        matrix = F.grid_sample(self.grid[index:index+1], query[:,None], padding_mode="border", align_corners=True)
        if interleave:
            matrix = matrix.view(1,12,1,h,w//cells,cells).transpose(-1,-2).reshape_as(matrix)
        matrix = matrix[:, :, 0].permute(0,2,3,1).reshape(1,h,w,3,4)
        return (matrix[..., :3] * image[..., None, :]).sum(-1) + matrix[..., 3]

    def regularization(self):
        return 10 * sum(self.grid.diff(dim=d).square().mean() for d in (2,3,4))

    def step(self, step, steps):
        self.optimizer.param_groups[0]["lr"] = 1e-5 * min(1., .01 + .99 * step/1000) * .01 ** (max(0, step-1000)/steps)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)


class SplatFit:
    def __init__(self, splats, normals, scene_scale, steps, position_lr, generator, relative=True):
        self.scale, self.steps, self.relative = scene_scale, steps, relative
        self.rates = {"scales":.005, "quats":.001, "sh0":.0025, "opacities":.05, "means":position_lr}
        self.moments = {k: (torch.zeros_like(splats[k]), torch.zeros_like(splats[k])) for k in self.rates}
        self.birth = splats["means"].detach().clone()
        self.normals = torch.where(normals.norm(dim=1, keepdim=True) > .5, F.normalize(normals, dim=1), 0.)
        self.stats = normals.new_zeros((len(normals), 2))
        self.generator = generator
        self.backend = backend_for(normals.device)
        self.interval = max(1, int(int(100 * (30000/steps)) * (steps/30000)))

    @torch.no_grad()
    def step(self, splats, out, step):
        ids = out.ids
        if self.steps > 500:
            self.stats[ids,0] += out.projected.grad[:, :2].norm(dim=1) * (.5 * out.colors.shape[1])
            self.stats[ids,1] += 1
        for key, rate in self.rates.items():
            weights = splats[key]
            m, v = self.moments[key]
            relative = key == "means" and self.relative
            if key == "means":
                rate *= .01 ** (step/self.steps)
            if self.backend == "triton":
                from .gaussian_triton import visible_adam_
                visible_adam_(weights, m, v, ids, rate, splats["scales"] if relative else None)
            else:
                g = weights.grad[ids]
                a, b = .9*m[ids] + .1*g, .999*v[ids] + .001*g.square()
                m[ids], v[ids] = a, b
                delta = rate * a / (b.sqrt()+1e-15)
                if relative:
                    delta *= splats["scales"][ids].amax(-1,keepdim=True).exp()
                weights[ids] -= delta
            weights.grad = None
        if step > 500 and step % self.interval == 0:
            self.refine(splats)

    def refine(self, splats):
        # Split large high-gradient ellipsoids on their local axes, clone small
        # ones, and carry the surface anchors through both operations.
        grow = self.stats[:,0] > .0002 * self.stats[:,1].clamp_min(1)
        keep = splats["opacities"].sigmoid() >= .005
        big = splats["scales"].amax(-1).exp() > .01 * self.scale
        split = (keep & grow & big).nonzero().flatten()
        clone = (keep & grow & ~big).nonzero().flatten()
        old = (keep & ~(grow & big)).nonzero().flatten()
        index = torch.cat((old,clone,split,split))
        for key, param in list(splats.items()):
            splats[key] = torch.nn.Parameter(param[index])
            if key in self.moments:
                self.moments[key] = tuple(F.pad(x[old], (0,0)*(x.ndim-1)+(0,len(index)-len(old))) for x in self.moments[key])
        self.birth, self.normals = self.birth[index], self.normals[index]
        self.stats = self.stats.new_zeros((len(index),2))
        if len(split):
            children = slice(-2*len(split),None)
            scale = splats["scales"][children]
            offsets = torch.randn(scale.shape, device=scale.device, generator=self.generator) * scale.exp()
            axes = _quaternion_matrices(splats["quats"][children])
            splats["means"][children] += (axes @ offsets.unsqueeze(-1)).squeeze(-1)
            scale.sub_(math.log(1.6))
