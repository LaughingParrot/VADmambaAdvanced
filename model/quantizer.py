"""Vector quantisation bottleneck (paper Eq. 1-2) and its extension options.

Baseline (defaults, identical to the released code): nearest-codebook quantisation with
``L_vq = ||sg(z_e) - z_q||^2 + beta ||z_e - sg(z_q)||^2``; the quantised features are passed
on *without* a straight-through estimator.

Extension options (TCG-Mamba, C4 / C13):
  * ``straight_through`` -- ``z = z_e + sg(z_q - z_e)``: the decoder's gradient reaches the
    encoder output, so the prediction loss trains which code is chosen.
  * dead-code reset -- codes unused since the last reset are re-initialised to random recent
    encoder outputs (:meth:`reset_dead_codes`), preventing codebook collapse.
  * ``regions`` -- an ``R x R`` grid of codebooks over the *full frame*: a token may only use the
    codebook of the region it lies in, so an object normal elsewhere cannot borrow a code
    that is valid only in another part of the scene.

Every call also returns the code indices, the distance of every token to its code (the
implicit anomaly score, extension E2) and the codebook perplexity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings=50, embedding_dim=768, beta=0.25, straight_through=False, regions=1,
                 track_usage=False, reservoir=4096):
        super().__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = beta
        self.straight_through = straight_through
        self.regions = int(regions)
        self.track_usage = track_usage  # off for the baseline: sampling the reservoir would consume RNG
        n_codes = self.K * self.regions ** 2
        self.embedding = nn.Embedding(n_codes, self.D)
        self.embedding.weight.data.uniform_(-1 / self.K, 1 / self.K)
        self.register_buffer("usage", torch.zeros(n_codes), persistent=False)
        self.register_buffer("recent", torch.zeros(0, self.D), persistent=False)
        self.reservoir = reservoir

    # ---------------------------------------------------------------- helpers
    def _region_mask(self, region_ids: torch.Tensor | None, n_tokens: int, device) -> torch.Tensor | None:
        """Boolean ``(N, R^2 K)`` mask of the codes each token may use (``None`` = all)."""
        if self.regions == 1:
            return None
        if region_ids is None:
            raise ValueError("Region codebooks need the region index of every token")
        code_region = torch.arange(self.regions ** 2, device=device).repeat_interleave(self.K)
        return region_ids.reshape(-1, 1) == code_region.reshape(1, -1)

    def forward(self, latents: torch.Tensor, region_ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        latents_shape = latents.shape
        flat = latents.reshape(-1, self.D)  # (N, D)
        weight = self.embedding.weight
        dist = (flat.pow(2).sum(1, keepdim=True) + weight.pow(2).sum(1) - 2 * flat @ weight.t())  # (N, codes)
        mask = self._region_mask(region_ids, flat.shape[0], flat.device)
        if mask is not None:
            dist = dist.masked_fill(~mask, float("inf"))
        idx = torch.argmin(dist, dim=1)
        one_hot = F.one_hot(idx, weight.shape[0]).to(latents.dtype)
        quantized = (one_hot @ weight).view(latents_shape)

        commitment_loss = F.mse_loss(quantized.detach(), latents)
        codebook_loss = F.mse_loss(quantized, latents.detach())
        z = latents + (quantized - latents).detach() if self.straight_through else quantized

        with torch.no_grad():
            token_dist = (flat.detach() - quantized.detach().reshape(-1, self.D)).pow(2).sum(1).sqrt()
            probs = one_hot.float().mean(0)
            perplexity = torch.exp(-(probs * torch.log(probs + 1e-10)).sum())
            if self.training and self.track_usage:
                self.usage += one_hot.float().sum(0)
                keep = flat.detach()[torch.randperm(flat.shape[0], device=flat.device)[:256]].float()
                self.recent = torch.cat([keep, self.recent])[: self.reservoir]
        return {
            "z": z,
            "z_loss": commitment_loss * self.beta + codebook_loss,
            "indices": idx.view(latents_shape[:-1]),
            "distance": token_dist.view(latents_shape[:-1]),
            "perplexity": perplexity,
        }

    @torch.no_grad()
    def reset_dead_codes(self) -> int:
        """Re-initialise codes unused since the last call to random recent encoder outputs; return how many."""
        dead = torch.nonzero(self.usage == 0).flatten()
        if dead.numel() and self.recent.shape[0]:
            pick = torch.randint(0, self.recent.shape[0], (dead.numel(),), device=self.recent.device)
            self.embedding.weight.data[dead] = self.recent[pick].to(self.embedding.weight.dtype)
        n = int(dead.numel()) if self.recent.shape[0] else 0
        self.usage.zero_()
        return n


__all__ = ["VectorQuantizer"]
