"""Vector quantisation bottleneck (paper Eq. 1-2)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """Nearest-codebook quantisation with the VQ-VAE objective.

    ``z_q = e_k, k = argmin_j ||z_e - e_j||_2`` and
    ``L_vq = ||sg(z_e) - z_q||^2 + beta * ||z_e - sg(z_q)||^2`` with ``beta = 0.25``.

    As in the released implementation the quantised features are passed on without a
    straight-through estimator, so the decoder's gradient reaches the codebook but not
    the encoder output; the encoder is trained through the skip connections and the
    commitment term.
    """

    def __init__(self, num_embeddings=50, embedding_dim=768, beta=0.25):
        super().__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = beta
        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(-1 / self.K, 1 / self.K)

    def forward(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
        latents_shape = latents.shape
        flat_latents = latents.reshape(-1, self.D)  # (BHW, D)

        # squared L2 distance to every code: (BHW, K)
        dist = (
            torch.sum(flat_latents ** 2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight ** 2, dim=1)
            - 2 * torch.matmul(flat_latents, self.embedding.weight.t())
        )
        encoding_inds = torch.argmin(dist, dim=1, keepdim=True)  # nearest code

        encoding_one_hot = torch.zeros(encoding_inds.size(0), self.K, device=latents.device, dtype=latents.dtype)
        encoding_one_hot.scatter_(1, encoding_inds, 1)
        quantized_latents = torch.matmul(encoding_one_hot, self.embedding.weight).view(latents_shape)

        commitment_loss = F.mse_loss(quantized_latents.detach(), latents)
        vq_loss = F.mse_loss(quantized_latents, latents.detach())
        return {"z": quantized_latents, "z_loss": commitment_loss * self.beta + vq_loss}


__all__ = ["VectorQuantizer"]
