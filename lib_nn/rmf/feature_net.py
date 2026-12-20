import torch
import torch.nn as nn
import torch.nn.functional as F

from lib_nn.common.feature_net import GaussianFourierProjection, get_activation


class MeanFlowFeatureEncoder(nn.Module):
    """Per-point MLP on [object latent, position + time embeddings, position], with two
    time embeddings (current t, target s) for the MeanFlow average velocity u(x, t, s).

    Args (non-obvious ones):
        enc_dim: width of the position embedding, which is added to each time embedding
        enc_dim_t: width of each time embedding; must equal enc_dim (None: enc_dim)
        dropout, dropout_prob: hidden layers with dropout, and its probability
        latent_dropout_prob: dropout probability on the object latent
    """

    def __init__(
        self,
        latent_size,
        dims,
        in_dim=3,
        enc_dim=256,
        enc_dim_t=None,
        out_dim=1,
        dropout=None,
        dropout_prob=0.0,
        latent_dropout_prob=0.2,
        norm_layers=(),
        latent_in=(),
        weight_norm=False,
        activation="silu",
        use_tanh=False,
    ):
        super().__init__()
        enc_dim_t = enc_dim if enc_dim_t is None else enc_dim_t
        assert enc_dim_t == enc_dim, (
            f"enc_dim_t ({enc_dim_t}) must equal enc_dim ({enc_dim}): the position "
            "embedding is added to each time embedding"
        )

        ## Time Embedings Encoder ##
        self.time_embed_t = nn.Sequential(
            GaussianFourierProjection(embed_dim=enc_dim_t),
            nn.Linear(enc_dim_t, enc_dim_t),
            nn.SiLU(),
        )
        # Second time embedding for MeanFlow average-velocity u(x, t, s):
        # the network must be conditioned on both the current time t and the
        # target time s.
        self.time_embed_s = nn.Sequential(
            GaussianFourierProjection(embed_dim=enc_dim_t),
            nn.Linear(enc_dim_t, enc_dim_t),
            nn.SiLU(),
        )
        self.x_embed = nn.Sequential(
            nn.Linear(in_dim, enc_dim),
            nn.SiLU(),
        )

        self.out_dim = out_dim
        self.latent_size = latent_size
        self.in_dim = in_dim
        dims = [latent_size + enc_dim * 2 + in_dim] + dims + [out_dim]

        self.num_layers = len(dims)
        self.norm_layers = norm_layers
        self.latent_in = latent_in
        self.weight_norm = weight_norm

        for layer in range(0, self.num_layers - 1):
            in_dim = dims[layer]
            if layer in self.latent_in:
                in_dim += dims[0]
            out_dim = dims[layer + 1]

            if weight_norm and layer in self.norm_layers:
                setattr(
                    self,
                    "lin" + str(layer),
                    nn.utils.parametrizations.weight_norm(nn.Linear(in_dim, out_dim)),
                )
            else:
                setattr(self, "lin" + str(layer), nn.Linear(in_dim, out_dim))

            if (
                (not weight_norm)
                and self.norm_layers is not None
                and layer in self.norm_layers
            ):
                setattr(self, "bn" + str(layer), nn.LayerNorm(out_dim))

        self.acti = get_activation(activation)()

        self.dropout_prob = dropout_prob
        self.latent_dropout_prob = latent_dropout_prob
        self.dropout = dropout
        self.use_tanh = use_tanh

    def forward(self, x_in, timesteps, latent_vecs, timesteps_s):
        """x_in [B, P, in_dim], timesteps (t) and timesteps_s (s) [B, P], latent_vecs
        [B, P, latent_size] -> [B, P, out_dim]."""
        ## Encode TimeStep
        # convention: t <= s <= r
        t_emb_t = self.time_embed_t(timesteps)
        t_emb_s = self.time_embed_s(timesteps_s)
        ts_emb = torch.cat([t_emb_t, t_emb_s], dim=-1)
        ## Encode Position
        x_emb = self.x_embed(x_in)

        xt_emb = x_emb.repeat(1, 1, 2) + ts_emb
        latent_vecs = F.dropout(
            latent_vecs, p=self.latent_dropout_prob, training=self.training
        )
        x0 = torch.cat([latent_vecs, xt_emb, x_in], dim=-1)
        x = x0.clone()

        for layer in range(0, self.num_layers - 1):
            lin = getattr(self, "lin" + str(layer))
            if layer in self.latent_in:
                x = torch.cat([x, x0], dim=-1)
            x = lin(x)
            if layer < self.num_layers - 2:
                if (
                    self.norm_layers is not None
                    and layer in self.norm_layers
                    and not self.weight_norm
                ):
                    bn = getattr(self, "bn" + str(layer))
                    x = bn(x)
                x = self.acti(x)
                if self.dropout is not None and layer in self.dropout:
                    x = F.dropout(x, p=self.dropout_prob, training=self.training)

        if self.use_tanh:
            x = torch.tanh(x)
        return x
