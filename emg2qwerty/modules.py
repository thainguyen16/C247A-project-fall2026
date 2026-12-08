# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)

# Conformer Implementation
class ConformerFeedForward(nn.Module):
    def __init__(self, d_model=256, ff_dim=1024, dropout=0.1):
        super().__init__()
        self.net= nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class ConformerSelfAttention(nn.Module):
    def __init__(self, d_model=256, num_heads=4, max_pos_emb=512, dropout=0.1):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be a positive multiple of num_heads")

        self.heads = num_heads
        self.dim_head = d_model // num_heads
        self.scale = self.dim_head ** -0.5

        self.norm = nn.LayerNorm(d_model)
        self.to_q = nn.Linear(d_model, d_model)
        self.to_k = nn.Linear(d_model, d_model)
        self.to_v = nn.Linear(d_model, d_model)
        self.to_out = nn.Linear(d_model, d_model)

        self.max_pos_emb = max_pos_emb
        self.rel_pos_emb = nn.Embedding(
            2 * self.max_pos_emb + 1,
            self.dim_head
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        T, N, D = x.size()
        x = self.norm(x)

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q = q.reshape(T, N, self.heads, self.dim_head)
        k = k.reshape(T, N, self.heads, self.dim_head)
        v = v.reshape(T, N, self.heads, self.dim_head)

        q = q.permute(1, 2, 0, 3)
        k = k.permute(1, 2, 0, 3)
        v = v.permute(1, 2, 0, 3)

        scores = q @ k.transpose(-2, -1)

        seq = torch.arange(T, device=x.device)
        dist = seq[:, None] - seq[None, :]
        dist = dist.clamp(-self.max_pos_emb, self.max_pos_emb)
        dist = dist + self.max_pos_emb
        rel_pos = self.rel_pos_emb(dist).to(q)

        pos_scores = torch.einsum(
            "nhid,ijd->nhij",
            q,
            rel_pos
        )

        scores = (scores + pos_scores) * self.scale

        if padding_mask is not None:
            scores = scores.masked_fill(
                padding_mask[:, None, None, :],
                float("-inf")
            )

        attn = scores.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        out = attn @ v

        out = out.permute(2, 0, 1, 3)
        out = out.reshape(T, N, D)
        out = self.out_dropout(self.to_out(out))

        if padding_mask is not None:
            out = out.masked_fill(
                padding_mask.T.unsqueeze(-1),
                0.0
            )

        return out

class ConformerConvolution(nn.Module):
    def __init__(self, d_model=256, kernel_size=31, dropout=0.1):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd")

        self.norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=d_model
        )
        self.conv_norm = nn.LayerNorm(d_model)
        self.activation = nn.SiLU()

        self.pointwise2 = nn.Conv1d(
            d_model, d_model, kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        x = self.norm(x)
        x = x.permute(1, 2, 0)
        x = self.pointwise1(x)
        x = self.glu(x)

        if padding_mask is not None:
            x = x.masked_fill(
                padding_mask.unsqueeze(1), 0.0
            )

        x = self.depthwise(x)

        x = x.transpose(1, 2)
        x = self.conv_norm(x)
        x = x.transpose(1, 2)

        x = self.activation(x)
        x = self.pointwise2(x)

        x = x.permute(2, 0, 1)
        x = self.dropout(x)

        if padding_mask is not None:
            x = x.masked_fill(
                padding_mask.T.unsqueeze(-1), 0.0
            )

        return x

class ConformerBlock(nn.Module):
    def __init__(self, d_model=256, num_heads=4, ff_dim=1024, kernel_size=31, dropout=0.1):
        super().__init__()
        self.ffn1 = ConformerFeedForward(
            d_model=d_model,
            ff_dim=ff_dim,
            dropout=dropout,
        )

        self.conv = ConformerConvolution(
            d_model=d_model,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        self.attn = ConformerSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.ffn2 = ConformerFeedForward(
            d_model=d_model,
            ff_dim=ff_dim,
            dropout=dropout,
        )

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, padding_mask=None):
        def zero_pad(x):
            if padding_mask is not None:
                x = x.masked_fill(
                    padding_mask.T.unsqueeze(-1), 0.0
                )
            return x

        x = zero_pad(x)
        x = zero_pad(x + 0.5 * self.ffn1(x))
        x = zero_pad(x + self.attn(x, padding_mask))
        x = zero_pad(x + self.conv(x, padding_mask))
        x = zero_pad(x + 0.5 * self.ffn2(x))

        x = zero_pad(self.final_norm(x))

        return x



class ConformerEncoder(nn.Module):
    def __init__(self, in_features=768, d_model=256, num_layers=3, num_heads=4, ff_dim=1024, kernel_size=31, dropout=0.1):
        super().__init__()
        self.in_features = in_features
        self.input_projection = nn.Linear(in_features, d_model)
        self.layers = nn.ModuleList([
            ConformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                ff_dim=ff_dim,
                kernel_size=kernel_size,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, lengths):
        T, N, _ = x.shape
        lengths = lengths.to(x.device)
        if lengths.shape != (N,) or ((lengths < 1) | (lengths > T)).any():
            raise ValueError("lengths must contain one valid frame count per sample")
        positions = torch.arange(T, device=x.device)

        padding_mask = (
                positions.unsqueeze(0) >= lengths.unsqueeze(1)
        )

        x = self.input_projection(x)

        x = x.masked_fill(
            padding_mask.T.unsqueeze(-1), 0.0
        )

        for block in self.layers:
            x = block(x, padding_mask)

        return x
