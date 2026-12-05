"""Compact reliability-aware residual fusion for speech emotion recognition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .features import FAMILY_SPECS


class AttentiveStatisticsPool(nn.Module):
    """Learned temporal pooling retaining both mean and variability."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        hidden = max(32, input_dim // 4)
        self.score = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def forward(self, frames: Tensor, mask: Tensor | None = None) -> Tensor:
        logits = self.score(frames).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), torch.finfo(logits.dtype).min)
        weight = logits.softmax(dim=1).unsqueeze(-1)
        mean = torch.sum(weight * frames, dim=1)
        variance = torch.sum(weight * (frames - mean.unsqueeze(1)).square(), dim=1)
        return torch.cat((mean, variance.clamp_min(1e-6).sqrt()), dim=-1)


class ConformerLiteBlock(nn.Module):
    """Small pre-norm Conformer block for short cached speech sequences."""

    def __init__(self, model_dim: int, num_heads: int, dropout: float, kernel_size: int = 15) -> None:
        super().__init__()
        feedforward_dim = 4 * model_dim
        self.ffn1_norm = nn.LayerNorm(model_dim)
        self.ffn1 = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(feedforward_dim, model_dim), nn.Dropout(dropout),
        )
        self.attention_norm = nn.LayerNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            model_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.conv_norm = nn.LayerNorm(model_dim)
        self.pointwise_in = nn.Conv1d(model_dim, 2 * model_dim, 1)
        self.depthwise = nn.Conv1d(
            model_dim, model_dim, kernel_size, padding=kernel_size // 2,
            groups=model_dim,
        )
        self.batch_norm = nn.BatchNorm1d(model_dim)
        self.pointwise_out = nn.Conv1d(model_dim, model_dim, 1)
        self.conv_dropout = nn.Dropout(dropout)
        self.ffn2_norm = nn.LayerNorm(model_dim)
        self.ffn2 = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(feedforward_dim, model_dim), nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(model_dim)

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        normalized = self.attention_norm(x)
        attended, _ = self.attention(
            normalized, normalized, normalized, key_padding_mask=padding_mask,
            need_weights=False,
        )
        x = x + self.attention_dropout(attended)
        convolved = self.conv_norm(x).transpose(1, 2)
        convolved = F.glu(self.pointwise_in(convolved), dim=1)
        convolved = self.depthwise(convolved)
        convolved = F.silu(self.batch_norm(convolved))
        convolved = self.conv_dropout(self.pointwise_out(convolved)).transpose(1, 2)
        x = x + convolved
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        x = self.final_norm(x)
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return x


class ConformerLiteEncoder(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            ConformerLiteBlock(model_dim, num_heads, dropout) for _ in range(layers)
        )

    def forward(self, x: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, padding_mask)
        return x


class MultiScaleTemporalCNN(nn.Module):
    """Local acoustic-contour encoder with three temporal receptive fields."""

    def __init__(self, input_dim: int, model_dim: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, model_dim), nn.SiLU()
        )
        self.pre_norm = nn.LayerNorm(model_dim)
        self.branches = nn.ModuleList(
            nn.Conv1d(
                model_dim, model_dim, kernel_size=kernel,
                padding=(kernel // 2) * dilation, dilation=dilation,
                groups=model_dim,
            )
            for kernel, dilation in ((3, 1), (5, 2), (5, 4))
        )
        self.mix = nn.Sequential(
            nn.Linear(3 * model_dim, 2 * model_dim), nn.GLU(dim=-1),
            nn.Dropout(dropout), nn.Linear(model_dim, model_dim), nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(model_dim)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        x = self.input(x)
        source = self.pre_norm(x).transpose(1, 2)
        multiscale = torch.cat(
            [F.silu(branch(source)).transpose(1, 2) for branch in self.branches], dim=-1
        )
        x = self.output_norm(x + self.mix(multiscale))
        if mask is not None:
            x = x.masked_fill(~mask.bool().unsqueeze(-1), 0.0)
        return x


@dataclass
class SafeDySEROutput:
    logits: Tensor
    coarse_logits: Tensor
    implied_coarse_probs: Tensor
    embedding: Tensor
    acoustic_embedding: Tensor
    dynamics_embedding: Tensor | None
    family_gates: dict[str, Tensor]
    residual_scale: Tensor
    mfcc_gate: Tensor | None = None
    family_compatibility: dict[str, Tensor] | None = None
    leave_one_out_logits: dict[str, Tensor] | None = None
    ssl_layer_weights: Tensor | None = None


class SafeDySER(nn.Module):
    """Small family-wise model supporting controlled fusion ablations.

    Modes are ``acoustic`` (SSL only), ``feature`` (mathematical features
    only), ``concat`` (ordinary late concatenation), ``gate`` (reliability
    gates without a protected residual), ``rezero`` (protected residuals
    without reliability), and ``safe`` (both mechanisms).
    """

    VALID_MODES = {"acoustic", "feature", "concat", "gate", "rezero", "safe"}

    def __init__(
        self,
        speech_dim: int,
        families: list[str] | tuple[str, ...],
        model_dim: int = 192,
        family_dim: int = 32,
        num_classes: int = 8,
        num_coarse: int = 4,
        fine_to_coarse: tuple[int, ...] = (0, 0, 1, 2, 3, 2, 3, 1),
        num_heads: int = 4,
        temporal_layers: int = 2,
        dropout: float = 0.2,
        mode: str = "safe",
        temporal_encoder: str = "transformer",
        mfcc_dim: int = 0,
        acoustic_encoder: str = "conformer",
        routing: str = "standard",
        ssl_layer_count: int = 1,
        reliability_aggregation: str = "monotonic",
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(self.VALID_MODES)}")
        unknown = set(families) - set(FAMILY_SPECS)
        if unknown:
            raise ValueError(f"Unknown feature families: {sorted(unknown)}")
        if mode != "acoustic" and not families:
            raise ValueError(f"Mode {mode!r} requires at least one feature family")
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if len(fine_to_coarse) != num_classes:
            raise ValueError("fine_to_coarse must contain one item per class")
        if temporal_encoder not in {"transformer", "conformer"}:
            raise ValueError("temporal_encoder must be 'transformer' or 'conformer'")
        if acoustic_encoder not in {"conformer", "cnn"}:
            raise ValueError("acoustic_encoder must be 'conformer' or 'cnn'")
        if routing not in {"standard", "rpmu"}:
            raise ValueError("routing must be 'standard' or 'rpmu'")
        if reliability_aggregation not in {"fixed", "monotonic"}:
            raise ValueError("reliability_aggregation must be 'fixed' or 'monotonic'")

        self.mode = mode
        self.families = tuple(families)
        self.routing = routing
        self.reliability_aggregation = reliability_aggregation
        self.ssl_layer_count = ssl_layer_count
        self.ssl_layer_logits = (
            nn.Parameter(torch.zeros(ssl_layer_count)) if ssl_layer_count > 1 else None
        )
        assignment = torch.zeros(num_classes, num_coarse)
        assignment[torch.arange(num_classes), torch.tensor(fine_to_coarse)] = 1.0
        self.register_buffer("fine_to_coarse_matrix", assignment)

        # Frozen WavLM frames still require temporal contextualization. Direct
        # utterance pooling was fast but discarded emotion trajectories and
        # caused the first SAFE experiment to underfit badly.
        self.speech_projection = nn.Sequential(
            nn.LayerNorm(speech_dim),
            nn.Linear(speech_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if temporal_encoder == "conformer":
            self.temporal_encoder = ConformerLiteEncoder(
                model_dim, num_heads, temporal_layers, dropout
            )
        else:
            temporal_layer = nn.TransformerEncoderLayer(
                d_model=model_dim,
                nhead=num_heads,
                dim_feedforward=4 * model_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=temporal_layers)
        self.pool = AttentiveStatisticsPool(model_dim)
        self.acoustic_encoder = nn.Sequential(
            nn.LayerNorm(2 * model_dim), nn.Linear(2 * model_dim, model_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.mfcc_dim = mfcc_dim
        if mfcc_dim:
            mfcc_model_dim = max(64, model_dim // 2)
            mfcc_heads = 4 if mfcc_model_dim % 4 == 0 else 2
            if acoustic_encoder == "cnn":
                self.mfcc_projection = nn.Identity()
                self.mfcc_encoder = MultiScaleTemporalCNN(
                    mfcc_dim, mfcc_model_dim, dropout
                )
            else:
                self.mfcc_projection = nn.Sequential(
                    nn.LayerNorm(mfcc_dim), nn.Linear(mfcc_dim, mfcc_model_dim), nn.SiLU(),
                    nn.Dropout(dropout),
                )
                self.mfcc_encoder = ConformerLiteEncoder(
                    mfcc_model_dim, mfcc_heads, 1, dropout
                )
            self.mfcc_pool = AttentiveStatisticsPool(mfcc_model_dim)
            self.mfcc_projector = nn.Sequential(
                nn.LayerNorm(2 * mfcc_model_dim), nn.Linear(2 * mfcc_model_dim, model_dim),
                nn.SiLU(), nn.Dropout(dropout),
            )
            # The route is sample-dependent but bounded. A zero-initialized
            # residual coefficient preserves the WavLM starting point.
            self.mfcc_router = nn.Sequential(
                nn.LayerNorm(2 * model_dim), nn.Linear(2 * model_dim, model_dim // 4),
                nn.SiLU(), nn.Linear(model_dim // 4, 1), nn.Sigmoid(),
            )
            self.mfcc_alpha = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("mfcc_alpha", None)
        self.family_encoders = nn.ModuleDict()
        self.reliability_gates = nn.ModuleDict()
        self.family_projectors = nn.ModuleDict()
        self.reliability_weight_logits = nn.ParameterDict()
        for name in self.families:
            spec = FAMILY_SPECS[name]
            self.family_encoders[name] = nn.Sequential(
                nn.LayerNorm(spec.feature_dim),
                nn.Linear(spec.feature_dim, family_dim, bias=False),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.reliability_gates[name] = nn.Sequential(
                nn.Linear(spec.reliability_dim, family_dim // 2),
                nn.GELU(),
                nn.Linear(family_dim // 2, 1),
                nn.Sigmoid(),
            )
            self.family_projectors[name] = nn.Sequential(
                nn.LayerNorm(family_dim),
                nn.Linear(family_dim, model_dim, bias=False),
            )
            self.reliability_weight_logits[name] = nn.Parameter(
                torch.zeros(spec.reliability_dim)
            )

        if routing == "rpmu" and self.families:
            self.family_cross_attention = nn.ModuleDict({
                name: nn.MultiheadAttention(
                    model_dim, num_heads, dropout=dropout, batch_first=True
                )
                for name in self.families
            })
            self.family_cross_norm = nn.ModuleDict({
                name: nn.LayerNorm(model_dim) for name in self.families
            })
            self.utility_routers = nn.ModuleDict({
                name: nn.Sequential(
                    nn.LayerNorm(2 * model_dim + FAMILY_SPECS[name].reliability_dim),
                    nn.Linear(2 * model_dim + FAMILY_SPECS[name].reliability_dim, model_dim // 2),
                    nn.SiLU(), nn.Dropout(dropout), nn.Linear(model_dim // 2, 1),
                    nn.Sigmoid(),
                )
                for name in self.families
            })

        dynamics_width = max(1, len(self.families) * family_dim)
        self.dynamics_encoder = nn.Sequential(
            nn.LayerNorm(dynamics_width),
            nn.Linear(dynamics_width, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.concat_projection = nn.Sequential(
            nn.LayerNorm(2 * model_dim), nn.Linear(2 * model_dim, model_dim), nn.GELU()
        )
        # One exact-zero ReZero coefficient per family permits independent
        # acceptance or rejection. Epoch-zero SAFE output is still exactly
        # the acoustic model, regardless of unreliable feature estimates.
        self.residual_alpha = nn.Parameter(torch.zeros(len(self.families)))
        self.fusion_norm = nn.LayerNorm(model_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim // 2, num_classes),
        )
        self.coarse_classifier = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, num_coarse)
        )

    def _encode_families(
        self, features: dict[str, Tensor], reliability: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
        tokens, gates, projected = [], {}, {}
        for name in self.families:
            token = self.family_encoders[name](features[name])
            gate = self.reliability_gates[name](reliability[name])
            gates[name] = gate
            projected[name] = self.family_projectors[name](token)
            tokens.append(token if self.mode in {"feature", "concat", "rezero"} else token * gate)
        return self.dynamics_encoder(torch.cat(tokens, dim=-1)), gates, projected

    def _classifier_without_dropout(self, embedding: Tensor) -> Tensor:
        """Use shared classifier weights without stochastic dropout for utility targets."""
        value = embedding
        for layer in self.classifier:
            if not isinstance(layer, nn.Dropout):
                value = layer(value)
        return value

    def _monotonic_reliability(self, name: str, evidence: Tensor) -> Tensor:
        """Positive weighted geometric mean of physical reliability evidence."""
        expected = FAMILY_SPECS[name].reliability_dim
        if evidence.shape[-1] != expected:
            return evidence.clamp(0.0, 1.0)
        if self.reliability_aggregation == "fixed":
            return evidence.clamp(0.0, 1.0).prod(dim=-1, keepdim=True).pow(1.0 / expected)
        weights = self.reliability_weight_logits[name].softmax(dim=0)
        log_quality = torch.log(evidence.clamp(1e-4, 1.0))
        return torch.exp(torch.sum(log_quality * weights, dim=-1, keepdim=True))

    def forward(
        self,
        speech_frames: Tensor,
        features: dict[str, Tensor],
        reliability: dict[str, Tensor],
        frame_mask: Tensor | None = None,
        mfcc_frames: Tensor | None = None,
        mfcc_mask: Tensor | None = None,
        reliability_prior: dict[str, Tensor] | None = None,
    ) -> SafeDySEROutput:
        ssl_layer_weights = None
        if speech_frames.ndim == 4:
            if self.ssl_layer_logits is None:
                raise ValueError("Layer-resolved SSL input requires ssl_layer_count > 1")
            if speech_frames.shape[1] != self.ssl_layer_count:
                raise ValueError(
                    f"Expected {self.ssl_layer_count} SSL layers, got {speech_frames.shape[1]}"
                )
            ssl_layer_weights = self.ssl_layer_logits.softmax(dim=0)
            speech_frames = torch.einsum("bltd,l->btd", speech_frames, ssl_layer_weights)
        speech = self.speech_projection(speech_frames)
        padding_mask = None if frame_mask is None else ~frame_mask.bool()
        if isinstance(self.temporal_encoder, nn.TransformerEncoder):
            speech = self.temporal_encoder(speech, src_key_padding_mask=padding_mask)
        else:
            speech = self.temporal_encoder(speech, padding_mask)
        acoustic = self.acoustic_encoder(self.pool(speech, frame_mask))
        mfcc_gate = None
        if self.mfcc_dim:
            if mfcc_frames is None or mfcc_mask is None:
                raise ValueError("mfcc_frames and mfcc_mask are required when mfcc_dim > 0")
            mfcc_padding = ~mfcc_mask.bool()
            if isinstance(self.mfcc_encoder, MultiScaleTemporalCNN):
                mfcc = self.mfcc_encoder(mfcc_frames, mfcc_mask)
            else:
                mfcc = self.mfcc_projection(mfcc_frames)
                mfcc = self.mfcc_encoder(mfcc, mfcc_padding)
            mfcc = self.mfcc_projector(self.mfcc_pool(mfcc, mfcc_mask))
            mfcc_gate = self.mfcc_router(torch.cat((acoustic, mfcc), dim=-1))
            acoustic = acoustic + torch.tanh(self.mfcc_alpha) * mfcc_gate * mfcc
        dynamics = None
        family_gates: dict[str, Tensor] = {}
        family_compatibility: dict[str, Tensor] = {}
        leave_one_out_logits: dict[str, Tensor] = {}

        if self.mode == "acoustic":
            embedding = self.fusion_norm(acoustic)
        else:
            dynamics, family_gates, projected = self._encode_families(features, reliability)
            family_contributions: dict[str, Tensor] = {}
            if self.routing == "rpmu":
                for name in self.families:
                    query = (
                        projected[name]
                        if projected[name].ndim == 3
                        else projected[name].unsqueeze(1)
                    )
                    attended, _ = self.family_cross_attention[name](
                        query=query, key=speech, value=speech,
                        key_padding_mask=padding_mask, need_weights=False,
                    )
                    attended = self.family_cross_norm[name](query + attended)
                    projected[name] = (
                        attended if projected[name].ndim == 3 else attended.squeeze(1)
                    )
                    acoustic_context = (
                        acoustic.unsqueeze(1).expand(-1, projected[name].shape[1], -1)
                        if projected[name].ndim == 3 else acoustic
                    )
                    compatibility = self.utility_routers[name](torch.cat(
                        (acoustic_context, projected[name], reliability[name]), dim=-1
                    ))
                    prior = (
                        torch.ones_like(compatibility)
                        if reliability_prior is None
                        else self._monotonic_reliability(name, reliability_prior[name])
                    )
                    family_compatibility[name] = compatibility
                    family_gates[name] = prior.clamp(0.0, 1.0) * compatibility
                    family_contributions[name] = (
                        (family_gates[name] * projected[name]).mean(dim=1)
                        if projected[name].ndim == 3
                        else family_gates[name] * projected[name]
                    )
            else:
                for name in self.families:
                    family_contributions[name] = (
                        (family_gates[name] * projected[name]).mean(dim=1)
                        if projected[name].ndim == 3
                        else family_gates[name] * projected[name]
                    )
            dynamics_summary = dynamics.mean(dim=1) if dynamics.ndim == 3 else dynamics
            if self.mode == "feature":
                embedding = dynamics_summary
            elif self.mode == "concat":
                embedding = self.concat_projection(torch.cat((acoustic, dynamics_summary), dim=-1))
            else:
                protected = self.mode in {"rezero", "safe"}
                scale = torch.tanh(self.residual_alpha) if protected else acoustic.new_ones(len(self.families))
                residual = torch.zeros_like(acoustic)
                for index, name in enumerate(self.families):
                    if self.mode in {"gate", "safe"}:
                        contribution = family_contributions[name]
                    else:
                        contribution = (
                            projected[name].mean(dim=1)
                            if projected[name].ndim == 3 else projected[name]
                        )
                    residual = residual + scale[index] * contribution
                residual = residual / max(1.0, len(self.families) ** 0.5)
                embedding = self.fusion_norm(acoustic + residual)

        logits = self.classifier(embedding)
        if self.routing == "rpmu" and self.families and self.mode in {"gate", "rezero", "safe"}:
            # Leave out one complete global family, or one local segment at a
            # time for trajectory inputs. This supplies segment-level marginal
            # utility targets without using validation/test labels.
            divisor = max(1.0, len(self.families) ** 0.5)
            full_pre_norm = acoustic + residual
            for index, name in enumerate(self.families):
                if projected[name].ndim == 3:
                    quality = (
                        family_gates[name]
                        if self.mode in {"gate", "safe"}
                        else torch.ones_like(family_gates[name])
                    )
                    local_contribution = quality * projected[name] / projected[name].shape[1]
                    without = full_pre_norm.unsqueeze(1) - (
                        scale[index] * local_contribution / divisor
                    )
                else:
                    contribution = (
                        family_contributions[name]
                        if self.mode in {"gate", "safe"}
                        else projected[name]
                    )
                    without = full_pre_norm - scale[index] * contribution / divisor
                leave_one_out_logits[name] = self._classifier_without_dropout(
                    self.fusion_norm(without)
                )
            leave_one_out_logits["__full__"] = self._classifier_without_dropout(embedding)
        return SafeDySEROutput(
            logits=logits,
            coarse_logits=self.coarse_classifier(embedding),
            implied_coarse_probs=logits.softmax(dim=-1) @ self.fine_to_coarse_matrix,
            embedding=embedding,
            acoustic_embedding=acoustic,
            dynamics_embedding=dynamics,
            family_gates=family_gates,
            residual_scale=torch.tanh(self.residual_alpha),
            mfcc_gate=mfcc_gate,
            family_compatibility=family_compatibility,
            leave_one_out_logits=leave_one_out_logits,
            ssl_layer_weights=ssl_layer_weights,
        )

