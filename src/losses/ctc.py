"""CTC loss implementation for ASR training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CTCLoss(nn.Module):
    """CTC Loss with optional label smoothing and focal loss.
    
    This implementation provides CTC loss with additional features:
    - Label smoothing for better generalization
    - Focal loss for handling class imbalance
    - Blank token weighting
    """
    
    def __init__(
        self,
        blank: int = 0,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
        focal_alpha: float = 1.0,
        focal_gamma: float = 2.0,
        blank_weight: float = 1.0,
    ) -> None:
        """Initialize CTC loss.
        
        Args:
            blank: Blank token index
            reduction: Reduction method ('mean', 'sum', 'none')
            label_smoothing: Label smoothing factor
            focal_alpha: Focal loss alpha parameter
            focal_gamma: Focal loss gamma parameter
            blank_weight: Weight for blank token
        """
        super().__init__()
        self.blank = blank
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.blank_weight = blank_weight
        
        self.ctc_loss = nn.CTCLoss(
            blank=blank,
            reduction="none",
            zero_infinity=True,
        )
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.
        
        Args:
            logits: Model predictions [T, N, C]
            targets: Target sequences [N, S]
            input_lengths: Input sequence lengths [N]
            target_lengths: Target sequence lengths [N]
            
        Returns:
            Computed loss
        """
        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            logits = self._apply_label_smoothing(logits, targets)
        
        # Compute base CTC loss
        loss = self.ctc_loss(logits, targets, input_lengths, target_lengths)
        
        # Apply focal loss if specified
        if self.focal_gamma > 0:
            loss = self._apply_focal_loss(loss, logits, targets)
        
        # Apply blank token weighting
        if self.blank_weight != 1.0:
            loss = self._apply_blank_weighting(loss, logits, targets)
        
        # Apply reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss
    
    def _apply_label_smoothing(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Apply label smoothing to CTC loss."""
        # Convert targets to one-hot
        vocab_size = logits.size(-1)
        targets_one_hot = torch.zeros_like(logits)
        
        # Fill target positions
        for i, target_seq in enumerate(targets):
            for j, token in enumerate(target_seq):
                if token < vocab_size:
                    targets_one_hot[:, i, token] = 1.0
        
        # Apply smoothing
        smoothed_targets = (1 - self.label_smoothing) * targets_one_hot + \
                         self.label_smoothing / vocab_size
        
        # Compute smoothed loss
        log_probs = F.log_softmax(logits, dim=-1)
        smoothed_loss = -torch.sum(smoothed_targets * log_probs, dim=-1)
        
        return smoothed_loss.mean(dim=0)
    
    def _apply_focal_loss(
        self,
        loss: torch.Tensor,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Apply focal loss to CTC loss."""
        # Compute probabilities
        probs = torch.softmax(logits, dim=-1)
        
        # Get target probabilities
        target_probs = torch.zeros_like(loss)
        for i, target_seq in enumerate(targets):
            for j, token in enumerate(target_seq):
                if j < probs.size(0) and token < probs.size(-1):
                    target_probs[i] += probs[j, i, token]
        
        # Apply focal loss
        focal_weight = self.focal_alpha * (1 - target_probs) ** self.focal_gamma
        return focal_weight * loss
    
    def _apply_blank_weighting(
        self,
        loss: torch.Tensor,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Apply blank token weighting."""
        # Count blank tokens in predictions
        blank_probs = torch.softmax(logits, dim=-1)[:, :, self.blank]
        blank_count = blank_probs.sum(dim=0)
        
        # Apply weighting
        weight = 1.0 + (self.blank_weight - 1.0) * blank_count
        return loss * weight
