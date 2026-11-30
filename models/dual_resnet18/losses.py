"""Combined loss for the dual-head model: L = L_age + lam * L_antler.

Both heads share the backbone and month MLP, so one summed loss and one backward pass teach the shared
layers from both tasks at once. Handoff Step 5; no antler masking (every image has an antler label).

Usage: imported by train.py. Tests: tests/test_dual_resnet18_pipeline.py (the dual_loss tests).
"""

import torch  # tensors
import torch.nn.functional as F  # cross_entropy


def inverse_frequency_weights(counts: list[int]) -> torch.Tensor:
    """Class weights so each class contributes equally to the loss on average: N / (K * n_k).

    Same formula as models/resnet18/train.py (and sklearn's class_weight='balanced').

    Args:
        counts: Training-split count per class, in class-index order (from DualDeerDataset.class_counts()).

    Returns:
        float32 tensor of shape (K,). A balanced split gives all ones; rarer classes get weights > 1.
    """
    counts_t = torch.tensor(counts, dtype=torch.float32)
    return counts_t.sum() / (len(counts) * counts_t)


def dual_loss(
    age_logits: torch.Tensor,
    antler_logits: torch.Tensor,
    age_y: torch.Tensor,
    antler_y: torch.Tensor,
    lam: float = 1.0,
    age_weight: torch.Tensor | None = None,
    antler_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted sum of the two heads' cross-entropy losses.

    Args:
        age_logits: (B, 2) raw age scores from the model.
        antler_logits: (B, 2) raw antler scores from the model.
        age_y: (B,) int64 age labels (0 adult, 1 young).
        antler_y: (B,) int64 antler labels (0 antlerless, 1 antlered).
        lam: Weight on the antler loss relative to the age loss.
        age_weight: Optional (2,) class weights for the age loss.
        antler_weight: Optional (2,) class weights for the antler loss.

    Returns:
        (total, loss_age, loss_antler). `total` is what you call .backward() on. The two parts are
        returned .detach()-ed, for logging only (detached = no gradient history, so they can't be
        accidentally backpropagated a second time or keep the graph in memory).
    """

# Notes:
    # λ just sets how much each task pulls on the shared backbone.
    # With λ = 0, the antler head gets no gradient and stays random. The backbone learns only age features, so you effectively have an age-only classifier.
    # With λ = 1, both tasks count equally.
    # With λ > 1, antler counts more. That's allowed, since λ isn't capped at 1.
    # λ only affects training. The antlered + young constraint is a separate step at inference.
    # You'd tune λ if one head's F1 lags behind the other's. The per-head losses in the log CSV show this.  
    # What cross-entropy actually measures: it's −log of the probability the model gave to the true class. If the model is confident and right, the loss is near 0. If it's confident and wrong, the loss grows large.
    
    # REASON FOR COMBINED LOSS:
    # With separate updates, it would zig-zag between the tasks, and one step could partly undo the other. 
    # Features useful to both tasks get reinforced twice, which is part of why multi-task models can generalize better than two separate models.
    # Summing doesn't remove gradient conflict between tasks; it averages it. 


    loss_age = F.cross_entropy(age_logits, age_y, weight=age_weight) 
    loss_antler = F.cross_entropy(antler_logits, antler_y, weight=antler_weight)
    total_loss = loss_age + lam * loss_antler

    return total_loss, loss_age.detach(), loss_antler.detach()
    # Only total is backpropagated. The two detached parts are for logging to see which head is struggling.