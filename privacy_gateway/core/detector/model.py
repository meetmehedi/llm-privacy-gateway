"""
Lightweight Multilingual Sensitive-Data Detector Model Architecture.
Supports dual-head (token-level BIO tagging & sentence-level contextual disclosure)
and InfoNCE contrastive representation learning objective vs Cross-Entropy baseline (RQ2).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple
from transformers import AutoModel, AutoConfig


class InfoNCELoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy (InfoNCE) loss.
    Pulls representations of inputs with identical sensitivity labels together,
    while pushing apart dissimilar representations across batch samples.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: [Batch, Projection_Dim] normalized embeddings.
            labels: [Batch] categorical labels (0: benign, 1: sensitive/contextual).
        Returns:
            InfoNCE loss scalar.
        """
        batch_size = embeddings.shape[0]
        if batch_size <= 1:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        # Pairwise cosine similarity matrix
        sim_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature

        # Create mask for same-class positives (excluding self)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(embeddings.device)
        diag_mask = torch.eye(batch_size, device=embeddings.device)
        positives_mask = mask - diag_mask

        # For numerical stability subtract max
        max_sim, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        logits = sim_matrix - max_sim.detach()

        exp_logits = torch.exp(logits) * (1.0 - diag_mask)
        denominator = exp_logits.sum(dim=1, keepdim=True) + 1e-8

        log_prob = logits - torch.log(denominator)

        # Mean over positive pairs per sample
        positives_count = positives_mask.sum(dim=1)
        # Avoid division by zero for samples with no other positive in batch
        positives_count = torch.clamp(positives_count, min=1.0)
        mean_log_prob_pos = (positives_mask * log_prob).sum(dim=1) / positives_count

        loss = -mean_log_prob_pos.mean()
        return loss


class MultilingualPrivacyEncoder(nn.Module):
    """
    DistilBERT-based encoder with dual heads:
    1. Token-level tagging (BIO span extraction for pseudonymization)
    2. Sequence-level contextual classification (InfoNCE contrastive + binary disclosure head)
    """

    def __init__(
        self,
        backbone_name: str = "distilbert/distilbert-base-multilingual-cased",
        num_token_labels: int = 15,
        projection_dim: int = 128,
        use_contrastive: bool = True,
        dropout_prob: float = 0.2
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_contrastive = use_contrastive
        self.config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = AutoModel.from_pretrained(backbone_name, config=self.config)
        hidden_size = self.config.hidden_size

        self.dropout = nn.Dropout(dropout_prob)

        # 1. Token Classification Head (Token-level NER spans)
        self.token_classifier = nn.Linear(hidden_size, num_token_labels)

        # 2. Sequence Classification Head (Contextual disclosure score)
        self.sequence_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size // 2, 2)
        )

        # 3. Contrastive Projection Head (for InfoNCE embedding space)
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, projection_dim)
        )

        self.infonce_loss = InfoNCELoss(temperature=0.07)
        self.token_loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        self.seq_loss_fct = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_labels: Optional[torch.Tensor] = None,
        seq_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Forward pass producing token logits, sequence logits, and contrastive loss if labels provided.
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state  # [Batch, Seq_Len, Hidden]

        # Mean pooling with attention mask for sequence representation
        mask_expanded = attention_mask.unsqueeze(-1).expand(sequence_output.size()).float()
        sum_embeddings = torch.sum(sequence_output * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask

        # Apply dropout
        dropped_seq = self.dropout(sequence_output)
        dropped_pool = self.dropout(pooled_output)

        # Token and sequence logits
        token_logits = self.token_classifier(dropped_seq)
        seq_logits = self.sequence_classifier(dropped_pool)

        # Normalized contrastive projections
        projection = self.projector(pooled_output)
        normalized_proj = F.normalize(projection, p=2, dim=1)

        result: Dict[str, Any] = {
            "token_logits": token_logits,
            "seq_logits": seq_logits,
            "embeddings": normalized_proj,
            "loss": None
        }

        # Calculate joint or ablation losses if targets provided
        total_loss = torch.tensor(0.0, device=input_ids.device)
        has_loss = False

        if token_labels is not None:
            # Reshape for cross entropy
            token_loss = self.token_loss_fct(
                token_logits.view(-1, token_logits.shape[-1]),
                token_labels.view(-1)
            )
            total_loss = total_loss + token_loss
            result["token_loss"] = token_loss.item()
            has_loss = True

        if seq_labels is not None:
            seq_loss = self.seq_loss_fct(seq_logits, seq_labels)
            total_loss = total_loss + seq_loss
            result["seq_loss"] = seq_loss.item()
            has_loss = True

            if self.use_contrastive:
                contra_loss = self.infonce_loss(normalized_proj, seq_labels)
                total_loss = total_loss + 0.5 * contra_loss
                result["contrastive_loss"] = contra_loss.item()

        if has_loss:
            result["loss"] = total_loss

        return result
