import torch
import torch.nn as nn
import torch.nn.functional as F

def tversky_loss_binary_from_logits(
    logits: torch.Tensor,
    target01: torch.Tensor,
    alpha: float = 0.7,   # FP(hair on bg) 패널티 ↑
    beta: float = 0.3,    # FN(hair miss) 패널티 ↓
    smooth: float = 1.0,
) -> torch.Tensor:
    # class=1(hair) 확률
    if logits.shape[1] == 2:
        prob = torch.softmax(logits, dim=1)[:, 1]  # (B,H,W)
    else:
        prob = torch.sigmoid(logits[:, 0])

    prob = prob.float().view(prob.shape[0], -1)
    tgt  = target01.float().view(target01.shape[0], -1)

    tp = (prob * tgt).sum(dim=1)
    fp = (prob * (1.0 - tgt)).sum(dim=1)
    fn = ((1.0 - prob) * tgt).sum(dim=1)

    ti = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return (1.0 - ti).mean()

def focal_tversky_loss_binary_from_logits(
    logits: torch.Tensor,
    target01: torch.Tensor,
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 1.33,  # hard pixel 집중
    smooth: float = 1.0,
) -> torch.Tensor:
    if logits.shape[1] == 2:
        prob = torch.softmax(logits, dim=1)[:, 1]
    else:
        prob = torch.sigmoid(logits[:, 0])

    prob = prob.float().view(prob.shape[0], -1)
    tgt  = target01.float().view(target01.shape[0], -1)

    tp = (prob * tgt).sum(dim=1)
    fp = (prob * (1.0 - tgt)).sum(dim=1)
    fn = ((1.0 - prob) * tgt).sum(dim=1)

    ti = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return (1.0 - ti).clamp_min(0.0).pow(gamma).mean()

class CEDiceLoss(nn.Module):
    """
    기존 이름 유지(호환용) + 내부에서 dice/tversky/focal_tversky 선택
    - bg 더 집중: alpha > beta (예: 0.7/0.3), 그리고 CE에서 bg weight도 크게
    """
    def __init__(
        self,
        ce_weight=(1.5, 0.7),    # [bg, hair]
        dice_weight=0.5,         # seg term 가중치(키 호환)
        smooth=1.0,
        loss_type="focal_tversky",  # "dice" | "tversky" | "focal_tversky"
        alpha=0.7,
        beta=0.3,
        gamma=1.33,
    ):
        super().__init__()
        self.register_buffer("ce_w", torch.tensor(ce_weight, dtype=torch.float32))
        self.seg_weight = float(dice_weight)
        self.smooth = float(smooth)
        self.loss_type = str(loss_type).lower()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.ce_w)

        if self.loss_type == "tversky":
            seg = tversky_loss_binary_from_logits(
                logits, target, alpha=self.alpha, beta=self.beta, smooth=self.smooth
            )
        elif self.loss_type in {"focal_tversky", "focal-tversky", "ftl"}:
            seg = focal_tversky_loss_binary_from_logits(
                logits, target, alpha=self.alpha, beta=self.beta, gamma=self.gamma, smooth=self.smooth
            )
        else:
            # 필요하면 기존 dice 버전도 남겨두고 여기서 분기 추가
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        return ce + self.seg_weight * seg
