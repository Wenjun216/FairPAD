import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# --------- GRL implementation ---------
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None

def grad_reverse(x, lambda_=1.0):
    return GradientReversalFunction.apply(x, lambda_)

# --------- MMD loss ---------
def gaussian_kernel(x, y, sigma=1.0):
    x_norm = x.pow(2).sum(dim=1).view(-1, 1)
    y_norm = y.pow(2).sum(dim=1).view(1, -1)
    dist = x_norm + y_norm - 2.0 * torch.mm(x, y.t())
    return torch.exp(-dist / (2 * sigma ** 2))

def compute_mmd(x, y):
    xx = gaussian_kernel(x, x)
    yy = gaussian_kernel(y, y)
    xy = gaussian_kernel(x, y)
    return xx.mean() + yy.mean() - 2 * xy.mean()

# --------- FairViT ---------
class FairViT(nn.Module):
    def __init__(
        self,
        model_name='vit_base_patch16_224',
        num_classes=2,
        num_sensitive=2,
        lambda_adv=1.0,
        lambda_mmd=1.0,
        pretrained=True,
        enable_fairness_head=True,
        enable_grl=True,
        enable_mmd=True,
    ):
        super(FairViT, self).__init__()
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.feature_dim = self.vit.num_features
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        self.enable_fairness_head = enable_fairness_head
        self.enable_grl = enable_grl
        self.enable_mmd = enable_mmd
        self.lambda_adv = lambda_adv
        self.lambda_mmd = lambda_mmd
        if self.enable_fairness_head:
            self.fairness_head = nn.Linear(self.feature_dim, num_sensitive)

    def forward(self, x, group_labels=None, compute_mmd_loss=False):
        features = self.vit(x)  # [B, D]
        logits = self.classifier(features)

        # --- Fairness head & adversarial training ---
        adv_logits = None
        if self.enable_fairness_head:
            if self.enable_grl:
                rev_features = grad_reverse(features, self.lambda_adv)
            else:
                rev_features = features.detach()  # 不反传梯度
            adv_logits = self.fairness_head(rev_features)
        else:
            adv_logits = None

        # --- MMD Loss ---
        mmd_loss = torch.tensor(0.0, device=x.device)
        if self.enable_mmd and compute_mmd_loss and group_labels is not None:
            unique_groups = group_labels.unique()
            group_feats = [features[group_labels == g] for g in unique_groups]
            for i in range(len(group_feats)):
                for j in range(i + 1, len(group_feats)):
                    if group_feats[i].shape[0] > 1 and group_feats[j].shape[0] > 1:  # 避免极小样本崩溃
                        mmd_loss += compute_mmd(group_feats[i], group_feats[j])
            mmd_loss = self.lambda_mmd * mmd_loss

        return logits, adv_logits, mmd_loss

# ---------- 用法举例 ----------
if __name__ == "__main__":
    model = FairViT(
        model_name='vit_base_patch16_224',
        num_classes=2,
        num_sensitive=3,
        lambda_adv=1.0,
        lambda_mmd=0.5,
        pretrained=False,
        enable_fairness_head=True,
        enable_grl=True,
        enable_mmd=True,
    )
    inputs = torch.randn(8, 3, 224, 224)
    group_labels = torch.randint(0, 3, (8,))
    logits, adv_logits, mmd_loss = model(inputs, group_labels, compute_mmd_loss=True)
    print(logits.shape, adv_logits.shape if adv_logits is not None else None, mmd_loss.item())
