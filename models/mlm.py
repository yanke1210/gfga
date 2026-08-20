from collections import OrderedDict
import torch
import torch.nn as nn

from .transformer import Transformer, QuickGELU, LayerNorm

class CrossModalMLM(nn.Module):
    def __init__(self, txt_dim,img_dim,cmt_depth, vocab_size, num_heads=None):
        super(CrossModalMLM, self).__init__()
        self.txt_dim = txt_dim
        self.img_dim = img_dim
        self.cmt_depth = cmt_depth
        self.vocab_size = vocab_size
        self.num_heads=num_heads or txt_dim//64

        self.img_proj = nn.Linear(self.img_dim, self.txt_dim)

        self.cross_attn =nn.MultiheadAttention(self.txt_dim,
                                               self.num_heads,
                                               batch_first=True
        )
        self.cross_modal_transformer = Transformer(
            width=self.txt_dim,
            layers=self.cmt_depth,
            heads=self.num_heads
        )

        scale = self.cross_modal_transformer.width ** -0.5

        self.ln_pre_t = LayerNorm(self.txt_dim)
        self.ln_pre_i = LayerNorm(self.txt_dim)
        self.ln_post = LayerNorm(self.txt_dim)

        proj_std = scale * ((2 * self.cross_modal_transformer.layers) ** -0.5)
        attn_std = scale

        fc_std = (2 * self.cross_modal_transformer.width) ** -0.5
        for block in self.cross_modal_transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        nn.init.normal_(self.cross_attn.in_proj_weight, std=attn_std)
        nn.init.normal_(self.cross_attn.out_proj.weight, std=proj_std)

        self.mlm_head = nn.Sequential(
            OrderedDict([
                ('dense', nn.Linear(self.txt_dim, self.txt_dim)),
                ('gelu', QuickGELU()),
                ('ln', LayerNorm(self.txt_dim)),
                ('fc', nn.Linear(self.txt_dim, self.vocab_size))
            ])
        )
        nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
        nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)
        
    def cross_former(self, q, k, v):
        x = self.cross_attn(
            self.ln_pre_t(q),
            self.ln_pre_i(k),
            self.ln_pre_i(v),
            need_weights=False
        )[0]
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.cross_modal_transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_post(x)
        return x
    
    def forward(self, mlm_feats, image_feats, mlm_labels):
        image_feats = self.img_proj(image_feats)
        x = self.cross_former(mlm_feats, image_feats, image_feats)
        mask = mlm_labels.ne(0)
        if not mask.any():
            scores = x.new_zeros((0, self.vocab_size))
            labels = mlm_labels.new_zeros((0,), dtype=torch.long)
            return scores, labels
        scores = self.mlm_head(x[mask])
        labels = mlm_labels[mask]
        return scores, labels


class NodeMLMHead(nn.Module):
    """Predict masked tokens from GFGA-fused text nodes."""

    def __init__(self, hid_dim, vocab_size):
        super(NodeMLMHead, self).__init__()
        self.hid_dim = hid_dim
        self.vocab_size = vocab_size
        self.mlm_head = nn.Sequential(
            OrderedDict([
                ('dense', nn.Linear(hid_dim, hid_dim)),
                ('gelu', QuickGELU()),
                ('ln', LayerNorm(hid_dim)),
                ('fc', nn.Linear(hid_dim, vocab_size))
            ])
        )
        fc_std = (2 * hid_dim) ** -0.5
        proj_std = hid_dim ** -0.5
        nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
        nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)

    def forward(self, txt_feats, mlm_labels):
        mask = mlm_labels.ne(0)
        if not mask.any():
            scores = txt_feats.new_zeros((0, self.vocab_size))
            labels = mlm_labels.new_zeros((0,), dtype=torch.long)
            return scores, labels
        scores = self.mlm_head(txt_feats[mask])
        labels = mlm_labels[mask]
        return scores, labels
