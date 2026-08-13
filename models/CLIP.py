import torch
import torch.nn.init
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.cuda.amp import autocast, GradScaler
import clip
import torch.nn.functional as F
from .mlm import CrossModalMLM
from .objectives import compute_mlm

class FineTunedCLIP(object):

    def __init__(self, clip_name, lr, device, grad_clip,use_mlm=False,
                 mlm_loss_weight=1.0, cmt_depth=4, vocab_size=49408, text_length=77, 
                 mlm_lr_factor=5.0, img_dim=1024, txt_dim=768):

        model, transform = clip.load(clip_name, device)
        # clip.load puts the model in FP16 on CUDA; GradScaler requires FP32 params.
        # Keep master weights in FP32 and let autocast handle mixed precision.
        self.clip_model = model.float()
        self.transform = transform
        self.device = device
        self.grad_clip = grad_clip
        self.scaler = GradScaler(enabled=torch.device(device).type == 'cuda')

        self.use_mlm = use_mlm
        self.mlm_loss_weight = mlm_loss_weight

        for name, layer in self.clip_model.named_modules():
            if name == 'transformer':
                layer.register_forward_hook(self.text_hook_fn)
            if name == 'visual.transformer':
                layer.register_forward_hook(self.image_hook_fn)

        self.mlm_module = None
        if self.use_mlm:
            self.mlm_module = CrossModalMLM(
                txt_dim=txt_dim,
                img_dim=img_dim,
                cmt_depth=cmt_depth,
                vocab_size=vocab_size
            ).to(device)

            clip_params = list(self.clip_model.parameters())
            mlm_params = list(self.mlm_module.parameters())

            self.optimizer = torch.optim.Adam([
                {'params': clip_params, 'lr': lr},
                {'params': mlm_params, 'lr': lr * mlm_lr_factor}
            ], eps=1e-6)
            self.tune_params = clip_params + mlm_params
        else:
            self.tune_params = list(self.clip_model.parameters())
            self.optimizer = torch.optim.Adam(self.tune_params, lr=lr, eps=1e-6)

    def text_hook_fn(self, module, input, output):
        self.txt_feature = output.permute(1,0,2).float()
    
    def image_hook_fn(self, module, input, output):
        self.img_feature = output.permute(1,0,2).float()

    def train(self):
        return
    
    def eval(self):
        self.clip_model.eval()
    
    def to(self, device):
        self.device = device
        self.clip_model.to(device)
        if self.mlm_module is not None:
            self.mlm_module.to(device)

    def state_dict(self):
        return self.clip_model.state_dict()

    def mlm_state_dict(self):
        if self.mlm_module is None:
            return None
        return self.mlm_module.state_dict()            
        
    def load_state_dict(self, state_dict):
        self.clip_model.load_state_dict(state_dict)

    def load_mlm_state_dict(self, state_dict):
        if self.mlm_module is not None and state_dict is not None:
            self.mlm_module.load_state_dict(state_dict)

    def parameters(self):
        if self.mlm_module is not None:
            return list(self.clip_model.parameters()) + list(self.mlm_module.parameters())
        return self.clip_model.parameters()
    
    def encode_image(self, images):
        images = images.to(self.device)
        img_global_feature = self.clip_model.encode_image(images).float()
        img_local_feature = self.img_feature.float()
        img_global_feature = F.normalize(img_global_feature, p=2, dim=-1)
        return img_global_feature, img_local_feature

    def encode_text(self, texts):
        tokens = clip.tokenize(texts, truncate=True).to(self.device)
        lengths = torch.argmax(tokens, dim=-1) + 1
        txt_global_feature = self.clip_model.encode_text(tokens).float()
        txt_local_feature = self.txt_feature.float()
        txt_global_feature = F.normalize(txt_global_feature, p=2, dim=-1)
        return txt_global_feature, txt_local_feature, lengths

    def encode_text_token(self,token_ids):
        token_ids = token_ids.to(self.device)
        self.clip_model.encode_text(token_ids)
        return self.txt_feature.float()
    
    def forward_global_emb(self, images, texts):
        img_global_emb, img_local_emb = self.encode_image(images)

        txt_global_emb, txt_local_emb, lengths = self.encode_text(texts)

        return img_global_emb, img_local_emb, \
                txt_global_emb, txt_local_emb, lengths
    
    def forward_logits(self, images, texts):
        images = images.to(self.device)
        tokens = clip.tokenize(texts, truncate=True).to(self.device)
        return self.clip_model(images, tokens)

    def forward_nce_loss(self, logits_per_image, logits_per_text):
        labels = torch.arange(logits_per_image.size(0)).to(logits_per_image.device)
        loss_i = F.cross_entropy(logits_per_image, labels)
        loss_t = F.cross_entropy(logits_per_text, labels)
        loss = (loss_i + loss_t) / 2.0
        return loss.sum()

    def forward_mlm(self, mlm_ids, mlm_labels, img_local_emb):
        mlm_feats = self.encode_text_token(mlm_ids)
        scores, labels = self.mlm_module(mlm_feats, img_local_emb, mlm_labels)

        if scores.size(0) == 0:
            mlm_loss = (mlm_feats.sum() + img_local_emb.sum()) * 0.0
            mlm_acc = torch.tensor(0.0, device=mlm_feats.device)
            return mlm_loss, mlm_acc

        scores = scores.float()
        mlm_loss = compute_mlm(scores, labels) * self.mlm_loss_weight
        pred = scores.max(1)[1]
        mlm_acc = (pred == labels).float().mean()
        return mlm_loss, mlm_acc

    def train_emb(self, images, texts,mlm_ids=None, mlm_labels=None):

        self.optimizer.zero_grad()
        with autocast(enabled=self.scaler.is_enabled()):
            logits_per_image, logits_per_text = self.forward_logits(images, texts)
            itc_loss = self.forward_nce_loss(logits_per_image, logits_per_text)
            total_loss = itc_loss

            mlm_loss_val = 0.0
            mlm_acc_val = 0.0
            if self.use_mlm and mlm_ids is not None:
                img_local_emb = self.img_feature
                mlm_loss, mlm_acc = self.forward_mlm(mlm_ids, mlm_labels, img_local_emb)
                total_loss = total_loss + mlm_loss
                mlm_loss_val = mlm_loss.item()
                mlm_acc_val = mlm_acc.item()

        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        clip_grad_norm_(self.tune_params, self.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return { 
            "itc_loss": itc_loss.item(), 
            "mlm_loss": mlm_loss_val, 
            "mlm_acc": mlm_acc_val 
        }
