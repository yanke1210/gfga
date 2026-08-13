import torch


ckpt_path = r"D:\projects\gfga_modified\gfga\checkpoints\flickr30k_clip_vit_l14_fft_mlm5\checkpoint.pth.tar"
ckpt = torch.load(ckpt_path,map_location='cpu')

print("current epoch",ckpt['epoch'])
print("current epoch number",ckpt['config']["num_epochs"])

# ckpt["config"]["num_epochs"] = 4
#
# torch.save(ckpt,ckpt_path)