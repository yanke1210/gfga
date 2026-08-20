from copy import deepcopy
import torch
from tqdm import tqdm
import json

from models.wrapper import Wrapper
from evaluation import cal_similarity, eval_rank

import argparse
from utils.utils import load_checkpoint, get_dataloaders, save_checkpoint, set_seed

def main():

    # config file
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default='./configs/flickr30k_gfga_config.json', help='path of config file')
    parser.add_argument('--dataset_root', type=str, help='root path of dataset')

    args = parser.parse_args()
    with open(args.config_file, 'r') as f:
        config = json.load(f)
    
    set_seed(config['seed'])
    use_mlm = config.get('use_mlm', False)
    
    # checkpoint
    exp_name = config['exp_name']
    logger, checkpoint = load_checkpoint(exp_name)
    init_ckpt_name = config.get('gfga_init_checkpoint')
    if init_ckpt_name:
        _, init_checkpoint = load_checkpoint(init_ckpt_name, False)
    else:
        init_checkpoint = None
    config = checkpoint['config'] if checkpoint is not None else config
    use_mlm = config.get('use_mlm', False)
    logger.info('config file is: %s ' %(config))
    _, clip_checkpoint = load_checkpoint(config['clip_checkpoint'], need_logger=False)

    # Construct the wrapper
    device = torch.device(config['device'])
    wrapper = Wrapper(clip_name=config['clip_name'],
                img_dim=config['img_dim'], 
                txt_dim=config['txt_dim'],
                global_dim=config['global_dim'],
                hid_dim=config['hid_dim'],
                num_concepts=config['num_concepts'],
                num_dustbins=config['num_dustbins'],
                num_cross_layers=config['num_cross_layers'],
                num_cross_heads=config['num_cross_heads'],
                sinkhorn_eps=config['sinkhorn_eps'],
                sinkhorn_iters=config['sinkhorn_iters'],
                device=device,
                grad_clip=config['grad_clip'],
                lr=config['lr'],
                clip_param=clip_checkpoint['best_val_param'],
                num_epochs=config['num_epochs'],
                warmup_steps=config['warmup_steps'],
                use_concept_fusion=config['use_concept_fusion'],
                use_graph_matching=config['use_graph_matching'],
                use_dustbin=config['use_dustbin'],
                use_node_masker=config['use_node_masker'],
                use_mlm=use_mlm,
                mlm_loss_weight=config.get('mlm_loss_weight', 0.1),
                vocab_size=config.get('vocab_size', 49408),
                mlm_lr_factor=config.get('mlm_lr_factor', 5.0))
    wrapper.to(device)
    if init_checkpoint is not None:
        wrapper.load_state_dict(init_checkpoint['best_val_param'])
        if use_mlm:
            wrapper.load_mlm_state_dict(init_checkpoint.get('best_mlm_param'))
    if checkpoint is not None:
        wrapper.load_state_dict(checkpoint['best_val_param'])
        if use_mlm:
            wrapper.load_mlm_state_dict(checkpoint.get('best_mlm_param'))
    if init_checkpoint is not None:
        del init_checkpoint
    del clip_checkpoint
        

    dataloaders = get_dataloaders(args.dataset_root+config['data_name'], config['data_file'], 
                                  wrapper.clip_model.transform, config['batch_size'],
                                  use_mlm=use_mlm,
                                  text_length=config.get('text_length', 77))
    print('start training')

    start_epoch = checkpoint['epoch'] if checkpoint is not None else 1
    best_rsum = checkpoint['best_rsum'] if checkpoint is not None else 0
    best_val_param = checkpoint['best_val_param'] if checkpoint is not None else None
    best_mlm_param = checkpoint.get('best_mlm_param') if checkpoint is not None else None
    num_epochs = config['num_epochs']
    del checkpoint


    # Train
    for epoch in range(start_epoch, num_epochs+1):

        #train for one epoch
        train(dataloaders['train'], wrapper, epoch, num_epochs, use_mlm)

        # evaluate on validation set
        with torch.no_grad():
            r1, r5, r10, medr, meanr, r1i, r5i, r10i, medri, meanri, rsum = validate(wrapper, dataloaders['val'], config['k_candidates'])

        logger.info('Epoch [%d/%d] image to text: %.4f %.4f %.4f %.4f %.4f' %(epoch, num_epochs, r1, r5, r10, medr, meanr))
        logger.info('Epoch [%d/%d] text to image: %.4f %.4f %.4f %.4f %.4f' %(epoch, num_epochs, r1i, r5i, r10i, medri, meanri))

        if rsum > best_rsum:
            best_rsum = rsum
            best_val_param = {k: v.cpu() for k, v in wrapper.state_dict().items()}
            if use_mlm:
                best_mlm_param = {k: v.cpu() for k, v in wrapper.mlm_state_dict().items()}
            logger.info('Epoch [%d/%d] best validation model has been saved.' %(epoch, num_epochs))
        
        save_checkpoint(
            exp_name=exp_name,
            config=config,
            epoch=epoch+1,
            best_rsum=best_rsum,
            last_param=wrapper.state_dict(),
            best_val_param=best_val_param,
            last_mlm_param=wrapper.mlm_state_dict() if use_mlm else None,
            best_mlm_param=best_mlm_param
        )
    
    print('start testing')
    best_val_param = {k: v.cuda() for k,v in best_val_param.items()}
    wrapper.load_state_dict(best_val_param)
    if use_mlm and best_mlm_param is not None:
        wrapper.load_mlm_state_dict(best_mlm_param)
    with torch.no_grad():
        r1, r5, r10, medr, meanr, r1i, r5i, r10i, medri, meanri, rsum = validate(wrapper, dataloaders['test'], config['k_candidates'])

    logger.info('image to text: %.4f %.4f %.4f %.4f %.4f' %(r1, r5, r10, medr, meanr))
    logger.info('text to image: %.4f %.4f %.4f %.4f %.4f' %(r1i, r5i, r10i, medri, meanri))
    


def train(train_loader, wrapper, epoch, num_epochs, use_mlm=False):
    wrapper.train()

    bar = tqdm(total=len(train_loader), desc='Epoch [%d/%d]' %(epoch, num_epochs))

    for i, train_data in enumerate(train_loader):
        if use_mlm:
            images, texts, mlm_ids, mlm_labels, ids = train_data
            mlm_ids = mlm_ids.to(wrapper.device)
            mlm_labels = mlm_labels.to(wrapper.device)
            loss = wrapper.train_emb(images, texts, mlm_ids, mlm_labels)
            bar.set_postfix(
                itc='%.4f'% loss['itc_loss'],
                mlm='%.4f'% loss['mlm_loss'],
                acc='%.4f'% loss['mlm_acc']
            )
        else:
            images, texts, ids = train_data
            loss = wrapper.train_emb(images, texts)
            bar.set_postfix(itc='%.4f'% loss['itc_loss'])
        bar.update(1)
    
    bar.close()
    wrapper.linear_scheduler.step()
    return

def validate(wrapper, dataloader, k_candidates):
    # compute the encoding for all the validation images and captions
    wrapper.eval()
    sim = cal_similarity(wrapper, dataloader, k_candidates)

    img_to_txt_r1, img_to_txt_r5, img_to_txt_r10, img_to_txt_medr, img_to_txt_meanr, \
    txt_to_img_r1, txt_to_img_r5, txt_to_img_r10, txt_to_img_medr, txt_to_img_meanr = eval_rank(sim)
    
    rsum =  img_to_txt_r1 + img_to_txt_r5 + img_to_txt_r10 + txt_to_img_r1 + txt_to_img_r5 + txt_to_img_r10

    return img_to_txt_r1, img_to_txt_r5, img_to_txt_r10, img_to_txt_medr, img_to_txt_meanr, \
    txt_to_img_r1, txt_to_img_r5, txt_to_img_r10, txt_to_img_medr, txt_to_img_meanr, rsum


if __name__ == '__main__':
    main()
