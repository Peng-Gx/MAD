# from __future__ import print_function, division
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
from torch.autograd import Variable
import torchvision.utils as vutils
import torch.nn.functional as F
import numpy as np
import time
from tensorboardX import SummaryWriter
from datasets import __datasets__
# from models import __models__, model_loss_train_attn_only, model_loss_train_freeze_attn, model_loss_train, model_loss_test
from utils import *
from torch.utils.data import DataLoader
import gc
# from apex import amp
import cv2

from models.coexnet.myCoEx import myCoEx
from models.coexnet.CoEx import CoEx
from tqdm import tqdm

import torch
import torch.nn.functional as F
import shutil


def _torch_load(path):
    # keeps checkpoints loadable on CPU-only nodes (smoke tests)
    return torch.load(path, map_location="cuda" if torch.cuda.is_available() else "cpu")


def warp(x, disp):
    """
    warp an image/tensor (im2) back to im1, according to the optical flow
    x: [B, C, H, W] (im2)
    flo: [B, 2, H, W] flow
    """
    B, C, H, W = x.size()
    # mesh grid
    xx = torch.arange(0, W).view(1, -1).repeat(H, 1)
    yy = torch.arange(0, H).view(-1, 1).repeat(1, W)
    xx = xx.view(1, 1, H, W).repeat(B, 1, 1, 1)
    yy = yy.view(1, 1, H, W).repeat(B, 1, 1, 1)
    grid = torch.cat((xx, yy), 1).float()

    if x.is_cuda:
        vgrid = grid.cuda()
    else:
        vgrid = grid
    vgrid[:,:1,:,:] = vgrid[:,:1,:,:] - disp

    # scale grid to [-1,1]
    vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :] / max(W - 1, 1) - 1.0
    vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :] / max(H - 1, 1) - 1.0

    vgrid = vgrid.permute(0, 2, 3, 1)
    output = F.grid_sample(x, vgrid, align_corners=True)
    return output

def SSIM(x, y):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    
    #(input, kernel, stride, padding)
    sigma_x  = F.avg_pool2d(x ** 2, 3, 1, 1) - mu_x ** 2
    sigma_y  = F.avg_pool2d(y ** 2, 3, 1, 1) - mu_y ** 2
    sigma_xy = F.avg_pool2d(x * y , 3, 1, 1) - mu_x * mu_y
    
    SSIM_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    SSIM_d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
    
    SSIM = SSIM_n / SSIM_d
    
    return torch.clamp((1 - SSIM) / 2, 0, 1)

def gradient(pred):
    D_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    D_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    return D_dx, D_dy

def compute_grad2_smoothness_loss(flo, image, beta):
    """
    Calculate the image-edge-aware second-order smoothness loss
    """
    
    img_grad_x, img_grad_y = gradient(image)

    # print(image.shape)
    # print(img_grad_x.shape)
    # print(img_grad_y.shape)

    mask_x = (torch.mean(torch.abs(img_grad_x), 1, keepdim=True)<0.1)[:,:, :, 1:]
    mask_y = (torch.mean(torch.abs(img_grad_y), 1, keepdim=True)<0.1)[:, :, 1:, :]

    weights_x = torch.exp(-10.0 * torch.mean(torch.abs(img_grad_x), 1, keepdim=True))
    weights_y = torch.exp(-10.0 * torch.mean(torch.abs(img_grad_y), 1, keepdim=True))

    dx, dy = gradient(flo)
    dx2, dxdy = gradient(dx)
    dydx, dy2 = gradient(dy)

    return (torch.mean(beta*(weights_x[:,:, :, 1:]*torch.abs(dx2))[mask_x]) + torch.mean(beta*(weights_y[:, :, 1:, :]*torch.abs(dy2))[mask_y])) / 2.0

def reconstruction_loss(x, y, mask):
    ssim = torch.mean(SSIM(x, y)[mask])
    l1 = torch.mean(torch.abs(x - y)[mask])
    return 0.85*ssim + 0.15*l1

def myloss(input, target, weight):
    #input, target are torch.tensor
    diff = torch.abs(input-target)/target
    diff = diff*weight
    mu = 0.05
    loss = torch.where(diff<mu, diff**2/2, mu*diff-mu**2/2)
    return loss.sum()

def getmask(teacher, imgL, imgR):
    
    pseudo_l_gt = teacher(imgL, imgR)[0].unsqueeze(1)
    pseudo_r_gt = teacher(imgR.flip(3), imgL.flip(3))[0].unsqueeze(1).flip(3)
    pseudo_r2l_gt = warp(pseudo_r_gt, pseudo_l_gt)
    pseudo_l2r_gt = warp(pseudo_l_gt.flip(3), pseudo_r_gt.flip(3)).flip(3)
    pseudo_r22l_gt = warp(pseudo_l2r_gt, pseudo_l_gt)
    pseudo_l22r_gt = warp(pseudo_r2l_gt.flip(3), pseudo_r_gt.flip(3)).flip(3)

    l_mask = (torch.abs(pseudo_r2l_gt-pseudo_l_gt)<pseudo_l_gt*0.01)&(torch.abs(pseudo_r22l_gt-pseudo_l_gt)<pseudo_l_gt*0.01)\
        &(torch.abs(pseudo_r22l_gt-pseudo_r2l_gt)<pseudo_l_gt*0.01)&(torch.abs(pseudo_r2l_gt-pseudo_l_gt)<1)\
        &(torch.abs(pseudo_r22l_gt-pseudo_l_gt)<1)&(torch.abs(pseudo_r22l_gt-pseudo_r2l_gt)<1)
    r_mask = (torch.abs(pseudo_l2r_gt-pseudo_r_gt)<pseudo_r_gt*0.01)&(torch.abs(pseudo_l22r_gt-pseudo_r_gt)<pseudo_r_gt*0.01)\
        &(torch.abs(pseudo_l22r_gt-pseudo_l2r_gt)<pseudo_r_gt*0.01)&(torch.abs(pseudo_l2r_gt-pseudo_r_gt)<1)\
        &(torch.abs(pseudo_l22r_gt-pseudo_r_gt)<1)&(torch.abs(pseudo_l22r_gt-pseudo_l2r_gt)<1)
    
    img_r2l = warp(imgR, pseudo_l_gt)
    img_l2r = warp(imgL.flip(3), pseudo_r_gt.flip(3)).flip(3)
    img_l2r2l = warp(img_l2r, pseudo_l_gt)
    img_r2l2r = warp(img_r2l, pseudo_r_gt)

    loss_recon_l = 0.85*SSIM(img_r2l, imgL)+0.15*torch.abs(img_r2l-imgL)
    loss_recon_l = torch.sum(loss_recon_l, dim=1, keepdim=False).unsqueeze(1)/3

    loss_recon_ll = 0.85*SSIM(img_l2r2l, imgL)+0.15*torch.abs(img_l2r2l-imgL)
    loss_recon_ll = torch.sum(loss_recon_ll, dim=1, keepdim=False).unsqueeze(1)/3

    loss_recon_r = 0.85*SSIM(img_l2r, imgR)+0.15*torch.abs(img_l2r-imgR)
    loss_recon_r = torch.sum(loss_recon_r, dim=1, keepdim=False).unsqueeze(1)/3

    loss_recon_rr = 0.85*SSIM(img_r2l2r, imgR)+0.15*torch.abs(img_r2l2r-imgR)
    loss_recon_rr = torch.sum(loss_recon_rr, dim=1, keepdim=False).unsqueeze(1)/3
    
    return l_mask, r_mask, loss_recon_l, loss_recon_r, loss_recon_ll, loss_recon_rr, pseudo_l_gt, pseudo_r_gt



def generate_random_mask(target, density=0.05):
    b,c,h,w = target.shape
    
    mask = torch.zeros(target.shape, dtype=torch.bool, device=target.device)

    n = int(h*w*density)

    # 随机生成 3x3 方格的起始位置
    random_h = torch.randint(0, h-2, (b, n))  # 随机选择行起始位置，保证不超出边界
    random_w = torch.randint(0, w-2, (b, n))  # 随机选择列起始位置，保证不超出边界

    # 在随机位置填充 3x3 的掩码区域
    for i in range(b):
        mask[i,:, random_h[i].unsqueeze(1) + torch.tensor([0,0,0]).unsqueeze(0), random_w[i].unsqueeze(1) + torch.arange(3).unsqueeze(0)] = True
        mask[i,:, random_h[i].unsqueeze(1) + torch.tensor([1,1,1]).unsqueeze(0), random_w[i].unsqueeze(1) + torch.arange(3).unsqueeze(0)] = True
        mask[i,:, random_h[i].unsqueeze(1) + torch.tensor([2,2,2]).unsqueeze(0), random_w[i].unsqueeze(1) + torch.arange(3).unsqueeze(0)] = True
 
    return mask      

def compute_loss(imgL, imgR, epoch, only_recon_epoch, smth_loss_weight, lr_loss_weight):

    global averageRatio
    global iterCount

    imgL_ast = imgL.flip(3)
    imgR_ast = imgR.flip(3)

    with torch.no_grad():

        l_mask, r_mask, loss_recon_l, loss_recon_r, loss_recon_ll, loss_recon_rr, pseudo_l_gt, pseudo_r_gt = getmask(teacher_model, imgL, imgR)
        l_mask2, r_mask2, loss_recon_l2, loss_recon_r2, loss_recon_ll2, loss_recon_rr2, pseudo_l_gt2, pseudo_r_gt2 = getmask(teacher_model_another, imgL, imgR)

        l_mask = l_mask & (loss_recon_l<0.5) & (loss_recon_ll<0.5)
        r_mask = r_mask & (loss_recon_r<0.5) & (loss_recon_rr<0.5)
        l_mask2 = l_mask2 & (loss_recon_l2<0.5) & (loss_recon_ll2<0.5)
        r_mask2 = r_mask2 & (loss_recon_r2<0.5) & (loss_recon_rr2<0.5)

        # Confidence-aware fusion (new rule; replaces the paper's max rule).
        # Default wherever the fine-tuned teacher accepts the pixel: its label.
        # Switch to the source teacher only if its photometric residual is smaller
        # by `--conf_margin`; average where the two teachers agree within
        # `--agree_tau` px. Rationale: results/analysis/oracle_fusion_*.csv shows
        # max/min/mean are all worse than ft alone, while the per-pixel oracle is
        # 14-17% better, so the selection rule - not the idea - is the bottleneck.
        pre_l, pre_r = pseudo_l_gt.clone(), pseudo_r_gt.clone()

        pseudo_l_gt[l_mask2] = pseudo_l_gt2[l_mask2]
        pseudo_r_gt[r_mask2] = pseudo_r_gt2[r_mask2]

        both_l = l_mask & l_mask2
        both_r = r_mask & r_mask2
        agree_l = both_l & (torch.abs(pre_l - pseudo_l_gt2) <= args.agree_tau)
        agree_r = both_r & (torch.abs(pre_r - pseudo_r_gt2) <= args.agree_tau)

        pre_better_l = both_l & (loss_recon_l < loss_recon_l2 - args.conf_margin)
        pre_better_r = both_r & (loss_recon_r < loss_recon_r2 - args.conf_margin)
        pseudo_l_gt[pre_better_l] = pre_l[pre_better_l]
        pseudo_r_gt[pre_better_r] = pre_r[pre_better_r]

        pseudo_l_gt[agree_l] = (pre_l[agree_l] + pseudo_l_gt2[agree_l]) / 2
        pseudo_r_gt[agree_r] = (pre_r[agree_r] + pseudo_r_gt2[agree_r]) / 2

        l_mask_all = l_mask|l_mask2
        r_mask_all = r_mask|r_mask2


        # pseudo_l_gt[~l_mask&l_mask2] = pseudo_l_gt2[~l_mask&l_mask2]
        # pseudo_l_gt[l_mask&l_mask2] = (pseudo_l_gt[l_mask&l_mask2]+pseudo_l_gt2[l_mask&l_mask2])/2
        # l_mask_all = l_mask|l_mask2

        # pseudo_r_gt[~r_mask&r_mask2] = pseudo_r_gt2[~r_mask&r_mask2]
        # pseudo_r_gt[r_mask&r_mask2] = (pseudo_r_gt[r_mask&r_mask2]+pseudo_r_gt2[r_mask&r_mask2])/2
        # r_mask_all = r_mask|r_mask2


        # smaller_recon_l = loss_recon_l<loss_recon_l2
        # smaller_recon_r = loss_recon_r< loss_recon_r2

        # l_mask_and = l_mask & l_mask2 & smaller_recon_l
        # r_mask_and = r_mask & r_mask2 & smaller_recon_r

        # l_mask_final = l_mask & (~l_mask2) | l_mask_and
        # l_mask2_final = l_mask | l_mask2 & (~l_mask_final)

        # r_mask_final = r_mask & (~r_mask2) | r_mask_and
        # r_mask2_final = r_mask | r_mask2 & (~r_mask_final)

        # pseudo_l_gt[l_mask2_final] = pseudo_l_gt2[l_mask2_final]
        # pseudo_r_gt[r_mask2_final] = pseudo_r_gt2[r_mask2_final]

        # l_mask = l_mask_final | l_mask2_final
        # r_mask = r_mask_final | r_mask2_final

        # loss_recon_l[l_mask2_final] = loss_recon_l2[l_mask2_final]
        # loss_recon_r[r_mask2_final] = loss_recon_r2[r_mask2_final]


        # l_mask_ratio = l_mask.float().mean()
        # r_mask_ratio = r_mask.float().mean()

        # averageRatio = (averageRatio*iterCount+(l_mask_ratio+r_mask_ratio)/2)/(iterCount+1)
        # iterCount +=1




    # estimate left disparity
    l_disps = model(imgL, imgR)
    l_disps = [x.unsqueeze(1) for x in l_disps]

    # estimate right disparity
    r_disps_ast = model(imgR_ast, imgL_ast)
    r_disps_ast = [x.unsqueeze(1) for x in r_disps_ast]

    # b,c,h,w = imgR.shape
    l_disps = [F.interpolate(x,size=(imgR.shape[-2], imgR.shape[-1]),mode='bilinear') if x.shape[-1]!=imgR.shape[-1] else x for x in l_disps]
    r_disps_ast = [F.interpolate(x,size=(imgR.shape[-2], imgR.shape[-1]),mode='bilinear') if x.shape[-1]!=imgR.shape[-1] else x for x in r_disps_ast]


    weight = [0.5, 0.5, 0.7, 1.0] 
    loss = []
    loss_dict = {}
    for idx,(l_disp,r_disp_ast) in enumerate(zip(l_disps, r_disps_ast)):

        mask_ratio = 0.05

        if l_mask_all.float().mean() > mask_ratio:
            # l_rand_mask = torch.rand(l_mask_all.size(), device = l_mask_all.device) < mask_ratio/l_mask_all.float().mean()
            l_rand_mask = generate_random_mask(l_mask_all, density=(mask_ratio/l_mask_all.float().mean())/9)
            l_mask = l_mask_all&l_rand_mask
        else:
            l_mask = l_mask_all


        if r_mask_all.float().mean() > mask_ratio:
            # r_rand_mask = torch.rand(r_mask_all.size(), device = r_mask_all.device) < mask_ratio/r_mask_all.float().mean()
            r_rand_mask = generate_random_mask(r_mask_all, density=(mask_ratio/r_mask_all.float().mean())/9)
            r_mask = r_mask_all&r_rand_mask
        else:
            r_mask = r_mask_all 

        # # compute left reconstruction loss
        # recon_imgL = warp(imgR, l_disp)
        # left_recon_loss = reconstruction_loss(recon_imgL[:,:,:, 75:575], imgL[:,:,:, 75:575], mask=l_mask_noc.repeat(1,3,1,1)[:,:,:, 75:575])

        # # compte right reconstruction loss
        # recon_imgR_ast = warp(imgL_ast, r_disp_ast)
        # recon_imgR = recon_imgR_ast.flip(3)
        # right_recon_loss = reconstruction_loss(recon_imgR[:,:,:, 0:500], imgR[:,:,:, 0:500], mask=r_mask_noc.repeat(1,3,1,1)[:,:,:, 0:500])

        # recon_loss= left_recon_loss + right_recon_loss
        # loss_dict["recon_loss"] = recon_loss

        l_weight = F.avg_pool2d(l_mask_all.float(),3,1,1)
        r_weight = F.avg_pool2d(r_mask_all.float(),3,1,1)

        # l_mask = l_weight>0.5
        # r_mask = r_weight>0.5
        
        r_disp = r_disp_ast.flip(3)

        # left_l1_loss = F.smooth_l1_loss(l_disp[l_mask], pseudo_l_gt[l_mask], reduction='mean')
        # right_l1_loss = F.smooth_l1_loss(r_disp[r_mask], pseudo_r_gt[r_mask], reduction='mean')
        left_l1_loss = myloss(l_disp[l_mask], pseudo_l_gt[l_mask], l_weight[l_mask])/(l_weight[l_mask].sum()+1e-5)
        right_l1_loss = myloss(r_disp[r_mask], pseudo_r_gt[r_mask], r_weight[r_mask])/(r_weight[r_mask].sum()+1e-5)
        l1_loss= left_l1_loss+right_l1_loss
        loss_dict['{}_l1_loss'.format(idx)] = l1_loss
        loss.append(l1_loss)

        # return l1_loss, loss_dict

        # # compute total loss
        # if epoch >= only_recon_epoch:

        #     # compute left reconstruction loss
        #     recon_imgL = warp(imgR, l_disp)
        #     left_recon_loss = reconstruction_loss(recon_imgL, imgL, mask=l_mask_recon.repeat(1,3,1,1))

        #     # compte right reconstruction loss
        #     recon_imgR_ast = warp(imgL_ast, r_disp_ast)
        #     recon_imgR = recon_imgR_ast.flip(3)
        #     right_recon_loss = reconstruction_loss(recon_imgR, imgR, mask=r_mask_recon.repeat(1,3,1,1))

        #     recon_loss= left_recon_loss + right_recon_loss
        #     loss_dict["recon_loss"] = recon_loss

        #     # compute left disparity smoothness loss
        #     left_smth_loss = compute_grad2_smoothness_loss(l_disp/20, imgL, 1.0)
        #     # compute right disparity smoothness loss
        #     right_smth_loss = compute_grad2_smoothness_loss(r_disp/20, imgR, 1.0)

        #     smth_loss = left_smth_loss + right_smth_loss
        #     loss_dict['smth_loss'] = smth_loss

        #     return l1_loss+20*smth_loss+recon_loss*(l1_loss.detach()/recon_loss.detach()), loss_dict

        #     # compute left-right consistency loss
        #     r2l_disp = warp(r_disp, l_disp)
        #     l_disp_ast = l_disp.flip(3) 
        #     l2r_disp_ast = warp(l_disp_ast, r_disp_ast)

        #     l2r_disp = l2r_disp_ast.flip(3)

        #     lr_right_loss = torch.mean(torch.abs(l_disp[:, :, :, 75:575] - r2l_disp[:, :, :, 75:575])[l_mask_noc[:, :, :, 75:575]])
        #     lr_left_loss = torch.mean(torch.abs(r_disp[:, :, :, 0:500] - l2r_disp[:, :, :, 0:500])[r_mask_noc[:, :, :, 0:500]])
        #     lr_loss = lr_left_loss + lr_right_loss

        #     loss_dict['smth_loss'] = smth_loss
        #     loss_dict['lr_loss'] = lr_loss

        #     smth_lr_loss= smth_loss_weight * smth_loss + lr_loss_weight * lr_loss
        #     loss = recon_loss +  smth_lr_loss
        #     return loss,loss_dict
        # loss = recon_loss 
    loss = sum([loss[i]*weight[i] for i in range(len(loss))])/sum(weight)
    return loss,loss_dict

def train():

    for epoch_idx in range(start_epoch, args.epochs):

        # learning rate
        adjust_learning_rate(optimizer, epoch_idx, args.lr, args.lrepochs)
        print("setting learning rate to {}".format(optimizer.param_groups[0]['lr']))
        
        # training
        avg_train_scalars = AverageMeterDict()
        with tqdm(total=len(TrainImgLoader),desc="Train epoch {}/{}".format(epoch_idx,args.epochs)) as pbar:
            for batch_idx, sample in enumerate(TrainImgLoader):
                start_time = time.time()
                loss, scalar_outputs = train_sample(sample, epoch_idx)
                avg_train_scalars.update(scalar_outputs)
                del scalar_outputs 
                pbar.update(1)
                pbar.set_postfix({'train loss':'{:.3f}'.format(loss),'time':'{:.3f}'.format(time.time() - start_time)})
        avg_train_scalars = avg_train_scalars.mean()

        # save training data
        save_scalars(logger, 'fulltrain', avg_train_scalars, (epoch_idx + 1))
        save_scalars(logger, 'fulltrain', {'lr':optimizer.param_groups[0]['lr']}, (epoch_idx + 1))
        with open(os.path.join(args.logdir,'train_result.txt'),'a') as file:
            file.write(f'epoch_idx:{epoch_idx+1}\n')
            for k,v in avg_train_scalars.items():
                file.write(f'{k}:{v}\n')
            file.write('lr:{}\n\n'.format(optimizer.param_groups[0]['lr']))
        gc.collect()


        # testing
        avg_test_scalars = AverageMeterDict()
        with tqdm(total=len(TestImgLoader),desc="Test epoch {}/{}".format(epoch_idx,args.epochs)) as pbar:
            for batch_idx, sample in enumerate(TestImgLoader):    
                start_time = time.time()
                loss, scalar_outputs = test_sample(sample)
                avg_test_scalars.update(scalar_outputs)
                del scalar_outputs 
                pbar.update(1)
                pbar.set_postfix({'test loss':'{:.3f}'.format(loss),'time':'{:.3f}'.format(time.time() - start_time)})
        avg_test_scalars = avg_test_scalars.mean()

        save_scalars(logger, 'fulltest', avg_test_scalars, (epoch_idx + 1))
        with open(os.path.join(args.logdir,'test_result.txt'),'a') as file:
            file.write(f'epoch_idx:{epoch_idx+1}\n')
            for k,v in avg_test_scalars.items():
                file.write(f'{k}:{v}\n')
            file.write('\n')
        print("avg_test_scalars", avg_test_scalars)
        gc.collect() 
               
        # saving checkpoints
        if (epoch_idx + 1) % args.save_freq == 0:
            checkpoint_data = {'epoch': epoch_idx, 'model': model.state_dict(), 'optimizer': optimizer.state_dict()}
            torch.save(checkpoint_data, "{}/checkpoint_{:0>6}.ckpt".format(args.logdir, epoch_idx))

            #ckpt通信
            # torch.save(checkpoint_data, "./temp_sf/checkpoint_{:0>6}.ckpt".format(epoch_idx))

def train_sample(sample, epoch):
    model.train()
    imgL, imgR = sample['left'], sample['right']
    if torch.cuda.is_available() and args.cuda:
        imgL = imgL.cuda()
        imgR = imgR.cuda()
        # disp_gt = disp_gt.cuda()

    optimizer.zero_grad()
    loss, loss_dict = compute_loss(imgL, imgR, epoch, only_recon_epoch=25, smth_loss_weight=10, lr_loss_weight=0.1)
    if loss > 0:
        loss.backward()
        optimizer.step()
    scalar_outputs = {"loss": loss}
    scalar_outputs.update(loss_dict)
    return tensor2float(loss), tensor2float(scalar_outputs)


# test one sample
@make_nograd_func
def test_sample(sample):
    model.eval()
    imgL, imgR, disp_gt = sample['left'], sample['right'], sample['disparity']
    if torch.cuda.is_available() and args.cuda:
        imgL = imgL.cuda()
        imgR = imgR.cuda()
        disp_gt = disp_gt.cuda()

    disp_est = model(imgL, imgR)[0]
    # disp_est_r = model(imgR.flip(3), imgL.flip(3))[0].flip(2)
    # disp_est_ast = warp(disp_est_r.unsqueeze(1), disp_est.unsqueeze(1)).squeeze(1)

    # mask_consistency = (torch.abs((disp_est-disp_est_ast)/disp_est)<=0.01)
    # mask_consistency = torch.abs(disp_est-disp_est_ast)<3
    mask = (disp_gt < args.maxdisp) & (disp_gt > 0)

    # mask = (disp_gt < args.maxdisp) & (disp_gt > 0)

    # mask_cout = torch.mean(mask_consistency.int().float())
    

    if mask.float().mean()<0.01:
        loss=torch.tensor(0, dtype=torch.float32, device=disp_gt.device)
    else:
        loss = F.smooth_l1_loss(disp_est[mask], disp_gt[mask], reduction='mean')

    scalar_outputs = {"loss": loss}
    scalar_outputs["EPE"] = [EPE_metric(disp_est, disp_gt, mask)]
    scalar_outputs["D1"] = [D1_metric(disp_est, disp_gt, mask)]
    scalar_outputs["Thres1"] = [Thres_metric(disp_est, disp_gt, mask, 1.0)]
    scalar_outputs["Thres2"] = [Thres_metric(disp_est, disp_gt, mask, 2.0)]
    scalar_outputs["Thres3"] = [Thres_metric(disp_est, disp_gt, mask, 3.0)]

    # scalar_outputs['mask_cout'] = mask_cout

    # disp_est = disp_est*mask_consistency.int()
    return tensor2float(loss), tensor2float(scalar_outputs)


if __name__ == '__main__':
    cudnn.benchmark = True
    # os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

    parser = argparse.ArgumentParser(description='Stereo Matching')
    parser.add_argument('--maxdisp', type=int, default=192, help='maximum disparity')

    parser.add_argument('--dataset', default='kitti_raw', help='dataset name', choices=__datasets__.keys())
    parser.add_argument('--testdataset', default='kitti', help='dataset for the per-epoch test', choices=__datasets__.keys())
    parser.add_argument('--datapath', default="../Datasets/KITTI_raw", help='data path')
    parser.add_argument('--datapath_another', default="../Datasets/KITTI_raw", help='data path')
    parser.add_argument('--trainlist', default='filenames/kitti_train_files_2024-12-09.txt', help='training list')
    parser.add_argument('--testlist',default='filenames/kitti_val_files_2024-12-09.txt', help='testing list')
    parser.add_argument('--batch_size', type=int, default=12, help='training batch size')
    parser.add_argument('--test_batch_size', type=int, default=4, help='testing batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='num_workers')

    parser.add_argument('--lr', type=float, default=0.0005, help='base learning rate')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train')
    parser.add_argument('--lrepochs',default="200:10", type=str,  help='the epochs to decay lr: the downscale rate')

    parser.add_argument('--logdir',default='./log_train', help='the directory to save logs and checkpoints')
    parser.add_argument('--loadtchckpt', default='./pretrained_model/pretrained_model_sceneflow.ckpt',help='load the weights from a specific checkpoint')
    parser.add_argument('--loadtchckpt2', default='./pretrained_model/pretrained_model_sceneflow.ckpt',help='load the weights from a specific checkpoint')
    parser.add_argument('--loadstuckpt', default='./pretrained_model/pretrained_model_sceneflow.ckpt',help='load the weights from a specific checkpoint')

    parser.add_argument('--resume', action='store_true', help='continue training the model')
    parser.add_argument('--seed', type=int, default=42, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--agree_tau', type=float, default=1.0,
                        help='both teachers within this many px are averaged; otherwise the '
                             'fine-tuned teacher is kept unless the source residual is smaller')
    parser.add_argument('--conf_margin', type=float, default=0.1,
                        help='switch to the source teacher only if its photometric residual '
                             'is smaller than the fine-tuned one by this margin')
    # parser.add_argument('--summary_freq', type=int, default=100, help='the frequency of saving summary')
    parser.add_argument('--save_freq', type=int, default=1, help='the frequency of saving checkpoint')
    parser.add_argument('--cuda', default=True, action='store_true', help='use cuda to train the model')

    parser.add_argument('--finetune', default=False, action='store_true', help='load pretrained model to train the model')


    # parser.add_argument('--only_disp4', default=False, action='store_true',  help='only train disp4 weights')
    # parser.add_argument('--freezen_disp4', default=False, action='store_true',  help='freeze disp4 weights parameters')
    # parser.add_argument('--whole_with_ckpt', default=False, action='store_true',  help='train the whole model with ckpt')
    # parser.add_argument('--mode', default='RGB', help='train data color, RGB or L')

    # parse arguments, set seeds
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and args.cuda:
        torch.cuda.manual_seed(args.seed)

    # dataset, dataloader
    StereoDataset = __datasets__[args.dataset]
    if args.dataset=='kitti' or args.dataset=='kitti_aug':
        train_dataset = StereoDataset(args.datapath, args.datapath_another, args.trainlist, True)
    else:
        train_dataset = StereoDataset(args.datapath, args.trainlist, True)
    TrainImgLoader = DataLoader(train_dataset, args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    
    _sf = os.environ.get("SCENEFLOW", "data/datasets/SceneFlow")
    if args.testdataset == 'kitti':
        test_dataset = __datasets__['kitti'](os.path.join(_sf, "kitti15"), os.path.join(_sf, "kitti12"), args.testlist, False)
    else:
        test_dataset = __datasets__[args.testdataset](args.datapath, args.testlist, False)
    TestImgLoader = DataLoader(test_dataset, args.test_batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)

    # model
    from models.gwcnet.gwcnet import GwcNet_G as stereonet
    model = stereonet(192)
    model = nn.DataParallel(model)
    if torch.cuda.is_available() and args.cuda:
        model.cuda()

    teacher_model = stereonet(192)
    teacher_model = nn.DataParallel(teacher_model)
    if torch.cuda.is_available() and args.cuda:
        teacher_model.cuda()

    teacher_model_another = stereonet(192)
    teacher_model_another = nn.DataParallel(teacher_model_another)
    if torch.cuda.is_available() and args.cuda:
        teacher_model_another.cuda()

    # optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    # create summary logger
    os.makedirs(args.logdir, exist_ok=True)
    if not args.resume:
        args.logdir=os.path.join(args.logdir,time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime()))
    logger = SummaryWriter(args.logdir)


    #保存命令行参数
    with open(os.path.join(args.logdir,'config.txt'),'a') as file:
        for k,v in vars(args).items():
            file.write(f'{k}:{v}\n')
        file.write('\n')

    # #保存模型文件
    # shutil.copy(stereonet.__file__,args.logdir)
    shutil.copy(__file__,args.logdir)

    #加载参数
    print("loading teacher model {}".format(args.loadtchckpt))
    state_dict = _torch_load(args.loadtchckpt)
    teacher_model.load_state_dict(state_dict['model'])
    teacher_model.eval()

    print("loading another teacher model {}".format(args.loadtchckpt2))
    state_dict = _torch_load(args.loadtchckpt2)
    teacher_model_another.load_state_dict(state_dict['model'])
    teacher_model_another.eval()

    if args.finetune:
        print("loading student model {}".format(args.loadstuckpt))
        state_dict = _torch_load(args.loadstuckpt)
        # model_dict = model.state_dict()
        # pre_dict = {k: v for k, v in state_dict['model'].items() if k in model_dict and model_dict[k].shape==state_dict['model'][k].shape}
        # model_dict.update(pre_dict) 
        model.load_state_dict(state_dict['model'])

    
    # load parameters
    start_epoch = 0
    if args.resume:
        # find all checkpoints file and sort according to epoch id
        all_saved_ckpts = []
        if os.path.isdir(args.logdir):
            all_saved_ckpts = [fn for fn in os.listdir(args.logdir) if fn.endswith(".ckpt")]
        all_saved_ckpts = sorted(all_saved_ckpts, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        if all_saved_ckpts:
            loadckpt = os.path.join(args.logdir, all_saved_ckpts[-1])
            print("loading the lastest model in logdir: {}".format(loadckpt))
            state_dict = _torch_load(loadckpt)
            model.load_state_dict(state_dict['model'])
            optimizer.load_state_dict(state_dict['optimizer'])
            start_epoch = state_dict['epoch'] + 1
        else:
            print("resume requested but no checkpoint found; starting from scratch")

    print("start at epoch {}".format(start_epoch))

    #train 全局变量
    averageRatio = 0
    iterCount = 0

    train()