# Modified by the VSS-UNet authors.
# Adapted from VM-UNet (https://github.com/JCruan519/VM-UNet).
# See LICENSE for license information.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torchvision.transforms.functional as TF
import numpy as np
import os
import math
import random
import logging
import logging.handlers
from matplotlib import pyplot as plt
from PIL import Image

from scipy.ndimage import zoom
import SimpleITK as sitk
from medpy import metric
import cv2


def set_seed(seed):
    # for hash
    os.environ['PYTHONHASHSEED'] = str(seed)
    # for python and numpy
    random.seed(seed)
    np.random.seed(seed)
    # for cpu gpu
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # for cudnn
    cudnn.benchmark = False
    cudnn.deterministic = True


def get_logger(name, log_dir):
    '''
    Args:
        name(str): name of logger
        log_dir(str): path of log
    '''

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    info_name = os.path.join(log_dir, '{}.info.log'.format(name))
    info_handler = logging.handlers.TimedRotatingFileHandler(info_name,
                                                             when='D',
                                                             encoding='utf-8')
    info_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(message)s',
                                  datefmt='%Y-%m-%d %H:%M:%S')

    info_handler.setFormatter(formatter)

    logger.addHandler(info_handler)

    return logger


def log_config_info(config, logger):
    config_dict = config.__dict__
    log_info = f'#----------Config info----------#'
    logger.info(log_info)
    for k, v in config_dict.items():
        if k[0] == '_':
            continue
        else:
            log_info = f'{k}: {v},'
            logger.info(log_info)



def get_optimizer(config, model):
    assert config.opt in ['Adadelta', 'Adagrad', 'Adam', 'AdamW', 'Adamax', 'ASGD', 'RMSprop', 'Rprop', 'SGD'], 'Unsupported optimizer!'

    if config.opt == 'Adadelta':
        return torch.optim.Adadelta(
            model.parameters(),
            lr = config.lr,
            rho = config.rho,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Adagrad':
        return torch.optim.Adagrad(
            model.parameters(),
            lr = config.lr,
            lr_decay = config.lr_decay,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Adam':
        return torch.optim.Adam(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay,
            amsgrad = config.amsgrad
        )
    elif config.opt == 'AdamW':
        return torch.optim.AdamW(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay,
            amsgrad = config.amsgrad
        )
    elif config.opt == 'Adamax':
        return torch.optim.Adamax(
            model.parameters(),
            lr = config.lr,
            betas = config.betas,
            eps = config.eps,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'ASGD':
        return torch.optim.ASGD(
            model.parameters(),
            lr = config.lr,
            lambd = config.lambd,
            alpha  = config.alpha,
            t0 = config.t0,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'RMSprop':
        return torch.optim.RMSprop(
            model.parameters(),
            lr = config.lr,
            momentum = config.momentum,
            alpha = config.alpha,
            eps = config.eps,
            centered = config.centered,
            weight_decay = config.weight_decay
        )
    elif config.opt == 'Rprop':
        return torch.optim.Rprop(
            model.parameters(),
            lr = config.lr,
            etas = config.etas,
            step_sizes = config.step_sizes,
        )
    elif config.opt == 'SGD':
        return torch.optim.SGD(
            model.parameters(),
            lr = config.lr,
            momentum = config.momentum,
            weight_decay = config.weight_decay,
            dampening = config.dampening,
            nesterov = config.nesterov
        )
    else: # default opt is SGD
        return torch.optim.SGD(
            model.parameters(),
            lr = 0.01,
            momentum = 0.9,
            weight_decay = 0.05,
        )


def get_scheduler(config, optimizer):
    assert config.sch in ['StepLR', 'MultiStepLR', 'ExponentialLR', 'CosineAnnealingLR', 'ReduceLROnPlateau',
                        'CosineAnnealingWarmRestarts', 'WP_MultiStepLR', 'WP_CosineLR'], 'Unsupported scheduler!'
    if config.sch == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size = config.step_size,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'MultiStepLR':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones = config.milestones,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'ExponentialLR':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma = config.gamma,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'CosineAnnealingLR':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max = config.T_max,
            eta_min = config.eta_min,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode = config.mode, 
            factor = config.factor, 
            patience = config.patience, 
            threshold = config.threshold, 
            threshold_mode = config.threshold_mode, 
            cooldown = config.cooldown, 
            min_lr = config.min_lr, 
            eps = config.eps
        )
    elif config.sch == 'CosineAnnealingWarmRestarts':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0 = config.T_0,
            T_mult = config.T_mult,
            eta_min = config.eta_min,
            last_epoch = config.last_epoch
        )
    elif config.sch == 'WP_MultiStepLR':
        lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else config.gamma**len(
                [m for m in config.milestones if m <= epoch])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)
    elif config.sch == 'WP_CosineLR':
        lr_func = lambda epoch: epoch / config.warm_up_epochs if epoch <= config.warm_up_epochs else 0.5 * (
                math.cos((epoch - config.warm_up_epochs) / (config.epochs - config.warm_up_epochs) * math.pi) + 1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)

    return scheduler



def save_imgs(img, msk, msk_pred, i, save_path, datasets, threshold=0.5, test_data_name=None):
    img = img.squeeze(0).permute(1,2,0).detach().cpu().numpy()
    img = img / 255. if img.max() > 1.1 else img
    if datasets == 'retinal':
        msk = np.squeeze(msk, axis=0)
        msk_pred = np.squeeze(msk_pred, axis=0)
    else:
        msk = np.where(np.squeeze(msk, axis=0) > 0.5, 1, 0)
        msk_pred = np.where(np.squeeze(msk_pred, axis=0) > threshold, 1, 0) 

    plt.figure(figsize=(7,15))

    plt.subplot(3,1,1)
    plt.imshow(img)
    plt.axis('off')

    plt.subplot(3,1,2)
    plt.imshow(msk, cmap= 'gray')
    plt.axis('off')

    plt.subplot(3,1,3)
    plt.imshow(msk_pred, cmap = 'gray')
    plt.axis('off')

    if test_data_name is not None:
        save_path = save_path + test_data_name + '_'
    plt.savefig(save_path + str(i) +'.png')
    plt.close()
    


class BCELoss(nn.Module):
    def __init__(self):
        super(BCELoss, self).__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, pred, target):
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)

        return self.bceloss(pred_, target_)


class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, pred, target):
        smooth = 1
        size = pred.size(0)

        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        intersection = pred_ * target_
        dice_score = (2 * intersection.sum(1) + smooth)/(pred_.sum(1) + target_.sum(1) + smooth)
        dice_loss = 1 - dice_score.sum()/size

        return dice_loss
    

class nDiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(nDiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


class CeDiceLoss(nn.Module):
    def __init__(self, num_classes, loss_weight=[0.4, 0.6]):
        super(CeDiceLoss, self).__init__()
        self.celoss = nn.CrossEntropyLoss()
        self.diceloss = nDiceLoss(num_classes)
        self.loss_weight = loss_weight
    
    def forward(self, pred, target):
        loss_ce = self.celoss(pred, target[:].long())
        loss_dice = self.diceloss(pred, target, softmax=True)
        loss = self.loss_weight[0] * loss_ce + self.loss_weight[1] * loss_dice
        return loss


class BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(BceDiceLoss, self).__init__()
        self.bce = BCELoss()
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        bceloss = self.bce(pred, target)
        diceloss = self.dice(pred, target)

        loss = self.wd * diceloss + self.wb * bceloss
        return loss
    

class GT_BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super(GT_BceDiceLoss, self).__init__()
        self.bcedice = BceDiceLoss(wb, wd)

    def forward(self, gt_pre, out, target):
        bcediceloss = self.bcedice(out, target)
        gt_pre5, gt_pre4, gt_pre3, gt_pre2, gt_pre1 = gt_pre
        gt_loss = self.bcedice(gt_pre5, target) * 0.1 + self.bcedice(gt_pre4, target) * 0.2 + self.bcedice(gt_pre3, target) * 0.3 + self.bcedice(gt_pre2, target) * 0.4 + self.bcedice(gt_pre1, target) * 0.5
        return bcediceloss + gt_loss



class myToTensor:
    def __init__(self):
        pass
    def __call__(self, data):
        image, mask = data
        # 确保输入是numpy数组
        if not isinstance(image, np.ndarray):
            image = np.array(image)
        if not isinstance(mask, np.ndarray):
            mask = np.array(mask)
            
        # 确保数据类型正确
        image = image.astype(np.float32)
        mask = mask.astype(np.float32)
        
        return torch.tensor(image).permute(2,0,1), torch.tensor(mask).permute(2,0,1)
       

class myResize:
    def __init__(self, size_h=256, size_w=256):
        self.size_h = size_h
        self.size_w = size_w
    def __call__(self, data):
        image, mask = data
        # 兼容numpy和PIL格式
        if isinstance(image, np.ndarray):
            from PIL import Image
            image_pil = Image.fromarray(image.astype(np.uint8))
            mask_pil = Image.fromarray(mask.squeeze().astype(np.uint8)) if mask.ndim == 3 else Image.fromarray(mask.astype(np.uint8))
            
            image_resized = TF.resize(image_pil, [self.size_h, self.size_w])
            mask_resized = TF.resize(mask_pil, [self.size_h, self.size_w], interpolation=TF.InterpolationMode.NEAREST)
            
            image = np.array(image_resized)
            mask = np.array(mask_resized)
            if mask.ndim == 2:
                mask = mask[..., np.newaxis]
        else:
            image = TF.resize(image, [self.size_h, self.size_w])
            mask = TF.resize(mask, [self.size_h, self.size_w], interpolation=TF.InterpolationMode.NEAREST)
        return image, mask
       

class myRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            # 兼容numpy和PIL格式
            if isinstance(image, np.ndarray):
                image = np.flip(image, axis=1)
                mask = np.flip(mask, axis=1)
            else:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
        return image, mask
            

class myRandomVerticalFlip:
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            # 兼容numpy和PIL格式
            if isinstance(image, np.ndarray):
                image = np.flip(image, axis=0)
                mask = np.flip(mask, axis=0)
            else:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
        return image, mask


class myRandomRotation:
    def __init__(self, p=0.5, degree=[0,360]):
        self.p = p
        self.degree = degree
    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            angle = random.uniform(self.degree[0], self.degree[1])
            # 兼容numpy和PIL格式
            if isinstance(image, np.ndarray):
                from scipy import ndimage
                image = ndimage.rotate(image, angle, reshape=False, order=1)
                mask = ndimage.rotate(mask, angle, reshape=False, order=0)
            else:
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle)
        return image, mask 


class myNormalize:
    def __init__(self, data_name, train=True):
        if data_name == 'isic18':
            if train:
                self.mean = 157.561
                self.std = 26.706
            else:
                self.mean = 149.034
                self.std = 32.022
        elif data_name == 'isic17':
            if train:
                self.mean = 159.922
                self.std = 28.871
            else:
                self.mean = 148.429
                self.std = 25.748
        elif data_name == 'isic18_82':
            if train:
                self.mean = 156.2899
                self.std = 26.5457
            else:
                self.mean = 149.8485
                self.std = 35.3346
            
    def __call__(self, data):
        img, msk = data
        # 确保输入是numpy数组
        if not isinstance(img, np.ndarray):
            img = np.array(img)
        if not isinstance(msk, np.ndarray):
            msk = np.array(msk)
            
        img_normalized = (img-self.mean)/self.std
        img_normalized = ((img_normalized - np.min(img_normalized)) 
                            / (np.max(img_normalized)-np.min(img_normalized))) * 255.
        return img_normalized, msk
    


from thop import profile		 ## 导入thop模块
def cal_params_flops(model, size, logger):
    input = torch.randn(1, 3, size, size).cuda()
    flops, params = profile(model, inputs=(input,))
    print('flops',flops/1e9)			## 打印计算量
    print('params',params/1e6)			## 打印参数量

    total = sum(p.numel() for p in model.parameters())
    print("Total params: %.2fM" % (total/1e6))
    logger.info(f'flops: {flops/1e9}, params: {params/1e6}, Total params: : {total/1e6:.4f}')






def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0 and gt.sum()>0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    elif pred.sum() > 0 and gt.sum()==0:
        return 1, 0
    else:
        return 0, 0



def test_single_volume(image, label, net, classes, patch_size=[256, 256], 
                    test_save_path=None, case=None, z_spacing=1, val_or_test=False):
    image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
    if len(image.shape) == 3:
        prediction = np.zeros_like(label)
        for ind in range(image.shape[0]):
            slice = image[ind, :, :]
            x, y = slice.shape[0], slice.shape[1]
            if x != patch_size[0] or y != patch_size[1]:
                slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=3)
            input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()
            net.eval()
            with torch.no_grad():
                outputs = net(input)
                out = torch.argmax(torch.softmax(outputs, dim=1), dim=1).squeeze(0)
                out = out.cpu().detach().numpy()
                if x != patch_size[0] or y != patch_size[1]:
                    pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
                else:
                    pred = out
                prediction[ind] = pred
    else:
        input = torch.from_numpy(image).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(net(input), dim=1), dim=1).squeeze(0)
            prediction = out.cpu().detach().numpy()
    # === 针对切片的多类别精细后处理 ===
    print("config.num_classes:", classes)
    print("prediction.shape:", prediction.shape)
    print("prediction dtype:", prediction.dtype)
    print("prediction unique values:", np.unique(prediction))
    kernel_sizes = [3, 5, 3, 3, 5, 7, 3, 3, 7]
    min_sizes = [0, 100, 50, 50, 100, 200, 50, 50, 200]
    processed_prediction = np.zeros_like(prediction)
    for i in range(prediction.shape[0]):  # 遍历每个切片
        slice_pred = prediction[i]
        slice_processed = np.zeros_like(slice_pred)
        for c in range(classes):
            mask = (slice_pred == c).astype(np.uint8)
            mask = postprocess_mask(mask, kernel_size=kernel_sizes[c])
            # 连通域分析
            if min_sizes[c] > 0:
                nb_components, output, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
                sizes = stats[1:, -1]
                nb_components = nb_components - 1
                new_mask = np.zeros(output.shape, dtype=np.uint8)
                for j in range(0, nb_components):
                    if sizes[j] >= min_sizes[c]:
                        new_mask[output == j + 1] = 1
                mask = new_mask
            slice_processed[mask == 1] = c
        processed_prediction[i] = slice_processed
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(processed_prediction == i, label == i))
    return metric_list


class myRandomScale:
    def __init__(self, scale_range=(0.9, 1.1), p=0.2):
        self.scale_range = scale_range
        self.p = p

    def __call__(self, data):
        image, mask = data
        if random.random() < self.p:
            scale = random.uniform(*self.scale_range)
            # 获取原始尺寸
            if isinstance(image, np.ndarray):
                h, w = image.shape[:2]
            else:
                h, w = image.size[::-1]  # PIL Image的size是(w, h)
            
            new_h, new_w = int(h * scale), int(w * scale)
            
            # 兼容PIL和numpy
            if isinstance(image, np.ndarray):
                from PIL import Image
                image_pil = Image.fromarray(image.astype(np.uint8))
                if mask.ndim == 3 and mask.shape[2] == 1:
                    mask_pil = Image.fromarray(mask.squeeze(-1).astype(np.uint8))
                else:
                    mask_pil = Image.fromarray(mask.astype(np.uint8))
                
                # 执行缩放
                image_scaled = TF.resize(image_pil, (new_h, new_w))
                mask_scaled = TF.resize(mask_pil, (new_h, new_w), interpolation=TF.InterpolationMode.NEAREST)
                
                # 再resize回原始大小
                image_resized = TF.resize(image_scaled, (h, w))
                mask_resized = TF.resize(mask_scaled, (h, w), interpolation=TF.InterpolationMode.NEAREST)
                
                # 转回numpy
                image = np.array(image_resized)
                mask = np.array(mask_resized)
                if mask.ndim == 2:
                    mask = mask[..., np.newaxis]
            else:
                # 执行缩放
                image = TF.resize(image, (new_h, new_w))
                mask = TF.resize(mask, (new_h, new_w), interpolation=TF.InterpolationMode.NEAREST)
                
                # 再resize回原始大小
                image = TF.resize(image, (h, w))
                mask = TF.resize(mask, (h, w), interpolation=TF.InterpolationMode.NEAREST)
        
        return image, mask


class SimpleBoundaryLoss(nn.Module):
    """
    简化版Boundary Loss：只对前景（类别1）计算SDF，适用于二分类或主类别分割。
    显存消耗低，优化mean_hd95效果依然显著。
    """
    def __init__(self):
        super(SimpleBoundaryLoss, self).__init__()

    def forward(self, pred, target):
        # pred: (B, C, H, W) logits，target: (B, H, W) 或 (B, 1, H, W)
        B, C, H, W = pred.shape
        if target.dim() == 4 and target.size(1) == 1:
            target = target.squeeze(1)  # (B, H, W)
        # 只对前景类别（1）计算SDF
        with torch.no_grad():
            fg_mask = (target == 1).float()
            fg_mask = fg_mask.cpu().numpy()
            from scipy.ndimage import distance_transform_edt as edt
            sdf = np.zeros_like(fg_mask, dtype=np.float32)
            for b in range(fg_mask.shape[0]):
                posmask = fg_mask[b] > 0.5
                negmask = ~posmask
                sdf[b] = edt(negmask) - edt(posmask)
            sdf = torch.from_numpy(sdf).to(pred.device)
        if C > 1:
            pred_soft = torch.softmax(pred, dim=1)[:, 1]  # 只取前景类别概率 (B, H, W)
        else:
            pred_soft = torch.sigmoid(pred).squeeze(1)   # (B, H, W)
        loss = (pred_soft * sdf).abs().mean()
        return loss


def postprocess_mask(mask, kernel_size=3):
    """
    对分割mask进行形态学开闭运算后处理，去除伪影、平滑边界。
    mask: numpy array, 0/1或0/255
    kernel_size: 卷积核大小，默认3
    返回处理后的mask（同shape）
    """
    mask = (mask > 0.5).astype(np.uint8)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def postprocess_mask_advanced(mask, kernel_size=3, min_size=0):
    """
    mask: numpy array, 0/1或0/255
    kernel_size: 形态学操作卷积核大小
    min_size: 连通域最小面积（小于该面积的区域会被去除）
    返回处理后的mask（同shape）
    """
    mask = (mask > 0.5).astype(np.uint8)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if min_size > 0:
        nb_components, output, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        sizes = stats[1:, -1]
        nb_components = nb_components - 1
        new_mask = np.zeros(output.shape, dtype=np.uint8)
        for i in range(0, nb_components):
            if sizes[i] >= min_size:
                new_mask[output == i + 1] = 1
        mask = new_mask
    return mask

def postprocess_multiclass_mask(mask, kernel_sizes=None, min_sizes=None):
    """
    mask: numpy array, shape=(H, W) 或 (C, H, W)
    kernel_sizes: dict或list，指定每个类别的kernel_size
    min_sizes: dict或list，指定每个类别的min_size
    返回处理后的mask，shape同输入
    """
    if mask.ndim == 2:
        mask = mask[np.newaxis, ...]
    C = mask.shape[0]
    processed = np.zeros_like(mask)
    for c in range(C):
        k = kernel_sizes[c] if kernel_sizes is not None else 3
        m = min_sizes[c] if min_sizes is not None else 0
        processed[c] = postprocess_mask_advanced(mask[c], kernel_size=k, min_size=m)
    if processed.shape[0] == 1:
        return processed[0]
    return processed