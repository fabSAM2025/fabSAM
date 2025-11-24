import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry, SamPredictor
from segment_anything.utils.transforms import ResizeLongestSide
import torchvision.transforms as transforms
from mmseg.apis import init_model, inference_model
import mmcv

class BDeeplabv3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def setup(self):
        # self.deeplab = init_model(self.cfg.deeplab.config_path, self.cfg.deeplab.checkpoint)
        # self.deeplab.train()
        #self.checkpoint = "/root/xyf/semantic segmentation MMseg/mmsegmentation/work_dirs/danet_r50-d8_4xb4-80k_AI4b_tif-256x256/iter_80000.pth"
        #self.config = "/root/xyf/semantic segmentation MMseg/mmsegmentation/work_dirs/danet_r50-d8_4xb4-80k_AI4b_tif-256x256/danet_r50-d8_4xb4-80k_AI4b_tif-256x256.py"
        self.checkpoint = self.cfg.deeplab.checkpoint
        self.config = self.cfg.deeplab.config_path
        self.deeplabv3 = init_model(self.config, self.checkpoint)
        self.deeplabv3.eval()
        # if self.cfg.deeplab.freeze.backbone:
        #             for param in self.deeplab.backbone.parameters():
        #                 param.requires_grad = False
        #             for param in self.deeplab.decode_head.parameters():
        #                 param.requires_grad = False
        #             for param in self.deeplab.auxiliary_head.parameters():
        #                 param.requires_grad = False

    def forward(self, images, pre_masks):
        #images: Tensor in (N,C,H,W)
        #return pred_mask & pred_logit: List
        pred_mask= []
        pred_logit=[]
        for image in images:
            image = image.cpu().numpy().transpose(1,2,0)
            result = inference_model(self.deeplabv3, image)
            pred_mask.append(result.pred_sem_seg.data)
            pred_logit.append(result.seg_logits.data[1,:,:])
        return pred_mask, pred_logit
       
        



