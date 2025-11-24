import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry, SamPredictor
from segment_anything.utils.transforms import ResizeLongestSide
import torchvision.transforms as transforms
from mmseg.apis import init_model, inference_model
import mmcv

class DLSAM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def setup(self):
        self.sam = sam_model_registry[self.cfg.sam.type](checkpoint=self.cfg.sam.checkpoint)

        #load decoder's dict
        # self.mask_decoder_state_dict = torch.load(self.cfg.sam.decoder_path).state_dict()
        self.mask_decoder_state_dict = torch.load(self.cfg.sam.decoder_path)
        self.mask_decoder_state_dict = self.sam.mask_decoder.state_dict()
        self.sam.mask_decoder.load_state_dict(self.mask_decoder_state_dict)

        self.transform = ResizeLongestSide(self.sam.image_encoder.img_size)
        #self.sam.image_encoder.img_size = 256
        self.sam.train()
        if self.cfg.sam.freeze.image_encoder:
            for param in self.sam.image_encoder.parameters():
                param.requires_grad = False
        if self.cfg.sam.freeze.prompt_encoder:
            for param in self.sam.prompt_encoder.parameters():
                param.requires_grad = False
        if self.cfg.sam.freeze.mask_decoder:
            for param in self.sam.freeze.mask_decoder:
                param.requires_grad = False

    def forward(self, images, pre_masks):
        _, _, H, W = images.shape
        #preprocess
        target_size = self.sam.image_encoder.img_size
        images = torch.stack([self.preprocess(x) for x in torch.unbind(images, dim=0)], dim=0)
        
        #image_encoder
        image_embeddings = self.sam.image_encoder(images)
        pred_masks = []
        ious = []
        for embedding, pre_mask in zip(image_embeddings, pre_masks):
            #prompt_encoder with pre_masks
            sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
                points=None,
                boxes=None,
                masks=pre_mask,
            )

            #mask_decoder
            low_res_masks, iou_predictions = self.sam.mask_decoder(
                image_embeddings=embedding.unsqueeze(0),
                image_pe=self.sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )

            masks = F.interpolate(
                low_res_masks,
                (self.sam.image_encoder.img_size, self.sam.image_encoder.img_size),
                mode="bilinear",
                align_corners=False,
             )
            masks = masks[..., :H, :W]
            original_size = (256,256)
            masks = F.interpolate(masks, original_size, mode="bilinear", align_corners=False)
            pred_masks.append(masks.squeeze(1))
            ious.append(iou_predictions)

        return pred_masks, ious

    def get_predictor(self):
        return SamPredictor(self.sam)

    def preprocess(self, image: torch.Tensor) -> torch.Tensor:
        # Normalize colors
        image = (image - self.sam.pixel_mean) / self.sam.pixel_std

        # Pad
        h, w = image.shape[-2:]
        padh = self.sam.image_encoder.img_size - h
        padw = self.sam.image_encoder.img_size - w
        image = F.pad(image, (0, padw, 0, padh))

        return image
       
        



