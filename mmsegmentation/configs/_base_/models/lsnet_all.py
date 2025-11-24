norm_cfg = dict(type='SyncBN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    # mean=[47.126, 52.149, 33.347],
    # std=[36.678, 25.168, 20.205],
    bgr_to_rgb=False,
    pad_val=0,
    seg_pad_val=255)
model = dict(
    pretrained=None,
    type='EncoderDecoder',
    backbone=dict(
        type='lsnet_b',
        style='pytorch',
        pretrained= 'pretrain/lsnet_b.pth',
        frozen_stages=-1,
    ),
    neck=dict(
        type='LSNetFPN',
        in_channels=[128, 256, 384, 512],
        out_channels=256,
        num_outs=4,
        # num_extra_trans_convs=1,
        ),
    decode_head=dict(num_classes=150))