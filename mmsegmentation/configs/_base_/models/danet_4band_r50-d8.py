# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[47.126, 52.149, 33.347], #mean=[3261.03, 524.81, 766.41, 513.02],
    std=[36.678, 25.168, 20.205], #std=[1353.53, 465.44, 437.63, 442.62],    
    bgr_to_rgb=False,   #True
    pad_val=0,
    seg_pad_val=255)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained='open-mmlab://resnet50_v1c',    #'open-mmlab://resnet50_v1c'
    backbone=dict(
        type='ResNetV1c',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    decode_head=dict(
        type='DAHead',
        in_channels=2048,
        in_index=3,
        channels=512,
        pam_channels=64,
        dropout_ratio=0.2,  #0.1
        num_classes=2,  #19
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='DiceLoss', use_sigmoid=True, loss_weight=1.0)),  #CrossEntropyLoss
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=1024,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.2,  #0.1
        num_classes=2,  #19
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='DiceLoss', use_sigmoid=True, loss_weight=0.4)),  #CrossEntropyLossn
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
