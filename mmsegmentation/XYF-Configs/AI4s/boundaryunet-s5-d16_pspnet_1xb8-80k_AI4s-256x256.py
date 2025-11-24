_base_ = [
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/models/pspnet_unet_s5-d16.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/datasets/AI4b_tif.py',
     '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/default_runtime.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/schedules/schedule_80k.py'
]
crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(num_classes=2,
        loss_decode=[dict(type='DiceLoss', loss_name='loss_dice', use_sigmoid=True, loss_weight=3.0),
            dict(type='FocalLoss', loss_name='loss_Focal', gamma=2.0, alpha=0.75, loss_weight=20.0)
            ]),
    auxiliary_head=dict(num_classes=2,
        loss_decode=[dict(type='DiceLoss', loss_name='loss_dice', use_sigmoid=True, loss_weight=3.0),
            dict(type='FocalLoss', loss_name='loss_Focal', gamma=2.0, alpha=0.75, loss_weight=20.0)
            ]),
    test_cfg=dict(mode='whole'))
optimizer = dict(type='SGD', lr=0.004, momentum=0.9, weight_decay=0.0001)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)
