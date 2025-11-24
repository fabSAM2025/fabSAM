_base_ = [
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/models/deeplabv3plus_r50-d8.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/datasets/AI4s_tif.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/default_runtime.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/schedules/schedule_80k.py'
]
crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(num_classes=2,
        loss_decode=dict(
            type='FocalLoss', loss_weight=1.0)),
    auxiliary_head=dict(num_classes=2,
        loss_decode=dict(
            type='FocalLoss', loss_weight=1.0)))
            #type='DiceLoss', use_sigmoid=True, loss_weight=0.4)))
optimizer = dict(type='SGD', lr=0.004, momentum=0.9, weight_decay=0.0001)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)
