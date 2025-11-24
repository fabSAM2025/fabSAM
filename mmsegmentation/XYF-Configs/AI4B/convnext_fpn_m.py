_base_ = [
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/models/convnext.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/datasets/AI4b_tif.py',
     '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/default_runtime.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/schedules/schedule_80k.py'
]
crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(num_classes=2),
    auxiliary_head=dict(num_classes=2),
    test_cfg=dict(mode='whole'))
# optimizer = dict(type='SGD', lr=0.004, momentum=0.9, weight_decay=0.0001)
optimizer = dict(type='AdamW', lr=0.001, weight_decay=0.0001)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)