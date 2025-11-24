_base_ = [
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/models/lsnet.py', 
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/datasets/AI4b_tif.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/default_runtime.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/schedules/schedule_80k.py'
]
crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='lsnet_b',
        style='pytorch',
        img_size=256,
        embed_dims=[128, 256, 384, 512],
        depths=[4, 8, 25, 8],
    ),
    decode_head=dict(num_classes=2,
                     in_channels=512,
                     c1_in_channels=128),
    auxiliary_head=dict(num_classes=2,
                        in_channels=384))



# model = dict(
#     data_preprocessor=data_preprocessor,
#     decode_head=dict(num_classes=2),
#     auxiliary_head=dict(num_classes=2),
#     test_cfg=dict(mode='whole'))
# optimizer = dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001)
# optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)

# gpu_multiplier = 1

optimizer = dict(type='AdamW', lr=0.0001, weight_decay=0.0001)
# optimizer = dict(type='SGD', lr=0.004, momentum=0.9, weight_decay=0.0001)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)

# data = dict(
#     samples_per_gpu=2,
#     workers_per_gpu=2
# )

# runner = dict(max_iters=80000)

# checkpoint_config = dict(interval=4000)

# evaluation = dict(interval=4000)