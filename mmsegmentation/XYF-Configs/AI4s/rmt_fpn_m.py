_base_ = [
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/models/RMT_fpn.py', 
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/datasets/AI4s_tif.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/default_runtime.py',
    '/root/xyf/semantic segmentation MMseg/mmsegmentation/configs/_base_/schedules/schedule_80k.py'
]
crop_size = (256, 256)
data_preprocessor = dict(size=crop_size)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        embed_dims=[80, 160, 320, 512],
        depths=[4, 8, 25, 8],
        num_heads=[5, 5, 10, 16],
        init_values=[2, 2, 2, 2],
        heads_ranges=[5, 5, 6, 6],
        mlp_ratios=[4, 4, 3, 3],
        drop_path_rate=0.4,
        chunkwise_recurrents=[True, True, True, False],
        layerscales=[False, False, True, True],
        layer_init_values=1e-6,
        out_indices = (0, 1, 2, 3)
    ),
    neck=dict(
        type='FPN',
        in_channels=[80, 160, 320, 512],
        out_channels=256,
        num_outs=4),
    decode_head=dict(num_classes=2,loss_decode=dict(
            type='FocalLoss', loss_weight=1.0, use_sigmoid=True)))



# model = dict(
#     data_preprocessor=data_preprocessor,
#     decode_head=dict(num_classes=2),
#     auxiliary_head=dict(num_classes=2),
#     test_cfg=dict(mode='whole'))
# optimizer = dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001)
# optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)

# gpu_multiplier = 1

# optimizer = dict(type='AdamW', lr=0.001, weight_decay=0.0001)
optimizer = dict(type='SGD', lr=0.004, momentum=0.9, weight_decay=0.0001)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)

# data = dict(
#     samples_per_gpu=2,
#     workers_per_gpu=2
# )

# runner = dict(max_iters=80000)

# checkpoint_config = dict(interval=4000)

# evaluation = dict(interval=4000)