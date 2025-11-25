# MGMap Plugin Dependencies

This repository originally embeds MGMap as an MMDetection3D plugin. The files under `projects/mmdet3d_plugin` import a variety of components from the upstream MMDetection3D/MMDetection/MMCV stacks. The most relevant imports for the MGMap pipeline are grouped below to make it easier to decide which pieces must be ported into a standalone repository.

## Datasets and evaluation
- Dataset registration and wrappers: `mmdet.datasets.DATASETS`, `mmdet.datasets.builder._concat_dataset`, and dataset wrappers such as `ClassBalancedDataset` and `CBGSDataset` are used in `projects/mmdet3d_plugin/datasets/builder.py`. These pieces enable dataset construction and concatenation. 【F:projects/mmdet3d_plugin/datasets/builder.py†L14-L134】
- NuScenes derivatives: MGMap inherits from `mmdet3d.datasets.NuScenesDataset` in `nuscenes_dataset.py`, `nuscenes_map_dataset.py`, and `av2_map_dataset.py`, and relies on utilities like `to_tensor` and `DataContainer` from MMCV for batching. 【F:projects/mmdet3d_plugin/datasets/nuscenes_dataset.py†L1-L34】【F:projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py†L1-L26】
- Evaluation utilities: Map evaluation hooks extend `mmcv.runner` hooks and reuse `mmdet.core.evaluation` overlap and IoU calculators in `core/evaluation/eval_hooks.py` and `datasets/map_utils/*.py`. 【F:projects/mmdet3d_plugin/core/evaluation/eval_hooks.py†L1-L49】【F:projects/mmdet3d_plugin/datasets/map_utils/tpfp.py†L1-L37】

## Model heads and losses
- Detection heads build on `mmdet.models.dense_heads.DETRHead` and transformer helpers such as `inverse_sigmoid`. MGMap-specific heads (`map_head_ins.py`) use MMCV transformer bricks, `Linear`, and MMDetection bbox coders. 【F:projects/mmdet3d_plugin/mgmap/dense_heads/map_head_ins.py†L1-L203】
- BBox coders and assigners: Custom coders (`nms_free_coder.py`) and assigners (`map_assigner.py`, `hungarian_assigner_3d.py`) register into `mmdet.core.bbox` registries and rely on IoU and cost builders from MMDetection. 【F:projects/mmdet3d_plugin/core/bbox/coders/nms_free_coder.py†L1-L96】【F:projects/mmdet3d_plugin/mgmap/assigners/map_assigner.py†L1-L71】
- Losses: MGMap maps to MMDetection loss registries (`LOSSES`, `MATCH_COST`) and uses focal, L1, GIoU, and custom point-wise losses. 【F:projects/mmdet3d_plugin/mgmap/losses/map_loss.py†L1-L118】

## Backbone and transformer modules
- Image backbones and necks rely on MMDetection/MCV base modules for ResNet, EfficientNet, and Swin implementations (e.g., `models/backbones/resnet/model.py`, `models/backbones/swin.py`). These make heavy use of MMCV’s `BaseModule`, `ConvModule`, and registry. 【F:projects/mmdet3d_plugin/models/backbones/resnet/model.py†L1-L60】【F:projects/mmdet3d_plugin/models/backbones/swin.py†L1-L48】
- Transformer layers for BEV/Map reasoning extend MMCV’s transformer bricks and deformable attention ops (`mmcv.ops.multi_scale_deform_attn`). See `mgmap/modules/transformer_1.py` and BEVFormer encoders/decoders. 【F:projects/mmdet3d_plugin/mgmap/modules/transformer_1.py†L1-L64】【F:projects/mmdet3d_plugin/bevformer/modules/transformer.py†L1-L73】

## Runners, hooks, and APIs
- Training and evaluation entrypoints reuse MMCV runners (`EpochBasedRunner`) and hooks (`EvalHook`, `DistEvalHook`) as seen in `bevformer/runner/epoch_based_runner.py` and `core/evaluation/eval_hooks.py`. 【F:projects/mmdet3d_plugin/bevformer/runner/epoch_based_runner.py†L1-L87】【F:projects/mmdet3d_plugin/core/evaluation/eval_hooks.py†L1-L49】
- Tools wrap MMDetection APIs such as `train_detector`, distributed parallel wrappers, and checkpoint utilities in `bevformer/apis/train.py` and `bevformer/apis/mmdet_train.py`. 【F:projects/mmdet3d_plugin/bevformer/apis/train.py†L1-L48】【F:projects/mmdet3d_plugin/bevformer/apis/mmdet_train.py†L1-L101】

These references highlight the minimum surface area that must be re-implemented or replaced when extracting MGMap into a standalone package.
