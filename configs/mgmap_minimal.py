# Minimal MGMap configuration for the standalone skeleton.
model = dict(
    type="MGMap",
    backbone=dict(type="SimpleBackbone", in_channels=3, hidden_dim=32, out_dim=64),
    head=dict(
        type="MapHead",
        embed_dims=64,
        num_queries=16,
        num_points=10,
        num_classes=3,
        transformer=dict(type="IdentityTransformer", embed_dims=64),
        loss_pts=dict(type="PtsL1Loss", loss_weight=1.0),
        loss_cls=dict(type="SimpleLoss", pos_weight=2.0, loss_weight=1.0),
        assigner=dict(type="NaiveAssigner"),
    ),
)

dataset = dict(
    type="DummyMapDataset",
    length=16,
    num_points=10,
    num_classes=3,
)

train = dict(
    epochs=2,
    batch_size=2,
    lr=1e-3,
    weight_decay=1e-4,
)
