# TERPNet model card

TERPNet maps an RGB image to camouflage segmentation logits. Its intended use is research on
natural-image segmentation. The reference network, compact inference graph and frozen-feature
probe have separate purposes. Read the [protocols](../REPRODUCE.md) before comparing results.

- The full graph uses a custom B4-scale encoder and a trainable texture stream.
- The inference copy removes unused projections and the last unused backbone stage.
  It combines response kernels without changing the intended inference function.
- The diagnostic freezes a stock torchvision B4, uses a shallow feature for texture, and trains
  smaller heads. Its scores cannot verify historical full-model accuracy.
- The archive reported a single COD10K S-alpha of 0.882 for Base + RAPM and 0.826 for the full
  model. Original predictions and checkpoints are absent from this release. The discrepancy
  is unresolved. These values should not be used to claim a benefit from combining modules.
- Measurements depend on the split, input grid, preprocessing, training initialization,
  hardware and software. A lower parameter count does not establish lower latency.
- No calibration, safety-critical validation or evaluation outside natural RGB imagery
  is provided.
