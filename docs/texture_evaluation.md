# Texture CNN evaluation

The active app checkpoint uses a 9×9 local average to emphasize edges and texture, stride-one first convolution and spatial plus maximum pooling to retain more detail. It was trained on 75 captures and selected with the original nine-image validation split. The 27-image comparison cohort was held out from training and validation and uses the same camera as the earlier work.

| Model | Accuracy | Crack recall | Missed cracks | False alarms | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot CNN | 17/27 (63.0%) | 14/16 (87.5%) | 2 | 8 | 0.682 |
| Expanded pilot CNN | 17/27 (63.0%) | 11/16 (68.8%) | 5 | 5 | 0.682 |
| Texture CNN | 23/27 (85.2%) | 15/16 (93.8%) | 1 | 3 | 0.972 |

The 0.5 crack threshold defines these scores. At the app's separate 70% confidence threshold, the texture CNN flags 5 of 27 images for manual review versus 27 of 27 for the pilot. The original nine-image pilot results remain in `results/metrics.json`. The new cohort has distinct timestamps and no exact decoded matches to the training data. The publisher does not provide physical-part IDs, and measurements on this small single-camera sample may not transfer to production steel plates.

[Per-image scores](../results/texture/comparison.json) · [Texture metrics](../results/texture/metrics.json)
