# SteelScan AI follow-up experiment

The label audit checked all 60 original pilot images against the publisher folder and regenerated every prepared image from the source. All checks matched. The original nine-image evaluation remains in `results/metrics.json`.

## Training and selection

- Baseline CNN with 42 training images. Best original validation loss 0.68924.
- Revised brightness augmentation and batch normalization with the same 42 images. Best original validation loss 0.68378.
- Original CNN with 33 additional captures and 75 total training images. Best original validation loss 0.67775.

The expanded model had the lowest loss on the unchanged nine-image validation set, so it was selected before scoring the follow-up sample. The original test images were excluded from training. The follow-up used 22 new capture timestamps from the same camera and archive, with 12 cracked and 10 non-defective labels. Decoded pixel hashes were checked for overlap. The publisher provides no physical part IDs, so repeated parts across timestamps remain possible.

## Follow-up results at a 0.5 crack threshold

| Model | Correct | Crack recall | Missed cracks | False alarms | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 14/22 (63.6%) | 10/12 (83.3%) | 2 | 6 | 0.708 |
| Expanded training | 15/22 (68.2%) | 8/12 (66.7%) | 4 | 3 | 0.700 |

Both models flag all 22 images for manual review at the default 70% confidence threshold. The expanded model made one more correct prediction overall but missed two additional cracked examples. The app keeps the original checkpoint because crack recall matters for this use case and the follow-up does not establish reliability.

[Per-image scores and validation losses](../results/followup_comparison.json) · [Publisher dataset](https://zenodo.org/records/18731788)
