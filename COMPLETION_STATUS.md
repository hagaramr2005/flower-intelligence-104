# Completion status

Audited the **full** profile.

The evidence satisfies the technical submission checks.

## Verified dataset

- The training split contains 10,191 images after quarantine.
- The validation split contains 2,548 images.
- The supplied test split contains 3,712 images.
- The development pool quarantine contains 14 exact duplicate images.
- The three splits share 0 exact duplicates.

## Experiments and evidence

- 21 of 21 CNN runs have every epoch checkpoint.
- Finished CNN runs — custom_noaug, custom_aug, custom_lr, custom_wd, custom_long, custom_long_noaug, vgg_frozen, vgg_fine, vgg_lr, vgg_wd, vgg_deep, resnet_frozen, resnet_fine, resnet_lr, resnet_wd, resnet_deep, googlenet_frozen, googlenet_fine, googlenet_lr, googlenet_wd, googlenet_deep
- Unfinished CNN runs — None
- Validation prompt comparisons completed.
- Ensemble method comparison completed.
- 6 systems have recorded benchmark predictions.
- Executed submission notebooks verified.
- Final PDF and DOCX recorded.

The smoke profile recorded 0 of 21 CNN runs with epoch checkpoints and 0 benchmarked systems.

## Automated tests

19 tests, 0 failures, 0 errors, 0 skipped.

## Reproduction

See [README.md](README.md) for Windows and GPU notebook commands.

The team roster, IDs, TA registration and IS or DS department require administrative confirmation.
