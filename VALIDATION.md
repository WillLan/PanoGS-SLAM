# Release validation

These comparisons check the updated implementation against the research checkout at commit `80b1a75c0edad58e459dacfbe84b39db23934bab`. They are single-sequence diagnostics. Use the paper for the benchmark tables and the description of the original method.

## Method

Each run used a single RTX 5090 D v2, CUDA 12.8, PyTorch 2.11.0, seed 123, an offline W&B run, local visualization and map capture at window boundaries. Reference and release used the same input directories. The reference was repeated to measure run-to-run variation. Each release row was produced by `run.py --capture`. For Barbershop, all three runs used GPU 0. For Lion, the first reference and the release used GPU 1 and the reference repeat used GPU 0.

The configurations agree on algorithm settings, image resolution, frame ranges and evaluation splits. The export replaces absolute paths, repacks the learned modules without optimizer histories, updates file hashes and removes disabled PaGeR configuration. All 318 learned state tensors in the adapter, Gaussian head, voxel refiner and sky classifier were compared with their source tensors for matching dtype and exact equality. The backbone file is unchanged. The vocabulary has the original eight non-metadata arrays. We removed private paths from its metadata after inference and verified identical word assignments for 4,096 descriptors.

An earlier extraction of the same pipeline also completed both sequences. On Lion it selected 156 keyframes, with 16 different keyframe flags and four changed windows relative to the first reference. At frame index 207 the two parallax estimates were 2.038° and 1.987° with 1,232 matches each. This variability matters when interpreting the final run below.

The installer checks nine files. The release suite passed 518 tests on the CUDA host. Full training, a fresh installation on another host, Holo360D inference and all-scene evaluation remain unverified.

## OB3D · Barbershop, Egocentric

| Run | Frames | Final anchors | ATE RMSE | All PSNR | Held-out views | Held-out PSNR | Held-out SSIM | Held-out LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 100 | 140628 | 0.006791 | 25.350 | 12 | 25.3427 | 0.8102 | 0.1815 |
| Reference repeat | 100 | 141272 | 0.007011 | 26.055 | 12 | 26.1596 | 0.8419 | 0.1666 |
| Release | 100 | 140327 | 0.006975 | 25.293 | 12 | 25.2674 | 0.8074 | 0.1838 |

| Compared with first reference | Keyframe flags | Window membership | BA acceptance | Factor counts | Committed loop counts | Max absolute pose entry change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference repeat | 11 | 5 | 0 | 11 | 0 | 0.017706 |
| Release | 0 | 0 | 0 | 14 | 0 | 0.002503 |

The repeat first differed at frame index 72. Its estimated parallax of 2.052° and the first run’s 1.993° fall on opposite sides of the 2° keyframe threshold. Both frames had 1,666 matches.

## RaR · O_lion

| Run | Frames | Final anchors | ATE RMSE | All PSNR | Held-out views | Held-out PSNR | Held-out SSIM | Held-out LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 253 | 376905 | 0.068475 | 19.823 | 32 | 19.8630 | 0.6972 | 0.3272 |
| Reference repeat | 253 | 378188 | 0.069963 | 19.780 | 32 | 19.7965 | 0.6976 | 0.3309 |
| Release | 253 | 377224 | 0.068897 | 19.817 | 32 | 19.8440 | 0.6967 | 0.3286 |

| Compared with first reference | Keyframe flags | Window membership | BA acceptance | Factor counts | Committed loop counts | Max absolute pose entry change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference repeat | 0 | 0 | 0 | 54 | 0 | 0.015743 |
| Release | 0 | 0 | 0 | 55 | 0 | 0.012067 |

RaR uses OpenSfM reconstruction poses as a reference. This comparison uses the same evaluation protocol for every run.

## Interpretation

For the two final release runs the keyframe flags, window memberships, BA acceptance decisions, loop commit counts and submap graph counts matched the first reference. Factor counts and numerical results differed.

The comparison counts frames whose keyframe flag changed and windows whose corresponding field changed. The pose column is the largest absolute elementwise difference in unaligned camera-to-world matrices. It is a debugging measure. ATE uses global Sim(3) alignment. PSNR is in dB.

The original system can take different branches across runs with identical initial seeds. The release retains the same thresholds and asynchronous photometric schedule. The observed differences preclude a guarantee of identical decisions, trajectories, Gaussian counts or pixel values. These small samples do not establish statistical equivalence. For independent runs use `python scripts/compare_runs.py REFERENCE CANDIDATE` and inspect both the decisions and metrics.

The retrieval vocabulary was trained on images from RaR and OB3D. This comparison tests implementation parity within those domains. See [training data](TRAINING.md#retrieval-vocabulary) for details.
