# Four-class fused versus pretrained Antoine on the centered test set

The four-class fused checkpoint returned the correct stroke on 143 of 305 clips at its validation-selected threshold of 95%. Pretrained Antoine returned 134 at its stock threshold of 98%. Fused made 13 wrong stroke calls and Antoine made 26. The test contains 142 forehands, 123 backhands and 40 serves across six recordings. All are AI-labeled strokes. [Per-clip predictions and confusion counts](../../../outputs/runs/no-shot-pilot-20261130/held-out-fused-vs-antoine/comparison.json)

## At the locked detector settings

| Result | Four-class fused | Pretrained Antoine |
| --- | ---: | ---: |
| Correct stroke on all 305 clips | 143 (46.9%) | 134 (43.9%) |
| Correct forehands / 142 | 40 | 63 |
| Correct backhands / 123 | 70 | 59 |
| Correct serves / 40 | 33 | 12 |
| Wrong stroke emitted | 13 | 26 |
| Tracked, no stroke emitted | 149 | 57 |
| No usable tracking window | 0 | 88 |
| Correct among emitted calls | 143/156 (91.7%) | 134/160 (83.8%) |

All 305 clips completed processing in both pipelines. Fused selected `no_shot` on 15 real strokes (14 forehands, one backhand). On 134 other clips a stroke won but its score did not clear 95%. Of Antoine's 57 tracked clips without a call, 11 had `neutral` win every scored window, and 46 had a stroke win a window without clearing 98%. Both detectors used a two-second minimum gap.

## Matched comparisons

| Comparison on the same clip IDs | Four-class fused correct | Pretrained Antoine correct |
| --- | ---: | ---: |
| Both tracked, locked detector thresholds | 93/217 | 134/217 |
| Both tracked, highest of four classes with no cutoff | 161/217 | 141/217 |
| Both tracked, forced to choose one of the three strokes | 169/217 | 171/217 |
| Both emitted a stroke at their locked thresholds | 79/88 | 76/88 |
| All clips, common 95% threshold | 143/305 (13 wrong calls) | 145/305 (33 wrong calls) |
| All clips, common 98% threshold | 29/305 (2 wrong calls) | 134/305 (26 wrong calls) |

For the threshold-free comparisons, Antoine's probabilities were averaged over its valid windows in each clip. Fused had one centered window per clip. Across all 305, the four-way top-class totals were 242 correct, 48 wrong strokes and 15 background for fused. Antoine had 141 correct, 31 wrong strokes, 45 background and 88 without tracking. On the 88 clips Antoine could not track, fused made 50 correct calls at 95%.

## Variation by recording

| Recording | Test strokes | Fused correct | Antoine correct | Antoine without tracking |
| --- | ---: | ---: | ---: | ---: |
| Sabalenka vs. Badosa | 32 | 10 | 15 | 9 |
| Alcaraz vs. Dimitrov | 62 | 30 | 36 | 10 |
| Alcaraz vs. Shelton | 81 | 21 | 43 | 5 |
| Joe Edmunds vs. Sammy | 13 | 3 | 4 | 2 |
| Tiafoe vs. Shelton | 8 | 2 | 2 | 1 |
| Jason vs. Justin Bangs | 109 | 77 | 34 | 61 |

Fused's overall advantage came from Jason vs. Justin. Across the other five recordings fused returned 66 correct calls and Antoine returned 100.

## Test protocol

The run verified that the active classifier manifest and the four-class training manifest contain the same 305 test events. All six test recording hashes were checked. Test media, split groups and YouTube IDs were disjoint from the four-class model's training and validation sources. Settings were fixed before this comparison. [Versioned dataset](../../../datasets/dataset-manifests/archive-no-shot-pilot/manifest.json) · [Decoder settings and checkpoint hashes](../../../outputs/runs/no-shot-pilot-20261130/validation-settings.json)

The fused checkpoint scored the existing 60-frame held-out pose, ball and racket tensors. The run verified the feature recipe, clip identity and sampling grid. The native pretrained pipeline reran MoveNet and the released GRU on the corresponding original frames, resetting the crop per clip. The shared decoder accepted the highest-scoring qualifying stroke peak per two-second clip. Fused reproduced all 305 earlier top-class labels. Antoine reproduced all 305 earlier detector outcomes and every window probability. [Model scoring](../../../outputs/runs/no-shot-pilot-20261130/held-out-fused-vs-antoine/score_models.py) · [Paired evaluation](../../../outputs/runs/no-shot-pilot-20261130/held-out-fused-vs-antoine/compare.py)

The centered test has zero labeled background clips, so false alarms during idle play must be measured separately. On the existing 20 human-reviewed frozen clips, the shared scorer confirmed that fused retained three of five forehands and both backhands, with one false backhand on 13 negative clips. Native Antoine retained all five forehands and one of two backhands, with zero false positives on the 13 negatives. Fused missed the zero-miss criterion used for that comparison. [Frozen fused results](../../../outputs/runs/no-shot-pilot-20261130/frozen-four_joints_ball_racket-metrics.json) · [Frozen Antoine results](../../../outputs/runs/no-shot-pilot-20261130/frozen-Antoine-metrics.json)
