# GRU training on stroke classifier v3

This run compares the joints-only GRU with the GRU that also uses ball and racket tracks. The expanded v3 manifest selects 1,253 AI-labeled training clips and 349 AI-labeled validation clips. The 305 test clips are held out of both fitting and checkpoint selection.

The [local run directory](../../../outputs/runs/stroke-gru-v3-20261129/) contains a snapshot of the expanded manifest (SHA-256 `a161deeae50b8ca941aa86bb05a77453469ac5c4921cb270f39e58f714377300`), labels, media, trainer, tracker code and weights. The run uses the saved v2 extractor with support for resizing non-1080p input, and samples 60 steps at 30 Hz. Both models start with seed 1234. The trainer selects each checkpoint by validation macro-F1, using validation loss to break ties.

Fresh feature arrays and timestamps matched v2 exactly for two control clips, one from 1080p footage and one from lower-resolution footage. The run reused 1,008 matching v2 windows and scheduled 594 for extraction. The [cache record](../../../outputs/runs/stroke-gru-v3-20261129/cache-provenance.json) identifies the source run and gives each reused window's SHA-256.

The [launch script](../../../outputs/runs/stroke-gru-v3-20261129/run.sh) runs feature extraction and then trains both models. The [run log](../../../outputs/runs/stroke-gru-v3-20261129/run.log) records progress. On completion, `gru/results.json` contains validation predictions, per-class metrics and confusion matrices for both checkpoints. The checkpoints are `gru/joints.pt` and `gru/joints_ball_racket.pt`.

The run finished at 3:32 p.m. ET on November 29. Exporting the 594 new windows took about 3 h 29 min, or 3 h 34 min including cache preparation. Fitting the joints-only GRU took 5.2 seconds and yielded 0.903 validation macro-F1 and 90.5% accuracy. Fitting the joints, ball and racket GRU took 3.7 seconds and yielded 0.895 validation macro-F1 and 89.7% accuracy. Both evaluations used the same 349 AI-labeled validation clips. [Validation results](../../../outputs/runs/stroke-gru-v3-20261129/gru/results.json)

## Held-out test

Both saved checkpoints scored all 305 AI-labeled test clips from six recordings. The evaluation used the same feature recipe as training and verified that test recordings and split groups were disjoint from fitting and validation. It reused 174 matching test windows from v2 and extracted 131 more. Every clip had at least one frame with a valid normalized pose.

| Checkpoint | Correct | Accuracy | Macro-F1 | Forehands correct | Backhands correct | Serves correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joints only | 263/305 | 86.2% | 0.870 | 124/142 | 103/123 | 36/40 |
| Joints, ball and racket | 258/305 | 84.6% | 0.851 | 117/142 | 105/123 | 36/40 |

Alcaraz vs. Shelton accounted for 27 of the joints-only model's 42 errors. The [test results](../../../outputs/runs/stroke-gru-v3-20261129/held-out/results.json) record each clip's label, both predictions, checkpoint hashes, and per-recording confusion matrices.

### V2 and v3 on the same test clips

All four checkpoints scored the same 305 feature tensors. The test recordings were disjoint from both generations’ training and validation splits by media hash, YouTube ID and split group. The repeated v3 inference reproduced the saved logits exactly.

| Inputs | V2 correct | V3 correct | V2 macro-F1 | V3 macro-F1 | V2 errors corrected by v3 | V2 correct clips missed by v3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joints only | 246 | 263 | 0.809 | 0.870 | 23 | 6 |
| Joints, ball and racket | 224 | 258 | 0.652 | 0.851 | 48 | 14 |

Jason vs. Justin Bangs accounted for the aggregate improvement. On its 109 clips, joints-only correct predictions rose from 88 to 106 and fused correct predictions rose from 72 to 108. Across the other five recordings combined, the corresponding counts fell from 158 to 157 and from 152 to 150. [Per-clip comparison](../../../outputs/runs/stroke-gru-v3-20261129/held-out/v2-comparison/results.json)

### Antoine Keller pretrained Tennis RNN

All 305 clips completed inference. MoveNet tracked 30 consecutive frames on 217 clips and failed to produce a usable window on 88. With the default peak threshold above 98%, the detector issued labels on 160 clips and abstained on 57 tracked clips. Of the 160 labels issued, 134 were correct and 26 were misclassifications. This gives 83.8% classification accuracy at 52.5% label coverage. Across all 305 clips, the pipeline returned the correct stroke on 43.9%.

| Clips compared | Antoine correct | V3 joints correct | V3 joints, ball and racket correct |
| --- | ---: | ---: | ---: |
| 160 clips labeled by the default Antoine detector | 134 (83.8%) | 135 (84.4%) | 134 (83.8%) |
| All 217 clips with a usable Antoine tracking window | 171 (78.8%) | 181 (83.4%) | 173 (79.7%) |

The second row assigns Antoine’s highest mean stroke score on every tracked clip. Both rows use identical clip IDs across models. Tracking restarts per clip on the original video frames sampled for the GRUs. [Per-clip detector results](../../../outputs/runs/stroke-gru-v3-20261129/held-out/antoine-pretrained/results.json) · [Raw window scores](../../../outputs/runs/stroke-gru-v3-20261129/held-out/antoine-pretrained/predictions.json)
