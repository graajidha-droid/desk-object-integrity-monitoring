# Experiment log

## Verified demonstration on the real desk clip

Date of verification was 22 November 2026. Input was the same 30.56-second H.264 video used in the first run. It has 848 × 480 resolution, 59.26 FPS and 1,811 decoded frames. The demo ran on 363 samples, one every five source frames. All 363 passed the desk alignment check.

The initial analysis used 1,827 YOLOv8n boxes and produced 77 track IDs and 28 candidate events. Replay with box filtering, desk alignment, bounded centre recovery and a repeated baseline yielded 771 track observations, eight IDs and seven events. It suppressed the false laptop movement and found a nearby person candidate for the mouse. The detector still missed the phone movement in that replay.

The verified demo uses `configs/real_desk_demo.json`. It reruns video decoding and desk-relative processing, starts from those same cached YOLO predictions, and obtains the phone observations directly from the video using the optional shape check. Settings include a 12-second, 142-sample baseline, a 45% observation requirement per track, 45 px of movement for four observations, a one-second absence threshold and a two-second possible-removal threshold. The phone has a 3.5-second possible-removal threshold.

The demo accepted **744 YOLO observations and 318 phone shape observations** across seven track IDs. Its baseline contains the mouse, laptop and phone. The filtered ID count includes changes in box selection and does not quantify tracking accuracy.

- Phone temporarily absent at 16.20 s, re-observed at 18.65 s and flagged moved at 18.90 s. The red evidence marker identifies the new phone position. The source video shows the phone being handled and repositioned. No physical return to its original position was observed.
- Mouse temporarily absent at 20.17 s and flagged possible removal at 21.18 s. Visual review shows the pickup and the empty location after it.
- Both main alerts record person track P1 as a nearby candidate. The relationship is inferred from position and time. Attribution does not establish contact or responsibility.
- Eight total candidate events included three unusual-item observations. The original false laptop movement alert and the intermediate false phone possible-removal alert did not recur in the verified run.

Saved outputs are in `outputs/frames/real_desk_demo_verified/`. Verified 31 readable annotations, eight readable evidence images, three readable heatmaps, and identical event keys in CSV and SQLite. Reviewed the phone and mouse evidence images against the source scene. The Streamlit smoke test loaded the saved demo, filtered to the mouse possible-removal event, and switched to the synthetic run. The local service returned HTTP 200 for its health endpoint and dashboard.

## Synthetic and focused checks

Seven focused cases passed. They cover camera translation on textured input, duplicate suppression, short-gap ID recovery, the shape check, a repeated baseline with two return cycles, per-class removal timing and ambiguous multi-person attribution. The initial registration fixture did not converge on a sudden 16 px jump in random texture. A smaller translation on textured input passed. The real clip is a test of this profile on a moving view. More substantial changes in viewpoint need separate validation.

The existing synthetic M3 through M9 checks and synthetic end-to-end integration passed during development with outputs redirected under `outputs/real_review_verification/`. M9 matched all three scripted events in the synthetic ground truth and recorded one synthetic ID switch. Those observations apply to the scripted evaluation.

## Evaluation limits

The real clip was used to calibrate the profile. Full-frame instance annotations and an independent validation clip are unavailable, so real precision, recall and ID accuracy were left unestimated. The scissors remain outside the demo inventory, the cup is intermittent and the clip contains one actual person. The phone shape check can confuse similar dark objects and depends on the background and calibrated search region.

## Fresh inference with a desk crop

An exploratory pass reran YOLOv8n on all 363 selected source frames and on the desk crop. It generated 3,035 raw boxes, 1,267 accepted track observations and 14 candidate events. The additional crop detections put the bottle in the baseline, but intermittent bottle observations generated gap-and-return alerts. This run used the earlier two-second phone removal threshold and retained the false phone removal alert. The results are preserved in `outputs/frames/real_desk_demo/`. The verified dashboard demo uses full-frame detections and the adjusted phone threshold.

Final targeted synthetic regressions passed after the demo changes. M2 passed 7/7, M5 passed 4/4, and M6 passed 5/5. The regression logs are under `outputs/real_review_verification/demo_regression/`.

## Fresh inference with the final profile

A separate no-cache run repeated full-frame YOLOv8n inference on all 363 samples using the final demo profile. It reproduced the complete accepted detection CSV, three-item baseline, seven track IDs and all eight event records from the verified replay. All 31 annotated frames, eight event evidence images and three heatmaps were readable. CSV and SQLite event keys matched. Outputs are in `outputs/frames/real_desk_demo_fresh/`.
