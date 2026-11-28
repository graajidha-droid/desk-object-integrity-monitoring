# Data README

## Policy
- Only video/images that the project team is **authorized to collect and process** may be placed here.
- Protect bystander privacy. Do not commit real footage to a public repository.
- Annotate data with written permission records where applicable.

## Dataset plan
1. Initial pipeline validation: short authorized sample video (controlled desk scene).
2. Pretrained COCO model used for demo only (common object classes).
3. Custom small desk dataset to be collected later (see Milestone 4+).

## Folder structure
```
data/
  raw/           ← original video clips (NOT committed to git)
  processed/     ← extracted frames, resized clips
  annotations/   ← ground-truth event CSVs (schema below)
```

## Event annotation schema (Milestone 9)
```
video_id, start_time, end_time, desk_id, object_class,
event_type, person_track_id, attribution_confidence,
event_confidence, evidence_frame, reviewer_note
```

## Splits (to be defined at Milestone 9)
- Train/val: used for threshold tuning
- Test: held out, never used for tuning
