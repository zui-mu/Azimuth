# Azimuth calibrated view fusion pilot

Use two matched CPU runs on six known poses with a fixed camera triple, then two
matched development runs using the canonical 24 training and six validation poses.
Sample the same pose batches and camera triples for both models. Keep the dataset's
six historical test poses for a later, separately designed evaluation. Final pilot
comparison uses step 300 for every run, with step 0/50/.../300 progress reports.

- Validate projection, triangulation, camera separation and pilot schedule. Freeze
  metadata-based camera selection before training.
- Compare existing MultiViewPose against its geometry branch with supervised
  image heatmaps, geometry-derived visibility proxies and 69-parameter output.
  Both share initialization of common layers, AdamW and pose/FK losses. Treat
  auxiliary supervision plus geometric fusion as one intervention.
- Measure exact same-camera swaps and evaluate with training mean, zero-RGB,
  correct image and donor-target comparisons. Report known and held-out poses
  separately. Evaluate MPJPE in chair coordinates including the pelvis.
- Verify checkpoint loading and independent three-photo prediction, export
  sample mesh and retain experiment output and reproducible command.

Prototype development is staged inside the writable workspace. The existing
Azimuth checkout is read-only until explicit sandbox-approved copying. The small
CPU pilot is not a mesh/contact training or unseen-family assessment.
