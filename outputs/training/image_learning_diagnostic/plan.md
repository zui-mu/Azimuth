# Image Learning Diagnostic Implementation Plan

> Use executing-plans for core implementation; independent selection and finalreview via agents.

**Goal:** Determine whether currentnetwork can learn image-dependent SMPL-X poses, with reproducible checkpoint diagnostics and a six-pose fixed-camera experiment.
**Architecture:** Add isolated azimuth.training.image_diagnostic CLI usingexistingdata,model,FK andcheckpoint APIs. Existingtrainingbehavior unchanged. Stageimplementationthenpublishverifiedmodule/results.
**Tech Stack:** ExistingPython/CPUtorch/NumPy/Pillow/Blender.
**Spec:** design.md inthisdirectory.

## Global Constraints
Training-onlysample selection. Originalnetwork/loss. Seed2026,6poses,3sharedcameras,192x144,4CPUthreads,max4000steps,eval50,AdamW.001/wd.001,noaug/scheduler. Preservehistoricalresults. NoGitproject; stageinwritableworkspace andinstallwithauthorizedescalation.

## Tasks
- [x] Freezeinputselectionandprotocol; image/label provenance and train-only membership.
- [x] Testdiagnosticguards/metricsemantics/checkpointloading first; observefailure; implementmodule and passfocusedtests.
- [x] Probe beststep1vsfinal12000 onfixedsamples andbroadertraining-onlycamera samples; record andinterpret.
- [x] Run boundedfixed-cameraRGB/controltraining,gradient/updatechecks,saveweights/curves/meshes andinputhashes.
- [x] Verify publicprediction, visualizeall6outputs, independentcode/resultreview, runprojecttests, publishresults/progress.

## Interfaces
selection.json: pose_ids:list[str]len6,camera_ids:list[str]len3, plusselectionevidence. modulevalidate_selection rejectsnontrainingposes/cameras/duplicates andnonsharedcamera arrays. donorcycle rotatesrowswithoutchangingcameras; metricscompareoriginalanddonortargets separately. checkpointloader mustusemodel_stateforlastjournal andbest_model_state onlywhenexplicitlyrequested; publicformat1weights unchanged.

## Review Focus / Tests
1. Lastcheckpoint versusbest-stateconfusion: synthesizeddifferentmodelstates mustloadrequestedsource, journalstep12000 separatebeststep1.
2. Label leakage: nontrainingselection rejected evenifdata.labels includesvalidation; normalizationcomputedonlyselectedtrainrows.
3. Wrongimages metric: perfectdonorpredictionmustscorezeroagainstDONOR andnonzeroagainstoriginal; constantpredictorfailsgate.
4. Checkpoint roundtrip: savednewweights andnativeinfer exactlyreproduceevaluation; zeroimagecontrol receivesallzeros.
5. Non-finite gradients/features andmisleading aggregate: rejectnonfinites, per-posemaxgate soonebadposecannot hideinmean.

Tests run unittest withprojectcode+stageandexistingdeps. ExpectedRED newmodulemissing, expectedGREENsemanticcasespass, endfullprojectdiscover. Runtimeexperimentsaremeasuredoutcomes, nottestsforcedtopass.
