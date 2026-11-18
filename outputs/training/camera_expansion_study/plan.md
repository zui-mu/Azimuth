# Camera Curriculum Implementation Plan

> Use executing-plans for rootimplementation, independentselection andfinalreview.

**Goal:** Complete matchedcurriculum/direct6000stepcameraexpansion andheldoutviewassessment on6fixedposes.
**Architecture:** New azimuth.training.camera_curriculum module reuses existingdata/model/loss/inference. Immutablecamera_plan.json producedbyindependentselection. Ownrunstate/metrics/checkpoints, noexistingdefaultbehaviorchanges.
**Tech Stack:** ExistingPythonCPUtorch,NumPy,Blender,Pillow.
**Spec:** design.md inthisstage.

## Tasks
- [x] Freeze camera pools/triplets/provenance withfullframe auditanddisjointroles.
- [x] Write failing tests forcamera planvalidation,warmstartguards,stageboundaries,deterministicsampling/checkpointselect; implementandpass.
- [x] Traincurriculum anddirect,6000updates each,commonvalidationonly, retainmodels/stagecurves.
- [x] Freezevalidationselection thenassessbothpluswarmbaseline onheldoutcamera tuples; all6posebreakdowns,wrongimagecontrols.
- [x] Independentreview/installedtests/publicprediction/Blenderproof,documentsandartifactsinstalled.

## Interfaces
camera_plan.json: pose_ids,base_camera_ids,stages[{name,camera_ids,camera_count}],validation{camera_ids,triplets},assessment{camera_ids,triplets},minimum_pair_azimuth_gap_deg,camera_azimuth_deg,demo,provenance/quality/distribution. selectionworkerownsfile.
NewCLI --mode train|evaluate --project --dataset --plan --source-weights --output [--variant curriculum|direct] [--resume]. Trainmodeonlywritesitsvariant;evaluateexpectsbothcompletedanddoesnottrain. Internalcommonvalidation/assessmentbatch hasall6poses same3cams; neverdonatecameraarraysbetweenposes.
Tests: rejectcamera/poseleakage andnon-nestedpools,sharedheldoutcam,invalidtriples/coverage; rejectdifferentnorm/sourcecameras/split/hash; exactstageboundariesstep1/2000/2001/4000/4001/6000,deterministicsampler min25degincluding359wrap; resumeidentityandselectionstepbelongsstage. Smaller syntheticstepscanexercisejournal/restore withoutlongtraining.

## Constraints
6000steps each,2000perstage,eval200,seed2026,4CPUthreads,192x144,all6posebatch,AdamW.001/.001,noaug/scheduler. Freshoptimizeratshared300stepwarmstart,continueacrossstagechanges. Allcamera/pseudotestrolesexplicit. NoGitproject: stageandchecksuminstall. Donotdeletehistoricaldata.
