# DriveSpatial QA

Generate question–answer pairs from multi-view driving scenes and their spatial and temporal annotations.


## 1. Download the source datasets

Download data from the official sources and follow their access and usage terms. Retain camera images, calibration, poses, annotations, and any LiDAR files referenced by the metadata. For QA creation, select the **validation scenes**, even when the source distributes annotations as a combined train/validation package.

| Dataset | Download | Data to prepare | DriveSpatial adapter |
|:--|:--|:--|:--|
| nuScenes | [Official downloads](https://www.nuscenes.org/download) | Validation scenes and `v1.0-trainval` metadata | [`nuScenes.py`](data_collection/data/nuScenes.py) |
| Argoverse 2 | [Sensor dataset](https://www.argoverse.org/av2.html#download-link) | Sensor dataset `val` split, with annotations and calibration | [`argoverse2.py`](data_collection/data/argoverse2.py) |
| ONCE | [Official downloads](https://once-for-auto-driving.github.io/download.html#downloads) | Labeled validation sequences, images, point clouds, and sequence JSON files | [`once.py`](data_collection/data/once.py) |
| Waymo Open Dataset | [Official dataset](https://waymo.com/open/) | Perception validation sequences with camera and 3D annotations | [`waymo.py`](data_collection/data/waymo.py) |
| MAN TruckScenes | [Official dataset](https://www.man.eu/truckscenes) | Validation scenes and `v1.1-trainval` metadata, as used by the adapter | [`truckscenes.py`](data_collection/data/truckscenes.py) |

## 2. Process validation metadata

Our data preparation workflow builds on the processing code from [Far3D](https://github.com/megvii-research/Far3D), [StreamPETR](https://github.com/exiawsh/streampetr), [ONCE Benchmark](https://github.com/PointsCoder/ONCE_Benchmark), and [Birds-eye-view Perception](https://github.com/opendrivelab/birds-eye-view-perception).

Run upstream commands from the corresponding upstream repository, after following its environment setup. These tools are not bundled in this checkout. Keep the validation output for QA generation.

### nuScenes

Follow [StreamPETR's data preparation guide](https://github.com/exiawsh/StreamPETR/blob/main/docs/data_preparation.md). Place the downloaded data under its `data/nuscenes` directory, then run:

```bash
# From the StreamPETR repository.
python tools/create_data_nusc.py \
  --root-path ./data/nuscenes \
  --out-dir ./data/nuscenes \
  --extra-tag nuscenes2d \
  --version v1.0
```

This upstream step creates train and validation metadata. Retain `nuscenes2d_temporal_infos_val.pkl`. DriveSpatial reads an `infos` dictionary and additionally expects fields such as `scene_token`, `gt_instance_tokens`, `gt_2dinstance_tokens`, and `visibilities`; check these against the [adapter](data_collection/data/nuScenes.py) when adapting the upstream output.

### Argoverse 2

Follow [Far3D's data preparation instructions](https://github.com/megvii-research/Far3D/blob/main/docs/get_started.md). Configure `split` as `val` and set the dataset and output paths in its preprocessing scripts before running:

```bash
# From the Far3D repository, after configuring paths and the validation split.
python tools/create_infos_av2/gather_argo2_anno_feather.py
python tools/create_infos_av2/create_av2_infos.py
```

Retain the validation metadata and ensure it contains `infos` and `split`, with `split` set to `val`. The [DriveSpatial adapter](data_collection/data/argoverse2.py) uses fields including `scene_id`, `cam_infos`, `gt3d_infos`, and `lidar_timestamp_ns`. Camera paths are resolved relative to `data_path`; LiDAR paths are constructed under `data_path/val/<scene_id>/sensors/lidar/`.

### ONCE

Follow the [ONCE Benchmark preparation guide](https://github.com/PointsCoder/ONCE_Benchmark/blob/master/docs/GETTING_STARTED.md). Preserve the upstream `ImageSets/val.txt` split list and sequence directory layout, then run:

```bash
# From the ONCE_Benchmark repository.
python -m pcdet.datasets.once.once_dataset \
  --func create_once_infos \
  --cfg_file tools/cfgs/dataset_configs/once_dataset.yaml
```

Retain the validation infos output. The [DriveSpatial adapter](data_collection/data/once.py) expects a pickled **list of frame records**, including `timestamp`, `sequence_id`, camera paths (`cam01`, `cam03`, `cam05`, `cam06`, `cam07`, `cam08`, `cam09`), `lidar`, and `annos`. Adapt upstream records to this schema, including the per-camera `annos['boxes_2d']` used by the loader.

### Waymo Open Dataset

Start with the Waymo processing workflow in the [Birds-eye-view Perception toolbox](https://github.com/OpenDriveLab/Birds-eye-view-Perception/tree/master/bev_toolbox). Download the validation sequences and process their camera images, calibration, poses, and annotations.

The resulting data must be adapted into a pickle with an `infos` list for the [DriveSpatial Waymo loader](data_collection/data/waymo.py). Each record includes `timestamp`, `frame_token`, `cams`, `lidar_path`, 3D boxes and labels, 2D annotations, instance identities, and coordinate transforms. A KITTI-format export alone is not the final DriveSpatial metadata format. The DriveSpatial conversion command is pending release.

### MAN TruckScenes

Download the data and use the [official TruckScenes devkit](https://github.com/TUMFTM/truckscenes-devkit) to access the validation scene split, sensor calibration, poses, and annotations. The current adapter opens `v1.1-trainval`.

Prepare a validation pickle containing an `infos` list, following the fields read by the [DriveSpatial TruckScenes loader](data_collection/data/truckscenes.py). These include scene tokens, timestamps, camera and LiDAR paths, 3D and 2D annotations, instance identities, visibility, and coordinate transforms. The DriveSpatial converter for exporting this metadata is pending release.

### Metadata handoff

Each dataset configuration uses three keys, as defined in [`loader.py`](data_collection/data/loader.py):

| Key | Meaning |
|:--|:--|
| `name` | One of `nuScenes`, `argoverse2`, `once`, `waymo`, or `truckscenes` (case-sensitive) |
| `data_path` | Root directory of the downloaded dataset |
| `ann_file` | Path to that dataset's processed validation metadata pickle |

For example, this is the nuScenes configuration shape; it is not a standalone generation command:

```python
{
    "name": "nuScenes",
    "data_path": "/path/to/nuscenes/",
    "ann_file": "/path/to/nuscenes/nuscenes2d_temporal_infos_val.pkl",
}
```

Before generating QA pairs, verify that records belong to the validation split, referenced files exist, calibration and annotations match their camera frames, and frames remain grouped by scene in temporal order. Use each adapter's `_parse_info` implementation as the field-level reference.

## 3. Generate QA pairs

The QA code is organized into the following stages:

| Stage | Implementation | Purpose |
|:--|:--|:--|
| Load scenes | [`data_collection/data`](data_collection/data) | Read dataset-specific metadata into frame records. |
| Extract information | [`data_collection/algorithms`](data_collection/algorithms) | Derive scene context, relations, interactions, and occlusion information. |
| Sample records | [`question_generation/samplers`](question_generation/samplers) | Select records for construction, relational, and temporal reasoning tasks. |
| Generate questions | [`question_generation/tasks`](question_generation/tasks) | Build task-specific questions and answers. |
| Render views | [`question_generation/utils`](question_generation/utils) | Produce multi-view and BEV visualizations. |

The current code imports shared modules under `sources.*`, including database, dataset-enum, and sampling modules that are absent from this checkout. A complete installation and generation command will accompany their release. Until then, use the [released QA dataset](https://huggingface.co/datasets/haov3830/DriveSpatial) to access the benchmark pairs.
