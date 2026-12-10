<div align="center">

# DriveSpatial
### A Benchmark for Spatiotemporal Intelligence in VLMs for Autonomous Driving

**Accepted at NeurIPS 2026 — E&D Track**

Hao Vo, Khoa Vo, Phu Loc Nguyen, Sieu Tran, Duc Minh Nguyen,<br>
Ngo Xuan Cuong, Gladys Gawugah, Sreevenkata Anjani Tishita Godavarthi,<br>
Chase Rainwater, Nghi D. Q. Bui, Anh Nguyen, Duy Minh Ho Nguyen, Ngan Le

<sub>Full affiliations are available on the project page.</sub>

[![Paper](https://img.shields.io/badge/arXiv-2605.23176-b31b1b.svg)](https://arxiv.org/abs/2605.23176)
[![Project](https://img.shields.io/badge/Project-DriveSpatial-f4b183)](https://uark-aicv.github.io/DriveSpatial/)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-DriveSpatial-ffd21e)](https://huggingface.co/datasets/haov3830/DriveSpatial)
[![Conference](https://img.shields.io/badge/NeurIPS_2026-E%26D-6840a6)](https://uark-aicv.github.io/DriveSpatial/)

**15.6K QA pairs · 20 tasks · 5 driving datasets**

[![DriveSpatial overview](https://uark-aicv.github.io/DriveSpatial/assets/teaser.png)](https://uark-aicv.github.io/DriveSpatial/)

</div>

DriveSpatial evaluates how vision-language models understand driving scenes across cameras and time. This repository focuses on **DriveSpatial QA**, the pipeline for generating question–answer pairs from multi-view images, 3D annotations, and temporal scene information.


## QA generation pipeline

![DriveSpatial benchmark construction pipeline](https://uark-aicv.github.io/DriveSpatial/assets/pipeline.png)

**Download source data → Prepare validation metadata → Extract scene information → Sample scenes → Generate QA pairs.**

The pipeline brings together **nuScenes, Argoverse 2, ONCE, Waymo, and TruckScenes**. Dataset adapters load camera views, annotations, and calibration; extractors capture scene attributes and relationships; task generators use these records to construct questions and answers.

| Component | Code |
|:--|:--|
| Dataset adapters and metadata loading | [`data_collection/data`](drivespatial-qa/data_collection/data) |
| Scene, relation, interaction, and occlusion extraction | [`data_collection/algorithms`](drivespatial-qa/data_collection/algorithms) |
| Scene sampling | [`question_generation/samplers`](drivespatial-qa/question_generation/samplers) |
| QA task generators | [`question_generation/tasks`](drivespatial-qa/question_generation/tasks) |
| Multi-view and BEV visualization | [`question_generation/utils`](drivespatial-qa/question_generation/utils) |

## Getting started

To use the released QA pairs, visit the [DriveSpatial dataset on Hugging Face](https://huggingface.co/datasets/haov3830/DriveSpatial).

To prepare data for QA generation, follow the [QA generation guide](drivespatial-qa/README.md). Start by downloading each source dataset and processing its **validation split** into metadata compatible with the corresponding DriveSpatial adapter.



## TODO

- [x] Release QA dataset adapters, scene extractors, samplers, and task generators (`drivespatial-qa/`).
- [ ] Prepare and document the DriveSpatial API (`drivespatial-api/`).
- [ ] Prepare and document the DriveSpatial UI (`drivespatial-ui/`).

## Acknowledgements

We thank [Far3D](https://github.com/megvii-research/Far3D), [StreamPETR](https://github.com/exiawsh/streampetr), [ONCE Benchmark](https://github.com/PointsCoder/ONCE_Benchmark), and [Birds-eye-view Perception](https://github.com/opendrivelab/birds-eye-view-perception) for their open-source data processing code, which provides the foundation for our data preparation workflow.

We also thank the teams behind nuScenes, Argoverse 2, ONCE, Waymo Open Dataset, and MAN TruckScenes for making their datasets available.

## Citation

If you use DriveSpatial in your research, please cite:

```bibtex
@article{vo2026drivespatial,
  title={DRIVESPATIAL: A Benchmark for Spatiotemporal Intelligence in VLMs for Autonomous Driving},
  author={Vo, Hao and Vo, Khoa and Nguyen, Phu Loc and Tran, Sieu and Nguyen, Duc Minh and Cuong, Ngo Xuan and Gawugah, Gladys and Godavarthi, Sreevenkata Anjani Tishita and Rainwater, Chase and Bui, Nghi DQ and others},
  journal={arXiv preprint arXiv:2605.23176},
  year={2026}
}
```
