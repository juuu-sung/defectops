# DefectOps

**English** | [한국어](README.ko.md)

**Open-source toolkit for visual anomaly detection and human-in-the-loop inspection in manufacturing.**

`Python 3.11+` · `PyTorch / Anomalib` · `FastAPI` · `Streamlit` · `SQLite` · [Apache 2.0](#license)

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](#system-architecture) · [Documentation](#documentation) · [Roadmap](#roadmap) · [Contributing](#contributing)

## Key features

- **Benchmark detectors.** Fit PaDiM and PatchCore on defect-free images, then compare missed defects and false alarms on a [fixed test set](#mvtec-ad-transistor).
- **Build a memory bank on an 8 GB GPU.** Process [millions of patch features](#mpi-pcb-on-an-8-gb-gpu) in batches and resume selection from a checkpoint.
- **Review an alert.** Compare the source image with its anomaly map. [Trace each revision](#system-architecture) back to the model output, the reviewer's notes, and any supporting procedure or approval.

> **Local research prototype.** DefectOps has not been validated on a production line. Scores do not measure defect probability or severity, and the system never automatically accepts a part.

## Quick start

### Try a synthetic inspection without a GPU

The 3D demo uses fixed examples and runs no model inference. You only need Git, Python 3, and a browser. If you already have the repository, run the last command from its root. On Windows, use `python` instead of `python3`.

```sh
git clone https://github.com/juuu-sung/defectops.git
cd defectops
python3 -m http.server 8791 --bind 127.0.0.1 --directory output/defectops-inspection-lab
```

Open [the inspection workspace](http://127.0.0.1:8791/). The interface is in Korean.

1. In **CASE 01**, select **시연 시작** (Start demo). The left lead bends outward, but the example map highlights the top of the transistor body.
2. Select **결과 확인하고 검토하기** (Review results), then **예시 의견 불러오기** (Load example). Compare the observation with the map.
3. Select **검토 의견 저장** (Save review). The first revision stays in this browser. Stop the server with `Ctrl+C` when finished.

<details>
<summary>Continue Case 01 through mock approval and ticket creation</summary>

1. Select **현재 개정에 근거 연결** (Link procedure to this revision), then **모의 조치와 승인으로 이동** (Continue to approval).
2. Select **초안 작성** (Create draft), then **모의 승인** (Simulate approval).
3. Select **모의 티켓 열기** (Open mock ticket), then **모의 티켓 생성** (Create mock ticket).
4. Select **검토 의견 수정** (Edit review), change the note, and select **새 검토 개정 저장** (Save new revision). The first ticket stays in the history. Issuing another ticket requires a new approval.

</details>

![The 3D inspection workspace with three synthetic cases and the bent lead in Case 01](output/defectops-inspection-lab/screenshots/01-workspace.png)

### Run the CPU tests

Use Python 3.11 or later from the repository root. In Windows PowerShell, create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests/
```

<details>
<summary>Try the Streamlit review app with a separate SQLite database</summary>

The test dependencies include Streamlit. With the same environment active, run the following commands once.

```sh
python scripts/prepare_synthetic_demo.py
python scripts/serve_review_ui.py --db artifacts/demo/synthetic-review-v1/reviews.sqlite3 --port 8781
```

Open [the review app](http://127.0.0.1:8781/) and select `synthetic-transistor-001`. Enter `demo-reviewer`, choose **판단 보류** (Defer judgment), write an observation, check the acknowledgment box, and select **검토 의견 저장** (Save review). Edit the note and save again. **검토 이력** (Review history) should show both revisions.

The image, map, and scores are synthetic. The app writes real SQLite records. To reopen them, run only the server command. The generator refuses to overwrite an existing demo.

[Watch the 23-second walkthrough](docs/assets/synthetic-demo/review-demo.gif) · [Screenshots and instructions for a fresh demo](docs/synthetic-demo.md)

</details>

## Benchmarks

### MVTec AD transistor

Both configurations used 170 normal images for fitting and the 95th percentile of scores on 43 other normal images as the alert threshold. Results are means across seeds 42, 43, and 44 on the **same 40 defective and 60 normal test images**.

| Configuration | Defect recall | False alarm rate | Image AUROC |
| --- | ---: | ---: | ---: |
| PaDiM + ResNet-18 | 60.0% | 2.78% | 0.9175 |
| PatchCore + Wide ResNet-50-2 | **92.5%** | **1.67%** | **0.9911** |

PatchCore flagged **37 of 40 defective images** and one normal image in every run. Its mean recall exceeded PaDiM's by **32.5 percentage points**. Both the detector and the backbone changed. The extra PatchCore runs were planned after the first results were known, making this an exploratory comparison.

**CPU and GPU agreement.** A Mac CPU and a lab GPU agreed on all 100 alert decisions. Adding an anomaly area criterion to a lower score threshold reduced misses from three to zero and increased false alarms from one to two. This rule was selected on the same 100 images and awaits independent evaluation. The API still uses the original threshold.

[Three-seed results](reports/transistor-multiseed-exploratory-v1.md) · [Errors and timing](reports/padim-vs-patchcore-transistor-exploratory-v1.md) · [Per-image CPU and GPU comparison](https://github.com/juuu-sung/defectops/tree/main/reports/transistor-inspection-100)

### MPI-PCB on an 8 GB GPU

The [PatchCore experiment](scripts/run_mpi_patchcore_raw_bank.py) selected **78,643 representative features from 3,145,728 candidates** extracted from 256 normal training images. It cached features on disk and in host memory, processed them in [GPU batches](scripts/mpi_patchcore_scaling_runtime.py), and saved progress so selection could resume after interruption.

| Measurement | Lab result |
| --- | ---: |
| Feature selection, calibration, and reload | ~14 h 30 min |
| Peak GPU memory reserved by PyTorch | 2.928 GiB |
| Peak sampled process memory (RSS) | 13.413 GiB |
| Mean warm inference per image (12 regions) | 1.16 s |

The GPU figure measures memory reserved by PyTorch alone. Warm timing excludes model loading, file writes, and HTTP responses.

The candidate flagged all 55 known defective images but also flagged **15 of 256** images in a separate normal validation set, above the target of 12. Results varied when the calibration samples changed. The candidate remains [a research experiment](reports/mpi-patchcore-raw-bank-v1-received-review.md) separate from the transistor API.

## System architecture

```mermaid
flowchart LR
    A["FastAPI + PatchCore"] --> B["Inspection files"]
    B -->|Auto-register| C[("SQLite")]
    D["Manual import"] --> C
    C <--> E["Streamlit review"]
    E -->|Approved revision| F["Mock ticket"]
```

- **Inspection.** A single local [FastAPI worker](src/defectops/inspection_api.py) loads the transistor model once. It saves the image, score, threshold, map, and model identifiers. If registration fails, retry registration with the same inspection ID.
- **Human review.** The [review store](src/defectops/review_store.py) verifies file hashes and appends revisions. Each mock ticket links to the exact review, standard operating procedure (SOP) text, and approved draft. Editing a review requires fresh approval. Reviewer names are self-reported and tickets stay local.

**Upgrading an existing review database.** [Back up and explicitly upgrade](docs/api-review-integration.md#검토-db-확인과-명시적-이관) v1–v3 stores before opening them. Research-only results stay out of the review queue. If two tabs edit the same revision, the second writer must inspect the newer opinion before saving. A repeated review submission does not create another revision.

A [Windows GPU run](docs/api-review-integration.md) confirmed automatic registration, a saved review, and an SOP link after a browser refresh for one image. A [separate manually imported case](reports/local-review-to-mock-ticket-demo-v1.md) reached approval and mock ticket creation.

## Documentation

Most guides and reports are in Korean. For real inference, use a full Git clone and keep the unauthenticated API on `127.0.0.1`.

| Goal | Start here |
| --- | --- |
| Explore the demos | [3D workspace](output/defectops-inspection-lab/) · [Streamlit walkthrough](docs/assets/synthetic-demo/review-demo.gif) |
| Reproduce a benchmark | [Dataset preparation](data/README.md) · [Fixed split and checksums](data/manifests/transistor-v1.json) · [Seed protocol](docs/transistor-multiseed.md) · [Configs](configs/) |
| Inspect a real image | [Local API setup](docs/patchcore-local-api.md) for Windows CUDA or Apple Silicon CPU. Requires the matching model and evaluation bundles plus a 1024 × 1024 RGB PNG. |
| Review an existing inspection | [Import results](docs/review-store.md) · [Walk through a mock ticket](docs/demo-runbook.md) |
| Explore other datasets | [Real-IAD, VisA, and MPI-PCB reports](reports/) · [MPI input review](docs/mpi-input-review-notes-v1.md) |

To check the MVTec AD split before a run, place the original transistor dataset under `data/transistor/`. The [verification script](scripts/prepare_data.py) checks the files against the published manifest. Expect 170 training, 43 calibration, and 100 test images.

```sh
python scripts/prepare_data.py verify --root data --manifest data/manifests/transistor-v1.json
```

## Roadmap

- Verify approval, mock ticket creation, and recovery after server restart on the same automatically registered GPU case.
- Measure end-to-end API latency and prevent duplicate inspection requests.
- Evaluate the frozen transistor rule on independent images and investigate MPI-PCB false alarms and calibration sensitivity.

## Contributing

[Open an issue](https://github.com/juuu-sung/defectops/issues) with a reproducible example, expected behavior, and actual output. For a pull request, run the [CPU tests](#run-the-cpu-tests) and include a regression test for behavior changes. For benchmark changes, report the split, seeds, hardware, and threshold selection method. Use synthetic examples in public reports.

## License

The public release uses the [Apache License 2.0](https://github.com/juuu-sung/defectops/blob/main/LICENSE) for original code and documentation unless marked otherwise. See [NOTICE](https://github.com/juuu-sung/defectops/blob/main/NOTICE) and [third-party notices](https://github.com/juuu-sung/defectops/blob/main/THIRD_PARTY_NOTICES.md) for exceptions. Dataset images, masks, pretrained weights, lab checkpoints, and real review databases are excluded from the source distribution. Data and model providers set their own terms.
