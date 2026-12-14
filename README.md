# MarineGuard AI

Underwater marine debris detection on the **SeaClear** dataset (29 fine-grained classes) using **YOLOv8n** (`imgsz=640`), paired with downstream ecological priority scoring (**XGBoost**) and grounded cleanup guidance (**Local RAG + LLM**).

## Detection Benchmark (`YOLOv8n`, `imgsz=640`)

| Stage | Split | `mAP50` | `mAP50-95` | Precision | Recall | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **M0 (Baseline)** | Smoke subset | `0.340` | `0.209` | — | — | Initial pipeline verification |
| **M1 (Full Train, 20 ep)** | `val` (773 imgs) | `0.486` | `0.343` | `0.744` | `0.418` | Trained on Tesla T4 (`train_20ep_t4`) |
| **M1 (Held-Out Eval)** | `test` (773 imgs) | **`0.5648`** | **`0.4130`** | **`0.7669`** | **`0.4900`** | `4.1 ms` inference per image on T4 |

## Key Takeaways & Limitations
- **Strong performance on key debris types:** High detection accuracy on `bag_plastic` (`0.995` mAP50), `tire_rubber` (`0.990`), `tube_cement` (`0.973`), `boot_rubber` (`0.934`), and `net_plastic` (`0.855`).
- **Class imbalance:** Rare classes with very few test instances (such as `sanitaries_plastic`, `cardboard_paper`, and `lid_plastic`) remain challenging and motivate targeted underwater augmentation (`M2`) and downstream risk prioritization.

## Planned Next Steps
1. **M2 Ablation:** Evaluate underwater-focused augmentations (`degrees`, `mixup`, `copy_paste`) on the same held-out `test` split.
2. **Ecological Priority Scorer:** Rank detections by hazard type, relative size, and density using **XGBoost**.
3. **Interactive Application:** Combine retrieved marine conservation guidelines (**RAG + LLM**) with priority scores in a **Streamlit** interface.
