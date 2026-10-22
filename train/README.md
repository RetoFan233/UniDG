# Training

The paper path is Diversity-SFT, then Consistency-RFT. RFT scores each sample with Defect-Und and Defect-Recog at equal weight. The released Defect-Recog model is SegFormer-B5.

Install from the repository root, then edit the `/path/to/...` entries in the yaml you are about to run.

```bash
pip install -r requirements.txt
pip install -r train/requirements.txt
```

| Stage | Guide | Launch |
|---|---|---|
| Inpainting Agent | [recover/README.md](recover/README.md) | `accelerate launch --num_processes 8 train/recover/train.py --config train/recover/config.yaml` |
| Diversity-SFT | [sft/README.md](sft/README.md) | `accelerate launch --num_processes 8 train/sft/train.py --config train/sft/config.yaml` |
| Consistency-RFT | [rft/README.md](rft/README.md) | `accelerate launch --num_processes 8 train/rft/train.py --config train/rft/config.py:unidg` |
| Reward models | [rewards/README.md](rewards/README.md) | see that guide |

## Data the trainers expect

SFT and the recognition reward read the same tree. One folder per dataset:

```
Generation/
  mvtec-ad/
    train/
      NG/             # defect images
      refined_mask/   # mask with the same file stem; pesudo_mask is the fallback
research_data_2_processed/
  <dataset>/
    train/
      NG/
      refined_mask/
```

There is no `train/OK` split in the Diversity-SFT tree. The Inpainting Agent writes `train/inpainting_result/<stem>_inpainted.png` beside `NG/`, and Diversity-SFT reads that file for the cosine penalty. The understanding-reward json and the RFT jsonl point at files inside this tree. Image paths in `train/rewards/und/defect_reward_train.json` are relative to the directory that contains both `Generation/` and `research_data_2_processed/`.
