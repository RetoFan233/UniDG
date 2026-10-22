# Training

The paper path is Diversity-SFT, then Consistency-RFT. RFT scores samples with the Defect-Und reward. The Defect-Recog reward is trained separately and is not called by the released RFT loop.

Install from the repository root, then edit the `/path/to/...` entries in the yaml you are about to run.

```bash
pip install -r requirements.txt
pip install -r train/requirements.txt
```

| Stage | Guide | Launch |
|---|---|---|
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

There is no `train/OK` split. The understanding-reward json and the RFT jsonl point at files inside this tree. Image paths in `train/rewards/und/defect_reward_train.json` are relative to the directory that contains both `Generation/` and `research_data_2_processed/`.
