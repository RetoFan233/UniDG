# Reward models

Consistency-RFT calls both rewards at weight 0.5. Defect-Und is a Qwen3-VL-4B model that scores how well a generated defect matches the reference. Defect-Recog is a SegFormer-B5 segmenter. The paper describes that reward as a ResNet-34 classifier plus a ViT-B/16 segmenter; the released checkpoint and trainer are the SegFormer-B5 update. RFT still reduces its output to the paper's score, the mean of classification match, pixel AUROC, pixel AP, and PRO.

The released checkpoints are on Hugging Face:

| Model | Backbone | Where |
|---|---|---|
| Defect-Und-Reward | Qwen3-VL-4B-Instruct | [retofan23333/UniDG-Defect-Und-Reward-Release](https://huggingface.co/retofan23333/UniDG-Defect-Und-Reward-Release) |
| Defect-Recog-Reward | SegFormer-B5 (`nvidia/mit-b5`) | [retofan23333/UniDG-Defect-Recog-Reward-Release](https://huggingface.co/retofan23333/UniDG-Defect-Recog-Reward-Release) |

Commands are run from the repository root. The shared image layout is in [train/README.md](../README.md).

## Defect-Und-Reward

`train/rewards/und/defect_reward_train.json` has 13,786 conversations. Each record has four images, in this order: reference image, reference mask, target image, target mask. Paths look like `Generation/mpdd/SFT_Gen/ref_image/...png` and are relative to the directory that contains both `Generation/` and `research_data_2_processed/`.

The user turn is the four images plus a transfer sentence. The assistant turn is a JSON score with `Analysis`, `Reference Adherence`, `Consistency`, `Reasonability`, and `Overall Quality`.

Train it with [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) on `Qwen/Qwen3-VL-4B-Instruct`. Register the file as a ShareGPT-style multimodal dataset:

```json
"unidg_defect_reward": {
  "file_name": "defect_reward_train.json",
  "formatting": "sharegpt",
  "columns": {"messages": "messages", "images": "images"},
  "tags": {
    "role_tag": "role",
    "content_tag": "content",
    "user_tag": "user",
    "assistant_tag": "assistant"
  }
}
```

Put the json where LLaMA-Factory can see it, and set that tool's image folder to the parent of `Generation/`. This repository does not include the LoRA rank or learning rate from the original 4B run.

RFT loads the reward with `Qwen3VLForConditionalGeneration.from_pretrained`. After LLaMA-Factory training, merge the LoRA into the base model and pass that full directory as `reward_model` in `train/rft/config.yaml`.

## Defect-Recog-Reward

The open-source reward model is SegFormer-B5 (`nvidia/mit-b5`), 28 classes, 512 input, batch size 32, AdamW at `6e-5`, 100 epochs, cross-entropy plus Dice. This replaces the ResNet-34 / ViT-B/16 pair in the paper. `mvtec-ad` is the validation set. Only datasets that contain an `SFT_Gen` directory are scanned. The file RFT loads is `final_model.pth`.

```bash
pip install -r requirements.txt
pip install -r train/requirements.txt
```

Edit `data.data_roots` in `train/rewards/recog/config/default.yaml`. Both entries must be real directories before launch:

```yaml
data:
  data_roots:
    - /path/to/Generation
    - /path/to/research_data_2_processed
```

```bash
python train/rewards/recog/train.py --config train/rewards/recog/config/default.yaml
```

WandB is off. Set `logging.wandb.enabled` to `true` to turn it on. Checkpoints are written every 10 epochs under `checkpoints/segformer_b5_all_data_no_early_stop/`, relative to the working directory. Logs go to `logs/train.log`.
