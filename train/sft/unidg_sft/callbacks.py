import lightning as L
from PIL import Image, ImageFilter, ImageDraw
import numpy as np
from transformers import pipeline
import cv2
import torch
import os
from ..models.pipeline_tools import encode_images, prepare_text_input
import json
import math

try:
    import wandb
except ImportError:
    wandb = None

def f(r, T=0.6, beta=0.1):
    return np.where(r < T, beta + (1 - beta) / T * r, 1)


def get_bbox_from_mask(mask):
    h,w = mask.shape[0],mask.shape[1]

    if mask.sum() < 10:
        return 0,h,0,w
    rows = np.any(mask,axis=1)
    cols = np.any(mask,axis=0)
    y1,y2 = np.where(rows)[0][[0,-1]]
    x1,x2 = np.where(cols)[0][[0,-1]]
    return (y1,y2,x1,x2)



def expand_bbox(mask, yyxx, ratio, min_crop=0):
    y1,y2,x1,x2 = yyxx
    H,W = mask.shape[0], mask.shape[1]

    yyxx_area = (y2-y1+1) * (x2-x1+1)
    r1 = yyxx_area / (H * W)
    r2 = f(r1)
    ratio = math.sqrt(r2 / r1)

    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    h = ratio * (y2-y1+1)
    w = ratio * (x2-x1+1)
    h = max(h,min_crop)
    w = max(w,min_crop)

    x1 = int(xc - w * 0.5)
    x2 = int(xc + w * 0.5)
    y1 = int(yc - h * 0.5)
    y2 = int(yc + h * 0.5)

    x1 = max(0,x1)
    x2 = min(W,x2)
    y1 = max(0,y1)
    y2 = min(H,y2)
    return (y1,y2,x1,x2)


def pad_to_square(image, pad_value = 255, random = False):
    H,W = image.shape[0], image.shape[1]
    if H == W:
        return image

    padd = abs(H - W)
    if random:
        padd_1 = int(np.random.randint(0,padd))
    else:
        padd_1 = int(padd / 2)
    padd_2 = padd - padd_1

    if len(image.shape) == 2: 
        if H > W:
            pad_param = ((0, 0), (padd_1, padd_2))
        else:
            pad_param = ((padd_1, padd_2), (0, 0))
    elif len(image.shape) == 3: 
        if H > W:
            pad_param = ((0, 0), (padd_1, padd_2), (0, 0))
        else:
            pad_param = ((padd_1, padd_2), (0, 0), (0, 0))

    image = np.pad(image, pad_param, 'constant', constant_values=pad_value)
    return image


def expand_image_mask(image, mask, ratio=1.4):
    h,w = image.shape[0], image.shape[1]
    H,W = int(h * ratio), int(w * ratio) 
    h1 = int((H - h) // 2)
    h2 = H - h - h1
    w1 = int((W -w) // 2)
    w2 = W -w - w1

    pad_param_image = ((h1,h2),(w1,w2),(0,0))
    pad_param_mask = ((h1,h2),(w1,w2))
    image = np.pad(image, pad_param_image, 'constant', constant_values=255)
    mask = np.pad(mask, pad_param_mask, 'constant', constant_values=0)
    return image, mask

def box2squre(image, box):
    H,W = image.shape[0], image.shape[1]
    y1,y2,x1,x2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    h,w = y2-y1, x2-x1

    if h >= w:
        x1 = cx - h//2
        x2 = cx + h//2
    else:
        y1 = cy - w//2
        y2 = cy + w//2
    x1 = max(0,x1)
    x2 = min(W,x2)
    y1 = max(0,y1)
    y2 = min(H,y2)
    return (y1,y2,x1,x2)

def crop_back(pred, tar_image, extra_sizes, tar_box_yyxx_crop):
    H1, W1, H2, W2 = extra_sizes
    y1,y2,x1,x2 = tar_box_yyxx_crop    
    pred = cv2.resize(pred, (W2, H2))
    m = 2 # maigin_pixel

    if W1 == H1:
        tar_image[y1+m :y2-m, x1+m:x2-m, :] =  pred[m:-m, m:-m]
        return tar_image

    if W1 < W2:
        pad1 = int((W2 - W1) / 2)
        pad2 = W2 - W1 - pad1
        pred = pred[:,pad1: -pad2, :]
    else:
        pad1 = int((H2 - H1) / 2)
        pad2 = H2 - H1 - pad1
        pred = pred[pad1: -pad2, :, :]

    gen_image = tar_image.copy()
    gen_image[y1+m :y2-m, x1+m:x2-m, :] =  pred[m:-m, m:-m]
    return gen_image


class TrainingCallback(L.Callback):
    def __init__(self, run_name, training_config: dict = {}):
        self.run_name, self.training_config = run_name, training_config

        self.print_every_n_steps = training_config.get("print_every_n_steps", 10)
        self.save_interval = training_config.get("save_interval", 1000)
        self.sample_interval = training_config.get("sample_interval", 1000)
        self.save_path = training_config.get("save_path", "./output")

        self.wandb_config = training_config.get("wandb", None)
        self.use_wandb = (
            wandb is not None and os.environ.get("WANDB_API_KEY") is not None
        )

        self.total_steps = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        gradient_size = 0
        max_gradient_size = 0
        count = 0
        for _, param in pl_module.named_parameters():
            if param.grad is not None:
                gradient_size += param.grad.norm(2).item()
                max_gradient_size = max(max_gradient_size, param.grad.norm(2).item())
                count += 1
        if count > 0:
            gradient_size /= count

        self.total_steps += 1

        # Print training progress every n steps
        if self.use_wandb:
            report_dict = {
                "steps": batch_idx,
                "steps": self.total_steps,
                "epoch": trainer.current_epoch,
                "gradient_size": gradient_size,
            }
            loss_value = outputs["loss"].item() * trainer.accumulate_grad_batches
            report_dict["loss"] = loss_value
            report_dict["t"] = pl_module.last_t
            wandb.log(report_dict)

        if self.total_steps % self.print_every_n_steps == 0:
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps}, Batch: {batch_idx}, Loss: {pl_module.log_loss:.4f}, Gradient size: {gradient_size:.4f}, Max gradient size: {max_gradient_size:.4f}"
            )

        # Save LoRA weights at specified intervals
        if (self.total_steps % self.save_interval == 0 or self.total_steps == 1) and self.total_steps < 15500:
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps} - Saving LoRA weights"
            )
            pl_module.save_lora(
                f"{self.save_path}/{self.run_name}/ckpt/{self.total_steps}"
            )

        # Generate and save a sample image at specified intervals   or self.total_steps == 1
        if self.total_steps % self.sample_interval == 0 or self.total_steps == 1:
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps} - Generating a sample"
            )
            # self.generate_a_sample(
            #     trainer,
            #     pl_module,
            #     self.total_steps,
            #     f"{self.save_path}/{self.run_name}/output_diptych",
            #     f"lora_{self.total_steps}",
            # )

    @torch.no_grad()
    def generate_a_sample(
        self,
        trainer,
        pl_module,
        steps,
        save_path,
        file_name,
    ):
        # TODO: change this two variables to parameters

        seed = 42
        size = (768, 768)

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        def final_inference(test_dir):
            
            os.makedirs(os.path.join(save_path, f"{file_name}_seed{seed}"), exist_ok=True)

            source_dir = f"{test_dir}/tar_image"
            mask_dir = f"{test_dir}/tar_mask"
            reference_dir = f"{test_dir}/ref_image"
            ref_mask_dir = f"{test_dir}/ref_mask"

            source_images = [f for f in os.listdir(source_dir) if f.endswith(".png") or f.endswith(".jpg")]

            for source_image_filename in source_images:

                source_image_path = os.path.join(source_dir, source_image_filename)
                mask_image_path = os.path.join(mask_dir, source_image_filename)
  
                if os.path.exists(mask_image_path):

                    print(f"Processing {source_image_filename}...")

                    ref_image_path = os.path.join(reference_dir, source_image_filename)
                    ref_mask_path = os.path.join(ref_mask_dir, source_image_filename)

                    ref_image = cv2.imread(ref_image_path)
                    ref_image = cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB)
                    tar_image = cv2.imread(source_image_path)
                    tar_image = cv2.cvtColor(tar_image, cv2.COLOR_BGR2RGB)
                    ref_mask = (cv2.imread(ref_mask_path) > 128).astype(np.uint8)[:, :, 0]
                    tar_mask = (cv2.imread(mask_image_path) > 128).astype(np.uint8)[:, :, 0]

                    if tar_mask.shape != tar_image.shape:
                        tar_mask = cv2.resize(tar_mask, (tar_image.shape[1], tar_image.shape[0]))

                    ref_box_yyxx = get_bbox_from_mask(ref_mask)
                    ref_mask_3 = np.stack([ref_mask,ref_mask,ref_mask],-1)
                    masked_ref_image = ref_image * ref_mask_3 + np.ones_like(ref_image) * 255 * (1-ref_mask_3) 
                    y1,y2,x1,x2 = ref_box_yyxx
                    masked_ref_image = masked_ref_image[y1:y2,x1:x2,:] 
                    ref_mask = ref_mask[y1:y2,x1:x2] 
                    ratio = 1.3
                    masked_ref_image, ref_mask = expand_image_mask(masked_ref_image, ref_mask, ratio=ratio) 

                    masked_ref_image = pad_to_square(masked_ref_image, pad_value = 255, random = False) 

                    # kernel = np.ones((7, 7), np.uint8)
                    # iterations = 2
                    # tar_mask = cv2.dilate(tar_mask, kernel, iterations=iterations)

                    # zome in
                    tar_box_yyxx = get_bbox_from_mask(tar_mask)
                    tar_box_yyxx = expand_bbox(tar_mask, tar_box_yyxx, ratio=1.2)

                    tar_box_yyxx_crop =  expand_bbox(tar_image, tar_box_yyxx, ratio=2)    #1.2 1.6
                    tar_box_yyxx_crop = box2squre(tar_image, tar_box_yyxx_crop) # crop box
                    y1,y2,x1,x2 = tar_box_yyxx_crop

                    old_tar_image = tar_image.copy()

                    tar_image = tar_image[y1:y2,x1:x2,:]
                    tar_mask = tar_mask[y1:y2,x1:x2]

                    H1, W1 = tar_image.shape[0], tar_image.shape[1]
                    # zome in

                    tar_mask = pad_to_square(tar_mask, pad_value=0)
                    tar_mask = cv2.resize(tar_mask, size)

                    masked_ref_image = cv2.resize(masked_ref_image.astype(np.uint8), size).astype(np.uint8)
                    pipe_prior_output = pl_module.flux_redux(Image.fromarray(masked_ref_image))

                    tar_image = pad_to_square(tar_image, pad_value=255)
                    H2, W2 = tar_image.shape[0], tar_image.shape[1]

                    tar_image = cv2.resize(tar_image, size)
                    diptych_ref_tar = np.concatenate([masked_ref_image, tar_image], axis=1)

                    tar_mask = np.stack([tar_mask,tar_mask,tar_mask],-1)
                    mask_black = np.ones_like(tar_image) * 0
                    mask_diptych = np.concatenate([mask_black, tar_mask], axis=1)

                    diptych_ref_tar = Image.fromarray(diptych_ref_tar)
                    mask_diptych[mask_diptych == 1] = 255
                    mask_diptych = Image.fromarray(mask_diptych)

                    generator = torch.Generator(pl_module.device).manual_seed(seed)
                    edited_image = pl_module.flux_fill_pipe(
                        image=diptych_ref_tar,
                        mask_image=mask_diptych,
                        height=mask_diptych.size[1],
                        width=mask_diptych.size[0],
                        max_sequence_length=512,
                        generator=generator,
                        **pipe_prior_output,  # Use the output from the prior redux model
                    ).images[0]

                    t_width, t_height = edited_image.size
                    start_x = t_width // 2
                    edited_image = edited_image.crop((start_x, 0, t_width, t_height))

                    edited_image = np.array(edited_image)
                    edited_image = crop_back(edited_image, old_tar_image, np.array([H1, W1, H2, W2]), np.array(tar_box_yyxx_crop)) 
                    edited_image = Image.fromarray(edited_image)

                    # Save the result
                    edited_image_save_path = os.path.join(save_path, f"{file_name}_seed{seed}", f"{source_image_filename}")
                    edited_image.save(edited_image_save_path)
                else:
                    print(f"No mask for {source_image_filename}, skipping.")
                    
        # replace test_dir with the path to your test directory, like data/test/garment
        test_dir = "path/to/test"
        
        if os.path.exists(test_dir):
            final_inference(test_dir)


class TrainingIndustrialCallback(L.Callback):
    def __init__(self, run_name, training_config: dict = {}):
        self.run_name, self.training_config = run_name, training_config

        self.print_every_n_steps = training_config.get("print_every_n_steps", 10)
        self.save_interval = training_config.get("save_interval", 1000)
        self.sample_interval = training_config.get("sample_interval", 1000)
        self.save_path = training_config.get("save_path", "./output")

        self.wandb_config = training_config.get("wandb", None)
        # self.use_wandb = (
        #     wandb is not None and os.environ.get("WANDB_API_KEY") is not None
        # )
        self.use_wandb = wandb is not None and bool(self.wandb_config)
        # 获取wandb运行ID，用于断点续训
        self.wandb_run_id = training_config.get("wandb_run_id", None)
        
        
        # 初始化wandb
        if self.use_wandb and self.wandb_config:
            wandb_init_kwargs = {
                "project": self.wandb_config.get("project", "insert-anything-industrial"),
                "name": f"{run_name}",
                "config": training_config,
            }
            
            if self.wandb_run_id:
                # 如果有run_id，恢复之前的运行
                wandb_init_kwargs["id"] = self.wandb_run_id
                wandb_init_kwargs["resume"] = "must"
                print(f"Resuming wandb run with ID: {self.wandb_run_id}")
            else:
                # 新的运行，允许重新开始
                wandb_init_kwargs["resume"] = "allow"
            
            self.wandb_run = wandb.init(**wandb_init_kwargs)
            
            # 保存wandb run ID以供后续使用
            if self.wandb_run:
                print(f"WandB run ID: {self.wandb_run.id}")
                # 可以将这个ID保存到文件中
                self._save_wandb_run_id(self.wandb_run.id)

        self.total_steps = 0

    def _save_wandb_run_id(self, run_id):
        """保存wandb run ID到文件"""
        wandb_id_file = os.path.join(self.save_path, self.run_name, "wandb_run_id.txt")
        os.makedirs(os.path.dirname(wandb_id_file), exist_ok=True)
        with open(wandb_id_file, 'w') as f:
            f.write(run_id)

    def _load_wandb_run_id(self):
        """从文件加载wandb run ID"""
        wandb_id_file = os.path.join(self.save_path, self.run_name, "wandb_run_id.txt")
        if os.path.exists(wandb_id_file):
            with open(wandb_id_file, 'r') as f:
                return f.read().strip()
        return None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        gradient_size = 0
        max_gradient_size = 0
        count = 0
        for _, param in pl_module.named_parameters():
            if param.grad is not None:
                gradient_size += param.grad.norm(2).item()
                max_gradient_size = max(max_gradient_size, param.grad.norm(2).item())
                count += 1
        if count > 0:
            gradient_size /= count

        self.total_steps += 1

        # Print training progress every n steps
        if self.use_wandb:
            report_dict = {
                "steps": batch_idx,
                "total_steps": self.total_steps,
                "epoch": trainer.current_epoch,
                "gradient_size": gradient_size,
                "max_gradient_size": max_gradient_size,
            }
            loss_value = outputs["loss"].item() * trainer.accumulate_grad_batches
            report_dict["loss"] = loss_value
            report_dict["t"] = pl_module.last_t
            wandb.log(report_dict)

        if self.total_steps % self.print_every_n_steps == 0:
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps}, Batch: {batch_idx}, Loss: {pl_module.log_loss:.4f}, Gradient size: {gradient_size:.4f}, Max gradient size: {max_gradient_size:.4f}"
            )

        # Save LoRA weights at specified intervals
        if (self.total_steps % self.save_interval == 0 or self.total_steps == 1):
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps} - Saving LoRA weights"
            )
            pl_module.save_lora(
                f"{self.save_path}/{self.run_name}/ckpt/{self.total_steps}"
            )
            pl_module.save_dinov3_projector(
                f"{self.save_path}/{self.run_name}/ckpt/{self.total_steps}/dinov3_projector.pt"
            )

        # Generate and save a sample image at specified intervals
        if self.total_steps % self.sample_interval == 0 or self.total_steps == 1:
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps} - Generating a sample"
            )
            
            checkpoint_path = f"{self.save_path}/{self.run_name}/ckpt/{self.total_steps}"
        
            # 保存完整的训练状态（包括LoRA权重）
            pl_module.save_training_state(checkpoint_path, self.total_steps)
            
            # 如果使用wandb，记录检查点路径
            if self.use_wandb:
                wandb.log({
                    "checkpoint_path": checkpoint_path,
                    "checkpoint_step": self.total_steps
                })
            
            self.generate_a_sample(
                trainer,
                pl_module,
                self.total_steps,
                f"{self.save_path}/{self.run_name}/output_industrial",
                f"lora_{self.total_steps}",
            )

    @torch.no_grad()
    def generate_a_sample(
        self,
        trainer,
        pl_module,
        steps,
        save_path,
        file_name,
    ):
        seed = 42
        size = (768, 768)

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 用于wandb记录的图像列表
        wandb_images = []

        def load_pairs_from_dict_file(file_path: str) -> dict:
            """从字典格式的文件中加载配对关系"""
            local_namespace = {}
            
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                exec(content, {}, local_namespace)
            
            return local_namespace.get('file_pairs', {})

        def find_reference_image_and_mask_from_pairs(image_name: str, pairs_dict: dict, 
                                                   reference_images_dir: str, reference_masks_dir: str) -> tuple:
            """根据配对关系查找参考图像和对应的mask"""
            if image_name not in pairs_dict:
                return None, None
            
            # 获取配对的参考图像名称
            reference_image_name = pairs_dict[image_name]
            
            # 构建参考图像路径
            possible_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            reference_image_path = None
            reference_mask_path = None
            
            # 查找参考图像
            base_name = os.path.splitext(reference_image_name)[0]
            for ext in possible_extensions:
                ref_path = os.path.join(reference_images_dir, f"{base_name}{ext}")
                if os.path.exists(ref_path):
                    reference_image_path = ref_path
                    break
            
            if reference_image_path is None:
                print(f"Warning: Reference image not found for {reference_image_name}")
                return None, None
            
            # 查找对应的mask（通常以_mask后缀命名）
            for ext in ['.png', '.jpg', '.jpeg']:
                mask_path = os.path.join(reference_masks_dir, f"{base_name}_mask{ext}")
                if os.path.exists(mask_path):
                    reference_mask_path = mask_path
                    break
            
            if reference_mask_path is None:
                print(f"Warning: Reference mask not found for {reference_image_name}")
                return reference_image_path, None
            
            return reference_image_path, reference_mask_path

        def final_inference(test_dir):
            
            os.makedirs(os.path.join(save_path, f"{file_name}"), exist_ok=True)

            # 检查是否存在pairs文件
            pairs_file = None
            if self.training_config.get("pairs_file", None) is not None:
                pairs_file = self.training_config.get("pairs_file", None)
            else:
                # 尝试在test_dir下查找pairs文件
                possible_pairs_files = [
                    os.path.join(test_dir, "cross_inference_pairs", "ci_pairs_dict.py"),
                    os.path.join(test_dir, "pairs_dict.py"),
                    os.path.join(test_dir, "ci_pairs_dict.py")
                ]
                for pf in possible_pairs_files:
                    if os.path.exists(pf):
                        pairs_file = pf
                        break
            
            pairs_dict = {}
            if pairs_file and os.path.exists(pairs_file):
                try:
                    pairs_dict = load_pairs_from_dict_file(pairs_file)
                    print(f"Loaded {len(pairs_dict)} pairs from {pairs_file}")
                except Exception as e:
                    print(f"Error loading pairs file: {e}")
                    pairs_dict = {}

            # mvtec-ad类型的结构
            ng_path = os.path.join(test_dir, "NG")
            refined_mask_path = os.path.join(test_dir, "refined_mask")
            
            # 获取所有NG图像
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG']
            ng_images = []
            for ext in image_extensions:
                import glob
                ng_images.extend(glob.glob(os.path.join(ng_path, ext)))
            
            print(f"Found {len(ng_images)} images in {test_dir}")
            
            # 限制处理的图像数量以避免wandb日志过大
            ng_images = ng_images[:5]
            
            for image_path in ng_images:
                image_name = os.path.basename(image_path)
                image_name_no_ext = os.path.splitext(image_name)[0]
                mask_path = os.path.join(refined_mask_path, f"{image_name_no_ext}_mask.png")
                
                if not os.path.exists(mask_path):
                    print(f"No mask for {image_name}, skipping.")
                    continue
                
                print(f"Processing {image_name}...")
                
                # 使用pairs构建交叉测试样本
                if pairs_dict and image_name in pairs_dict:
                    # 根据pairs查找参考图像和mask
                    reference_path, reference_mask_path = find_reference_image_and_mask_from_pairs(
                        image_name, pairs_dict, ng_path, refined_mask_path
                    )
                    if reference_path is None or reference_mask_path is None:
                        print(f"No paired reference for {image_name}, skipping.")
                        continue
                else:
                    print(f"No pairs file found, skipping.")
                    continue
                
                print(f"Using paired reference: {os.path.basename(reference_path)}")
                
                ref_image = cv2.imread(reference_path)
                ref_image = cv2.cvtColor(ref_image, cv2.COLOR_BGR2RGB)
                tar_image = cv2.imread(image_path)
                tar_image = cv2.cvtColor(tar_image, cv2.COLOR_BGR2RGB)
                ref_mask = (cv2.imread(reference_mask_path) > 128).astype(np.uint8)[:, :, 0]
                tar_mask = (cv2.imread(mask_path) > 128).astype(np.uint8)[:, :, 0]

                if tar_mask.shape != tar_image.shape:
                    tar_mask = cv2.resize(tar_mask, (tar_image.shape[1], tar_image.shape[0]))

                ref_box_yyxx = get_bbox_from_mask(ref_mask)
                ref_mask_3 = np.stack([ref_mask,ref_mask,ref_mask],-1)
                masked_ref_image = ref_image * ref_mask_3 + np.ones_like(ref_image) * 255 * (1-ref_mask_3) 
                y1,y2,x1,x2 = ref_box_yyxx
                masked_ref_image = masked_ref_image[y1:y2,x1:x2,:] 
                ref_mask = ref_mask[y1:y2,x1:x2] 
                ratio = 1.3
                masked_ref_image, ref_mask = expand_image_mask(masked_ref_image, ref_mask, ratio=ratio) 

                masked_ref_image = pad_to_square(masked_ref_image, pad_value = 255, random = False) 

                # kernel = np.ones((7, 7), np.uint8)
                # iterations = 2
                # tar_mask = cv2.dilate(tar_mask, kernel, iterations=iterations)

                # zome in
                tar_box_yyxx = get_bbox_from_mask(tar_mask)
                tar_box_yyxx = expand_bbox(tar_mask, tar_box_yyxx, ratio=1.2)

                tar_box_yyxx_crop =  expand_bbox(tar_image, tar_box_yyxx, ratio=2)    #1.2 1.6
                tar_box_yyxx_crop = box2squre(tar_image, tar_box_yyxx_crop) # crop box
                y1,y2,x1,x2 = tar_box_yyxx_crop

                old_tar_image = tar_image.copy()

                tar_image = tar_image[y1:y2,x1:x2,:]
                tar_mask = tar_mask[y1:y2,x1:x2]

                H1, W1 = tar_image.shape[0], tar_image.shape[1]
                # zome in

                tar_mask = pad_to_square(tar_mask, pad_value=0)
                tar_mask = cv2.resize(tar_mask, size)

                masked_ref_image = cv2.resize(masked_ref_image.astype(np.uint8), size).astype(np.uint8)
                pipe_prior_output = pl_module.flux_redux(Image.fromarray(masked_ref_image))

                tar_image = pad_to_square(tar_image, pad_value=255)
                H2, W2 = tar_image.shape[0], tar_image.shape[1]

                tar_image = cv2.resize(tar_image, size)
                diptych_ref_tar = np.concatenate([masked_ref_image, tar_image], axis=1)

                tar_mask = np.stack([tar_mask,tar_mask,tar_mask],-1)
                mask_black = np.ones_like(tar_image) * 0
                mask_diptych = np.concatenate([mask_black, tar_mask], axis=1)

                diptych_ref_tar = Image.fromarray(diptych_ref_tar)
                mask_diptych[mask_diptych == 1] = 255
                mask_diptych = Image.fromarray(mask_diptych)

                generator = torch.Generator(pl_module.device).manual_seed(seed)
                edited_image = pl_module.flux_fill_pipe(
                    image=diptych_ref_tar,
                    mask_image=mask_diptych,
                    height=mask_diptych.size[1],
                    width=mask_diptych.size[0],
                    max_sequence_length=512,
                    num_inference_steps=20,
                    generator=generator,
                    **pipe_prior_output,  # Use the output from the prior redux model
                ).images[0]

                t_width, t_height = edited_image.size
                start_x = t_width // 2
                edited_image = edited_image.crop((start_x, 0, t_width, t_height))

                edited_image = np.array(edited_image)
                edited_image = crop_back(edited_image, old_tar_image, np.array([H1, W1, H2, W2]), np.array(tar_box_yyxx_crop)) 
                edited_image = Image.fromarray(edited_image)

                # Save the result
                edited_image_save_path = os.path.join(save_path, f"{file_name}", f"{image_name}")
                edited_image.save(edited_image_save_path)
            
            
                # 在拼接前确保所有图像具有相同的尺寸
                # 获取tar_image的尺寸作为目标尺寸
                target_height, target_width = tar_image.shape[:2]
                
                # 调整edited_image的尺寸以匹配tar_image
                if edited_image.size != (target_width, target_height):
                    edited_image = edited_image.resize((target_width, target_height), Image.Resampling.LANCZOS)
                
                # 确保edited_image是numpy数组格式
                edited_image_array = np.array(edited_image)
                
                comparison = np.concatenate([tar_image, tar_mask, edited_image_array], axis=1)
                
                # 为wandb准备图像
                if self.use_wandb:
                    wandb_images.append(
                        wandb.Image(
                            Image.fromarray(comparison),
                            caption=f"Step {steps} - {image_name}: Original | Masked | Recovered"
                        )
                    )

        # 设置测试目录路径
        test_dir = self.training_config.get("preview_dir") or ""
        was_training = pl_module.transformer.training
        try:
            if test_dir and os.path.exists(test_dir):
                final_inference(test_dir)
            elif test_dir:
                print(f"Preview directory {test_dir} not found, skipping sample generation")
        finally:
            if was_training:
                pl_module.transformer.train()

        # 上传图像到wandb
        if self.use_wandb and wandb_images:
            wandb.log({
                f"samples_step_{steps}": wandb_images,
                "sample_step": steps
            })
            print(f"Uploaded {len(wandb_images)} sample images to wandb")

    def on_train_end(self, trainer, pl_module):
        """训练结束时关闭wandb"""
        if self.use_wandb:
            wandb.finish()

class TrainingRecoverCallback(L.Callback):
    def __init__(self, run_name, training_config: dict = {}):
        self.run_name, self.training_config = run_name, training_config

        self.print_every_n_steps = training_config.get("print_every_n_steps", 10)
        self.save_interval = training_config.get("save_interval", 1000)
        self.sample_interval = training_config.get("sample_interval", 1000)
        self.save_path = training_config.get("save_path", "./output")

        self.wandb_config = training_config.get("wandb", None)
        # self.use_wandb = (
        #     wandb is not None and os.environ.get("WANDB_API_KEY") is not None
        # )
        self.use_wandb = wandb is not None and bool(self.wandb_config)
        # 获取wandb运行ID，用于断点续训
        self.wandb_run_id = training_config.get("wandb_run_id", None)
        
        
        # 初始化wandb
        if self.use_wandb and self.wandb_config:
            wandb_init_kwargs = {
                "project": self.wandb_config.get("project", "recover-anything"),
                "name": f"{run_name}",
                "config": training_config,
            }
            
            if self.wandb_run_id:
                # 如果有run_id，恢复之前的运行
                wandb_init_kwargs["id"] = self.wandb_run_id
                wandb_init_kwargs["resume"] = "must"
                print(f"Resuming wandb run with ID: {self.wandb_run_id}")
            else:
                # 新的运行，允许重新开始
                wandb_init_kwargs["resume"] = "allow"
            
            self.wandb_run = wandb.init(**wandb_init_kwargs)
            
            # 保存wandb run ID以供后续使用
            if self.wandb_run:
                print(f"WandB run ID: {self.wandb_run.id}")
                # 可以将这个ID保存到文件中
                self._save_wandb_run_id(self.wandb_run.id)

        self.total_steps = 0
    
    def _save_wandb_run_id(self, run_id):
        """保存wandb run ID到文件"""
        wandb_id_file = os.path.join(self.save_path, self.run_name, "wandb_run_id.txt")
        os.makedirs(os.path.dirname(wandb_id_file), exist_ok=True)
        with open(wandb_id_file, 'w') as f:
            f.write(run_id)

    def _load_wandb_run_id(self):
        """从文件加载wandb run ID"""
        wandb_id_file = os.path.join(self.save_path, self.run_name, "wandb_run_id.txt")
        if os.path.exists(wandb_id_file):
            with open(wandb_id_file, 'r') as f:
                return f.read().strip()
        return None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        gradient_size = 0
        max_gradient_size = 0
        count = 0
        for _, param in pl_module.named_parameters():
            if param.grad is not None:
                gradient_size += param.grad.norm(2).item()
                max_gradient_size = max(max_gradient_size, param.grad.norm(2).item())
                count += 1
        if count > 0:
            gradient_size /= count

        self.total_steps += 1

        # Print training progress every n steps
        if self.use_wandb:
            report_dict = {
                "steps": batch_idx,
                "total_steps": self.total_steps,
                "epoch": trainer.current_epoch,
                "gradient_size": gradient_size,
                "max_gradient_size": max_gradient_size,
            }
            loss_value = outputs["loss"].item() * trainer.accumulate_grad_batches
            report_dict["loss"] = loss_value
            report_dict["t"] = pl_module.last_t
            wandb.log(report_dict)

        if self.total_steps % self.print_every_n_steps == 0:
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps}, Batch: {batch_idx}, Loss: {pl_module.log_loss:.4f}, Gradient size: {gradient_size:.4f}, Max gradient size: {max_gradient_size:.4f}"
            )

        # Save LoRA weights at specified intervals
        if (self.total_steps % self.save_interval == 0 or self.total_steps == 1):
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps} - Saving LoRA weights"
            )
            pl_module.save_lora(
                f"{self.save_path}/{self.run_name}/ckpt/{self.total_steps}"
            )

        # Generate and save a sample image at specified intervals
        if self.total_steps % self.sample_interval == 0 or self.total_steps == 1:
            print(
                f"Epoch: {trainer.current_epoch}, Steps: {self.total_steps} - Generating a sample"
            )
            
            checkpoint_path = f"{self.save_path}/{self.run_name}/ckpt/{self.total_steps}"
        
            # 保存完整的训练状态（包括LoRA权重）
            pl_module.save_training_state(checkpoint_path, self.total_steps)
            
            # 如果使用wandb，记录检查点路径
            if self.use_wandb:
                wandb.log({
                    "checkpoint_path": checkpoint_path,
                    "checkpoint_step": self.total_steps
                })
            
            self.generate_a_sample(
                trainer,
                pl_module,
                self.total_steps,
                f"{self.save_path}/{self.run_name}/output_recover",
                f"lora_{self.total_steps}",
            )

    @torch.no_grad()
    def generate_a_sample(
        self,
        trainer,
        pl_module,
        steps,
        save_path,
        file_name,
    ):
        seed = 42
        size = (512, 512)

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        # 用于wandb记录的图像列表
        wandb_images = []

        def final_inference(test_dir):
            
            os.makedirs(os.path.join(save_path, f"{file_name}_seed{seed}"), exist_ok=True)
            os.makedirs(os.path.join(save_path, f"{file_name}_seed{seed}_compare"), exist_ok=True)

            source_dir = f"{test_dir}/NG"
            mask_dir = f"{test_dir}/refined_mask"

            if not os.path.exists(source_dir) or not os.path.exists(mask_dir):
                print(f"Test directories not found: {source_dir} or {mask_dir}")
                return

            source_images = [f for f in os.listdir(source_dir) if f.endswith((".png", ".jpg", ".jpeg"))]
            
            # 限制测试图像数量
            source_images = source_images[:5]  # 减少到5张以避免wandb日志过大

            for i, source_image_filename in enumerate(source_images):
                source_image_path = os.path.join(source_dir, source_image_filename)
                
                # 查找对应的mask文件
                base_name = os.path.splitext(source_image_filename)[0]
                mask_candidates = [
                    f"{base_name}_mask.png",
                    f"{base_name}.png",
                    source_image_filename  # 同名文件
                ]
                
                mask_image_path = None
                for mask_name in mask_candidates:
                    potential_path = os.path.join(mask_dir, mask_name)
                    if os.path.exists(potential_path):
                        mask_image_path = potential_path
                        break
                
                if not mask_image_path:
                    print(f"No mask found for {source_image_filename}, skipping.")
                    continue

                print(f"Processing {source_image_filename}...")

                # 加载图像和mask
                tar_image = cv2.imread(source_image_path)
                tar_image = cv2.cvtColor(tar_image, cv2.COLOR_BGR2RGB)
                tar_mask = cv2.imread(mask_image_path, cv2.IMREAD_GRAYSCALE)
                old_tar_mask = tar_mask.copy()
                tar_mask = (tar_mask > 128).astype(np.uint8)
                

                # 调整mask尺寸以匹配图像
                if tar_mask.shape != tar_image.shape[:2]:
                    tar_mask = cv2.resize(tar_mask, (tar_image.shape[1], tar_image.shape[0]))

                # 扩展mask边界（可选）
                kernel = np.ones((5, 5), np.uint8)
                tar_mask = cv2.dilate(tar_mask, kernel, iterations=1)

                # 获取mask区域的bounding box进行裁剪
                tar_box_yyxx = get_bbox_from_mask(tar_mask)
                tar_box_yyxx = expand_bbox(tar_mask, tar_box_yyxx, ratio=1.2)
                tar_box_yyxx_crop = expand_bbox(tar_image, tar_box_yyxx, ratio=1.5)
                tar_box_yyxx_crop = box2squre(tar_image, tar_box_yyxx_crop)
                
                y1, y2, x1, x2 = tar_box_yyxx_crop
                old_tar_image = tar_image.copy()

                # 裁剪图像和mask
                tar_image = tar_image[y1:y2, x1:x2, :]
                tar_mask = tar_mask[y1:y2, x1:x2]
                H1, W1 = tar_image.shape[0], tar_image.shape[1]

                # 填充为正方形并调整大小
                tar_image = pad_to_square(tar_image, pad_value=255)
                tar_mask = pad_to_square(tar_mask, pad_value=0)
                H2, W2 = tar_image.shape[0], tar_image.shape[1]

                tar_image = cv2.resize(tar_image, size)
                tar_mask = cv2.resize(tar_mask, size)

                # 转换为PIL图像
                image_pil = Image.fromarray(tar_image)
                mask_pil = Image.fromarray((tar_mask * 255).astype(np.uint8))

                # 使用RecoverAnything模型进行推理
                generator = torch.Generator(pl_module.device).manual_seed(seed)
                
                # 直接使用FluxFill管道进行图像修复
                edited_image = pl_module.flux_fill_pipe(
                    image=image_pil,
                    mask_image=mask_pil,
                    prompt="",  # 空文本提示
                    height=size[1],
                    width=size[0],
                    max_sequence_length=512,
                    generator=generator,
                    guidance_scale=3.5,
                ).images[0]

                # 将结果转换回原始尺寸和位置
                edited_image = np.array(edited_image)
                edited_image = crop_back(
                    edited_image, 
                    old_tar_image, 
                    np.array([H1, W1, H2, W2]), 
                    np.array(tar_box_yyxx_crop)
                )
                
                # 保存结果
                edited_image_pil = Image.fromarray(edited_image)
                edited_image_save_path = os.path.join(
                    save_path, 
                    f"{file_name}_seed{seed}", 
                    f"{source_image_filename}"
                )
                edited_image_pil.save(edited_image_save_path)
                
                # 创建对比图像
                # original_pil = Image.fromarray(old_tar_image)
                
                # 创建mask可视化
                # mask_vis = np.stack([tar_mask * 255, tar_mask * 255, tar_mask * 255], axis=-1)
                # mask_vis_pil = Image.fromarray(mask_vis.astype(np.uint8))
                
                # 创建被mask遮挡的图像
                # masked_image = old_tar_image.copy()
                # masked_image[tar_mask == 0] = 255  # 将mask区域设置为白色
                # masked_image_pil = Image.fromarray(masked_image)
                
                # 保存对比图
                # 创建被mask遮挡的图像用于可视化
                old_tar_mask_resized = cv2.resize(old_tar_mask, (old_tar_image.shape[1], old_tar_image.shape[0]))
                old_tar_mask_normalized = (old_tar_mask_resized > 128).astype(np.float32)
                old_tar_mask_3ch = np.stack([old_tar_mask_normalized, old_tar_mask_normalized, old_tar_mask_normalized], axis=-1)

                # 创建masked图像：mask区域显示为灰色/白色，非mask区域保持原样
                masked_visualization = old_tar_image * (1 - old_tar_mask_3ch) + np.ones_like(old_tar_image) * 128 * old_tar_mask_3ch

                comparison = np.concatenate([
                    old_tar_image,
                    masked_visualization.astype(np.uint8),
                    edited_image
                ], axis=1)
                
                comparison_path = os.path.join(
                    save_path, 
                    f"{file_name}_seed{seed}_compare", 
                    f"comparison_{source_image_filename}"
                )
                Image.fromarray(comparison).save(comparison_path)
                
                # 为wandb准备图像
                if self.use_wandb:
                    wandb_images.append(
                        wandb.Image(
                            Image.fromarray(comparison),
                            caption=f"Step {steps} - {source_image_filename}: Original | Masked | Recovered"
                        )
                    )

        # 设置测试目录路径
        test_dir = self.training_config.get("preview_dir") or ""
        was_training = pl_module.transformer.training
        try:
            if test_dir and os.path.exists(test_dir):
                final_inference(test_dir)
            elif test_dir:
                print(f"Preview directory {test_dir} not found, skipping sample generation")
        finally:
            if was_training:
                pl_module.transformer.train()

        # 上传图像到wandb
        if self.use_wandb and wandb_images:
            wandb.log({
                f"samples_step_{steps}": wandb_images,
                "sample_step": steps
            })
            print(f"Uploaded {len(wandb_images)} sample images to wandb")

    def on_train_end(self, trainer, pl_module):
        """训练结束时关闭wandb"""
        if self.use_wandb:
            wandb.finish()