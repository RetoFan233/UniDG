import lightning as L
from diffusers.pipelines import FluxFillPipeline, FluxPriorReduxPipeline
import torch
import os
import numpy as np
from peft import LoraConfig, get_peft_model_state_dict
import torch.nn as nn
import prodigyopt
from PIL import Image
from .transformer import tranformer_forward
from .pipeline_tools import encode_images, prepare_text_input, Flux_fill_encode_masks_images
from .image_project import image_output, image_output_with_dinov3, image_output_with_text
from .text_encoder import TextEncoderModule, TextPromptBuilder, get_zero_text_embeds
from .block import LearnableSobelLayer
from ..data.data_utils import get_bbox_from_mask
import torch.nn.functional as F

class InsertAnything(L.LightningModule):
    def __init__(
        self,
        flux_fill_id: str,
        flux_redux_id: str, 
        lora_path: str = None,
        lora_config: dict = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model_config: dict = {},
        optimizer_config: dict = None,
        gradient_checkpointing: bool = False,
        resume_from_checkpoint: str = None,  # 新增参数，LORA续训
        use_learnable_sobel_layer: bool = False,
        use_unsupervised_dinov3_condition: bool = False,
        dinov3_model_path: str = None,
        use_unsupervised_mask_refinement: bool = False,
        mask_refinement_method: str = "dino_v3",  # "dino_v3", "clip", "multi_scale",
        use_weighted_mask_attention: bool = False,
        use_text_condition: bool = False,  # 新增参数：是否使用文本条件
    ):
        # Initialize the LightningModule
        super().__init__()
        self.model_config = model_config
        self.optimizer_config = optimizer_config
        self.resume_from_checkpoint = resume_from_checkpoint
        self.lora_config = lora_config
        self.use_learnable_sobel_layer = use_learnable_sobel_layer
        self.use_unsupervised_mask_refinement = use_unsupervised_mask_refinement
        self.use_unsupervised_dinov3_condition = use_unsupervised_dinov3_condition
        self.dinov3_model_path = dinov3_model_path
        self.use_weighted_mask_attention = use_weighted_mask_attention
        self.use_text_condition = use_text_condition  # 保存文本条件开关
        # Load the Flux pipeline
        self.flux_fill_pipe: FluxFillPipeline = (
            FluxFillPipeline.from_pretrained(flux_fill_id).to(dtype=dtype).to(device)
        )

        self.flux_redux: FluxPriorReduxPipeline = (
            FluxPriorReduxPipeline.from_pretrained(flux_redux_id).to(dtype=dtype).to(device)
        )

        self.flux_redux.image_embedder.requires_grad_(False).eval()
        self.flux_redux.image_encoder.requires_grad_(False).eval()
        if self.use_learnable_sobel_layer:
            self.sobel_layer = LearnableSobelLayer()
        
        if self.use_unsupervised_dinov3_condition:
            from .feature_extractor import DINOv3FeatureExtractor
            self.dinov3_feature_extractor = DINOv3FeatureExtractor(
                model_path=self.dinov3_model_path,
                device=device
            )
            # self.dinov3_feature_extractor.eval()
            # self.dinov3_feature_extractor.requires_grad_(False)
            self.dinov3_projector = nn.Linear(768, 4096) # aim to concat with siglip prompt embeds, then as encoder hidden states to the attn(K, V).
            self.dinov3_projector.requires_grad_(True)
            self.dinov3_projector.to(device)
            self.dinov3_projector.to(dtype)

        # 初始化文本编码器模块（如果启用文本条件）
        if self.use_text_condition:
            self.text_encoder_module = TextEncoderModule(
                flux_fill_pipe=self.flux_fill_pipe,
                device=device,
                dtype=dtype,
                max_sequence_length=512,
            )
            print("TextEncoderModule initialized for text condition support")

        self.transformer = self.flux_fill_pipe.transformer
        self.transformer.gradient_checkpointing = gradient_checkpointing
        self.transformer.train()

        # Freeze the Flux pipeline
        self.flux_fill_pipe.text_encoder.requires_grad_(False).eval()
        self.flux_fill_pipe.text_encoder_2.requires_grad_(False).eval()
        self.flux_fill_pipe.vae.requires_grad_(False).eval()

        if self.use_unsupervised_mask_refinement:
            from models.mask_refiner import UnsupervisedMaskRefiner
            self.mask_refiner = UnsupervisedMaskRefiner(
                method=mask_refinement_method,
                device=device
            )
        # Initialize LoRA layers
        # if not resume_from_checkpoint:
            
    # 如果有检查点，恢复训练状态
        # if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        #     self.load_training_state(resume_from_checkpoint)
        # else:
        self.lora_layers = self.init_lora(lora_path, lora_config)
        
        self.to(device).to(dtype)

    def init_lora(self, lora_path: str, lora_config: dict):
        assert lora_path or lora_config
        if lora_path:
            # 首先需要添加LoRA适配器
            if lora_config is None:
                # 如果没有提供lora_config，使用默认配置
                # lora_config = {
                #     "r": 16,
                #     "lora_alpha": 32,
                #     "target_modules": ["to_k", "to_q", "to_v", "to_out.0"],
                #     "lora_dropout": 0.1,
                # }
                lora_config = self.lora_config
            
            print(f"Adding LoRA adapter with config: {lora_config}")
            self.transformer.add_adapter(LoraConfig(**lora_config))
            
            # 直接加载LoRA权重到transformer的状态字典中
            print(f"Loading LoRA weights from {lora_path}")
            import os
            if os.path.isdir(lora_path):
                # 如果是目录，查找pytorch_lora_weights.safetensors文件
                lora_file = os.path.join(lora_path, "pytorch_lora_weights.safetensors")
            else:
                lora_file = lora_path
                
            # 使用safetensors加载权重
            from safetensors.torch import load_file
            lora_state_dict = load_file(lora_file)
            
            # 将LoRA权重加载到transformer中
            # 这里需要确保键名匹配
            missing_keys, unexpected_keys = self.transformer.load_state_dict(lora_state_dict, strict=False)
            if missing_keys:
                print(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                print(f"Unexpected keys: {unexpected_keys}")
            
            # 获取可训练的LoRA参数
            lora_layers = filter(
                lambda p: p.requires_grad, self.transformer.parameters()
            )
            
            print(f"Successfully loaded LoRA from {lora_path}")
        else:
            # 创建新的LoRA适配器
            print(f"Creating new LoRA adapter with config: {lora_config}")
            self.transformer.add_adapter(LoraConfig(**lora_config))
            lora_layers = filter(
                lambda p: p.requires_grad, self.transformer.parameters()
            )
        
        return list(lora_layers)

    def save_lora(self, path: str):
        """保存LoRA权重，带错误处理机制"""
        try:
            FluxFillPipeline.save_lora_weights(
                save_directory=path,
                transformer_lora_layers=get_peft_model_state_dict(self.transformer),
                safe_serialization=True,
            )
            print(f"Successfully saved LoRA weights to {path}")
        except OSError as e:
            if e.errno == 28:  # ENOSPC - No space left on device
                print(f"ERROR: Insufficient disk space to save LoRA weights to {path}")
                print("Please free up disk space and try again.")
            elif e.errno == 13:  # EACCES - Permission denied
                print(f"ERROR: Permission denied when saving LoRA weights to {path}")
                print("Please check file permissions and try again.")
            else:
                print(f"ERROR: OS error occurred while saving LoRA weights: {e}")
            # raise e
        except Exception as e:
            print(f"ERROR: Unexpected error while saving LoRA weights to {path}: {e}")
            # raise e
    
    def save_training_state(self, path: str, global_step: int):
        """保存完整的训练状态，带错误处理机制"""
        try:
            # 先创建目录
            os.makedirs(path, exist_ok=True)
            
            # 保存LoRA权重
            lora_path = os.path.join(path, "lora_weights")
            try:
                self.save_lora(lora_path)
            except Exception as e:
                print(f"WARNING: Failed to save LoRA weights: {e}")
                print("Training will continue, but LoRA weights were not saved.")
                # 不抛出异常，继续尝试保存训练状态
            
            
            # 保存dinov3_projector权重
            if self.use_unsupervised_dinov3_condition and hasattr(self, 'dinov3_projector'):
                try:
                    dinov3_projector_path = os.path.join(path, "dinov3_projector.pt")
                    torch.save(self.dinov3_projector.state_dict(), dinov3_projector_path)
                    print(f"Successfully saved dinov3_projector weights to {dinov3_projector_path}")
                except Exception as e:
                    print(f"WARNING: Failed to save dinov3_projector weights: {e}")
            
            
            # 保存训练状态
            training_state = {
                "global_step": global_step,
                "model_config": self.model_config,
                "optimizer_config": self.optimizer_config,
                "use_unsupervised_dinov3_condition": self.use_unsupervised_dinov3_condition,
                "dinov3_model_path": getattr(self, 'dinov3_model_path', None),
            }
            
            state_path = os.path.join(path, "training_state.pt")
            try:
                torch.save(training_state, state_path)
                print(f"Successfully saved training state to {state_path}")
            except OSError as e:
                if e.errno == 28:  # ENOSPC - No space left on device
                    print(f"ERROR: Insufficient disk space to save training state to {state_path}")
                    print("Please free up disk space and try again.")
                elif e.errno == 13:  # EACCES - Permission denied
                    print(f"ERROR: Permission denied when saving training state to {state_path}")
                    print("Please check file permissions and try again.")
                else:
                    print(f"ERROR: OS error occurred while saving training state: {e}")
                print("WARNING: Training state was not saved. Training will continue.")
                # 不抛出异常，让训练继续
            except Exception as e:
                print(f"ERROR: Unexpected error while saving training state: {e}")
                print("WARNING: Training state was not saved. Training will continue.")
                # 不抛出异常，让训练继续
            
            print(f"Training state save operation completed for step {global_step}")
            
        except OSError as e:
            if e.errno == 28:  # ENOSPC - No space left on device
                print(f"ERROR: Insufficient disk space to create directory {path}")
            elif e.errno == 13:  # EACCES - Permission denied
                print(f"ERROR: Permission denied when creating directory {path}")
            else:
                print(f"ERROR: OS error occurred while creating directory: {e}")
            print("WARNING: Unable to save training state. Training will continue.")
            # 不抛出异常，让训练继续
        except Exception as e:
            print(f"ERROR: Unexpected error during training state save: {e}")
            print("WARNING: Unable to save training state. Training will continue.")
            # 不抛出异常，让训练继续

    def load_training_state(self, path: str):
        """加载训练状态"""
        # 加载LoRA权重
        lora_path = os.path.join(path, "lora_weights")
        if os.path.exists(lora_path):
            # 重新初始化LoRA以加载权重
            self.lora_layers = self.init_lora(lora_path, None)
            print(f"Loaded LoRA weights from {lora_path}")
        
        # 加载dinov3_projector权重
        dinov3_projector_path = os.path.join(path, "dinov3_projector.pt")
        if os.path.exists(dinov3_projector_path) and hasattr(self, 'dinov3_projector'):
            try:
                dinov3_projector_state = torch.load(dinov3_projector_path, map_location=self.device)
                self.dinov3_projector.load_state_dict(dinov3_projector_state)
                print(f"Loaded dinov3_projector weights from {dinov3_projector_path}")
            except Exception as e:
                print(f"WARNING: Failed to load dinov3_projector weights: {e}")
        
        # 加载训练状态
        state_path = os.path.join(path, "training_state.pt")
        if os.path.exists(state_path):
            training_state = torch.load(state_path, map_location=self.device)
            print(f"Loaded training state from {state_path}")
            # self.global_step = training_state.get("global_step", 0)
            # print(f"Loaded training state from {state_path}, global_step: {self.global_step}")

    def save_dinov3_projector(self, path: str):
        """单独保存dinov3_projector权重"""
        if not self.use_unsupervised_dinov3_condition or not hasattr(self, 'dinov3_projector'):
            print("dinov3_projector is not available or not enabled")
            return
        
        try:
            os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
            torch.save(self.dinov3_projector.state_dict(), path)
            print(f"Successfully saved dinov3_projector weights to {path}")
        except Exception as e:
            print(f"ERROR: Failed to save dinov3_projector weights to {path}: {e}")
    
    def load_dinov3_projector(self, path: str):
        """单独加载dinov3_projector权重"""
        if not self.use_unsupervised_dinov3_condition or not hasattr(self, 'dinov3_projector'):
            print("dinov3_projector is not available or not enabled")
            return
        
        try:
            if os.path.exists(path):
                state_dict = torch.load(path, map_location=self.device)
                self.dinov3_projector.load_state_dict(state_dict)
                print(f"Successfully loaded dinov3_projector weights from {path}")
            else:
                print(f"dinov3_projector weights file not found: {path}")
        except Exception as e:
            print(f"ERROR: Failed to load dinov3_projector weights from {path}: {e}")
    
    
    def configure_optimizers(self):
        # Freeze the transformer
        self.transformer.requires_grad_(False)
        opt_config = self.optimizer_config

        # self.trainable_params = self.lora_layers
        self.trainable_params = list(self.lora_layers)
        
        if self.use_unsupervised_dinov3_condition and hasattr(self, 'dinov3_projector'):
            dinov3_projector_params = list(self.dinov3_projector.parameters())
            self.trainable_params.extend(dinov3_projector_params)
            print(f"Added {len(dinov3_projector_params)} dinov3_projector parameters to training")
        
        
        # Unfreeze trainable parameters
        for p in self.trainable_params:
            p.requires_grad_(True)
            
        
        print(f"Total trainable parameters: {len(self.trainable_params)}")
        total_params = sum(p.numel() for p in self.trainable_params)
        print(f"Total trainable parameter count: {total_params:,}")

        # Initialize the optimizer
        if opt_config["type"] == "AdamW":
            optimizer = torch.optim.AdamW(self.trainable_params, **opt_config["params"])
        elif opt_config["type"] == "Prodigy":
            optimizer = prodigyopt.Prodigy(
                self.trainable_params,
                **opt_config["params"],
            )
        elif opt_config["type"] == "SGD":
            optimizer = torch.optim.SGD(self.trainable_params, **opt_config["params"])
        else:
            raise NotImplementedError

        return optimizer
    
    def get_precise_mask_during_inference(
        self, 
        src_before: torch.Tensor,
        generated_result: torch.Tensor,
        original_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        在推理阶段获取精确mask
        """
        if not self.use_unsupervised_mask_refinement:
            return original_mask
        
        # 构建生成后的src图像
        src_after = src_before * (1 - original_mask) + generated_result * original_mask
        
        # 使用无监督方法精确化mask
        precise_mask = self.mask_refiner.refine_mask(
            src_before.unsqueeze(0) if len(src_before.shape) == 3 else src_before,
            src_after.unsqueeze(0) if len(src_after.shape) == 3 else src_after,
            original_mask.unsqueeze(0) if len(original_mask.shape) == 3 else original_mask,
            threshold_method="adaptive",
            post_process=True
        )
        
        return precise_mask.squeeze(0) if precise_mask.shape[0] == 1 else precise_mask

    def training_step(self, batch, batch_idx):
        step_loss = self.step(batch)
        self.log_loss = (
            step_loss.item()
            if not hasattr(self, "log_loss")
            else self.log_loss * 0.95 + step_loss.item() * 0.05
        )
        return step_loss

    def step(self, batch):
        

        imgs = batch["result"]

        src = batch["src"]
        mask = batch["mask"]

        ref = batch["ref"]
        
        # 🔧 修正：检查batch中的has_original
        # has_original可能是tensor或list
        has_original_flags = batch.get("has_original", None)
        
        
        # 处理不同的数据类型
        if has_original_flags is not None:
            if isinstance(has_original_flags, torch.Tensor):
                # 如果是tensor，检查是否所有样本都有原始图像
                batch_has_original = has_original_flags.all().item()
                has_original_mask = has_original_flags  # [B]
            elif isinstance(has_original_flags, (list, tuple)):
                # 如果是list，转换为tensor
                has_original_mask = torch.tensor(has_original_flags, device=self.device)
                batch_has_original = all(has_original_flags)
            else:
                # 单个值（batch_size=1的情况）
                batch_has_original = bool(has_original_flags)
                has_original_mask = torch.tensor([batch_has_original], device=self.device)
        else:
            batch_has_original = False
            has_original_mask = torch.zeros(imgs.shape[0], dtype=torch.bool, device=self.device)
        # 🔧 获取原始图像（如果存在）
        original_imgs = batch.get("original", None) if batch_has_original else None

        if self.use_learnable_sobel_layer:
            #目的是将提取到的边缘信息用于src里右侧图里的mask部分，这个mask部分的坐标位置需要根据mask里白色区域求得。
            #最终将edge_ref缩放到和src里右侧图里的mask部分大小一致，然后和src里右侧图里的mask部分相加。    
            edge_ref = self.sobel_layer(ref)  # shape: [B, 1, H, W]
    
            # 获取mask中白色区域的坐标和边界框
            mask_white_regions = []
            scaled_edge_refs = []
            
            for i in range(mask.shape[0]):  # 遍历batch中的每个样本
                # 获取当前batch的mask，假设mask形状为[B, C, H, W]
                current_mask = mask[i]  # [C, H, W]
                
                # 如果mask有多个通道，取第一个通道或转为灰度
                if current_mask.shape[0] > 1:
                    current_mask = current_mask[0]  # [H, W]
                else:
                    current_mask = current_mask.squeeze(0)  # [H, W]
                
                # 转换为numpy进行处理
                mask_np = current_mask.cpu().numpy()
                
                # 找到白色区域（值接近1.0的区域）
                white_mask = (mask_np > 0.5).astype(np.uint8)
                
                # 获取白色区域的边界框
                if white_mask.sum() > 0:
                    # 使用您项目中已有的函数
                    y1, y2, x1, x2 = get_bbox_from_mask(white_mask)
                    
                    # 计算目标区域的尺寸
                    target_h = y2 - y1
                    target_w = x2 - x1
                    
                    # 获取当前batch的edge_ref
                    current_edge_ref = edge_ref[i:i+1]  # [1, 1, H, W]
                    
                    # 将edge_ref缩放到目标尺寸
                    scaled_edge_ref = torch.nn.functional.interpolate(
                        current_edge_ref, 
                        size=(target_h, target_w), 
                        mode='bilinear', 
                        align_corners=False
                    )  # [1, 1, target_h, target_w]
                    
                    # 创建一个与src相同尺寸的tensor，用于放置缩放后的edge信息
                    src_h, src_w = src.shape[-2:]
                    edge_for_src = torch.zeros(1, 1, src_h, src_w, 
                                            device=edge_ref.device, dtype=edge_ref.dtype)
                    
                    # 将缩放后的edge_ref放置到mask的白色区域
                    edge_for_src[0, 0, y1:y2, x1:x2] = scaled_edge_ref.squeeze(0).squeeze(0)
                    
                    scaled_edge_refs.append(edge_for_src)
                else:
                    # 如果没有白色区域，创建全零tensor
                    src_h, src_w = src.shape[-2:]
                    edge_for_src = torch.zeros(1, 1, src_h, src_w, 
                                            device=edge_ref.device, dtype=edge_ref.dtype)
                    scaled_edge_refs.append(edge_for_src)
            
            # 合并所有batch的结果
            scaled_edge_batch = torch.cat(scaled_edge_refs, dim=0)  # [B, 1, src_H, src_W]

            if src.shape[1] == 3:  # RGB图像
                # 将边缘信息复制到3个通道或选择一个通道
                edge_rgb = scaled_edge_batch.repeat(1, 3, 1, 1)  # [B, 3, H, W]
                src = src + edge_rgb * mask  # 只在mask区域添加边缘信息
        
        if self.use_unsupervised_dinov3_condition:
            #相比于通过Sobel算子提取边缘信息，这里用DINOv3提取的特征作为条件，能够表现更强的语义信息。
            dinov3_patch_features, dinov3_cls_token = self.dinov3_feature_extractor.extract_features(ref, return_cls_token=True, interpolate_to_input_size=False, is_spatial_features=False) # B, 196, 768 / B, 1, 768
            dinov3_patch_features = dinov3_patch_features.to(self.dinov3_projector.weight.dtype)
            dinov3_patch_features = self.dinov3_projector(dinov3_patch_features)
            dinov3_cls_token = dinov3_cls_token.to(self.dinov3_projector.weight.dtype)

        # 🔧 文本条件处理
        text_prompt_embeds = None
        text_pooled_prompt_embeds = None
        
        if self.use_text_condition and hasattr(self, 'text_encoder_module'):
            # 从batch中获取缺陷类别信息
            tar_defect_categories = batch.get("tar_defect_category", None)
            ref_defect_categories = batch.get("ref_defect_category", None)
            
            if tar_defect_categories is not None and ref_defect_categories is not None:
                # 确保是列表格式
                if isinstance(tar_defect_categories, str):
                    tar_defect_categories = [tar_defect_categories]
                if isinstance(ref_defect_categories, str):
                    ref_defect_categories = [ref_defect_categories]
                
                # 如果是tuple，转换为list
                if isinstance(tar_defect_categories, tuple):
                    tar_defect_categories = list(tar_defect_categories)
                if isinstance(ref_defect_categories, tuple):
                    ref_defect_categories = list(ref_defect_categories)
                
                # 检查是否有有效的缺陷类别信息
                has_valid_text = any(cat and cat != "" for cat in tar_defect_categories)
                
                if has_valid_text:
                    # 使用文本编码器编码
                    text_prompt_embeds, text_pooled_prompt_embeds = self.text_encoder_module.encode_with_builder(
                        ref_defect_categories=ref_defect_categories,
                        tar_defect_categories=tar_defect_categories,
                    )

        prompt_embeds = []
        pooled_prompt_embeds = []

        for i in range(ref.shape[0]):

            image_tensor = ref[i].cpu()

            image_tensor = image_tensor.permute(1, 2, 0)

            image_numpy = image_tensor.numpy()

            pil_image = Image.fromarray((image_numpy * 255).astype('uint8'))
            
            if self.use_unsupervised_dinov3_condition:
                prompt_embed, pooled_prompt_embed = image_output_with_dinov3(self.flux_redux, pil_image, self.device, dinov3_cls_token[i], dinov3_patch_features[i]) #1, 589, 4096 #1, 768
            elif self.use_text_condition and text_prompt_embeds is not None:
                # 使用文本条件的image_output
                # 取当前batch index对应的文本编码
                current_text_prompt_embeds = text_prompt_embeds[i:i+1] if text_prompt_embeds.shape[0] > 1 else text_prompt_embeds
                current_text_pooled_embeds = text_pooled_prompt_embeds[i:i+1] if text_pooled_prompt_embeds.shape[0] > 1 else text_pooled_prompt_embeds
                prompt_embed, pooled_prompt_embed = image_output_with_text(
                    self.flux_redux, 
                    pil_image, 
                    self.device,
                    current_text_prompt_embeds,
                    current_text_pooled_embeds
                ) #1, 512+729, 4096 #1, 768
            else:   
                prompt_embed, pooled_prompt_embed = image_output(self.flux_redux, pil_image, self.device) #1, 589, 4096 #1, 768


            prompt_embeds.append(prompt_embed.squeeze(1)) #
        
            pooled_prompt_embeds.append(pooled_prompt_embed.squeeze(1))     


        prompt_embeds = torch.cat(prompt_embeds, dim=0) #bs, 589, 4096
        pooled_prompt_embeds = torch.cat(pooled_prompt_embeds, dim=0) #bs, 768

        prompt_embeds, pooled_prompt_embeds, text_ids = prepare_text_input(
            self.flux_fill_pipe, prompt_embeds=prompt_embeds.to(self.device), pooled_prompt_embeds=pooled_prompt_embeds.to(self.device)
        )

        # Prepare inputs
        with torch.no_grad():


            # Prepare image input
            x_0, img_ids = encode_images(self.flux_fill_pipe, imgs) # batch_size, height//2 * width//2 , 16*4

            # 🔧 如果batch中有原始图像，编码它们
            if batch_has_original and original_imgs is not None:
                original_latent, _ = encode_images(self.flux_fill_pipe, original_imgs)
            else:
                original_latent = None
            
            
            # Prepare t and x_t
            t = torch.sigmoid(torch.randn((imgs.shape[0],), device=self.device))
            x_1 = torch.randn_like(x_0).to(self.device)
            t_ = t.unsqueeze(1).unsqueeze(1)
            x_t = ((1 - t_) * x_0 + t_ * x_1).to(self.dtype) # batch_size, height//2 * width//2 , 16*4

            # Prepare conditions
            src_latents, mask_latents = Flux_fill_encode_masks_images(self.flux_fill_pipe, src, mask) # batch_size, height//2 * width//2 , 64/256

            condition_latents = torch.cat((src_latents, mask_latents), dim=-1) # batch_size, height//2 * width//2 , 64+256(320)

            # Prepare guidance
            guidance = (
                torch.ones_like(t).to(self.device)
                if self.transformer.config.guidance_embeds
                else None
            )
            
            if self.use_weighted_mask_attention:
                batch_size = mask.shape[0]

                vae_scale = 8
                pack_scale = 2
                total_scale = vae_scale * pack_scale
                
                mask_latent = F.avg_pool2d(
                    mask[:, 0:1, :, :],
                    kernel_size=total_scale,
                    stride=total_scale
                )
                
                h_latent, w_latent = mask_latent.shape[2], mask_latent.shape[3]
                w_half = w_latent // 2
                
                mask_grid = mask_latent.view(batch_size, h_latent, w_latent)
                
                # 🔧 新增：从参考图像中提取mask
                # ref shape: [B, C, H, W]
                ref_mask = self._extract_ref_mask_from_image(ref, threshold=0.95)  # [B, 1, H, W]
                
                # 下采样ref_mask到latent空间
                ref_mask_latent = F.avg_pool2d(
                    ref_mask,
                    kernel_size=total_scale,
                    stride=total_scale
                )  # [B, 1, H_latent, W_latent]
                
                # 转换为布尔mask
                left_region = (ref_mask_latent[:, 0, :, :] > 0.5)  # [B, H_latent, W_latent]
                right_region = mask_grid[:, :, w_half:] > 0.5
                
                full_mask_grid = torch.cat([left_region, right_region], dim=2)
                mask_region_indices = full_mask_grid.view(batch_size, -1)
                
                # 存储到model_config中
                self.model_config['mask_region_indices'] = mask_region_indices
                self.model_config['mask_attention_weight'] = 2.0  # 可调参数
        # Forward pass
        transformer_out = tranformer_forward(
            self.transformer,
            # Model config
            model_config=self.model_config,
            hidden_states=torch.cat((x_t, condition_latents), dim=2), # batch_size, height//2 * width//2 , 320+16*4(384)
            timestep=t,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=img_ids,
            joint_attention_kwargs=None,
            return_dict=False,
        )
        pred = transformer_out[0]

        # Compute loss
        # loss = torch.nn.functional.mse_loss(pred, (x_1 - x_0), reduction="mean")
        main_loss = torch.nn.functional.mse_loss(pred, (x_1 - x_0), reduction="mean")
        
        # 🔧 计算正则化损失（支持混合batch）
        regularization_loss = 0.0
        if batch_has_original and original_latent is not None:
            
            '''
            x_t = (1 - t) * x_0 + t * x_1

            由于 pred = x_1 - x_0，所以：
            x_1 = x_0 + pred

            代入上式：
            x_t = (1 - t) * x_0 + t * (x_0 + pred)
            x_t = (1 - t) * x_0 + t * x_0 + t * pred
            x_t = x_0 - t * x_0 + t * x_0 + t * pred
            x_t = x_0 + t * pred

            因此：
            x_0 = x_t - t * pred
            '''
            t_ = t.unsqueeze(1).unsqueeze(1)
            x_0_pred = x_t - t_ * pred
            
            regularization_loss = self._compute_regularization_loss_l2(
                target_latent=x_0_pred,  # 使用预测的 x_0
                original_latent=original_latent,
                mask_latents=mask_latents,
                mask=mask,
                has_original_mask=has_original_mask  # 传入每个样本的标记
            )
        
        # 组合损失
        regularization_weight = self.model_config.get('regularization_weight', 1.0)
        # regularization_weight = self.model_config.get('regularization_weight', 0.2)
        total_loss = main_loss + regularization_weight * regularization_loss
        
        self.last_t = t.mean().item()
        
        # 记录损失
        if hasattr(self, 'log'):
            self.log('train/main_loss', main_loss, prog_bar=True)
            if isinstance(regularization_loss, torch.Tensor):
                self.log('train/reg_loss', regularization_loss, prog_bar=True)
            self.log('train/total_loss', total_loss, prog_bar=True)
        
        return total_loss
        # return loss
    
    def _compute_regularization_loss(
        self,
        target_latent: torch.Tensor,
        original_latent: torch.Tensor,
        mask_latents: torch.Tensor,
        mask: torch.Tensor,
        has_original_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        计算正则化损失：限制目标图像与原始图像在缺陷区域的特征不能过近
        """
        batch_size = target_latent.shape[0]
        
        # if hasattr(self, 'trainer') and self.trainer.is_global_zero:
        #     print(f"[DEBUG] target_latent.shape: {target_latent.shape}")
        #     print(f"[DEBUG] original_latent.shape: {original_latent.shape}")
        
        # 下采样mask到latent空间
        vae_scale = 8
        pack_scale = 2
        total_scale = vae_scale * pack_scale
        
        with torch.no_grad():
            mask_downsampled = F.avg_pool2d(
                mask[:, 0:1, :, :],
                kernel_size=total_scale,
                stride=total_scale
            )  # [B, 1, H_latent, W_latent]
        
        B, _, H_latent, W_latent = mask_downsampled.shape
        
        # diptych图像是左右拼接的，只关注右侧（目标图像）
        W_half = W_latent // 2
        right_mask = mask_downsampled[:, :, :, W_half:]  # [B, 1, H_latent, W_half]
        
        # 展平并重新pack（模拟Flux的packing过程）
        right_mask_packed = F.avg_pool2d(
            right_mask,
            kernel_size=pack_scale,
            stride=pack_scale
        )  # [B, 1, H_latent/2, W_half/2]
        
        mask_region = right_mask_packed.reshape(batch_size, -1)  # [B, seq_len_right]
        mask_region = mask_region > 0.5  # [B, seq_len_right]
        
        # 🔧 关键修复：target_latent是diptych（左右拼接），需要只取右半部分
        seq_len_full = target_latent.shape[1]  # 4608 (完整diptych)
        seq_len_half = seq_len_full // 2  # 2304 (右侧)
        target_latent_right = target_latent[:, seq_len_half:, :]  # [B, 2304, 64]
        
        # original_latent已经是只有右侧的了
        # original_latent.shape = [B, 2304, 64]
        
        # 确保mask长度与右侧latent序列长度匹配
        if mask_region.shape[1] > seq_len_half:
            mask_region = mask_region[:, :seq_len_half]
        elif mask_region.shape[1] < seq_len_half:
            # 填充
            padding = torch.zeros(
                batch_size, seq_len_half - mask_region.shape[1],
                dtype=mask_region.dtype, device=mask_region.device
            )
            mask_region = torch.cat([mask_region, padding], dim=1)
        
        # if hasattr(self, 'trainer') and self.trainer.is_global_zero:
            # print(f"[DEBUG] mask_region.shape after adjustment: {mask_region.shape}")
            # print(f"[DEBUG] target_latent_right.shape: {target_latent_right.shape}")
            # print(f"[DEBUG] original_latent.shape: {original_latent.shape}")
        
        # 逐样本计算损失
        regularization_loss = 0.0
        valid_samples = 0
        
        for b in range(batch_size):
            if not has_original_mask[b]:
                continue
            
            mask_b = mask_region[b]  # [seq_len_half]
            
            if mask_b.sum() == 0:
                continue
            
            # 🔧 现在维度匹配了：都是 [2304, 64]
            target_features = target_latent_right[b][mask_b]  # [N_mask, C]
            original_features = original_latent[b][mask_b]  # [N_mask, C]
            
            # 计算特征距离 - 使用余弦相似度
            target_norm = F.normalize(target_features, p=2, dim=-1)
            original_norm = F.normalize(original_features, p=2, dim=-1)
            cosine_sim = (target_norm * original_norm).sum(dim=-1).mean()
            
            # 正则化损失：相似度越高，损失越大
            similarity_margin = self.model_config.get('similarity_margin', 0.5)
            reg_loss_b = F.relu(cosine_sim - similarity_margin)
            
            regularization_loss += reg_loss_b
            valid_samples += 1
        
        # 平均损失
        if valid_samples > 0:
            regularization_loss = regularization_loss / valid_samples
        else:
            regularization_loss = torch.tensor(0.0, device=target_latent.device)
        
        return regularization_loss

    def _compute_regularization_loss_l2(
        self,
        target_latent: torch.Tensor,
        original_latent: torch.Tensor,
        mask_latents: torch.Tensor,
        mask: torch.Tensor,
        has_original_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        计算正则化损失：限制目标图像与原始图像在缺陷区域的特征不能过近
        """
        batch_size = target_latent.shape[0]
        
        # 下采样mask到latent空间
        vae_scale = 8
        pack_scale = 2
        total_scale = vae_scale * pack_scale
        
        # ⚠️ 不要使用 no_grad，让梯度可以传播
        mask_downsampled = F.avg_pool2d(
            mask[:, 0:1, :, :],
            kernel_size=total_scale,
            stride=total_scale
        )  # [B, 1, H_latent, W_latent]
        
        B, _, H_latent, W_latent = mask_downsampled.shape
        
        # diptych图像是左右拼接的，只关注右侧（目标图像）
        W_half = W_latent // 2
        right_mask = mask_downsampled[:, :, :, W_half:]  # [B, 1, H_latent, W_half]
        
        # 展平并重新pack（模拟Flux的packing过程）
        right_mask_packed = F.avg_pool2d(
            right_mask,
            kernel_size=pack_scale,
            stride=pack_scale
        )  # [B, 1, H_latent/2, W_half/2]
        
        mask_region = right_mask_packed.reshape(batch_size, -1)  # [B, seq_len_right]
        mask_weights = mask_region.clamp(0, 1)  # [B, seq_len_right] 使用软mask而不是硬阈值
        
        # 🔧 关键修复：target_latent是diptych（左右拼接），需要只取右半部分
        seq_len_full = target_latent.shape[1]  # 4608 (完整diptych)
        seq_len_half = seq_len_full // 2  # 2304 (右侧)
        target_latent_right = target_latent[:, seq_len_half:, :]  # [B, 2304, 64]
        
        # 确保mask长度与右侧latent序列长度匹配
        if mask_weights.shape[1] > seq_len_half:
            mask_weights = mask_weights[:, :seq_len_half]
        elif mask_weights.shape[1] < seq_len_half:
            # 填充
            padding = torch.zeros(
                batch_size, seq_len_half - mask_weights.shape[1],
                dtype=mask_weights.dtype, device=mask_weights.device
            )
            mask_weights = torch.cat([mask_weights, padding], dim=1)
        
        # 逐样本计算损失
        regularization_loss = 0.0
        valid_samples = 0
        
        for b in range(batch_size):
            if not has_original_mask[b]:
                continue
            
            mask_w = mask_weights[b]  # [seq_len_half]
            
            if mask_w.sum() < 1e-6:
                continue
            
            # 使用加权的特征
            target_features = target_latent_right[b]  # [seq_len_half, C]
            original_features = original_latent[b]  # [seq_len_half, C]
            
            # 🔧 改进：使用 L2 距离而不是余弦相似度
            # L2 距离对特征变化更敏感
            feature_diff = target_features - original_features  # [seq_len_half, C]
            squared_diff = (feature_diff ** 2).sum(dim=-1)  # [seq_len_half]
            
            # 加权平均（只关注mask区域）
            weighted_diff = (squared_diff * mask_w).sum() / (mask_w.sum() + 1e-8)
            
            # 正则化损失：距离越小，损失越大（我们希望它们不同）
            # 使用负的距离作为损失，鼓励特征远离
            similarity_margin = self.model_config.get('similarity_margin', 1.0)
            reg_loss_b = F.relu(similarity_margin - weighted_diff)
            
            regularization_loss += reg_loss_b
            valid_samples += 1
        
        # 平均损失
        if valid_samples > 0:
            regularization_loss = regularization_loss / valid_samples
        else:
            regularization_loss = torch.tensor(0.0, device=target_latent.device, requires_grad=True)
        
        return regularization_loss
    
    def _extract_ref_mask_from_image(self, ref_image: torch.Tensor, threshold: float = 0.95) -> torch.Tensor:
        """
        从参考图像中提取mask（基于白色背景）
        
        Args:
            ref_image: 参考图像 [B, C, H, W]，值域[0, 1]
            threshold: 白色阈值，高于此值的像素被认为是背景
        
        Returns:
            mask: 二值mask [B, 1, H, W]，1表示前景对象，0表示背景
        """
        # 计算每个像素的亮度（RGB平均值）
        # ref_image shape: [B, C, H, W]
        brightness = ref_image.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        
        # 白色背景的像素值接近1，前景对象的像素值较低
        # 使用阈值分割：亮度 < threshold 的是前景
        foreground_mask = (brightness < threshold).float()
        
        return foreground_mask
    
    def verify_mask_attention_alignment(self, batch, verbose=True):
        """
        验证mask索引与注意力权重的对齐情况
        
        Args:
            batch: 训练batch数据
            verbose: 是否打印详细信息
        
        Returns:
            dict: 包含验证结果的字典
        """
        imgs = batch["result"]
        mask = batch["mask"]
        
        results = {}
        
        with torch.no_grad():
            # 1. 原始数据
            results['original'] = {
                'mask_shape': mask.shape,
                'imgs_shape': imgs.shape,
            }
            
            # 2. 下采样
            vae_scale = 8
            pack_scale = 2
            total_scale = vae_scale * pack_scale
            
            mask_latent = F.avg_pool2d(
                mask[:, 0:1, :, :],
                kernel_size=total_scale,
                stride=total_scale
            )
            
            h_latent, w_latent = mask_latent.shape[2], mask_latent.shape[3]
            w_half = w_latent // 2
            
            results['downsampled'] = {
                'mask_latent_shape': mask_latent.shape,
                'h_latent': h_latent,
                'w_latent': w_latent,
                'expected_seq_len': h_latent * w_latent,
            }
            
            # 3. 左右分区
            mask_grid = mask_latent.view(mask.shape[0], h_latent, w_latent)
            left_region = torch.ones(
                mask.shape[0], h_latent, w_half,
                dtype=torch.bool,
                device=mask.device
            )
            right_region = mask_grid[:, :, w_half:] > 0.5
            
            results['regions'] = {
                'left_count': left_region[0].sum().item(),
                'right_count': right_region[0].sum().item(),
                'left_coverage': left_region[0].float().mean().item(),
                'right_coverage': right_region[0].float().mean().item(),
            }
            
            # 4. 最终索引
            full_mask_grid = torch.cat([left_region, right_region], dim=2)
            mask_region_indices = full_mask_grid.view(mask.shape[0], -1)
            
            results['final_indices'] = {
                'shape': mask_region_indices.shape,
                'total_count': mask_region_indices[0].sum().item(),
                'total_coverage': mask_region_indices[0].float().mean().item(),
            }
            
            # 5. 与hidden_states对齐
            x_0, img_ids = encode_images(self.flux_fill_pipe, imgs)
            
            results['alignment'] = {
                'hidden_states_shape': x_0.shape,
                'hidden_states_seq_len': x_0.shape[1],
                'mask_indices_seq_len': mask_region_indices.shape[1],
                'aligned': x_0.shape[1] == mask_region_indices.shape[1],
            }
            
            # 6. 可视化mask分布
            if verbose:
                print(f"\n{'='*80}")
                print(f"📊 Mask Attention Alignment Verification Report")
                print(f"{'='*80}")
                
                print(f"\n1️⃣ Original Data:")
                print(f"   Mask shape: {results['original']['mask_shape']}")
                print(f"   Imgs shape: {results['original']['imgs_shape']}")
                
                print(f"\n2️⃣ Downsampled (16x):")
                print(f"   Mask latent shape: {results['downsampled']['mask_latent_shape']}")
                print(f"   Grid size: {h_latent} x {w_latent}")
                print(f"   Expected sequence length: {results['downsampled']['expected_seq_len']}")
                
                print(f"\n3️⃣ Region Statistics (batch 0):")
                print(f"   Left region:  {results['regions']['left_count']:5d} tokens ({results['regions']['left_coverage']*100:5.1f}%)")
                print(f"   Right region: {results['regions']['right_count']:5d} tokens ({results['regions']['right_coverage']*100:5.1f}%)")
                
                print(f"\n4️⃣ Final Mask Indices:")
                print(f"   Shape: {results['final_indices']['shape']}")
                print(f"   Total masked: {results['final_indices']['total_count']:5d} / {mask_region_indices.shape[1]} ({results['final_indices']['total_coverage']*100:5.1f}%)")
                
                print(f"\n5️⃣ Alignment Check:")
                print(f"   Hidden states seq len: {results['alignment']['hidden_states_seq_len']}")
                print(f"   Mask indices seq len:  {results['alignment']['mask_indices_seq_len']}")
                status = "✅ ALIGNED" if results['alignment']['aligned'] else "❌ MISALIGNED"
                print(f"   Status: {status}")
                
                # 可视化
                print(f"\n6️⃣ Mask Distribution Visualization:")
                mask_2d = mask_region_indices[0].view(h_latent, w_latent).float().cpu()
                print(f"   Grid: {h_latent} x {w_latent}")
                print(f"   Left half | Right half")
                print(f"   {'-'*40}")
                step = max(1, h_latent // 10)
                for i in range(0, h_latent, step):
                    left_row = mask_2d[i, :w_half:max(1, w_half//20)]
                    right_row = mask_2d[i, w_half::max(1, w_half//20)]
                    left_str = ''.join(['█' if x > 0.5 else '·' for x in left_row])
                    right_str = ''.join(['█' if x > 0.5 else '·' for x in right_row])
                    print(f"   {left_str} | {right_str}")
                
                print(f"\n{'='*80}\n")
            
            return results


class RecoverAnything(L.LightningModule):
    def __init__(
        self,
        flux_fill_id: str,
        # flux_redux_id: str, 
        lora_path: str = None,
        lora_config: dict = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model_config: dict = {},
        optimizer_config: dict = None,
        gradient_checkpointing: bool = False,
        resume_from_checkpoint: str = None,  # 新增参数，LORA续训
    ):
        # Initialize the LightningModule
        super().__init__()
        self.model_config = model_config
        self.optimizer_config = optimizer_config
        self.resume_from_checkpoint = resume_from_checkpoint

        # Load the Flux pipeline
        self.flux_fill_pipe: FluxFillPipeline = (
            FluxFillPipeline.from_pretrained(flux_fill_id).to(dtype=dtype).to(device)
        )


        self.transformer = self.flux_fill_pipe.transformer
        self.transformer.gradient_checkpointing = gradient_checkpointing
        self.transformer.train()

        # Freeze the Flux pipeline
        self.flux_fill_pipe.text_encoder.requires_grad_(False).eval()
        self.flux_fill_pipe.text_encoder_2.requires_grad_(False).eval()
        self.flux_fill_pipe.vae.requires_grad_(False).eval()

        # Initialize LoRA layers
        self.lora_layers = self.init_lora(lora_path, lora_config)

        self.to(device).to(dtype)
        # 如果有检查点，恢复训练状态
        if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
            self.load_training_state(resume_from_checkpoint)

    # def init_lora(self, lora_path: str, lora_config: dict):
    #     assert lora_path or lora_config
    #     if lora_path:
    #         # TODO: Implement this
    #         raise NotImplementedError
    #     else:
    #         self.transformer.add_adapter(LoraConfig(**lora_config))
    #         # TODO: Check if this is correct (p.requires_grad)
    #         lora_layers = filter(
    #             lambda p: p.requires_grad, self.transformer.parameters()
    #         )
    #     return list(lora_layers)
    def init_lora(self, lora_path: str, lora_config: dict):
        assert lora_path or lora_config
        if lora_path:
            # 首先需要添加LoRA适配器
            if lora_config is None:
                # 如果没有提供lora_config，使用默认配置
                lora_config = {
                    "r": 16,
                    "lora_alpha": 32,
                    "target_modules": ["to_k", "to_q", "to_v", "to_out.0"],
                    "lora_dropout": 0.1,
                }
            
            print(f"Adding LoRA adapter with config: {lora_config}")
            self.transformer.add_adapter(LoraConfig(**lora_config))
            
            # 直接加载LoRA权重到transformer的状态字典中
            print(f"Loading LoRA weights from {lora_path}")
            import os
            if os.path.isdir(lora_path):
                # 如果是目录，查找pytorch_lora_weights.safetensors文件
                lora_file = os.path.join(lora_path, "pytorch_lora_weights.safetensors")
            else:
                lora_file = lora_path
                
            # 使用safetensors加载权重
            from safetensors.torch import load_file
            lora_state_dict = load_file(lora_file)
            
            # 将LoRA权重加载到transformer中
            # 这里需要确保键名匹配
            missing_keys, unexpected_keys = self.transformer.load_state_dict(lora_state_dict, strict=False)
            if missing_keys:
                print(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                print(f"Unexpected keys: {unexpected_keys}")
            
            # 获取可训练的LoRA参数
            lora_layers = filter(
                lambda p: p.requires_grad, self.transformer.parameters()
            )
            
            print(f"Successfully loaded LoRA from {lora_path}")
        else:
            # 创建新的LoRA适配器
            print(f"Creating new LoRA adapter with config: {lora_config}")
            self.transformer.add_adapter(LoraConfig(**lora_config))
            lora_layers = filter(
                lambda p: p.requires_grad, self.transformer.parameters()
            )
        
        return list(lora_layers)

    def save_lora(self, path: str):
        FluxFillPipeline.save_lora_weights(
            save_directory=path,
            transformer_lora_layers=get_peft_model_state_dict(self.transformer),
            safe_serialization=True,
        )
    
    def save_training_state(self, path: str, global_step: int):
        """保存完整的训练状态"""
        os.makedirs(path, exist_ok=True)
        
        # 保存LoRA权重
        lora_path = os.path.join(path, "lora_weights")
        self.save_lora(lora_path)
        
        # 保存训练状态
        training_state = {
            "global_step": global_step,
            "model_config": self.model_config,
            "optimizer_config": self.optimizer_config,
        }
        
        state_path = os.path.join(path, "training_state.pt")
        torch.save(training_state, state_path)
        
        print(f"Saved training state to {path}")

    def load_training_state(self, path: str):
        """加载训练状态"""
        # 加载LoRA权重
        lora_path = os.path.join(path, "lora_weights")
        if os.path.exists(lora_path):
            # 重新初始化LoRA以加载权重
            self.lora_layers = self.init_lora(lora_path, None)
            print(f"Loaded LoRA weights from {lora_path}")
        
        # 加载训练状态
        state_path = os.path.join(path, "training_state.pt")
        if os.path.exists(state_path):
            training_state = torch.load(state_path, map_location=self.device)
            self.global_step = training_state.get("global_step", 0)
            print(f"Loaded training state from {state_path}, global_step: {self.global_step}")

    def configure_optimizers(self):
        # Freeze the transformer
        self.transformer.requires_grad_(False)
        opt_config = self.optimizer_config

        self.trainable_params = self.lora_layers

        # Unfreeze trainable parameters
        for p in self.trainable_params:
            p.requires_grad_(True)

        # Initialize the optimizer
        if opt_config["type"] == "AdamW":
            optimizer = torch.optim.AdamW(self.trainable_params, **opt_config["params"])
        elif opt_config["type"] == "Prodigy":
            optimizer = prodigyopt.Prodigy(
                self.trainable_params,
                **opt_config["params"],
            )
        elif opt_config["type"] == "SGD":
            optimizer = torch.optim.SGD(self.trainable_params, **opt_config["params"])
        else:
            raise NotImplementedError

        return optimizer

    def training_step(self, batch, batch_idx):
        step_loss = self.step(batch)
        self.log_loss = (
            step_loss.item()
            if not hasattr(self, "log_loss")
            else self.log_loss * 0.95 + step_loss.item() * 0.05
        )
        return step_loss


    def step(self, batch):
        # 获取输入数据
        imgs = batch["pixel_values"]  # 完整的目标图像
        mask = batch["conditioning_pixel_values"]    # 遮罩 mask区域像素值为1，非 mask 区域像素值为 0

        # 创建被遮挡的源图像：将mask应用到完整图像上
        # 假设mask为1的地方是需要修复的区域，为0的地方保持原样
        src = imgs * (1 - mask)  # 被遮挡后的图像作为条件

        # 使用空的文本提示词
        prompt_embeds, pooled_prompt_embeds, text_ids = prepare_text_input(
            self.flux_fill_pipe, 
            prompt="",  # 空文本提示
        )

        # 准备输入
        with torch.no_grad():
            # 编码目标图像（完整的原始图像）
            x_0, img_ids = encode_images(self.flux_fill_pipe, imgs)

            # 准备时间步和噪声
            t = torch.sigmoid(torch.randn((imgs.shape[0],), device=self.device))
            x_1 = torch.randn_like(x_0).to(self.device)
            t_ = t.unsqueeze(1).unsqueeze(1)
            x_t = ((1 - t_) * x_0 + t_ * x_1).to(self.dtype)

            # 准备条件：被遮挡的源图像和遮罩
            src_latents, mask_latents = Flux_fill_encode_masks_images(self.flux_fill_pipe, src, mask)
            condition_latents = torch.cat((src_latents, mask_latents), dim=-1)

            # 准备guidance
            guidance = (
                torch.ones_like(t).to(self.device)
                if self.transformer.config.guidance_embeds
                else None
            )

        # 前向传播
        transformer_out = tranformer_forward(
            self.transformer,
            # Model config
            model_config=self.model_config,
            hidden_states=torch.cat((x_t, condition_latents), dim=2),#dim在2，表示是VAE Latents的最后一个维度。
            timestep=t,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=img_ids,
            joint_attention_kwargs=None,
            return_dict=False,
        )
        pred = transformer_out[0]

        # 计算损失
        loss = torch.nn.functional.mse_loss(pred, (x_1 - x_0), reduction="mean")
        self.last_t = t.mean().item()
        return loss
