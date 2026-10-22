"""
文本编码器模块：为InsertAnything框架提供文本条件支持

包含：
- TextPromptBuilder: 从defect_category构建结构化文本指令
- TextEncoderModule: 封装T5-XXL和CLIP文本编码器
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)


class TextPromptBuilder:
    """
    文本指令构建器
    从defect_category字段（格式为'object-defect'）解析对象类型和缺陷类型，
    自动构建语义化文本指令
    """
    
    @staticmethod
    def parse_defect_category(defect_category: str) -> Tuple[str, str]:
        """
        解析defect_category字符串
        
        Args:
            defect_category: 缺陷类别字符串，格式为'object-defect'（如'carpet-hole'）
            
        Returns:
            Tuple[str, str]: (object_category, defect_type)
        """
        if defect_category is None or defect_category == "":
            return "object", "defect"
        
        parts = defect_category.split('-')
        
        if len(parts) >= 2:
            object_category = parts[0]
            defect_type = parts[1]
        elif len(parts) == 1:
            object_category = parts[0]
            defect_type = "defect"
        else:
            object_category = "object"
            defect_type = "defect"
            
        return object_category, defect_type
    
    @staticmethod
    def build_prompt(ref_defect_category: str, tar_defect_category: str) -> str:
        """
        构建文本指令
        
        Args:
            ref_defect_category: 参考图像的缺陷类别，格式'object-defect'
            tar_defect_category: 目标图像的缺陷类别，格式'object-defect'
            
        Returns:
            str: "Add the {defect_type} defect from {ref_object} to {target_object}."
        """
        ref_object, defect_type = TextPromptBuilder.parse_defect_category(ref_defect_category)
        tar_object, _ = TextPromptBuilder.parse_defect_category(tar_defect_category)
        
        prompt = f"Add the {defect_type} defect from {ref_object} to {tar_object}."
        return prompt
    
    @staticmethod
    def build_batch_prompts(
        ref_defect_categories: List[str], 
        tar_defect_categories: List[str]
    ) -> List[str]:
        """
        批量构建文本指令
        
        Args:
            ref_defect_categories: 参考图像的缺陷类别列表
            tar_defect_categories: 目标图像的缺陷类别列表
            
        Returns:
            List[str]: 文本指令列表
        """
        assert len(ref_defect_categories) == len(tar_defect_categories), \
            "ref和tar的缺陷类别列表长度必须相同"
        
        prompts = []
        for ref_cat, tar_cat in zip(ref_defect_categories, tar_defect_categories):
            prompt = TextPromptBuilder.build_prompt(ref_cat, tar_cat)
            prompts.append(prompt)
        
        return prompts


class TextEncoderModule(nn.Module):
    """
    文本编码器模块
    封装T5-XXL和CLIP文本编码器，提供统一的文本编码接口
    
    使用FluxFillPipeline内部的编码器，避免重复加载模型
    """
    
    def __init__(
        self, 
        flux_fill_pipe,  # FluxFillPipeline实例
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_sequence_length: int = 512,
    ):
        """
        初始化文本编码器模块
        
        Args:
            flux_fill_pipe: FluxFillPipeline实例，复用其内部的文本编码器
            device: 设备
            dtype: 数据类型
            max_sequence_length: T5编码器的最大序列长度
        """
        super().__init__()
        
        self.device = device
        self.dtype = dtype
        self.max_sequence_length = max_sequence_length
        
        # 复用FluxFillPipeline的文本编码器
        # text_encoder: CLIPTextModel
        # text_encoder_2: T5EncoderModel
        self.text_encoder = flux_fill_pipe.text_encoder
        self.text_encoder_2 = flux_fill_pipe.text_encoder_2
        self.tokenizer = flux_fill_pipe.tokenizer
        self.tokenizer_2 = flux_fill_pipe.tokenizer_2
        
        # 确保编码器处于eval模式且冻结参数
        self.text_encoder.eval()
        self.text_encoder_2.eval()
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)
        
        logger.info("TextEncoderModule initialized with FluxFillPipeline encoders")
    
    @torch.no_grad()
    def encode(
        self, 
        prompts: Union[str, List[str]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码文本指令
        
        Args:
            prompts: 单个文本指令或文本指令列表
            
        Returns:
            Tuple[Tensor, Tensor]:
                - prompt_embeds: (batch, seq_len, 4096) T5-XXL输出
                - pooled_prompt_embeds: (batch, 768) CLIP pooled输出
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        
        batch_size = len(prompts)
        
        # 1. CLIP编码 -> pooled_prompt_embeds (batch, 768)
        clip_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        clip_input_ids = clip_inputs.input_ids.to(self.device)
        
        clip_outputs = self.text_encoder(
            clip_input_ids,
            output_hidden_states=False,
        )
        # CLIP的pooled输出
        pooled_prompt_embeds = clip_outputs.pooler_output  # (batch, 768)
        pooled_prompt_embeds = pooled_prompt_embeds.to(dtype=self.dtype)
        
        # 2. T5-XXL编码 -> prompt_embeds (batch, seq_len, 4096)
        t5_inputs = self.tokenizer_2(
            prompts,
            padding="max_length",
            max_length=self.max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        t5_input_ids = t5_inputs.input_ids.to(self.device)
        
        t5_outputs = self.text_encoder_2(
            t5_input_ids,
            output_hidden_states=False,
        )
        # T5的最后隐藏状态
        prompt_embeds = t5_outputs.last_hidden_state  # (batch, seq_len, 4096)
        prompt_embeds = prompt_embeds.to(dtype=self.dtype)
        
        return prompt_embeds, pooled_prompt_embeds
    
    def encode_with_builder(
        self,
        ref_defect_categories: List[str],
        tar_defect_categories: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用TextPromptBuilder构建指令并编码
        
        Args:
            ref_defect_categories: 参考图像的缺陷类别列表
            tar_defect_categories: 目标图像的缺陷类别列表
            
        Returns:
            Tuple[Tensor, Tensor]: (prompt_embeds, pooled_prompt_embeds)
        """
        prompts = TextPromptBuilder.build_batch_prompts(
            ref_defect_categories, 
            tar_defect_categories
        )
        return self.encode(prompts)


def get_zero_text_embeds(
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    max_sequence_length: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    获取零初始化的文本嵌入（用于不使用文本条件时的fallback）
    
    Args:
        batch_size: 批量大小
        device: 设备
        dtype: 数据类型
        max_sequence_length: 序列长度
        
    Returns:
        Tuple[Tensor, Tensor]:
            - prompt_embeds: (batch, max_sequence_length, 4096)
            - pooled_prompt_embeds: (batch, 768)
    """
    prompt_embeds = torch.zeros(
        (batch_size, max_sequence_length, 4096), 
        device=device, 
        dtype=dtype
    )
    pooled_prompt_embeds = torch.zeros(
        (batch_size, 768), 
        device=device, 
        dtype=dtype
    )
    return prompt_embeds, pooled_prompt_embeds
