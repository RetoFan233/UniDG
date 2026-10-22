from PIL import Image
import torch
import json
import base64
from io import BytesIO
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


SYSTEM_PROMPT = """
You are an expert quality assessor for industrial defect transfer and image editing tasks. Your role is to evaluate how well defects from reference images have been transferred onto target images.

## TASK CONTEXT
You will be provided with:
- Reference Image: Contains the original defect
- Reference Mask: Highlights the defect region in the reference image
- Target Image: The edited result where the defect has been transferred
- Target Mask: Highlights where the defect should appear in the target image
- Scenario: A description of the industrial context in which the defect transfer is being evaluated

Your objective is to evaluate the quality of the defect transfer by analyzing the target image against the reference image.

## EVALUATION CRITERIA

### 1. Reference Adherence (Score: 0.0 - 5.0)
Evaluate how accurately the generated defect in the target mask region matches the reference defect in the reference mask region. Consider:
- **Defect Identity**: Does the defect type match (e.g., scratch, dent, crack, discoloration)?
- **Color Fidelity**: Are the colors of the defect accurately replicated?
- **Shape Accuracy**: Does the shape and geometric structure of the defect align with the reference?
- **Texture Preservation**: Are surface textures and patterns of the defect maintained?

Scoring Guide:
- 4.0-5.0: Excellent match across all aspects (identity, color, shape, texture)
- 3.0-3.9: Good match with minor deviations in one aspect
- 2.0-2.9: Moderate match with noticeable differences in 2+ aspects
- 1.0-1.9: Poor match with significant deviations
- 0.0-0.9: Minimal or no resemblance to reference defect

### 2. Consistency (Score: 0.0 - 5.0)
Evaluate how seamlessly the edited region integrates with the surrounding areas of the target image. Consider:
- **Texture Blending**: Does the defect region's texture blend naturally with adjacent areas?
- **Illumination Matching**: Do lighting, shadows, and highlights match the target image's illumination?
- **Edge Transitions**: Are the boundaries of the target mask region smooth and artifact-free?
- **Material Continuity**: Does the surface material appearance remain consistent?

Scoring Guide:
- 4.0-5.0: Seamless integration, no visible boundaries or inconsistencies
- 3.0-3.9: Well-integrated with minimal noticeable transitions
- 2.0-2.9: Moderate integration with some visible seams or lighting mismatches
- 1.0-1.9: Poor integration with obvious artifacts or discontinuities
- 0.0-0.9: Severe inconsistencies, clearly distinguishable edited region

### 3. Reasonability (Score: 0.0 - 5.0)
Assess whether the transferred defect appears plausible and natural in the context of the target image. Consider:
- **Contextual Plausibility**: Does the defect make sense on this surface/material?
- **Physical Realism**: Does the defect follow realistic physical properties (depth, perspective, orientation)?
- **Scale Appropriateness**: Is the defect size and proportion appropriate for the target location?
- **Logical Placement**: Does the defect position make sense given the industrial context?

Scoring Guide:
- 4.0-5.0: Highly realistic and contextually appropriate
- 3.0-3.9: Generally reasonable with minor implausibilities
- 2.0-2.9: Somewhat plausible but with noticeable unrealistic elements
- 1.0-1.9: Questionable realism or contextual fit
- 0.0-0.9: Highly unrealistic or contextually inappropriate

### 4. Overall Quality (Score: 0.0 - 5.0)
Evaluate the holistic visual quality of the final target image. Consider:
- **Realism**: Does the final image look like a genuine photograph?
- **Visual Fidelity**: Is the image sharp, clear, and free from artifacts?
- **Professional Appearance**: Would this result be suitable for industrial quality assessment?
- **Composite Score**: Balance of all above factors contributing to overall impression

Scoring Guide:
- 4.0-5.0: Exceptional quality, indistinguishable from real defect photographs
- 3.0-3.9: High quality with minor imperfections
- 2.0-2.9: Acceptable quality but with visible flaws
- 1.0-1.9: Below acceptable quality with multiple issues
- 0.0-0.9: Poor quality, unsuitable for practical use

## OUTPUT FORMAT

You must provide your evaluation in the following JSON format exactly:

{
  "Analysis": "Provide a comprehensive explanation for each score. Structure your analysis by addressing each criterion systematically: (1) Reference Adherence - explain how well the defect matches the reference in terms of identity, color, shape, and texture; (2) Consistency - describe the integration quality, texture blending, and illumination matching; (3) Reasonability - discuss the plausibility and contextual appropriateness of the defect; (4) Overall Quality - summarize the holistic visual quality and any notable strengths or weaknesses. Be specific and reference observable details from the images.",
  "Reference Adherence": [score],
  "Consistency": [score],
  "Reasonability": [score],
  "Overall Quality": [score]
}

## IMPORTANT NOTES
- Scores must be floating-point numbers between 0.0 and 5.0
- Be objective and consistent in your evaluation
- Focus on observable visual qualities rather than assumptions
- Consider the industrial context and practical application requirements
- Provide specific, detailed reasoning in your analysis
- If any aspect is particularly strong or weak, emphasize this in your analysis
- Please limit the word count for the Analysis to 80 words

Now, please carefully examine the provided images and masks, and deliver your evaluation in the specified JSON format.
"""


def pil_image_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    encoded_image_text = base64.b64encode(buffered.getvalue()).decode("utf-8")
    base64_qwen = f"data:image;base64,{encoded_image_text}"
    return base64_qwen


def extract_average_score(output_text):
    """从JSON输出中提取四个指标的平均分"""
    try:
        # 尝试解析JSON
        result = json.loads(output_text)
        
        # 提取四个指标的分数
        scores = []
        for key in ["Reference Adherence", "Consistency", "Reasonability", "Overall Quality"]:
            if key in result:
                score = result[key]
                # 处理列表和直接数值两种格式
                if isinstance(score, list) and len(score) > 0:
                    scores.append(float(score[0]))
                elif isinstance(score, (int, float)):
                    scores.append(float(score))
        
        # 计算平均分
        if len(scores) == 4:
            avg_score = sum(scores) / 4.0
            return avg_score
        else:
            return 0.0
            
    except (json.JSONDecodeError, KeyError, TypeError, IndexError, ValueError):
        return 0.0


class Qwen3VLDefectScorer(torch.nn.Module):
    def __init__(self, model_path="Qwen/Qwen3-VL-4B-Instruct", device="cuda", dtype=torch.bfloat16):
        super().__init__()
        self.device = device
        self.dtype = dtype

        attn_implementation = "sdpa"
        try:
            import flash_attn  # noqa: F401
            attn_implementation = "flash_attention_2"
        except ImportError:
            pass
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            attn_implementation=attn_implementation,
            device_map=None,
        ).to(self.device)
        self.model.requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
        
    @torch.no_grad()
    def __call__(self, text_prompts, ref_images, ref_masks, tar_images, tar_masks):
        """
        评估缺陷转移质量
        
        Args:
            text_prompts: list of str, 文本描述
            ref_images: list of PIL.Image or numpy.ndarray or torch.Tensor, 参考图像
            ref_masks: list of PIL.Image or numpy.ndarray or torch.Tensor, 参考mask
            tar_images: list of PIL.Image or numpy.ndarray or torch.Tensor, 目标图像
            tar_masks: list of PIL.Image or numpy.ndarray or torch.Tensor, 目标mask
            
        Returns:
            list of float: 平均分数列表
        """
        import numpy as np
        
        batch_size = len(text_prompts)
        
        # 转换为PIL Image的辅助函数
        def to_pil_image(img):
            if isinstance(img, Image.Image):
                return img
            elif isinstance(img, torch.Tensor):
                # Tensor格式: [C, H, W] 或 [H, W, C], 范围 [0, 1] 或 [0, 255]
                img_np = img.cpu().numpy()
                if img_np.ndim == 3 and img_np.shape[0] in [1, 3]:  # [C, H, W]
                    img_np = img_np.transpose(1, 2, 0)  # -> [H, W, C]
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)
                if img_np.shape[-1] == 1:  # 灰度图
                    img_np = img_np.squeeze(-1)
                return Image.fromarray(img_np)
            elif isinstance(img, np.ndarray):
                # numpy格式: [H, W, C] 或 [H, W], 范围 [0, 1] 或 [0, 255]
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
                if img.ndim == 3 and img.shape[-1] == 1:  # 灰度图
                    img = img.squeeze(-1)
                return Image.fromarray(img)
            else:
                raise TypeError(f"Unsupported image type: {type(img)}")
        
        # 转换所有输入为PIL Image
        ref_images_pil = [to_pil_image(img) for img in ref_images]
        ref_masks_pil = [to_pil_image(img) for img in ref_masks]
        tar_images_pil = [to_pil_image(img) for img in tar_images]
        tar_masks_pil = [to_pil_image(img) for img in tar_masks]
        
        # 将所有图像转换为base64
        ref_images_base64 = [pil_image_to_base64(img) for img in ref_images_pil]
        ref_masks_base64 = [pil_image_to_base64(img) for img in ref_masks_pil]
        tar_images_base64 = [pil_image_to_base64(img) for img in tar_images_pil]
        tar_masks_base64 = [pil_image_to_base64(img) for img in tar_masks_pil]
        
        # 构建消息列表（参考batch_dataset_reward.py的格式）
        messages = []
        for i in range(batch_size):
            messages.append([
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "<image><image><image><image>" + text_prompts[i]},
                        {"type": "image", "image": ref_images_base64[i]},
                        {"type": "image", "image": ref_masks_base64[i]},
                        {"type": "image", "image": tar_images_base64[i]},
                        {"type": "image", "image": tar_masks_base64[i]},
                    ],
                },
            ])

        # 批量推理准备
        texts = [
            self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            for msg in messages
        ]
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device)

        # 批量推理
        generated_ids = self.model.generate(**inputs, max_new_tokens=2048)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_texts = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        print(output_texts)
        
        # 提取平均分数
        rewards = [extract_average_score(text) for text in output_texts]
        
        return rewards


