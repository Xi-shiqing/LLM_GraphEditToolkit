"""LLM API封装（请求/重试/解析）"""

import os
import time
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class LLMAgent:
    """LLM代理，负责与语言模型交互"""
    
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None, 
                 max_retries: int = 3, retry_delay: int = 1):
        """初始化LLM代理
        
        Args:
            model: 模型名称
            api_key: API密钥
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
        """
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # 根据模型选择客户端
        if "gpt" in model.lower():
            self._init_openai_client()
        elif "claude" in model.lower():
            self._init_anthropic_client()
        else:
            raise ValueError(f"不支持的模型: {model}")
    
    def _init_openai_client(self):
        """初始化OpenAI客户端"""
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
            self.provider = "openai"
        except ImportError:
            raise ImportError("请安装openai包: pip install openai")
    
    def _init_anthropic_client(self):
        """初始化Anthropic客户端"""
        try:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=self.api_key or os.getenv("ANTHROPIC_API_KEY"))
            self.provider = "anthropic"
        except ImportError:
            raise ImportError("请安装anthropic包: pip install anthropic")
    
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """生成LLM响应
        
        Args:
            system_prompt: 系统提示
            user_prompt: 用户提示
            
        Returns:
            LLM生成的文本
        """
        for attempt in range(self.max_retries):
            try:
                if self.provider == "openai":
                    return self._generate_openai(system_prompt, user_prompt)
                elif self.provider == "anthropic":
                    return self._generate_anthropic(system_prompt, user_prompt)
            except Exception as e:
                logger.warning(f"尝试 {attempt + 1}/{self.max_retries} 失败: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    raise
    
    def _generate_openai(self, system_prompt: str, user_prompt: str) -> str:
        """使用OpenAI API生成"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        return response.choices[0].message.content
    
    def _generate_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        """使用Anthropic API生成"""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ]
        )
        return response.content[0].text
    
    def generate_edit_suggestion(self, smiles: str, properties: Dict[str, float],
                                target: str) -> Dict[str, Any]:
        """生成图编辑建议
        
        Args:
            smiles: 当前分子的SMILES
            properties: 当前性质
            target: 优化目标
            
        Returns:
            包含操作和参数的字典
        """
        from .prompts import SYSTEM_PROMPT, create_user_prompt, parse_llm_response
        
        user_prompt = create_user_prompt(smiles, properties, target)
        response = self.generate(SYSTEM_PROMPT, user_prompt)
        
        return parse_llm_response(response)