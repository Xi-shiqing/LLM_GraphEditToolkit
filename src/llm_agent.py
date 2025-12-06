"""LLM API封装（请求/重试/解析）"""

import os
import time
import requests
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
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # 检查是否使用 Azure OpenAI（使用 requests 直接调用）
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_key = os.getenv("AZURE_OPENAI_KEY")
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        
        if azure_endpoint and azure_key and deployment:
            # 使用 Azure OpenAI - 按照导师的方式调用
            self.api_url = f"{azure_endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
            self.api_key = azure_key
            self.provider = "azure_requests"
            logger.info(f"使用 Azure OpenAI (requests方式)")
            logger.info(f"URL: {self.api_url}")
        else:
            # 使用标准 OpenAI
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            self.api_url = "https://api.openai.com/v1/chat/completions"
            self.provider = "openai"
            logger.info(f"使用标准 OpenAI API")
    
    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
        """生成LLM响应
        
        Args:
            system_prompt: 系统提示
            user_prompt: 用户提示
            temperature: 温度参数
            
        Returns:
            LLM生成的文本
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        for attempt in range(self.max_retries):
            try:
                return self._call_api(messages, temperature)
            except Exception as e:
                logger.warning(f"尝试 {attempt + 1}/{self.max_retries} 失败: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    raise
    
    def _call_api(self, messages: list, temperature: float) -> str:
        """调用API - 按照导师提供的方式"""
        headers = {
            'api-key': self.api_key,
            'Content-Type': 'application/json'
        }
        
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 1000,
            "n": 1
        }
        
        # 使用代理（如果环境变量中有设置）
        proxies = {}
        http_proxy = os.getenv("HTTP_PROXY")
        https_proxy = os.getenv("HTTPS_PROXY")
        if http_proxy:
            proxies['http'] = http_proxy
        if https_proxy:
            proxies['https'] = https_proxy
        
        try:
            response = requests.post(
                self.api_url, 
                json=payload, 
                headers=headers, 
                timeout=180,
                proxies=proxies if proxies else None
            )
            
            if response.status_code == 200:
                response_data = response.json()
                content = response_data['choices'][0]['message']['content']
                
                # 记录 token 使用情况
                if "usage" in response_data:
                    usage = response_data["usage"]
                    logger.info(f"Tokens - prompt: {usage.get('prompt_tokens', 0)}, "
                              f"completion: {usage.get('completion_tokens', 0)}, "
                              f"total: {usage.get('total_tokens', 0)}")
                
                return content
            else:
                error_msg = f"API调用失败 (状态码: {response.status_code}): {response.text}"
                logger.error(error_msg)
                raise Exception(error_msg)
                
        except requests.exceptions.RequestException as e:
            logger.error(f"请求异常: {e}")
            raise
    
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