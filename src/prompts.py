"""Prompt 模板与解析器"""

from typing import Dict, Any

# 系统提示模板
SYSTEM_PROMPT = """你是一个分子图编辑专家。你的任务是根据给定的分子结构（SMILES格式）和优化目标，提出合理的图编辑操作来改进分子性质。

可用的图编辑操作：
1. add_atom: 添加原子
2. remove_atom: 删除原子
3. add_bond: 添加化学键
4. remove_bond: 删除化学键
5. replace_atom: 替换原子
6. change_bond: 改变键类型

请以JSON格式返回你的编辑建议。"""

# 用户提示模板
USER_PROMPT_TEMPLATE = """
当前分子: {smiles}
当前性质: {properties}
优化目标: {target}

请提出一个合理的图编辑操作来改进分子性质。以JSON格式返回，例如：
{{"operation": "add_atom",
    "params": {{"atom": "C", "position": 0}},
    "reasoning": "添加碳原子以增加分子量"
}}
"""

def create_user_prompt(smiles: str, properties: Dict[str, float], target: str) -> str:
    """创建用户提示"""
    # 过滤掉 None 值
    valid_properties = {k: v for k, v in properties.items() if v is not None}
    properties_str = ", ".join([f"{k}: {v:.3f}" for k, v in valid_properties.items()])
    return USER_PROMPT_TEMPLATE.format(
        smiles=smiles,
        properties=properties_str,
        target=target
    )

def parse_llm_response(response: str) -> Dict[str, Any]:
    """解析LLM返回的JSON响应"""
    import json
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        #尝试提取JSON部分
        start = response.find('{')
        end = response.rfind('}') + 1
        if start != -1 and end > start:
            return json.loads(response[start:end])
        raise ValueError(f"无法解析LLM响应: {response}")