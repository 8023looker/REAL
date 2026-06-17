import openai
import numpy as np
import json
import time
import sys
import os
import random
import re

API_ERROR_OUTPUT = "$ERROR$"
API_MAX_RETRY = 30
API_RETRY_SLEEP = 1

deepseek_v3_kwargs = {
            'model': 'deepseek-v3', # 'deepseek-v3'
            # 'messages':[
            #     {"role": "user", "content": prompt}
            # ],
            # 'item': {
            #     'prompt': query, 
            # }, 
            'endpoints': {
                'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
                'api_key': 'sk-f3c3d1addd424b4ea2c06c6a62567879',
            }, 
            'remove_key': ['prompt'], 
            'token_cnt': True, 
            'require_json': True, 
            'response_format': {
                "type": "json_object"
            },
            'n': 1,
            'temperature': 0.7,
            'max_tokens': 128000, # gen_length,
        }


def chat_completions_with_backoff(prompt):
    kwargs = dict(**deepseek_v3_kwargs, **{
        'item': {
            'prompt': prompt,
        },
    })
    resp_str, total_tokens, prompt_tokens, completion_tokens = run_deepseek(**kwargs) # token_cnt: True
    print("RESP_STR", resp_str)
    print("TOTAL_TOKENS", total_tokens)
    print("PROMPT_TOKENS", prompt_tokens)
    print("COMPLETION_TOKENS", completion_tokens)
    return {
        'resp_str': resp_str,
        'total_tokens': total_tokens,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens
    }


def run_deepseek(item, model, endpoints, output_path=None, token_cnt=False, require_json=False, require_only_answer=True, remove_key=['prompt'], **kwargs):
    output = API_ERROR_OUTPUT
    openai_structure_output = False
    
    if isinstance(model, list):
        model = random.choice(model)
    # 一般都要包含base_url, api_key, 但是不要system_prompt
    client = openai.OpenAI(**{k: v for k, v in endpoints.items() if k != 'system_prompt'})
    
    messages = [
        *( [{"role": "system", "content": endpoints["system_prompt"]}] if endpoints.get("system_prompt", None) else [] ),
        *item.get('history', []),
        {"role": "user", "content": item['prompt']},
    ]
    
    # 因为openai的结构化输出与vllm的不同，所以这里先做一下区分
    if 'gpt' in model and 'extra_body' in kwargs and 'guided_json' in kwargs['extra_body']:
        openai_structure_output = True
    # openai好像不支持extra_body
    if 'gpt' in model:
        kwargs = {k:v for k, v in kwargs.items() if k!='extra_body'}
    
    for _ in range(API_MAX_RETRY):
        try:
            if openai_structure_output:
                completion = client.beta.chat.completions.parse(
                    model="gpt-4o-2024-08-06",
                    messages=messages,
                    response_format="?",
                    **kwargs
                )
            else:
                completion = client.chat.completions.create(
                            model=model,
                            messages=messages,
                            **kwargs
                )
            _output = completion.choices[0].message.content
            
            if require_only_answer: # pass
                _, _output = split_think_answer(_output)
            
            if require_json:
                output = json.loads(_output.strip("```json"))
            else:
                output = _output
                
            # 执行后处理和保存，如果后处理不满足要求的话，也进行重试
            if output_path:
                for key in remove_key:
                    if key in item:
                        del item[key]
                # del item['prompt']
                # item['instruction_augment'] = output['instruction']
                # item['reasoning'] = output['reasoning']
                if isinstance(output, dict):
                    item = {**item, **output, 'data_generator': model}
                elif isinstance(output, str):
                    item = {**item, 'final_output': output}
                with open(output_path, 'a', encoding='utf-8') as fout:
                    fout.write(json.dumps(item, ensure_ascii=False) + '\n')
            break
        except openai.RateLimitError as e:
            print(type(e), e, model)
            time.sleep(API_RETRY_SLEEP)
        except openai.BadRequestError as e:
            if "repetitive patterns in your prompt" in str(e):
                print("repetitive patterns in your prompt")
                return "$REPETITIVE PATTERNS$"
            print(type(e), e, model)
            # 打印错误数据
            # print(f"******错误数据******：\n{item['xxx']}")
        except KeyError:
            print(type(e), e, model)
            break
        except Exception as e:
            print(f"错误类型:{type(e)}, 错误原因:{e}, 模型:{model}")
            print(_output)
            # 打印错误数据
            print(f"******错误数据******：\n{item['prompt']}")
    if token_cnt:
        return output, completion.usage.total_tokens, completion.usage.prompt_tokens, completion.usage.completion_tokens
    else:
        return output


def split_think_answer(response):
    # 用正则表达式匹配 <thinking> 和 </thinking> 包裹的内容
    think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    
    # 提取think内容（如果存在）
    think_content = think_match.group(1).strip() if think_match else ''
    
    # 移除原字符串中的think部分得到answer
    answer_content = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).strip()
    
    return think_content.strip(), answer_content.strip()