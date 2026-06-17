import openai
import numpy as np
import json
import time
import sys
import os
import random
import re
# import google.generativeai as genai
from anthropic import Anthropic


API_ERROR_OUTPUT = "$ERROR$"
API_MAX_RETRY = 30
API_RETRY_SLEEP = 1


def get_openai_embedding(texts, model="text-embedding-ada-002"):
    texts = [text.replace("\n", " ") for text in texts]
    return np.array([openai.Embedding.create(input = texts, model=model)['data'][i]['embedding'] for i in range(len(texts))])

def set_anthropic_key():
    pass

def set_gemini_key():

    # Or use `os.getenv('GOOGLE_API_KEY')` to fetch an environment variable.
    # genai.configure(api_key=os.environ['GOOGLE_API_KEY'])
    pass

def set_openai_key():
    openai.api_key = os.environ['OPENAI_API_KEY']


def run_json_trials(query, num_gen=1, num_tokens_request=1000, 
                model='davinci', use_16k=False, temperature=1.0, wait_time=1, examples=None, input=None):

    run_loop = True
    counter = 0
    while run_loop:
        try:
            if examples is not None and input is not None:
                output = run_chatgpt_with_examples(query, examples, input, num_gen=num_gen, wait_time=wait_time, num_tokens_request=num_tokens_request, use_16k=use_16k, temperature=temperature).strip()
            else:
                output = run_chatgpt(query, num_gen=num_gen, wait_time=wait_time, model=model, num_tokens_request=num_tokens_request, use_16k=use_16k, temperature=temperature)
            output = output.replace('json', '') # this frequently happens
            facts = json.loads(output.strip())
            run_loop = False
        except json.decoder.JSONDecodeError:
            counter += 1
            time.sleep(1)
            print("Retrying to avoid JsonDecodeError, trial %s ..." % counter)
            print(output)
            if counter == 10:
                print("Exiting after 10 trials")
                sys.exit()
            continue
    return facts


def run_claude(query, max_new_tokens, model_name):

    if model_name == 'claude-sonnet':
        model_name = "claude-3-sonnet-20240229"
    elif model_name == 'claude-haiku':
        model_name = "claude-3-haiku-20240307"

    client = Anthropic(
    # This is the default and can be omitted
    api_key=os.environ.get("ANTHROPIC_API_KEY"),
    )
    # print(query)
    message = client.messages.create(
        max_tokens=max_new_tokens,
        messages=[
            {
                "role": "user",
                "content": query,
            }
        ],
        model=model_name,
    )
    print(message.content)
    return message.content[0].text


def run_gemini(model, content: str, max_tokens: int = 0):

    try:
        response = model.generate_content(content)
        return response.text
    except Exception as e:
        print(f'{type(e).__name__}: {e}')
        return None


def run_chatgpt(query, num_gen=1, num_tokens_request=1000, 
                model='chatgpt', use_16k=False, temperature=1.0, wait_time=1):

    completion = None
    while completion is None:
        wait_time = wait_time * 2
        try:
            # if model == 'davinci':
            #     completion = openai.Completion.create(
            #                     # model = "gpt-3.5-turbo",
            #                     model = "text-davinci-003",
            #                     temperature = temperature,
            #                     max_tokens = num_tokens_request,
            #                     n=num_gen,
            #                     prompt=query
            #                 )
            if model == 'chatgpt':
                messages = [
                        {"role": "system", "content": query}
                    ]
                completion = openai.ChatCompletion.create(
                    model="gpt-3.5-turbo",
                    temperature = temperature,
                    max_tokens = num_tokens_request,
                    n=num_gen,
                    messages = messages
                )
            elif 'gpt-4' in model:
                completion = openai.ChatCompletion.create(
                    model=model,
                    temperature = temperature,
                    max_tokens = num_tokens_request,
                    n=num_gen,
                    messages = [
                        {"role": "user", "content": query}
                    ]
                )
            else:
                print("Did not find model %s" % model)
                raise ValueError
        except openai.error.APIError as e:
            #Handle API error here, e.g. retry or log
            print(f"OpenAI API returned an API Error: {e}; waiting for {wait_time} seconds")
            time.sleep(wait_time)
            pass
        except openai.error.APIConnectionError as e:
            #Handle connection error here
            print(f"Failed to connect to OpenAI API: {e}; waiting for {wait_time} seconds")
            time.sleep(wait_time)
            pass
        except openai.error.RateLimitError as e:
            #Handle rate limit error (we recommend using exponential backoff)
            print(f"OpenAI API request exceeded rate limit: {e}")
            pass
        except openai.error.ServiceUnavailableError as e:
            #Handle rate limit error (we recommend using exponential backoff)
            print(f"OpenAI API request exceeded rate limit: {e}; waiting for {wait_time} seconds")
            time.sleep(wait_time)
            pass
        # except Exception as e:
        #     if e:
        #         print(e)
        #         print(f"Timeout error, retrying after waiting for {wait_time} seconds")
        #         time.sleep(wait_time)
    

    if model == 'davinci':
        outputs = [choice.get('text').strip() for choice in completion.get('choices')]
        if num_gen > 1:
            return outputs
        else:
            # print(outputs[0])
            return outputs[0]
    else:
        # print(completion.choices[0].message.content)
        return completion.choices[0].message.content
    

def run_chatgpt_with_examples(query, examples, input, num_gen=1, num_tokens_request=1000, use_16k=False, wait_time = 1, temperature=1.0):

    completion = None
    
    messages = [
        {"role": "system", "content": query}
    ]
    for inp, out in examples:
        messages.append(
            {"role": "user", "content": inp}
        )
        messages.append(
            {"role": "system", "content": out}
        )
    messages.append(
        {"role": "user", "content": input}
    )   
    
    while completion is None:
        wait_time = wait_time * 2
        try:
            completion = openai.ChatCompletion.create(
                model="gpt-3.5-turbo" if not use_16k else "gpt-3.5-turbo-16k",
                temperature = temperature,
                max_tokens = num_tokens_request,
                n=num_gen,
                messages = messages
            )
        except openai.error.APIError as e:
            #Handle API error here, e.g. retry or log
            print(f"OpenAI API returned an API Error: {e}; waiting for {wait_time} seconds")
            time.sleep(wait_time)
            pass
        except openai.error.APIConnectionError as e:
            #Handle connection error here
            print(f"Failed to connect to OpenAI API: {e}; waiting for {wait_time} seconds")
            time.sleep(wait_time)
            pass
        except openai.error.RateLimitError as e:
            #Handle rate limit error (we recommend using exponential backoff)
            print(f"OpenAI API request exceeded rate limit: {e}")
            pass
        except openai.error.ServiceUnavailableError as e:
            #Handle rate limit error (we recommend using exponential backoff)
            print(f"OpenAI API request exceeded rate limit: {e}; waiting for {wait_time} seconds")
            time.sleep(wait_time)
            pass
    
    return completion.choices[0].message.content


def run_deepseek(item, model, endpoints, output_path=None, token_cnt=False, require_json=False, require_only_answer=True, remove_key=['prompt'], **kwargs):
    output = API_ERROR_OUTPUT
    openai_structure_output = False
    
    if isinstance(model, list):
        model = random.choice(model)
    # 一般都要包含base_url, api_key, 但是不要system_prompt
    client = openai.OpenAI(**{k: v for k, v in endpoints.items() if k != 'system_prompt'})
    
    messages = [
        *([{"role": "system", "content": endpoints["system_prompt"]}] if endpoints.get("system_prompt", None) else [] ),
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
            
            if require_only_answer:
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
            print(f"******错误数据******: \n{item['prompt']}")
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