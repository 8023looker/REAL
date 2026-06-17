# added by KeerLu
# evaluate DeepSeek-V3

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import random
import os, json
from tqdm import tqdm
import openai
from openai import OpenAI
import time
from global_methods import run_deepseek


MAX_LENGTH={'deepseek-v3': 128000}
PER_QA_TOKEN_BUDGET = 50

QA_PROMPT = """
Based on the above context, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

Question: {} Short answer:
"""

QA_PROMPT_CAT_5 = """
Based on the above context, answer the following question.

Question: {} Short answer:
"""

# QA_PROMPT_BATCH = """
# Based on the above conversations, answer the following questions in a few words. Write the answers as a list of strings in the json format. Start and end with a square bracket.

# """

QA_PROMPT_BATCH = """
Based on the above conversations, write short answers for each of the following questions in a few words. Write the answers in the form of a json dictionary where each entry contains the question number as 'key' and the short answer as value. Use single-quote characters for named entities. Answer with exact words from the conversations whenever possible.

"""

# If no information is available to answer the question, write 'No information available'.

CONV_START_PROMPT = "Below is a conversation between two people: {} and {}. The conversation takes place over multiple days and the date of each conversation is wriiten at the beginning of the conversation.\n\n"


def get_cat_5_answer(model_prediction, answer_key):

    model_prediction = model_prediction.strip().lower()
    if len(model_prediction) == 1:
        if 'a' in model_prediction:
            return answer_key['a']
        else:
            return answer_key['b']
    elif len(model_prediction) == 3:
        if '(a)' in model_prediction:
            return answer_key['a']
        else:
            return answer_key['b']
    else:
        return model_prediction

def get_input_context(data, num_question_tokens, model, args):

    query_conv = ''
    min_session = -1
    stop = False
    session_nums = [int(k.split('_')[-1]) for k in data.keys() if 'session' in k and 'date_time' not in k]
    for i in range(min(session_nums), max(session_nums) + 1):
        if 'session_%s' % i in data:
            query_conv += "\n\n"
            for dialog in data['session_%s' % i][::-1]:
                turn = ''
                turn = dialog['speaker'] + ' said, \"' + dialog['text'] + '\"' + '\n'
                if "blip_caption" in dialog:
                    turn += ' and shared %s.' % dialog["blip_caption"]
                turn += '\n'

                query_conv = turn + query_conv

            query_conv = '\nDATE: ' + data['session_%s_date_time' % i] + '\n' + 'CONVERSATION:\n' + query_conv
        if stop:
            break

    return query_conv


# @backoff.on_exception(backoff.constant, (openai.RateLimitError), interval=5)
def chat_completions_with_backoff(**kwargs):
    # return client.chat.completions.create(**kwargs)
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


target_path = "/etc/ssd1/keerlu/agent_memory/datasets/general/locomo_new/kg_inference"
sys.path.append(target_path)
from memory_construction import MemoryConstructor, MemoryGraph
def read_memory_graph(conversation_idx) -> MemoryGraph:
    """Import graph from JSON file"""
    root_folder = "/etc/ssd1/keerlu/agent_memory/datasets/general/locomo_new/kg_inference/tmp_old/"
    file_path = root_folder + f"demo_graph_{str(conversation_idx)}.json"
    with open(file_path, 'r') as f:
        data = json.load(f)
    memory_graph = MemoryGraph.from_dict(data)

    return memory_graph


def get_deepseek_kg_answers(conversation_idx, model, in_data, out_data, prediction_key, args):

    assert len(in_data['qa']) == len(out_data['qa']), (len(in_data['qa']), len(out_data['qa']))

    # start instruction prompt
    speakers_names = list(set([d['speaker'] for d in in_data['conversation']['session_1']]))
    start_prompt = CONV_START_PROMPT.format(speakers_names[0], speakers_names[1])
    # start_tokens = model.count_tokens(start_prompt).total_tokens
    start_tokens = 100

    if args.rag_mode:
        raise NotImplementedError
    else:
        context_database, query_vectors = None, None

    # Memory Repository
    target_path = "/etc/ssd1/keerlu/agent_memory/datasets/general/locomo_new/kg_inference"
    sys.path.append(target_path)
    from memory_retrieval import MemoryRetriever
    memory_repository = read_memory_graph(conversation_idx) # MemoryGraph()
    memory_retriever = MemoryRetriever(memory_repository)

    for batch_start_idx in tqdm(range(0, len(in_data['qa'])), desc='Generating answers'):

        questions = []
        include_idxs = []
        cat_5_idxs = []
        cat_5_answers = []
        for i in range(batch_start_idx, batch_start_idx + 1):

            if i >= len(in_data['qa']):
                break

            qa = in_data['qa'][i]
            
            if prediction_key not in out_data['qa'][i] or args.overwrite:
                include_idxs.append(i)
            else:
                print("Skipping -->", qa['question'])
                continue

            if qa['category'] == 2:
                questions.append(qa['question'] + ' Use DATE of CONVERSATION to answer with an approximate date.')
            elif qa['category'] == 5:
                question = qa['question'] + " Select the correct answer: (a) {} (b) {}. "
                if random.random() < 0.5:
                    question = question.format('Not mentioned in the conversation', qa['answer'] if 'answer' in qa else '')
                    answer = {'a': 'Not mentioned in the conversation', 'b': qa['answer'] if 'answer' in qa else ''}
                else:
                    question = question.format(qa['answer'] if 'answer' in qa else '', 'Not mentioned in the conversation')
                    answer = {'b': 'Not mentioned in the conversation', 'a': qa['answer'] if 'answer' in qa else ''}

                cat_5_idxs.append(len(questions))
                questions.append(question)
                cat_5_answers.append(answer)
                # questions.append(qa['question'] + "Write NOT ANSWERABLE if the question cannot be answered")
            else:
                questions.append(qa['question'])


        if questions == []:
            continue


        context_ids = None
        if args.use_rag:
            
            raise NotImplementedError
        else:
            question_prompt = QA_PROMPT_BATCH + "\n".join(["%s: %s" % (k, q) for k, q in enumerate(questions)])
            # num_question_tokens = model.count_tokens(question_prompt).total_tokens
            num_question_tokens = 200
            # query_conv = get_input_context(in_data['conversation'], num_question_tokens + start_tokens, model, args)
            # query_conv = "\n".join(memory_retriever.retrieve(questions[0], beam_width=2, max_depth=3))
            query_conv = memory_retriever.retrieve(questions[0], beam_width=2, max_depth=3) # str format
            query_conv = start_prompt + query_conv


        # query
        query = query_conv + '\n\n' + QA_PROMPT.format(questions[0]) if len(cat_5_idxs) == 0 else query_conv + '\n\n' + QA_PROMPT_CAT_5.format(questions[0])

        endpoints = { # fill in your own DeepSeek API endpoint and key
            'base_url': 'xxx',
            'api_key': 'xxx',
        }
        response_format = {
            "type": "json_object"
        }
        remove_keys = ['prompt']
        kwargs = {
            'model': model, # 'deepseek-v3'
            # 'messages':[
            #     {"role": "user", "content": prompt}
            # ],
            'item': {
                'prompt': query, 
            }, 
            'endpoints': endpoints, 
            'remove_key': remove_keys, 
            'token_cnt': True, 
            'require_json': False, 
            'response_format': response_format,
            'n': 1,
            'temperature': 0.7,
            'max_tokens': 500, # gen_length,
        }
        resp_dict = chat_completions_with_backoff(**kwargs)
        answer = resp_dict['resp_str']
        
        if len(cat_5_idxs) > 0:
            answer = get_cat_5_answer(answer, cat_5_answers[0])

        out_data['qa'][include_idxs[0]][prediction_key] = answer.strip()
        if args.use_rag:
            out_data['qa'][include_idxs[0]][prediction_key + '_context'] = context_ids

    return out_data

