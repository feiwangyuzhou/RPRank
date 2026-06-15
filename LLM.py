## for llama
import transformers
from modelscope import AutoModelForCausalLM, AutoTokenizer

# ChatGPT
from openai import OpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_fixed,
)

import torch
import json
import pdb


def before_retry_fn(retry_state):
    if retry_state.attempt_number > 1:
        print(f"Retrying API call. Attempt #{retry_state.attempt_number}, f{retry_state}")
@retry(wait=wait_fixed(5), stop=stop_after_attempt(6), before=before_retry_fn)
def query_chatgpt_model(api_key: str, prompt: str, model: str = "gpt-3.5-turbo-1106", max_tokens: int = 256, temperature: float = 0):
    api_key = ""
    base_url = ""
    # 建立对象，注入参数
    client = OpenAI(base_url=base_url, api_key=api_key)
    # 函数
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
    )
    output = response.choices[0].message.content.strip()

    return output

def load_model_all(args):
    if args.LLMname == 'all':
        LLMname_list = ["llama3", "llama3.1", "qwen"]
        # LLMname_list = ["llama3", "qwen"]
        # LLMname_list = ["llama3", "llama3.1"]
        # LLMname_list = ["llama3.1", "qwen"]
    else:
        LLMname_list = [args.LLMname]
    pipeline_dict, terminators_dict = {}, {}
    for LLMname in LLMname_list:
        pipeline, terminators = load_model(LLMname)
        pipeline_dict[LLMname] = pipeline
        terminators_dict[LLMname] = terminators

    return pipeline_dict, terminators_dict


def load_model(LLMname):
    print(f"++++++++++++++++Loading model is {LLMname}+++++++")
    ##LLaMA-V3
    if LLMname == 'llama3':
        model_id = "Llama-3-8B-Instruct"
        pipeline = transformers.pipeline(
            "text-generation",
            model=model_id,
            model_kwargs={"torch_dtype": torch.float16},
            device="cuda",
        )
        terminators = [
            pipeline.tokenizer.eos_token_id,
            pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        ]

        return pipeline, terminators

    elif LLMname == 'llama3.1':
        model_id = "Llama-3.1-8B-Instruct"
        pipeline = transformers.pipeline(
            "text-generation",
            model=model_id,
            model_kwargs={"torch_dtype": torch.float16},
            device="cuda",
        )
        terminators = [
            pipeline.tokenizer.eos_token_id,
            pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        ]

        return pipeline, terminators

    elif LLMname == 'qwen':
        model_id = "Qwen2-7B-Instruct"
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        return model, tokenizer

    # ============== 新增模型：Qwen3-32B ==============
    elif LLMname == 'Qwen3-30B':
        model_id = "Qwen3-30B-A3B"
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)


        return model, tokenizer

    else:
        print("+++You can add the other large language models that you want to use!!!!+++")

def prediction(args, prompt, LLMname, pipeline=None, terminators=None):
    if 'llama3' in LLMname:
        messages = [
            {"role": "system", "content": "You are a helpful human assistant!"},
            {"role": "user", "content": prompt},
        ]
        prompt_messages = pipeline.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        outputs = pipeline(
            prompt_messages,
            max_new_tokens=256,
            eos_token_id=terminators,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
        )

        pred=outputs[0]["generated_text"][len(prompt_messages):]

    # ============== 新增模型推理：Qwen3-32B ==============
    elif 'Qwen3-30B' in LLMname:
        model = pipeline
        tokenizer = terminators

        messages = [
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=8192
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        try:
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        pred = content

    elif 'qwen' in LLMname:
        model = pipeline
        tokenizer = terminators
        device = "cuda"

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(device)

        generated_ids = model.generate(
            model_inputs.input_ids,
            attention_mask=model_inputs.attention_mask,
            max_new_tokens=256
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        pred = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        # pdb.set_trace()

    elif 'ChatGPT' in LLMname:
        # pdb.set_trace()
        pred = query_chatgpt_model(args.api_key, prompt)
    return pred


def get_prompt_head3(sample_scores, rel_j_text, tail_j_text, data):
    # pdb.set_trace()
    prompt="Link Prediction Task: (?,{relation},{tail entity}), please select 1 most possible {head entity} from {list}.\n"
    prompt+="Output the selected {head entity}. Prohibit outputting other text!!!\n"
    prompt += "{relation}:"+rel_j_text+"\n"
    prompt += "{tail entity}:" + tail_j_text + "\n"
    prompt += "{list}:\n"
    key_sample_scores = []
    num = 1
    for i in sample_scores:
        head_i_text = data.id2ent[i]
        prompt += head_i_text+"\n"
        key_sample_scores.append(head_i_text)
        num += 1
    # pdb.set_trace()
    return prompt, key_sample_scores

def get_prompt_tail3(sample_scores, rel_j_text, head_j_text, data):
    # pdb.set_trace()
    prompt = "Link Prediction Task: ({head entity},{relation},?), please select 1 most possible {tail entity} from {list}.\n"
    prompt += "Output the selected {tail entity}. Prohibit outputting other text!!!\n"
    prompt += "{head entity}:" + head_j_text + "\n"
    prompt += "{relation}:" + rel_j_text + "\n"
    prompt += "{list}:\n"
    key_sample_scores = []
    num = 1
    for i in sample_scores:
        tail_i_text = data.id2ent[i]
        prompt += tail_i_text + "\n"
        key_sample_scores.append(tail_i_text)
        num += 1
    # pdb.set_trace()
    return prompt, key_sample_scores



def get_prompt_head2(sample_scores, rel_j_text, tail_j_text, data):
    # pdb.set_trace()
    prompt = "Task: check the correctness of a {sentence}, output a score between [0, 1], higher score represents higher likelihood of correctness. The following gives a {sentence list}, please check each sentence one by one.\n"
    prompt += "The output format is {1:sentence:score\n2:sentence:score\n,...}. Prohibit outputting other text!!!.\n"
    # prompt += "The following is an example:\n"
    # prompt += "{Sentence}: Yao Ming is a football player.\n"
    # prompt += "{Output}: 0.01: because Yao Ming is a basketball player.\n"
    prompt += "{sentence list}:\n"
    key_sample_scores = []
    num = 1
    for i in sample_scores:
        head_i_text = data.id2ent[i]
        prompt += str(num)+":" + head_i_text+" "+ rel_j_text +" "+tail_j_text+"\n"
        key_sample_scores.append(head_i_text+" "+ rel_j_text +" "+tail_j_text)
        num += 1
    # pdb.set_trace()
    return prompt, key_sample_scores

def get_prompt_tail2(sample_scores, rel_j_text, head_j_text, data):
    # pdb.set_trace()
    prompt = "Task: check the correctness of a {sentence}, output a score between [0, 1], higher score represents higher likelihood of correctness. The following gives a {sentence list}, please check each sentence one by one.\n"
    prompt += "The output format is {1:sentence:score\n2:sentence:score\n,...}. Prohibit outputting other text!!!.\n"
    prompt += "{sentence list}:\n"
    key_sample_scores = []
    num = 1
    for i in sample_scores:
        tail_i_text = data.id2ent[i]
        prompt += str(num)+":" +head_j_text+" "+ rel_j_text +" "+tail_i_text+"\n"
        key_sample_scores.append(head_j_text+" "+ rel_j_text +" "+tail_i_text)
        num += 1
    # pdb.set_trace()
    return prompt, key_sample_scores


def get_prompt_head1(sample_scores, rel_j_text, tail_j_text, data):
    # pdb.set_trace()
    prompt="Link Prediction Task: (?,{relation},{tail entity}), please select the most possible {head entity} from {list}.\n"
    prompt+="Output the likelihood score between [0, 1] for each {head entity}. The output format is {1:head entity:score\n2:head entity:score\n,...}. Prohibit outputting other text!!!\n"
    prompt += "{relation}:"+rel_j_text+"\n"
    prompt += "{tail entity}:" + tail_j_text + "\n"
    prompt += "{list}:\n"
    key_sample_scores = []
    num = 1
    for i in sample_scores:
        head_i_text = data.id2ent[i]
        prompt += str(num)+":" + head_i_text+"\n"
        key_sample_scores.append(head_i_text)
        num += 1
    # pdb.set_trace()
    return prompt, key_sample_scores


def get_prompt_tail1(sample_scores, rel_j_text, head_j_text, data):
    # pdb.set_trace()
    prompt = "Link Prediction Task: ({head entity},{relation},?), please select the most possible {tail entity} from {list}.\n"
    prompt += "Output the likelihood score between [0, 1] for each {tail entity}. The output format is {1:tail entity:score\n2:tail entity:score\n,...}. No additional text.\n"
    prompt += "{head entity}:" + head_j_text + "\n"
    prompt += "{relation}:" + rel_j_text + "\n"
    prompt += "{list}:\n"
    key_sample_scores = []
    num = 1
    for i in sample_scores:
        tail_i_text = data.id2ent[i]
        prompt += str(num)+":" + tail_i_text + "\n"
        key_sample_scores.append(tail_i_text)
        num += 1
    # pdb.set_trace()
    return prompt, key_sample_scores
