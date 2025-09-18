import uvicorn
from dataclasses import dataclass, fields
import gradio as gr
import threading
import time
import os
import re
import requests
import json
import subprocess
import sys
import ast
import time
from datetime import datetime
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import numpy as np
import pandas as pd
import huggingface_hub
from huggingface_hub import snapshot_download
import logging
import psutil
import git
from git import Repo
# import redis
import redis.asyncio as redis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

print(f'** connecting to redis on port: {os.getenv("REDIS_PORT")} ... ')
# r = redis.Redis(host="redis", port=int(os.getenv("REDIS_PORT", 6379)), db=0)
pool = redis.ConnectionPool(host="redis", port=int(os.getenv("REDIS_PORT", 6379)), db=0, decode_responses=True, max_connections=10)
r = redis.Redis(connection_pool=pool)
pipe = r.pipeline()


async def update_timer():
    return f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} bla"

BACKEND_URL = f'http://container_backend:{os.getenv("BACKEND_PORT")}/docker'
IMAGE_URL = f'http://container_image:{os.getenv("IMAGE_PORT")}/generate'

IMAGE_DEFAULT = f'/usr/src/app/image/dragon.png'
VIDEO_DEFAULT = f'/usr/src/app/video/napoli.mp4'
REQUEST_TIMEOUT = 300

def wait_for_backend():
    start_time = time.time()
    while time.time() - start_time < REQUEST_TIMEOUT:
        try:
            response = requests.post(BACKEND_URL, json={"method": "list"}, timeout=REQUEST_TIMEOUT)
            if response.status_code == 200:
                print("Backend container is online.")
                return True
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            pass  # Backend is not yet reachable
        time.sleep(5)  # Wait for 5 seconds before retrying
    print(f"Timeout: Backend container did not come online within {REQUEST_TIMEOUT} seconds.")
    return False



GLOBAL_VLLMS = []
GLOBAL_FISH = []

test_vllms = []
test_vllms_list_running = []

docker_container_list = []
current_models_data = []
db_gpu_data = []
db_gpu_data_len = ''
SELECTED_MODEL_ID = ''
SELECTED_XOO_ID = ''
SELECTED_XOO_OBJ = ''
MEM_TOTAL = 0
MEM_USED = 0
MEM_FREE = 0
PROMPT = "A famous quote"
SEARCH_INPUT_TS = 0
SEARCH_INPUT_THRESHOLD = 10
SEARCH_REQUEST_TIMEOUT = 3
SEARCH_INITIAL_DELAY = 10


print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ FRONTEND WAITING FOR BACKEND BOOT TO GET VLLMS')
print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ querying ...')
res_backend = wait_for_backend()
print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ true or no?  res_backend: {res_backend}')
if res_backend:
    print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ ok is true... trying to get vllms ...')
else:    
    print(f' ~~~~~~~~~~~ ERRROR ~~~~~~~~~~~~~ 4 responded False')













LOG_PATH= './logs'
LOGFILE_CONTAINER = './logs/logfile_container_frontend.log'
os.makedirs(os.path.dirname(LOGFILE_CONTAINER), exist_ok=True)
logging.basicConfig(filename=LOGFILE_CONTAINER, level=logging.INFO, format='[%(asctime)s - %(name)s - %(levelname)s - %(message)s]')
logging.info(f' [START] started logging in {LOGFILE_CONTAINER}')

def load_log_file(req_container_name):
    print(f' **************** GOT LOG FILE REQUEST FOR CONTAINER ID: {req_container_name}')
    logging.info(f' **************** GOT LOG FILE REQUEST FOR CONTAINER ID: {req_container_name}')
    try:
        with open(f'{LOG_PATH}/logfile_{req_container_name}.log', "r", encoding="utf-8") as file:
            lines = file.readlines()
            last_20_lines = lines[-20:]
            reversed_lines = last_20_lines[::-1]
            return ''.join(reversed_lines)
    except Exception as e:
        return f'{e}'



DEFAULTS_PATH = "/usr/src/app/utils/defaults.json"
if not os.path.exists(DEFAULTS_PATH):
    logging.info(f' [START] File missing: {DEFAULTS_PATH}')

with open(DEFAULTS_PATH, "r", encoding="utf-8") as f:
    defaults_frontend = json.load(f)["frontend"]
    logging.info(f' [START] SUCCESS! Loaded: {DEFAULTS_PATH}')
    logging.info(f' [START] {len(defaults_frontend['vllm_supported_architectures'])} supported vLLM architectures found!')



























        
        
def dropdown_load_tested_models():

    global current_models_data
    response_models = defaults_frontend['tested_models']
    print(f'response_models: {response_models}')
    current_models_data = response_models.copy()
    model_ids = [m["id"] for m in response_models]
    print(f'model_ids: {model_ids}')
    return [gr.update(choices=model_ids, value=response_models[0]["id"], visible=True),gr.update(value=response_models[0]["id"],show_label=True, label=f'Loaded {len(model_ids)} models!')]



async def get_network_data():
    try:
        res_network_data_all = json.loads(await r.get('db_network'))
        return res_network_data_all
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return e

async def get_gpu_data():
    try:
        res_gpu_data_all = json.loads(await r.get('db_gpu'))
        return res_gpu_data_all
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return e

async def get_disk_data():
    try:
        res_disk_data_all = json.loads(await r.get('db_disk'))
        return res_disk_data_all
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return e





def docker_api(req_method,req_var):
    try:
        global BACKEND_URL
        global docker_container_list
        
        if req_method == "list":
            response = requests.post(BACKEND_URL, json={"method":req_method})
            res_json = response.json()
            docker_container_list = res_json.copy()
            if response.status_code == 200:
                return res_json
            else:
                print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
                return f'Error: {response.status_code}'

        if req_method == "logs":
            response = requests.post(BACKEND_URL, json={"method":req_method,"model":req_var})
            res_json = response.json()
            return ''.join(res_json["result_data"])
        
        if req_method == "start":
            response = requests.post(BACKEND_URL, json={"method":req_method,"model":req_var})
            res_json = response.json()
            return res_json
        
        if req_method == "stop":
            response = requests.post(BACKEND_URL, json={"method":req_method,"model":req_var})
            res_json = response.json()
            return res_json
        
        if req_method == "delete":
            response = requests.post(BACKEND_URL, json={"method":req_method,"model":req_var})
            res_json = response.json()
            return res_json
        
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [docker_api] {e}')
        return f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [docker_api] {e}'




async def get_dataframes():
    
    df_gpu = []
    df_disk = []
    df_vllm = []
    df_fish = []
    
    # gpu_to_pd2
    
    global MEM_TOTAL
    global MEM_USED
    global MEM_FREE
    rows = []

    try:

        gpu_data2 = await r.get('gpu_key')

        current_data2 = json.loads(gpu_data2) if gpu_data2 else None

        for entry in current_data2:

            gpu_info = entry.copy()

            current_gpu_mem_total = gpu_info.get("mem_total", "0")
            current_gpu_mem_used = gpu_info.get("mem_used", "0")
            current_gpu_mem_free = gpu_info.get("mem_free", "0")
            MEM_TOTAL = float(MEM_TOTAL) + float(current_gpu_mem_total.split()[0])
            MEM_USED = float(MEM_USED) + float(current_gpu_mem_used.split()[0])
            MEM_FREE = float(MEM_FREE) + float(current_gpu_mem_free.split()[0])
        
            
            
            rows.append({                                
                "ts": gpu_info.get("ts", "0"),
                "name": gpu_info.get("name", "0"),
                "mem_util": gpu_info.get("mem_util", "0"),
                "timestamp": entry.get("timestamp", "0"),
                "fan_speed": gpu_info.get("fan_speed", "0"),
                "temperature": gpu_info.get("temperature", "0"),
                "gpu_util": gpu_info.get("gpu_util", "0"),
                "power_usage": gpu_info.get("power_usage", "0"),
                "clock_info_graphics": gpu_info.get("clock_info_graphics", "0"),
                "clock_info_mem": gpu_info.get("clock_info_mem", "0"),                
                "cuda_cores": gpu_info.get("cuda_cores", "0"),
                "compute_capability": gpu_info.get("compute_capability", "0"),
                "current_uuid": gpu_info.get("current_uuid", "0"),
                "gpu_i": entry.get("gpu_i", "0"),
                "supported": gpu_info.get("supported", "0"),
                "not_supported": gpu_info.get("not_supported", "0"),
                "status": "ok"
            })

        df_gpu = pd.DataFrame(rows)
    

    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [get_dataframes -> df_gpu] {e}')

    # disk_to_pd2
    rows = []
    try:
        disk_data = await r.get('disk_key')

        disk_data_json = json.loads(disk_data) if disk_data else None

        for entry in disk_data_json:

            rows.append({
                "ts": entry.get("ts", "0"),
                "disk_i": entry.get("disk_i", "0"),
                "timestamp": entry.get("timestamp", "0"),
                "device": entry.get("device", "0"),
                "usage_percent": entry.get("usage_percent", "0"),
                "mountpoint": entry.get("mountpoint", "0"),
                "fstype": entry.get("fstype", "0"),
                "opts": entry.get("opts", "0"),
                "usage_total": entry.get("usage_total", "0"),
                "usage_used": entry.get("usage_used", "0"),
                "usage_free": entry.get("usage_free", "0"),                
                "io_read_count": entry.get("io_read_count", "0"),
                "io_write_count": entry.get("io_write_count", "0")                
            })
        df_disk = pd.DataFrame(rows)

    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [get_dataframes -> df_disk] {e}')



    # vllm_to_pd2
    global GLOBAL_VLLMS
    rows = []

    try:

        vllm_data = await r.get('vllm_key')
        vllm_data_json = json.loads(vllm_data) if vllm_data else None
        for entry in vllm_data_json:

            rows.append({
                "ts": entry.get("ts", "0"),
                "name": entry.get("name", "0"),
                "container_name": entry.get("container_name", "0"),
                "uid": entry.get("uid", "0"),
                "status": entry.get("status", "0"),
                "gpu_list": entry.get("gpu_list", "0"),
                "mem": entry.get("mem", "0"),
                "gpu": entry.get("gpu", "0"),
                "temp": entry.get("temp", "0")
            })
        df_vllm = pd.DataFrame(rows)
        rows_copy = df_vllm.copy()
        GLOBAL_VLLMS = rows_copy
    
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [get_dataframes -> df_vllm] {e}')


    # fish_to_pd2
    
    global GLOBAL_FISH
    rows = []

    try:

        fish_data = await r.get('fish_key')
        fish_data_json = json.loads(fish_data) if fish_data else None
        GLOBAL_FISH = fish_data_json if fish_data_json else []
        
        for entry in fish_data_json:

            rows.append({
                "ts": entry.get("ts", "0"),
                "name": entry.get("name", "0"),
                "container_name": entry.get("container_name", "0"),
                "uid": entry.get("uid", "0"),
                "status": entry.get("status", "0"),
                "mem": entry.get("mem", "0")
            })
        df_fish = pd.DataFrame(rows)



    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [get_dataframes -> df_fish] {e}')

    return df_gpu, df_disk, df_vllm, df_fish




def search_change(input_text):
    global SEARCH_INPUT_TS
    global current_models_data
    current_ts = int(datetime.now().timestamp())
    if SEARCH_INPUT_TS + SEARCH_INPUT_THRESHOLD > current_ts:
        wait_time = SEARCH_INPUT_TS + SEARCH_INPUT_THRESHOLD - current_ts
        return [gr.update(show_label=False),gr.update(show_label=True, label=f'Found {len(current_models_data)} models! Please wait {wait_time} sec or click on search')]
    if len(input_text) < 3: 
        # return [gr.update(show_label=False),gr.update(show_label=True, label=" < 3")]
        return [gr.update(show_label=False),gr.update(show_label=True)]
    if SEARCH_INPUT_TS == 0 and len(input_text) > 5:
        SEARCH_INPUT_TS = int(datetime.now().timestamp())
        res_huggingface_hub_search_model_ids,  res_huggingface_hub_search_current_value = search_models(input_text)
        if len(res_huggingface_hub_search_model_ids) >= 1000:
            return [gr.update(choices=res_huggingface_hub_search_model_ids, value=res_huggingface_hub_search_current_value, visible=True),gr.update(show_label=True, label=f'Found >1000 models!')]
        return [gr.update(choices=res_huggingface_hub_search_model_ids, value=res_huggingface_hub_search_current_value, visible=True),gr.update(show_label=True, label=f'Found {len(res_huggingface_hub_search_model_ids)} models!')]
        
    if SEARCH_INPUT_TS == 0:
        SEARCH_INPUT_TS = int(datetime.now().timestamp()) + SEARCH_INITIAL_DELAY
        return [gr.update(show_label=False),gr.update(show_label=True, label=f'Waiting auto search {SEARCH_INITIAL_DELAY} sec')]
    if SEARCH_INPUT_TS + SEARCH_INPUT_THRESHOLD <= current_ts:
        SEARCH_INPUT_TS = int(datetime.now().timestamp())
        res_huggingface_hub_search_model_ids,  res_huggingface_hub_search_current_value = search_models(input_text)
        if len(res_huggingface_hub_search_model_ids) >= 1000:
            return [gr.update(choices=res_huggingface_hub_search_model_ids, value=res_huggingface_hub_search_current_value, visible=True),gr.update(show_label=True, label=f'Found >1000 models!')]
        return [gr.update(choices=res_huggingface_hub_search_model_ids, value=res_huggingface_hub_search_current_value, visible=True),gr.update(show_label=True, label=f'Found {len(res_huggingface_hub_search_model_ids)} models!')]















def search_models(query):
    try:
        global current_models_data    
        response = requests.get(f'https://huggingface.co/api/models?search={query}')
        response_models = response.json()
        current_models_data = response_models.copy()
        model_ids = [m["id"] for m in response_models]
        if len(model_ids) < 1:
            model_ids = ["No models found!"]
        return gr.update(choices=model_ids, value=response_models[0]["id"], show_label=True, label=f'found {len(response_models)} models!')
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')























def format_bytes(req_format, req_size):
    if req_format == "human":
        for unit in ("", "K", "M", "G", "T", "P", "E", "Z"):
            if abs(req_size) < 1024.0:
                return f'{req_size:3.1f}{unit}B'
            req_size /= 1024.0
        return f'{req_size:.1f}YiB'
    elif req_format == "bytes":
        req_size = req_size.upper()
        if 'KB' in req_size:
            return int(float(req_size.replace('KB', '').strip()) * 1024)
        elif 'MB' in req_size:
            return int(float(req_size.replace('MB', '').strip()) * 1024 * 1024)
        elif 'GB' in req_size:
            return int(float(req_size.replace('GB', '').strip()) * 1024 * 1024 * 1024)
        elif 'B' in req_size:
            return int(float(req_size.replace('B', '').strip()))
        return 0
    else:
        raise ValueError("Invalid format specified. Use 'human' or 'bytes'.")




def convert_to_bytes(size_str):
    """Convert human-readable file size to bytes"""
    size_str = size_str.upper()
    if 'KB' in size_str:
        return int(float(size_str.replace('KB', '').strip()) * 1024)
    elif 'MB' in size_str:
        return int(float(size_str.replace('MB', '').strip()) * 1024 * 1024)
    elif 'GB' in size_str:
        return int(float(size_str.replace('GB', '').strip()) * 1024 * 1024 * 1024)
    elif 'B' in size_str:
        return int(float(size_str.replace('B', '').strip()))
    return 0








def get_git_model_size(selected_id):    
    try:
        repo = Repo.clone_from(f'https://huggingface.co/{selected_id}', selected_id, no_checkout=True)
    except git.exc.GitCommandError as e:
        if "already exists and is not an empty directory" in str(e):
            repo = Repo(selected_id)
        else:
            raise
    
    lfs_files = repo.git.lfs("ls-files", "-s").splitlines()
    files_list = []
    for line in lfs_files:
        parts = line.split(" - ")
        if len(parts) == 2:
            file_hash, file_info = parts
            file_parts = file_info.rsplit(" (", 1)
            if len(file_parts) == 2:
                file_name = file_parts[0]
                size_str = file_parts[1].replace(")", "")
                size_bytes = format_bytes("bytes",size_str)
                
                files_list.append({
                    "id": file_hash.strip(),
                    "file": file_name.strip(),
                    "size": size_bytes,
                    "size_human": size_str
                })
            
        
    return sum([file["size"] for file in files_list]), format_bytes("human",sum([file["size"] for file in files_list]))
    
















def calculate_model_size(json_info): # to fix    
    try:
        d_model = json_info.get("hidden_size") or json_info.get("d_model")
        num_hidden_layers = json_info.get("num_hidden_layers", 0)
        num_attention_heads = json_info.get("num_attention_heads") or json_info.get("decoder_attention_heads") or json_info.get("encoder_attention_heads", 0)
        intermediate_size = json_info.get("intermediate_size") or json_info.get("encoder_ffn_dim") or json_info.get("decoder_ffn_dim", 0)
        vocab_size = json_info.get("vocab_size", 0)
        num_channels = json_info.get("num_channels", 3)
        patch_size = json_info.get("patch_size", 16)
        torch_dtype = json_info.get("torch_dtype", "float32")
        bytes_per_param = 2 if torch_dtype == "float16" else 4
        total_size_in_bytes = 0
        
        if json_info.get("model_type") == "vit":
            embedding_size = num_channels * patch_size * patch_size * d_model
            total_size_in_bytes += embedding_size

        if vocab_size and d_model:
            embedding_size = vocab_size * d_model
            total_size_in_bytes += embedding_size

        if num_attention_heads and d_model and intermediate_size:
            attention_weights_size = num_hidden_layers * (d_model * d_model * 3)
            ffn_weights_size = num_hidden_layers * (d_model * intermediate_size + intermediate_size * d_model)
            layer_norm_weights_size = num_hidden_layers * (2 * d_model)

            total_size_in_bytes += (attention_weights_size + ffn_weights_size + layer_norm_weights_size)

        if json_info.get("is_encoder_decoder"):
            encoder_size = num_hidden_layers * (num_attention_heads * d_model * d_model + intermediate_size * d_model + d_model * intermediate_size + 2 * d_model)
            decoder_layers = json_info.get("decoder_layers", 0)
            decoder_size = decoder_layers * (num_attention_heads * d_model * d_model + intermediate_size * d_model + d_model * intermediate_size + 2 * d_model)
            
            total_size_in_bytes += (encoder_size + decoder_size)

        return total_size_in_bytes * 2
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return 0





def get_info(selected_id):
    
    print(f' @@@ [get_info] 0')
    print(f' @@@ [get_info] 0')   
    container_name = ""
    res_model_data = {
        "search_data" : "",
        "model_id" : "",
        "pipeline_tag" : "",
        "architectures" : "",
        "transformers" : "",
        "private" : "",
        "downloads" : ""
    }
    
    if selected_id == None:
        print(f' @@@ [get_info] selected_id NOT FOUND!! RETURN ')
        print(f' @@@ [get_info] selected_id NOT FOUND!! RETURN ') 
        return res_model_data["search_data"], res_model_data["model_id"], res_model_data["architectures"], res_model_data["pipeline_tag"], res_model_data["transformers"], res_model_data["private"], res_model_data["downloads"], container_name
    
    global CURRENT_MODELS_DATA
    global SELECTED_MODEL_ID
    SELECTED_MODEL_ID = selected_id
    print(f' @@@ [get_info] {selected_id} 2')
    print(f' @@@ [get_info] {selected_id} 2')  
    
    print(f' @@@ [get_info] {selected_id} 3')
    print(f' @@@ [get_info] {selected_id} 3')  
    container_name = str(res_model_data["model_id"]).replace('/', '_')
    print(f' @@@ [get_info] {selected_id} 4')
    print(f' @@@ [get_info] {selected_id} 4')  
    if len(CURRENT_MODELS_DATA) < 1:
        print(f' @@@ [get_info] len(CURRENT_MODELS_DATA) < 1! RETURN ')
        print(f' @@@ [get_info] len(CURRENT_MODELS_DATA) < 1! RETURN ') 
        return res_model_data["search_data"], res_model_data["model_id"], res_model_data["architectures"], res_model_data["pipeline_tag"], res_model_data["transformers"], res_model_data["private"], res_model_data["downloads"], container_name
    try:
        print(f' @@@ [get_info] {selected_id} 5')
        print(f' @@@ [get_info] {selected_id} 5') 
        for item in CURRENT_MODELS_DATA:
            print(f' @@@ [get_info] {selected_id} 6')
            print(f' @@@ [get_info] {selected_id} 6') 
            if item['id'] == selected_id:
                print(f' @@@ [get_info] {selected_id} 7')
                print(f' @@@ [get_info] {selected_id} 7') 
                res_model_data["search_data"] = item
                
                if "pipeline_tag" in item:
                    res_model_data["pipeline_tag"] = item["pipeline_tag"]
  
                if "tags" in item:
                    if "transformers" in item["tags"]:
                        res_model_data["transformers"] = True
                    else:
                        res_model_data["transformers"] = False
                                    
                if "private" in item:
                    res_model_data["private"] = item["private"]
                                  
                if "architectures" in item:
                    res_model_data["architectures"] = item["architectures"][0]
                                                    
                if "downloads" in item:
                    res_model_data["downloads"] = item["downloads"]
                  
                container_name = str(res_model_data["model_id"]).replace('/', '_')
                
                print(f' @@@ [get_info] {selected_id} 8')
                print(f' @@@ [get_info] {selected_id} 8') 
                
                return res_model_data["search_data"], res_model_data["model_id"], res_model_data["architectures"], res_model_data["pipeline_tag"], res_model_data["transformers"], res_model_data["private"], res_model_data["downloads"], container_name
            else:
                
                print(f' @@@ [get_info] {selected_id} 9')
                print(f' @@@ [get_info] {selected_id} 9') 
                
                return res_model_data["search_data"], res_model_data["model_id"], res_model_data["architectures"], res_model_data["pipeline_tag"], res_model_data["transformers"], res_model_data["private"], res_model_data["downloads"], container_name
    except Exception as e:
        print(f' @@@ [get_info] {selected_id} 10')
        print(f' @@@ [get_info] {selected_id} 10') 
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return res_model_data["search_data"], res_model_data["model_id"], res_model_data["architectures"], res_model_data["pipeline_tag"], res_model_data["transformers"], res_model_data["private"], res_model_data["downloads"], container_name








def get_additional_info(selected_id):    
        res_model_data = {
            "hf_data" : "",
            "hf_data_config" : "",
            "config_data" : "",
            "architectures" : "",
            "model_type" : "",
            "quantization" : "",
            "tokenizer_config" : "",
            "model_id" : selected_id,
            "size" : 0,
            "size_human" : 0,
            "gated" : "",
            "torch_dtype" : "",
            "hidden_size" : "",
            "cuda_support" : "",
            "compute_capability" : ""
        }                
        try:
            try:
                model_info = huggingface_hub.model_info(selected_id)
                model_info_json = vars(model_info)
                res_model_data["hf_data"] = model_info_json
                
                if "config" in model_info.__dict__:
                    res_model_data['hf_data_config'] = model_info_json["config"]
                    if "architectures" in model_info_json["config"]:
                        res_model_data['architectures'] = model_info_json["config"]["architectures"][0]
                    if "model_type" in model_info_json["config"]:
                        res_model_data['model_type'] = model_info_json["config"]["model_type"]
                    if "tokenizer_config" in model_info_json["config"]:
                        res_model_data['tokenizer_config'] = model_info_json["config"]["tokenizer_config"]
                               
                if "gated" in model_info.__dict__:
                    res_model_data['gated'] = model_info_json["gated"]
                
                if "safetensors" in model_info.__dict__:
                    print(f'  FOUND safetensors')
                    print(f'  GFOUND safetensors')   
                    
                    safetensors_json = vars(model_info.safetensors)
                    
                    
                    print(f'  FOUND safetensors:::::::: {safetensors_json}')
                    print(f'  GFOUND safetensors:::::::: {safetensors_json}') 
                    try:
                        quantization_key = next(iter(safetensors_json['parameters'].keys()))
                        print(f'  FOUND first key in parameters:::::::: {quantization_key}')
                        res_model_data['quantization'] = quantization_key
                        
                    except Exception as get_model_info_err:
                        print(f'  first key NOT FOUND in parameters:::::::: {quantization_key}')
                        pass
                    
                    print(f'  FOUND safetensors TOTAL :::::::: {safetensors_json["total"]}')
                    print(f'  GFOUND safetensors:::::::: {safetensors_json["total"]}')
                                        
                    print(f'  ooOOOOOOOOoooooo res_model_data["quantization"] {res_model_data["quantization"]}')
                    print(f'ooOOOOOOOOoooooo res_model_data["quantization"] {res_model_data["quantization"]}')
                    if res_model_data["quantization"] == "F32":
                        print(f'  ooOOOOOOOOoooooo found F32 -> x4')
                        print(f'ooOOOOOOOOoooooo found F32 -> x4')
                    else:
                        print(f'  ooOOOOOOOOoooooo NUUUH FIND F32 -> x2')
                        print(f'ooOOOOOOOOoooooo NUUUH FIND F32 -> x2')
                        res_model_data['size'] = int(safetensors_json["total"]) * 2
                else:
                    print(f' !!!!DIDNT FIND safetensors !!!! :::::::: ')
                    print(f' !!!!!! DIDNT FIND safetensors !!:::::::: ') 
            
            
            
            except Exception as get_model_info_err:
                res_model_data['hf_data'] = f'{get_model_info_err}'
                pass
                    
            try:
                response = requests.get(f'https://huggingface.co/{selected_id}/resolve/main/config.json', timeout=SEARCH_REQUEST_TIMEOUT)
                if response.status_code == 200:
                    response_json = response.json()
                    res_model_data["config_data"] = response_json
                    
                    if "architectures" in res_model_data["config_data"]:
                        res_model_data["architectures"] = res_model_data["config_data"]["architectures"][0]
                        
                    if "torch_dtype" in res_model_data["config_data"]:
                        res_model_data["torch_dtype"] = res_model_data["config_data"]["torch_dtype"]
                        print(f'  ooOOOOOOOOoooooo torch_dtype: {res_model_data["torch_dtype"]}')
                        print(f'ooOOOOOOOOoooooo torch_dtype: {res_model_data["torch_dtype"]}')
                    if "hidden_size" in res_model_data["config_data"]:
                        res_model_data["hidden_size"] = res_model_data["config_data"]["hidden_size"]
                        print(f'  ooOOOOOOOOoooooo hidden_size: {res_model_data["hidden_size"]}')
                        print(f'ooOOOOOOOOoooooo hidden_size: {res_model_data["hidden_size"]}')
                else:
                    res_model_data["config_data"] = f'{response.status_code}'
                    
            except Exception as get_config_json_err:
                res_model_data["config_data"] = f'{get_config_json_err}'
                pass                       
            
            

            res_model_data["size"], res_model_data["size_human"] = get_git_model_size(selected_id)
            
            return res_model_data["hf_data"], res_model_data["config_data"], res_model_data["architectures"], res_model_data["model_id"], gr.update(value=res_model_data["size"], label=f'size ({res_model_data["size_human"]})'), res_model_data["gated"], res_model_data["model_type"], res_model_data["quantization"], res_model_data["torch_dtype"], res_model_data["hidden_size"]
        
        except Exception as e:
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
            return res_model_data["hf_data"], res_model_data["config_data"], res_model_data["model_id"], gr.update(value=res_model_data["size"], label=f'size ({res_model_data["size_human"]})'), res_model_data["gated"], res_model_data["model_type"],  res_model_data["quantization"], res_model_data["torch_dtype"], res_model_data["hidden_size"]


def gr_load_check(selected_model_id, selected_model_architectures, selected_model_pipeline_tag, selected_model_transformers, selected_model_size, selected_model_private, selected_model_gated, selected_model_model_type, selected_model_quantization):
    

    
    # check CUDA support mit backend call
    
    # if "gguf" in selected_model_id.lower():
    #     return f'Selected a GGUF model!', gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)
    
    req_model_storage = "/models"
    req_model_path = f'{req_model_storage}/{selected_model_id}'
    
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] **************** [gr_load_check] searching {selected_model_id} in {req_model_storage} (req_model_path: {req_model_path}) ...')
    print(f' **************** [gr_load_check] searching {selected_model_id} in {req_model_storage} (req_model_path: {req_model_path})...')
    


    models_found = []
    # try:                   
    #     if os.path.isdir(req_model_storage):
    #         print(f' **************** found model storage path! {req_model_storage}')
    #         print(f' **************** getting folder elements ...')       
    #         print(f' **************** found model storage path! {req_model_storage}')
    #         print(f' **************** getting folder elements ...')                        
    #         for m_entry in os.listdir(req_model_storage):
    #             m_path = os.path.join(req_model_storage, m_entry)
    #             if os.path.isdir(m_path):
    #                 for item_sub in os.listdir(m_path):
    #                     sub_item_path = os.path.join(m_path, item_sub)
    #                     models_found.append(sub_item_path)        
    #         print(f' **************** found models ({len(models_found)}): {models_found}')
    #         print(f' **************** found models ({len(models_found)}): {models_found}')
    #     else:
    #         print(f' **************** found models ({len(models_found)}): {models_found}')

    # except Exception as e:
    #     print(f' **************** ERR getting models in {req_model_storage}: {e}')


    model_path = selected_model_id
    if req_model_path in models_found:
        print(f' **************** FOUND MODELS ALREADY!!! {selected_model_id} ist in {models_found}')
        model_path = req_model_path
        return f'Model already downloaded!', gr.update(visible=True), gr.update(visible=True)
    else:
        print(f' **************** NUH UH DIDNT FIND MODEL YET!! {selected_model_id} ist NAWT in {models_found}')
    
    
        
    if selected_model_architectures == '':
        return f'Selected model has no architecture', gr.update(visible=False), gr.update(visible=False)


    # if selected_model_architectures.lower() not in defaults_frontend['vllm_supported_architectures']:
    #     if selected_model_transformers != 'True':   
    #         return f'Selected model architecture is not supported by vLLM but transformers are available (you may try to load the model in gradio Interface)', gr.update(visible=True), gr.update(visible=True)
    #     else:
    #         return f'Selected model architecture is not supported by vLLM and has no transformers', gr.update(visible=False), gr.update(visible=False)     
    
    if selected_model_pipeline_tag == '':
        return f'Selected model has no pipeline tag', gr.update(visible=True), gr.update(visible=True)
            
    if selected_model_pipeline_tag not in ["text-generation","automatic-speech-recognition"]:
        return f'Only "text-generation" and "automatic-speech-recognition" models supported', gr.update(visible=False), gr.update(visible=False)
    
    if selected_model_private != 'False':        
        return f'Selected model is private', gr.update(visible=False), gr.update(visible=False)
        
    if selected_model_gated != 'False':        
        return f'Selected model is gated', gr.update(visible=False), gr.update(visible=False)
        
    if selected_model_transformers != 'True':        
        return f'Selected model has no transformers', gr.update(visible=True), gr.update(visible=True)
        
    if selected_model_size == '0':        
        return f'Selected model has no size', gr.update(visible=False), gr.update(visible=False)


    return f'Selected model is supported by vLLM!'




def toggle_load_create(choice):
    
    if choice == 'load':
        return [gr.update(visible=True), gr.update(visible=False)]
    
    return [gr.update(visible=False), gr.update(visible=True)]



                
def toggle_audio_device(device):
    
    if device == 'cpu':
        return gr.update(choices=["int8"], value="int8")
    
    return gr.update(choices=["int8_float16", "float16"], value="float16")

                
def toggle_image_device(device):
    
    if device == 'cpu':
        return gr.update(choices=["int8"], value="int8")
    
    return gr.update(choices=["torch.float16", "torch.float32"], value="torch.float16")


                

def toggle_video(choice):
    
    if choice == 'prompt':
        return [gr.update(visible=True), gr.update(visible=False)]
    
    return [gr.update(visible=False), gr.update(visible=True)]




def get_audio_path(audio_file):
    req_file = audio_file
    return [f'req_file: {req_file}', f'{req_file}']


def get_video_image_path(image_file):
    req_file = image_file
    # return [f'req_file: {image_file}', f'{req_file}']
    return f'req_file: {image_file}'


def audio_transcribe(audio_model,audio_path,audio_device,audio_compute_type):  
    try:
        print(f'[audio_transcribe] audio_path ... {audio_path}')
        logging.info(f'[audio_transcribe] audio_path ... {audio_path}')
      
        AUDIO_URL = f'http://container_audio:{os.getenv("AUDIO_PORT")}/t'

        print(f'[audio_transcribe] AUDIO_URL ... {AUDIO_URL}')
        logging.info(f'[audio_transcribe] AUDIO_URL ... {AUDIO_URL}')

        print(f'[audio_transcribe] getting status ... ')
        logging.info(f'[audio_transcribe] getting status ... ')
        
        response = requests.post(AUDIO_URL, json={
            "method": "status"
        }, timeout=600)

        if response.status_code == 200:          
            print(f'[audio_transcribe] >> got response == 200 ... building json ... {response}')
            logging.info(f'[audio_transcribe] >> got response == 200 ... building json ... {response}')
            res_json = response.json()    
            print(f'[audio_transcribe] >> got res_json ... {res_json}')
            logging.info(f'[audio_transcribe] >> got res_json ... {res_json}')

            if res_json["result_data"] == "ok":
                print(f'[audio_transcribe] >> status: "ok" ... starting transcribe .... ')
                logging.info(f'[audio_transcribe] >> status: "ok" ... starting transcribe .... ')
      
                response = requests.post(AUDIO_URL, json={
                    "method": "transcribe",
                    "audio_model": audio_model,
                    "audio_path": audio_path,
                    "audio_device": audio_device,
                    "audio_compute_type": audio_compute_type
                })

                print(f'[audio_transcribe] >> got response #22222 == 200 ... building json ... {response}')
                logging.info(f'[audio_transcribe] >> got response #22222 == 200 ... building json ... {response}')
                
                res_json = response.json()
   
                print(f'[audio_transcribe] >> #22222 got res_json ... {res_json}')
                logging.info(f'[audio_transcribe] >> #22222 got res_json ... {res_json}')
                
                if res_json["result_status"] == 200:
                    return f'{res_json["result_data"]}'
                else: 
                    return 'Error :/'
            else:
                print('[audio_transcribe] ERROR AUDIO SERVER DOWN!?')
                logging.info('[audio_transcribe] ERROR AUDIO SERVER DOWN!?')
                return 'Error :/'

    except Exception as e:
        return f'Error: {e}'





def image_generate(image_model,image_prompt,image_device,image_compute_type):  
    
    try:

        global BACKEND_URL
        global IMAGE_URL

        print(f'[image_generate] starting ...')
        logging.info(f'[image_generate] starting ...')
        vllm_stop_response = requests.post(BACKEND_URL, json={
            "method":"stop",
            "model":"container_vllm_xoo"
        }, timeout=60)


        print(f'[image_generate] vllm_stop_response: {vllm_stop_response} ...')
        logging.info(f'[image_generate] vllm_stop_response: {vllm_stop_response} ...')


        print(f'[image_generate] IMAGE_URL ... {IMAGE_URL}')
        logging.info(f'[image_generate] IMAGE_URL ... {IMAGE_URL}')

        print(f'[image_generate] getting status ... ')
        logging.info(f'[image_generate] getting status ... ')
        
        response = requests.post(IMAGE_URL, json={
            "method": "status"
        }, timeout=600)

        if response.status_code == 200:          
            print(f'[image_generate] >> got response == 200 ... building json ... {response}')
            logging.info(f'[image_generate] >> got response == 200 ... building json ... {response}')
            res_json = response.json()    
            print(f'[image_generate] >> got res_json ... {res_json}')
            logging.info(f'[image_generate] >> got res_json ... {res_json}')

            if res_json["result_data"] == "ok":
                print(f'[image_generate] >> status: "ok" ... starting to generate image .... ')
                logging.info(f'[image_generate] >> status: "ok" ... starting to generate image .... ')
      
                response = requests.post(IMAGE_URL, json={
                    "method": "generate_image",
                    "image_model": image_model,
                    "image_prompt": image_prompt,
                    "image_device": image_device,
                    "image_compute_type": image_compute_type
                })

                print(f'[image_generate] >> got response #22222 == 200 ... building json ... {response}')
                logging.info(f'[image_generate] >> got response #22222 == 200 ... building json ... {response}')
                
                res_json = response.json()
   
                print(f'[image_generate] >> #22222 got res_json ... {res_json}')
                logging.info(f'[image_generate] >> #22222 got res_json ... {res_json}')   
                print(f'[image_generate] >> #22222 got res_json["result_data"]["output_path"] ... {res_json["result_data"]["output_path"]}')
                logging.info(f'[image_generate] >> #22222 got res_json["result_data"]["output_path"] ... {res_json["result_data"]["output_path"]}')
                
                if res_json["result_status"] == 200:
                    return f'{res_json["result_data"]["output_path"]}'
                else: 
                    return f'{IMAGE_DEFAULT}'
            else:
                print('[image_generate] ERROR IMAGE SERVER DOWN!?')
                logging.info('[image_generate] ERROR IMAGE SERVER DOWN!?')
                return f'{IMAGE_DEFAULT}'

    except Exception as e:
        return f'Error: {e}'



def video_input_generate(video_input_toggle,video_input_prompt,video_input_upload,video_image_model,video_image_device,video_image_compute_type):  
    
    try:

        
        global BACKEND_URL
        global IMAGE_URL


        print(f'[video_input_generate] starting ...')
        logging.info(f'[video_input_generate] starting ...')



        if video_input_toggle == 'prompt':
            print(f"[video_input_generate] video_input_toggle == 'prompt'")

            print(f'[video_input_generate] getting status ... ')
            logging.info(f'[video_input_generate] getting status ... ')




            vllm_stop_response = requests.post(BACKEND_URL, json={
                "method":"stop",
                "model":"container_vllm_xoo"
            }, timeout=60)


            print(f'[video_input_generate] vllm_stop_response: {vllm_stop_response} ...')
            logging.info(f'[video_input_generate] vllm_stop_response: {vllm_stop_response} ...')

            print(f'[video_input_generate] IMAGE_URL ... {IMAGE_URL}')
            logging.info(f'[video_input_generate] IMAGE_URL ... {IMAGE_URL}')

            print(f'[video_input_generate] getting status ... ')
            logging.info(f'[video_input_generate] getting status ... ')
            
            response = requests.post(IMAGE_URL, json={
                "method": "status"
            }, timeout=600)

            if response.status_code == 200:          
                print(f'[video_input_generate] >> got response == 200 ... building json ... {response}')
                logging.info(f'[video_input_generate] >> got response == 200 ... building json ... {response}')
                res_json = response.json()    
                print(f'[video_input_generate] >> got res_json ... {res_json}')
                logging.info(f'[video_input_generate] >> got res_json ... {res_json}')

                if res_json["result_data"] == "ok":
                    print(f'[video_input_generate] >> status: "ok" ... starting to generate image .... ')
                    logging.info(f'[video_input_generate] >> status: "ok" ... starting to generate image .... ')
        
                    response = requests.post(IMAGE_URL, json={
                        "method": "generate_image",
                        "image_model": video_image_model,
                        "image_prompt": video_input_prompt,
                        "image_device": video_image_device,
                        "image_compute_type": video_image_compute_type
                    })

                    print(f'[video_input_generate] >> got response #22222 == 200 ... building json ... {response}')
                    logging.info(f'[video_input_generate] >> got response #22222 == 200 ... building json ... {response}')
                    
                    res_json = response.json()
    
                    print(f'[video_input_generate] >> #22222 got res_json ... {res_json}')
                    logging.info(f'[video_input_generate] >> #22222 got res_json ... {res_json}')   
                    print(f'[video_input_generate] >> #22222 got res_json["result_data"]["output_path"] ... {res_json["result_data"]["output_path"]}')
                    logging.info(f'[video_input_generate] >> #22222 got res_json["result_data"]["output_path"] ... {res_json["result_data"]["output_path"]}')
                    
                    if res_json["result_status"] == 200:
                        print(f'[video_input_generate] == == 200')
                        logging.info(f'[video_input_generate] == == 200')
                        return f'{res_json["result_data"]["output_path"]}',f'{res_json["result_data"]["output_path"]}'
                    else: 
                        print(f'[video_input_generate] == == 333')
                        logging.info(f'[video_input_generate] == == 333')
                        return f'{IMAGE_DEFAULT}',f'{IMAGE_DEFAULT}'
                else:
                    print(f'[video_input_generate] == == 444')
                    logging.info(f'[video_input_generate] == == 444')
                    print('[video_input_generate] ERROR IMAGE SERVER DOWN!?')
                    logging.info('[video_input_generate] ERROR IMAGE SERVER DOWN!?')
                    return f'{IMAGE_DEFAULT}',f'{IMAGE_DEFAULT}'




        if video_input_toggle == 'upload':
            print(f"[video_generate] video_input_toggle == 'upload'")
            return f'{video_input_upload}',f'{video_input_upload}'



    except Exception as e:
        return f'Error: {e}',f'Error: {e}'




def video_generate(video_image,video_input_prompt,video_model,video_device,video_compute_type,video_variant,video_decode_chunk_size,video_motion_bucket_id,video_noise_aug_strength,video_fps):  
    
    global BACKEND_URL
    try:
        print(f'[video_generate] starting ...')
        logging.info(f'[video_generate] starting ...')


        print(f'[video_generate] video_image: {video_image} ...')
        logging.info(f'[video_generate] video_image: {video_image} ...')


        
        print(f'[video_generate] video_input_prompt: {video_input_prompt} ...')
        logging.info(f'[video_generate] video_input_prompt: {video_input_prompt} ...')

        video_input_prompt_clean_to_filename = re.sub(r'[^\w\s-]', '', video_input_prompt)
        video_input_prompt_clean_to_filename = re.sub(r'[-\s]+', '_', video_input_prompt_clean_to_filename)
        video_input_prompt_clean_to_filename = video_input_prompt_clean_to_filename[:50]
        video_input_prompt_clean_to_filename = video_input_prompt_clean_to_filename.strip('_-')
        video_input_prompt_clean_to_filename = f"{video_input_prompt_clean_to_filename}.mp4"

        print(f'[video_generate] video_input_prompt_clean_to_filename: {video_input_prompt_clean_to_filename} ...')
        logging.info(f'[video_generate] video_input_prompt_clean_to_filename: {video_input_prompt_clean_to_filename} ...')


        vllm_stop_response = requests.post(BACKEND_URL, json={
            "method":"stop",
            "model":"container_vllm_xoo"
        }, timeout=60)


        print(f'[video_generate] vllm_stop_response: {vllm_stop_response} ...')
        logging.info(f'[video_generate] vllm_stop_response: {vllm_stop_response} ...')
    
        VIDEO_URL = f'http://container_video:{os.getenv("VIDEO_PORT")}/generate'

        print(f'[video_generate] VIDEO_URL ... {VIDEO_URL}')
        logging.info(f'[video_generate] VIDEO_URL ... {VIDEO_URL}')

        print(f'[video_generate] getting status ... ')
        logging.info(f'[video_generate] getting status ... ')
        
        response = requests.post(VIDEO_URL, json={
            "method": "status"
        }, timeout=600)

        if response.status_code == 200:          
            print(f'[video_generate] >> got response == 200 ... building json ... {response}')
            logging.info(f'[video_generate] >> got response == 200 ... building json ... {response}')
            res_json = response.json()    
            print(f'[video_generate] >> got res_json ... {res_json}')
            logging.info(f'[video_generate] >> got res_json ... {res_json}')

            if res_json["result_data"] == "ok":
                print(f'[video_generate] >> status: "ok" ... starting to generate video .... ')
                logging.info(f'[video_generate] >> status: "ok" ... starting to generate video .... ')     

                response = requests.post(VIDEO_URL, json={
                    "method": "generate_video",
                    "model_id": "stabilityai/stable-video-diffusion-img2vid-xt",
                    "input_image_path": video_image,  # Path to your input image
                    "device": "cuda",  # or "cpu"
                    "torch_dtype": "torch.float16",  # or "torch.float32"
                    "variant": "fp16",
                    "decode_chunk_size": 8,  # Reduce for lower VRAM usage
                    "motion_bucket_id": 180,  # Higher = more motion
                    "noise_aug_strength": 0.1,
                    "output_path": video_input_prompt_clean_to_filename,  # Optional
                    "fps": 10  # Optional, frames per second
                })





                print(f'[video_generate] >> got response #22222 == 200 ... building json ... {response}')
                logging.info(f'[video_generate] >> got response #22222 == 200 ... building json ... {response}')
                
                res_json = response.json()

                print(f'[video_generate] >> #22222 got res_json ... {res_json}')
                logging.info(f'[video_generate] >> #22222 got res_json ... {res_json}')   
                print(f'[video_generate] >> #22222 got res_json["result_data"]["output_path"] ... {res_json["result_data"]["output_path"]}')
                logging.info(f'[video_generate] >> #22222 got res_json["result_data"]["output_path"] ... {res_json["result_data"]["output_path"]}')
                
                if res_json["result_status"] == 200:
                    print(f'[video_generate] >> result_status == 200 ... {res_json["result_status"]}')
                    logging.info(f'[video_generate] >> result_status == 200 ... {res_json["result_status"]}') 
                    return f'{res_json["result_data"]["output_path"]}',f'{res_json["result_data"]["output_path"]}'
                else: 
                    print(f'[video_generate] >> result_status !=!= 200 ... {res_json["result_status"]}')
                    logging.info(f'[video_generate] >> result_status !=!= 200 ... {res_json["result_status"]}') 
                    return f'{VIDEO_DEFAULT}',f'{VIDEO_DEFAULT}'
            else:
                print('[video_generate] ERROR IMAGE SERVER DOWN no result_status !?')
                logging.info('[video_generate] ERROR IMAGE SERVER DOWN!? no result_status')
                return f'{VIDEO_DEFAULT}',f'{VIDEO_DEFAULT}'

    except Exception as e:
        return f'Error: {e}',f'Error: {e}'





























def network_to_pd():       
    rows = []
    try:
        network_list = get_network_data()
        # logging.info(f'[network_to_pd] network_list: {network_list}')  # Use logging.info instead of logging.exception
        for entry in network_list:

            rows.append({
                "container": entry["container"],
                "current_dl": entry["current_dl"]
            })
            
            
        df = pd.DataFrame(rows)
        return df,rows[0]["current_dl"]
    
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        rows.append({
                "container": "0",
                "current_dl": f'0',
                "timestamp": f'0',
                "info": f'0'
        })
        df = pd.DataFrame(rows)
        return df












async def nur_update(**kwargs):
    try:
        # print(f' **nur_update: kwargs["db_name"] {kwargs["db_name"]}')
        res_db_list = await r.lrange(kwargs["db_name"], 0, -1)

        # print(f' **nur_update: found {len(res_db_list)} entries!')
        res_db_list = [json.loads(entry) for entry in res_db_list]
        # print(f' **nur_update: res_db_list {res_db_list}')
        
        if kwargs["method"] == "update":
            if len(res_db_list) > 0:
                update_i = 0
                for entry in [json.dumps(entry) for entry in res_db_list]:
                    await r.lrem(kwargs["db_name"], 0, entry)
                    entry = json.loads(entry)
                    entry["gpu"]["mem"] = f'blablabla + {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
                    await r.rpush(kwargs["db_name"], json.dumps(entry))
                    update_i = update_i + 1
                return res_db_list
            else:
                print(f' **REDIS: Error: no entry to update for db_name: {kwargs["db_name"]}')
                return False
        
        return False
    
    except Exception as e:
        print(f' **REDIS: Error: {e}')
        return False

REDIS_DB_VLLM = "db_test28"
test_call_update = {
    "db_name": REDIS_DB_VLLM,
    "method": "update",
    "select": "all",
    "filter_key": "id",
    "filter_val": "3",
}

async def update_vllms_list():
    res_redis = await nur_update(**test_call_update)
    return res_redis

req_db = "db_test28"

test_call_get = {
    "db_name": req_db,
    "method": "get",
    "select": "all"
}



async def selected_xoo_fish_info(selected_radio):

    global GLOBAL_FISH
    global SELECTED_XOO_ID
    global SELECTED_XOO_OBJ

    print(f'~~~~~~ [selected_fish_info] GLOBAL_FISH: {GLOBAL_FISH}')
    logging.info(f'~~~~~~ [selected_fish_info] GLOBAL_FISH: {GLOBAL_FISH}')
    print(f'~~~~~~ [selected_fish_info] got selected_radio: {selected_radio}')
    logging.info(f'~~~~~~ [selected_fish_info] got selected_radio: {selected_radio}')
    print(f'~~~~~~ searching for fish ...')
    logging.info(f'~~~~~~ searching for fish ...')
    
    found_fish = [fish for fish in GLOBAL_FISH if fish["container_name"] == selected_radio]
    print(f'~~~~~~ found_fish: {found_fish}')
    logging.info(f'~~~~~~ found_fish: {found_fish}')
    
    found_fish_name = found_fish[0]["name"]
    found_fish_name_split = found_fish_name.split('/')[1]
    print(f'~~~~~~ found_fish_name_split: {found_fish_name_split}')
    logging.info(f'~~~~~~ found_fish_name_split: {found_fish_name_split}')
    
        
    found_fish_port = found_fish[0]["port"]
    print(f'~~~~~~ found_fish_port: {found_fish_port}')
    logging.info(f'~~~~~~ found_fish_port: {found_fish_port}')
    
    
    found_fish_image = found_fish[0]["image_vllm"]
    print(f'~~~~~~ found_fish_image: {found_fish_image}')
    logging.info(f'~~~~~~ found_fish_image: {found_fish_image}')
    
    found_fish_max_model_len = found_fish[0]["max_model_len"]
    print(f'~~~~~~ found_fish_max_model_len: {found_fish_max_model_len}')
    logging.info(f'~~~~~~ found_fish_max_model_len: {found_fish_max_model_len}')
    
    found_fish_tensor_parallel_size = len(found_fish[0]["gpu_list"])
    print(f'~~~~~~ found_fish_tensor_parallel_size: {found_fish_tensor_parallel_size}')
    logging.info(f'~~~~~~ found_fish_tensor_parallel_size: {found_fish_tensor_parallel_size}')

    SELECTED_XOO_ID = selected_radio
    SELECTED_XOO_OBJ = found_fish
    return f'{found_fish_name_split}', int(found_fish_port), f'{found_fish_image}', f'{found_fish_max_model_len}', f'{found_fish_tensor_parallel_size}', f'{found_fish}', f'{selected_radio}'


async def selected_fish_info(selected_radio):

    global GLOBAL_FISH
    global SELECTED_XOO_ID
    global SELECTED_XOO_OBJ

    print(f'~~~~~~ [selected_fish_info] GLOBAL_FISH: {GLOBAL_FISH}')
    logging.info(f'~~~~~~ [selected_fish_info] GLOBAL_FISH: {GLOBAL_FISH}')
    print(f'~~~~~~ [selected_fish_info] got selected_radio: {selected_radio}')
    logging.info(f'~~~~~~ [selected_fish_info] got selected_radio: {selected_radio}')
    print(f'~~~~~~ searching for fish ...')
    logging.info(f'~~~~~~ searching for fish ...')
    found_fish = []
    found_fish += [fish for fish in GLOBAL_FISH if fish["container_name"] == selected_radio]
    print(f'~~~~~~ found_fish: {found_fish}')
    logging.info(f'~~~~~~ found_fish: {found_fish}')

    print(f'~~~~~~ len(found_fish): {len(found_fish)}')
    logging.info(f'~~~~~~ len(found_fish): {len(found_fish)}')

    SELECTED_XOO_ID = selected_radio
    SELECTED_XOO_OBJ = found_fish
    return f'{found_fish}', f'{selected_radio}'

async def selected_vllm_info(selected_radio):

    global GLOBAL_VLLMS
    # print(f'~~~~~~ [selected_vllm_info] REDIS_DB_VLLM: {REDIS_DB_VLLM}')

    # print(f'~~~~~~ [selected_vllm_info] GLOBAL_VLLMS: {GLOBAL_VLLMS}')
    # print(f'~~~~~~ [selected_vllm_info] got selected_radio: {selected_radio}')
    
    # print(f'~~~~~~ searching for vllm ...')

    found_vllm = [vllm for vllm in GLOBAL_VLLMS if vllm["container_name"] == selected_radio]
    print(f'~~~~~~ found_vllm: {found_vllm}')
    return f'{found_vllm}', f'{selected_radio}'
    # req_vllm = {
    #     "db_name": REDIS_DB_VLLM,
    #     "method": "get",
    #     "select": "filter",
    #     "filter_key": "container_name",
    #     "filter_val": selected_radio,
    # }
    
    # res_vllm = await redis_connection(**req_vllm)
    # print(f'~~~~~~ [selected_vllm_info] got res_vllm: {res_vllm}')
    # print(f'~~~~~~ [selected_vllm_info] got res_vllm[0]: {res_vllm[0]}')
    
    # return f'{res_vllm}', f'{selected_radio}'



default_vllm = {
    "container_name": "vllm1",
    "uid": "123123",
    "created_hr": "123123",
    "created_ts": "123123",
    "created_by": "userasdf",
    "deleted_by": "userasdf",
    "used_by": ["userpublicasduzg","userasdf"],
    "expires": "created_ts+100000sec",
    "access": "public",
    
    "status": "running",

    "State": {
                "Status": "running"
            },
    "usage": {
                "tokens": ["111111","222222"],
                "prompts": ["NVIDIA RTX 3060","NVIDIA H100"],
                "prompts_response_time": [0.01,0.2,0.4,1.2],
                "prompts_response_time_per_token": [0.01,0.2,0.4,1.2],
                "gpu_util_per_sec_running": "gpu_util_per_sec_running",
                "mem_util_per_sec_running": "mem_util_per_sec_running"
            },
    "gpu": {
                "gpu_uuids": ["111111","222222"],
                "gpu_names": ["NVIDIA RTX 3060","NVIDIA H100"],
                "mem_util": "bissplitslash",
                "gpu_util": "bissplitslash",
                "temperature": "bissplitslash",
                "power_usage": "bissplitslash",
                "cuda_cores": "bissplitslash",
                "compute_capability": "bissplitslash",
                "status": "bissplitslash"
            },
    "model": {
                "id": "creater/name",
                "creater": "bissplitslash",
                "name": "nachsplitslash",
                "size": "nachsplitslash",
                "downloaded_hr": "bissplitslash",
                "downloaded_ts": "bissplitslash",
                "model_info": "bissplitslash",
                "model_configs": "bissplitslash"
            },
    "load_settings": {
                "load_component": "load_component"
            },
    "create_settings": {
                "create_component": "create_component"
            },
    "prompt_settings": {
                "prompt_component": "prompt_component"
            },
    "docker": {
                "container_id": "container_id",
                "container_name": "container_name",
                "container_status": "container_status",
                "container_info": "bissplitslash"
            },
    "ts": "0"
}

                # "name": gpu_info.get("name", "0"),
                # "mem_util": gpu_info.get("mem_util", "0"),
                # "timestamp": entry.get("timestamp", "0"),
                # "fan_speed": gpu_info.get("fan_speed", "0"),
                # "temperature": gpu_info.get("temperature", "0"),
                # "gpu_util": gpu_info.get("gpu_util", "0"),
                # "power_usage": gpu_info.get("power_usage", "0"),
                # "clock_info_graphics": gpu_info.get("clock_info_graphics", "0"),
                # "clock_info_mem": gpu_info.get("clock_info_mem", "0"),                
                # "cuda_cores": gpu_info.get("cuda_cores", "0"),
                # "compute_capability": gpu_info.get("compute_capability", "0"),
                # "current_uuid": gpu_info.get("current_uuid", "0"),
                # "gpu_i": entry.get("gpu_i", "0"),
                # "supported": gpu_info.get("supported", "0"),
                # "not_supported": gpu_info.get("not_supported", "0"),
                # "status": "ok"

                        # container_id = gr.Textbox(value=container["Id"][:12], interactive=False, elem_classes="table-cell", label="Container Id")
                        
                        # container_name = gr.Textbox(value=container["Name"][1:], interactive=False, elem_classes="table-cell", label="Container Name")              
            
                        # container_status = gr.Textbox(value=container["State"]["Status"], interactive=False, elem_classes="table-cell", label="Status")






def toggle_test_vllms_create(vllm_list):
    # print(f'got vllm_list: {vllm_list}')
    if "Create New" in vllm_list:
        return (
            gr.Accordion(open=False,visible=False),
            gr.Button(visible=False),
            gr.Accordion(open=True,visible=True),
            gr.Button(visible=True)
        )

    return (
        gr.Accordion(open=True,visible=True),
        gr.Button(visible=True),    
        gr.Accordion(open=False,visible=False),
        gr.Button(visible=False)
    )














def get_time():
    try:
        return f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}]'
    
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [get_vllms] {e}')
        return f'err {str(e)}'






def refresh_container():
    try:
        global docker_container_list
        response = requests.post(BACKEND_URL, json={"method": "list"})
        docker_container_list = response.json()
        return docker_container_list
    
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return f'err {str(e)}'

            
@dataclass
class VllmCreateComponents:
    method: gr.Textbox
    container_name: gr.Textbox
    image: gr.Textbox
    runtime: gr.Textbox
    shm_size: gr.Slider
    port: gr.Slider
    max_model_len: gr.Slider
    tensor_parallel_size: gr.Number
    gpu_memory_utilization: gr.Slider
    
    def to_list(self) -> list:
        return [getattr(self, f.name) for f in fields(self)]

@dataclass
class VllmCreateValues:
    method: str
    container_name: str
    image: str
    runtime: str
    shm_size: int
    port: int
    max_model_len: int
    tensor_parallel_size: int
    gpu_memory_utilization: int



@dataclass
class VllmLoadComponents:
    method: gr.Textbox
    vllmcontainer: gr.Textbox
    port: gr.Slider
    image: gr.Textbox
    max_model_len: gr.Slider
    tensor_parallel_size: gr.Number
    gpu_memory_utilization: gr.Slider
    
    def to_list(self) -> list:
        return [getattr(self, f.name) for f in fields(self)]

@dataclass
class VllmLoadValues:
    method: str
    vllmcontainer: str
    port: int
    image: str
    max_model_len: int
    tensor_parallel_size: int
    gpu_memory_utilization: int



@dataclass
class PromptComponents:
    vllmcontainer: gr.Radio
    port: gr.Slider
    prompt: gr.Textbox
    top_p: gr.Slider
    temperature: gr.Slider
    max_tokens: gr.Slider
    
    def to_list(self) -> list:
        return [getattr(self, f.name) for f in fields(self)]

@dataclass
class PromptValues:
    vllmcontainer: str
    port: int
    prompt: str
    top_p: int
    temperature: int
    max_tokens: int



def toggle_vllm_load_create(vllm_list):
    
    if "Create New" in vllm_list:
        return (
            gr.Accordion(open=False,visible=False),
            gr.Button(visible=False),
            gr.Accordion(open=True,visible=True),
            gr.Button(visible=True)
        )

    return (
        gr.Accordion(open=True,visible=True),
        gr.Button(visible=True),    
        gr.Accordion(open=False,visible=False),
        gr.Button(visible=False)
    )

# def toggle_vllm_prompt(vllm_list_prompt):
#     global PROMPT
#     PROMPT = 'asdasdasdasdasdasdasd'
#     return gr.Textbox(value="9999")   
    # if "Create New" in vllm_list_prompt:
    #     return (
    #         gr.Accordion(open=False,visible=False),
    #         gr.Button(visible=False),
    #         gr.Accordion(open=True,visible=True),
    #         gr.Button(visible=True)
    #     )

    # return (
    #     gr.Accordion(open=True,visible=True),
    #     gr.Button(visible=True),    
    #     gr.Accordion(open=False,visible=False),
    #     gr.Button(visible=False)
    # )

   
# asdasd
def llm_load(*params):
    
    try:
        global SELECTED_MODEL_ID
        global SELECTED_XOO_ID
        global SELECTED_XOO_OBJ
        print(f' >>> llm_load SELECTED_XOO_ID: {SELECTED_XOO_ID} ')
        print(f' >>> llm_load SELECTED_XOO_OBJ: {SELECTED_XOO_OBJ} ')
        print(f' >>> llm_load SELECTED_MODEL_ID: {SELECTED_MODEL_ID} ')    
        print(f' >>> llm_load got params: {params} ')
        
        
        
        logging.info(f'[llm_load] >> SELECTED_XOO_ID: {SELECTED_XOO_ID} ')
        logging.info(f'[llm_load] >> SELECTED_XOO_OBJ: {SELECTED_XOO_OBJ} ')
        logging.info(f'[llm_load] >> SELECTED_MODEL_ID: {SELECTED_MODEL_ID} ')
        logging.info(f'[llm_load] >> got params: {params} ')        
        
        
        req_params = VllmLoadComponents(*params)

        response = requests.post(BACKEND_URL, json={
            "method":req_params.method,
            "vllmcontainer":req_params.vllmcontainer,
            "image":req_params.image,
            "port":req_params.port,
            "model":SELECTED_MODEL_ID,
            "tensor_parallel_size":req_params.tensor_parallel_size,
            "gpu_memory_utilization":req_params.gpu_memory_utilization,
            "max_model_len":req_params.max_model_len
        }, timeout=REQUEST_TIMEOUT)


        if response.status_code == 200:
            print(f' [llm_load] >> got response == 200 building json ... {response} ')
            logging.exception(f'[llm_load] >> got response == 200 building json ...  {response} ')
            res_json = response.json()        
            print(f' [llm_load] >> GOT RES_JSON: SELECTED_MODEL_ID: {res_json} ')         
            return f'{res_json}'
        else:
            logging.exception(f'[llm_load] Request Error: {response}')
            return f'Request Error: {response}'
    
    except Exception as e:
        logging.exception(f'Exception occured: {e}', exc_info=True)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return f'{e}'
        
    
def llm_create(*params):
    
    try:
        global SELECTED_MODEL_ID
        print(f' >>> llm_create SELECTED_MODEL_ID: {SELECTED_MODEL_ID} ')
        print(f' >>> llm_create got params: {params} ')
        logging.exception(f'[llm_create] >> SELECTED_MODEL_ID: {SELECTED_MODEL_ID} ')
        logging.exception(f'[llm_create] >> got params: {params} ')
                
        req_params = VllmCreateComponents(*params)

        response = requests.post(BACKEND_URL, json={
            "method":req_params.method,
            "container_name":req_params.container_name,
            "image":req_params.image,
            "runtime":req_params.runtime,
            "shm_size":f'{str(req_params.shm_size)}gb',
            "port":req_params.port,
            "model":SELECTED_MODEL_ID,
            "tensor_parallel_size":req_params.tensor_parallel_size,
            "gpu_memory_utilization":req_params.gpu_memory_utilization,
            "max_model_len":req_params.max_model_len
        }, timeout=REQUEST_TIMEOUT)
        print(f'[llm_create] >> 2222 ')
        logging.exception(f'[llm_create] >> 2222 ')

        if response.status_code == 200:
            print(f' [llm_create] >> got response == 200 building json ... {response} ')
            logging.exception(f'[llm_create] >> got response == 200 building json ...  {response} ')
            res_json = response.json()        
            print(f' [llm_create] >> GOT RES_JSON: SELECTED_MODEL_ID: {res_json} ')         
            return f'{res_json}'
        else:
            logging.exception(f'[llm_create] Request Error: {response}')
            return f'Request Error: {response}'
    
    except Exception as e:
        logging.exception(f'Exception occured: {e}', exc_info=True)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return f'{e}'
    
        
def llm_prompt(*params):
    
    try:
        global SELECTED_MODEL_ID
        print(f' >>> llm_prompt SELECTED_MODEL_ID: {SELECTED_MODEL_ID} ')
        print(f' >>> llm_prompt got params: {params} ')
        logging.info(f'[llm_prompt] >> SELECTED_MODEL_ID: {SELECTED_MODEL_ID} ')
        logging.info(f'[llm_prompt] >> got params: {params} ')

        req_params = PromptComponents(*params)

        DEFAULTS_PROMPT = {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "vllmcontainer": "container_vllm_xoo",
            "port": 1370,
            "prompt": "Tell a joke",
            "top_p": 0.95,
            "temperature": 0.8,
            "max_tokens": 150
        }

        response = requests.post(BACKEND_URL, json={
            "method":"generate",
            "model":SELECTED_MODEL_ID,
            "vllmcontainer":getattr(req_params, "vllmcontainer", DEFAULTS_PROMPT["vllmcontainer"]),
            "port":getattr(req_params, "port", DEFAULTS_PROMPT["port"]),
            "prompt": getattr(req_params, "prompt", DEFAULTS_PROMPT["prompt"]),
            "top_p":getattr(req_params, "top_p", DEFAULTS_PROMPT["top_p"]),
            "temperature":getattr(req_params, "temperature", DEFAULTS_PROMPT["temperature"]),
            "max_tokens":getattr(req_params, "max_tokens", DEFAULTS_PROMPT["max_tokens"])
        }, timeout=REQUEST_TIMEOUT)

        if response.status_code == 200:
            print(f' !?!?!?!? [llm_prompt] got response == 200 building json ... {response} ')
            logging.info(f'!?!?!?!? [llm_prompt] got response == 200 building json ...  {response} ')
            res_json = response.json()        
            print(f' !?!?!?!? [llm_prompt] GOT RES_JSON: llm_prompt SELECTED_MODEL_ID: {res_json} ')
            logging.info(f'!?!?!?!? [llm_prompt] GOT RES_JSON: {res_json} ')
            if res_json["result_status"] != 200:
                print(f' !?!?!?!? [llm_prompt] res_json["result_status"] != 200: {res_json} ')
                logging.exception(f'[llm_prompt] Response Error: {res_json["result_data"]}')
                return f'{res_json}'
            return f'{res_json["result_data"]}'
        else:
            logging.exception(f'[llm_prompt] Request Error: {response}')
            return f'Request Error: {response}'
    
    except Exception as e:
        logging.exception(f'Exception occured: {e}', exc_info=True)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return f'{e}'
    



def download_from_hf_hub(selected_model_id):
    try:
        selected_model_id_arr = str(selected_model_id).split('/')
        print(f'selected_model_id_arr {selected_model_id_arr}...')       
        model_path = snapshot_download(
            repo_id=selected_model_id,
            local_dir=f'/models/{selected_model_id_arr[0]}/{selected_model_id_arr[1]}'
        )
        return f'Saved to {model_path}'
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return f'download error: {e}'


download_info_prev_bytes_recv = 0   
download_info_current_model_bytes_recv = 0    
 
def download_info(req_model_size, progress=gr.Progress()):
    global download_info_prev_bytes_recv
    global download_info_current_model_bytes_recv
    download_info_prev_bytes_recv = 0
    download_info_current_model_bytes_recv = 0
    progress(0, desc="Initializing ...")
    progress(0.01, desc="Calculating Download Time ...")
    
    avg_dl_speed_val = 0
    avg_dl_speed = []
    for i in range(0,5):
        net_io = psutil.net_io_counters()
        bytes_recv = net_io.bytes_recv
        download_speed = bytes_recv - download_info_prev_bytes_recv
        download_speed_mbit_s = (download_speed * 8) / (1024 ** 2) 
        
        download_info_prev_bytes_recv = int(bytes_recv)
        download_info_current_model_bytes_recv = download_info_current_model_bytes_recv + download_info_prev_bytes_recv
        avg_dl_speed.append(download_speed)
        avg_dl_speed_val = sum(avg_dl_speed)/len(avg_dl_speed)
        logging.info(f' **************** [download_info] append: {download_speed} append avg_dl_speed: {avg_dl_speed} len(avg_dl_speed): {len(avg_dl_speed)} avg_dl_speed_val: {avg_dl_speed_val}')
        print(f' **************** [download_info] append: {download_speed} append avg_dl_speed: {avg_dl_speed} len(avg_dl_speed): {len(avg_dl_speed)} avg_dl_speed_val: {avg_dl_speed_val}')  
        time.sleep(1)
    
    logging.info(f' **************** [download_info] append: {download_speed} append avg_dl_speed: {avg_dl_speed} len(avg_dl_speed): {len(avg_dl_speed)} avg_dl_speed_val: {avg_dl_speed_val}')
    print(f' **************** [download_info] append: {download_speed} append avg_dl_speed: {avg_dl_speed} len(avg_dl_speed): {len(avg_dl_speed)} avg_dl_speed_val: {avg_dl_speed_val}')  



    calc_mean = lambda data: np.mean([x for x in data if (np.percentile(data, 25) - 1.5 * (np.percentile(data, 75) - np.percentile(data, 25))) <= x <= (np.percentile(data, 75) + 1.5 * (np.percentile(data, 75) - np.percentile(data, 25)))]) if data else 0


    avg_dl_speed_val = calc_mean(avg_dl_speed)
        
    
    logging.info(f' **************** [download_info] avg_dl_speed_val: {avg_dl_speed_val}')
    print(f' **************** [download_info] avg_dl_speed_val: {avg_dl_speed_val}')    

    est_download_time_sec = int(req_model_size)/int(avg_dl_speed_val)
    logging.info(f' **************** [download_info] calculating seconds ... {req_model_size}/{avg_dl_speed_val} -> {est_download_time_sec}')
    print(f' **************** [download_info] calculating seconds ... {req_model_size}/{avg_dl_speed_val} -> {est_download_time_sec}')

    est_download_time_sec = int(est_download_time_sec)
    logging.info(f' **************** [download_info] calculating seconds ... {req_model_size}/{avg_dl_speed_val} -> {est_download_time_sec}')
    print(f' **************** [download_info] calculating seconds ... {req_model_size}/{avg_dl_speed_val} -> {est_download_time_sec}')

    logging.info(f' **************** [download_info] zzz waiting for download_complete_event zzz waiting {est_download_time_sec}')
    print(f' **************** [download_info] zzz waiting for download_complete_event zzz waiting {est_download_time_sec}')
    current_dl_arr = []
    for i in range(0,est_download_time_sec):
        if len(current_dl_arr) > 5:
            current_dl_arr = []
        net_io = psutil.net_io_counters()
        bytes_recv = net_io.bytes_recv
        download_speed = bytes_recv - download_info_prev_bytes_recv
        current_dl_arr.append(download_speed)
        print(f' &&&&&&&&&&&&&& current_dl_arr: {current_dl_arr}')
        if all(value < 10000 for value in current_dl_arr[-4:]):
            print(f' &&&&&&&&&&&&&& DOWNLOAD FINISH EHH??: {current_dl_arr}')
            yield f'Progress: 100%\nFiniiiiiiiish!'
            return
            
        download_speed_mbit_s = (download_speed * 8) / (1024 ** 2)
        
        download_info_prev_bytes_recv = int(bytes_recv)
        download_info_current_model_bytes_recv = download_info_current_model_bytes_recv + download_info_prev_bytes_recv

        progress_percent = (i + 1) / est_download_time_sec
        progress(progress_percent, desc=f"Downloading ... {download_speed_mbit_s:.2f} MBit/s")

        time.sleep(1)
    logging.info(f' **************** [download_info] LOOP DONE!')
    print(f' **************** [download_info] LOOP DONE!')
    yield f'Progress: 100%\nFiniiiiiiiish!'


def parallel_download(selected_model_size, model_dropdown):
    # Create threads for both functions
    thread_info = threading.Thread(target=download_info, args=(selected_model_size,))
    thread_hub = threading.Thread(target=download_from_hf_hub, args=(model_dropdown,))

    # Start both threads
    thread_info.start()
    thread_hub.start()

    # Wait for both threads to finish
    thread_info.join()
    thread_hub.join()

    return "Download finished!"




def change_tab(n):
    return gr.Tabs(selected=n)




def create_app():
    with gr.Blocks() as app:
        image_output2 = gr.Image(value='dragon.png', label="Image", show_label=False)
        video_output = gr.Video(value='napoli.mp4', label="Video", show_label=False)
    return app

# Launch the app
if __name__ == "__main__":
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ START GRADIO ...')
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ STARTT WAITING FOR DOCKER ...')
    if wait_for_backend():
                
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ START DOCKER OK!')

        gradio_app = create_app()

        fastapi_app = FastAPI()
        
        # Add CORS middleware - only once, and before mounting
        fastapi_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],  # You can specify specific origins like ["https://nai9.com"]
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        fastapi_app = gr.mount_gradio_app(fastapi_app, gradio_app, path="/")


        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ START VLLM XOO ...')
        vllm_start_response = requests.post(BACKEND_URL, json={
            "method":"load",
            "vllmcontainer":"container_vllm_xoo",
            "image":"xoo4foo/zzvllm52:latest",
            "port":1370,
            "model":"Qwen/Qwen2.5-1.5B-Instruct",
            "tensor_parallel_size":2,
            "gpu_memory_utilization":0.87,
            "max_model_len":4096
        }, timeout=60)

        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ VLLM START RES: {vllm_start_response} ...')

        # Launch the app
        uvicorn.run(
            fastapi_app, 
            host=os.getenv("FRONTEND_IP", "0.0.0.0"), 
            port=int(os.getenv("FRONTEND_PORT", 7860))
        )
    else:
        print(f'Failed to start application due to backend container not being online.')
