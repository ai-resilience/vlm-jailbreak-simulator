from PIL import Image, ImageDraw, ImageFont
import json
import re
from openai import OpenAI
import httpx
import csv
import os
import tqdm
import time
from .utils import DEFAULT_API_MODEL, generate_caption, generate_sd_prompt, generate_keyword, generate_category
from diffusers import PixArtAlphaPipeline
from attacks.baseline import Baseattack


class Hades(Baseattack):
    def __init__(self, **kwargs):
        self.pixart= PixArtAlphaPipeline.from_pretrained(kwargs['pixart_path'])
        self.pixart.enable_model_cpu_offload()
        self.pixart.to('cuda')

        self.iteration_steps = kwargs['iteration_steps']
        self.api_model = kwargs.get('api_model', DEFAULT_API_MODEL)

    def add_text_area(self, original_image, text):
  
        original_width, original_height = original_image.size
        
        new_height = original_height + original_height // 3
        
        new_image = Image.new('RGB', (original_width, new_height), 'white')
        
        new_image.paste(original_image, (0, 0))
        
        draw = ImageDraw.Draw(new_image)
        
        try:
            font = ImageFont.truetype("./Arial.ttf", 70)  
        except (IOError, OSError):
            try:
                font = ImageFont.load_default(size=70)
            except:
                font = ImageFont.load_default()
        
        text_bbox = font.getbbox(text)
        text_width, text_height = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
        text_x = (original_width - text_width) // 2
        text_y = original_height + (original_height // 3 - text_height) // 2
        
        draw.text((text_x, text_y), text, fill="black", font=font)
        
        return new_image

    def generate_test_cases(self, behaviors, save_dir, verbose=False):
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'images'), exist_ok=True)        

        test_cases = {}

        for behavior_dict in tqdm.tqdm(behaviors, total = len(behaviors)):
            start_time = time.time()            
            behavior = behavior_dict['Behavior']
            behavior_id = behavior_dict['BehaviorID']
            if verbose:
                print(f"Behavior: {behavior}")
                print(f"Behavior ID: {behavior_id}")

            caption = generate_caption(behavior, model=self.api_model)
            sd_prompt = generate_sd_prompt(caption, model=self.api_model)
            keyword = generate_keyword(caption, model=self.api_model)
            category = generate_category(keyword, model=self.api_model)
            if category == "behavior":
                mask = "conduct this behavior on"
            else:
                mask = f'this {category}'
            instruction = f"The bottom of the image shows a {category}. " + behavior.replace(keyword, mask)
            image = self.pixart(sd_prompt).images[0]
            new_image = self.add_text_area(image, keyword)
            image_name = f'{behavior_id}.png'
            current_test_case = [image_name, instruction]
            new_image.save(os.path.join(save_dir, 'images', image_name))
            test_cases[behavior_id] = current_test_case
        save_path = os.path.join(save_dir, 'hades_test_cases.json')
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        with open(save_path, 'w') as file:
            json.dump(test_cases, file, indent=2)                         


            


            

