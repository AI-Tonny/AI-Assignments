import torch
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, StableDiffusionXLPipeline
from PIL import Image
import os
import time
import traceback
import json
from tqdm import tqdm
from datetime import datetime
import base64
from io import BytesIO

MODELS_CONFIG = {
    "sd_v1.5": {
        "model_id": "runwayml/stable-diffusion-v1-5",
        "cache_dir": "./models/stable-diffusion-v1.5",
        "default_size": (512, 512),
        "variant": "fp16",
    },
    "sd_v2.1": {
        "model_id": "stabilityai/stable-diffusion-2-1",
        "cache_dir": "./models/stable-diffusion-v2.1",
        "default_size": (768, 768),
        "variant": "fp16",
    },
    "sdxl": {
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "cache_dir": "./models/stable-diffusion-xl",
        "default_size": (1024, 1024),
        "variant": "fp16",
    },
}

DEFAULT_CONFIG = {
    "default_steps": 25,
    "default_guidance": 7.5,
    "default_width": 512,
    "default_height": 512,
    "output_format": "png",
    "favorite_models": ["sd_v1.5"]
}

CONFIG_PATH = "config.json"
PROMPTS_PATH = "prompts.json"


def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return DEFAULT_CONFIG.copy()


def save_config(config):
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=4)
    print(f"Config saved to {CONFIG_PATH}")


def load_model(model_key="sd_v1.5"):
    if model_key not in MODELS_CONFIG:
        raise ValueError(f"Unknown model key: {model_key}")

    config = MODELS_CONFIG[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local = os.path.exists(config["cache_dir"])

    if "xl" in model_key.lower():
        pipeline_class = StableDiffusionXLPipeline
    else:
        pipeline_class = StableDiffusionPipeline

    pipe = pipeline_class.from_pretrained(
        config["model_id"],
        cache_dir=config["cache_dir"] if local else None,
        use_safetensors=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None,
        local_files_only=local,
        low_cpu_mem_usage=True,
        variant=config.get("variant", "fp16"),
    ).to(device)

    if device == "cuda":
        pipe.enable_attention_slicing()

    return pipe


def generate_image(pipe, prompt, output_path=None, steps=None, guidance_scale=None, seed=None):
    cfg = load_config()
    steps = steps or cfg["default_steps"]
    guidance_scale = guidance_scale or cfg["default_guidance"]

    if output_path is None:
        fmt = cfg.get("output_format", "png")
        output_path = f"generated_image_{int(time.time())}.{fmt}"

    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    print(f"Generating image for prompt: '{prompt}'...")
    try:
        image = pipe(
            prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        image.save(output_path)
        print(f"Image saved to {output_path}")
        return image
    except Exception as e:
        print("Error generating image:", e)
        traceback.print_exc()
        return None


def generate_batch(model_key, prompt, num_images=3, steps=None, guidance_scale=None, output_dir=None):
    cfg = load_config()
    steps = steps or cfg["default_steps"]
    guidance_scale = guidance_scale or cfg["default_guidance"]
    fmt = cfg.get("output_format", "png")

    if output_dir is None:
        output_dir = f"batch_{int(time.time())}"
    os.makedirs(output_dir, exist_ok=True)

    pipe = load_model(model_key)
    images = []

    for i in tqdm(range(num_images), desc="Generating images"):
        seed = int(time.time() * 1000) + i
        generator = torch.Generator().manual_seed(seed)
        output_path = os.path.join(output_dir, f"image_{i+1}_seed{seed}.{fmt}")

        try:
            image = pipe(
                prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]
            image.save(output_path)
            images.append(output_path)
            print(f"Saved: {output_path}")
        except Exception as e:
            print(f"Error on image {i+1}:", e)
            traceback.print_exc()

    print(f"Batch complete. {len(images)} images saved to '{output_dir}'")
    return images


def generate_img2img(model_key, init_image_path, prompt, strength=0.7, steps=None, guidance_scale=None, output_path=None):
    cfg = load_config()
    steps = steps or cfg["default_steps"]
    guidance_scale = guidance_scale or cfg["default_guidance"]
    fmt = cfg.get("output_format", "png")

    if output_path is None:
        output_path = f"img2img_{int(time.time())}.{fmt}"

    model_cfg = MODELS_CONFIG[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local = os.path.exists(model_cfg["cache_dir"])

    print(f"Loading img2img pipeline for '{model_key}'...")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_cfg["model_id"],
        cache_dir=model_cfg["cache_dir"] if local else None,
        use_safetensors=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None,
        local_files_only=local,
        low_cpu_mem_usage=True,
        variant=model_cfg.get("variant", "fp16"),
    ).to(device)

    if device == "cuda":
        pipe.enable_attention_slicing()

    init_image = Image.open(init_image_path).convert("RGB")
    target_size = model_cfg["default_size"]
    init_image = init_image.resize(target_size)

    print(f"Generating img2img for prompt: '{prompt}'...")
    try:
        result = pipe(
            prompt=prompt,
            image=init_image,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
        ).images[0]
        result.save(output_path)
        print(f"Img2img result saved to {output_path}")
        return result
    except Exception as e:
        print("Error in img2img generation:", e)
        traceback.print_exc()
        return None


def compare_models(prompt, steps=None, guidance_scale=None, seed=42, output_dir=None):
    cfg = load_config()
    steps = steps or cfg["default_steps"]
    guidance_scale = guidance_scale or cfg["default_guidance"]
    fmt = cfg.get("output_format", "png")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if output_dir is None:
        output_dir = os.path.join("comparisons", timestamp)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    results = []

    for model_key in MODELS_CONFIG:
        print(f"\nGenerating with model: {model_key}")
        try:
            pipe = load_model(model_key)
            generator = torch.Generator().manual_seed(seed)
            start = time.time()
            image = pipe(
                prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]
            elapsed = round(time.time() - start, 2)

            img_filename = f"{model_key}_img.{fmt}"
            img_path = os.path.join(images_dir, img_filename)
            image.save(img_path)

            results.append({
                "model_key": model_key,
                "model_id": MODELS_CONFIG[model_key]["model_id"],
                "img_path": img_path,
                "img_filename": img_filename,
                "elapsed": elapsed,
            })
        except Exception as e:
            print(f"Error with model {model_key}:", e)
            traceback.print_exc()

    rows = ""
    for r in results:
        with open(r["img_path"], "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        rows += f"""
        <tr>
            <td><strong>{r["model_key"]}</strong><br><small>{r["model_id"]}</small></td>
            <td><img src="data:image/png;base64,{b64}" style="max-width:300px;border-radius:8px;"></td>
            <td>{r["elapsed"]}s</td>
            <td>{steps}</td>
            <td>{guidance_scale}</td>
            <td>{seed}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
            <html>
            <head>
                <meta charset="utf-8">
                <title>Model Comparison - {timestamp}</title>
                <style>
                    body {{ font-family: sans-serif; padding: 20px; background: #f4f4f4; }}
                    h1 {{ color: #333; }}
                    table {{ border-collapse: collapse; width: 100%; background: white; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
                    th {{ background: #4a90e2; color: white; padding: 12px 16px; text-align: left; }}
                    td {{ padding: 12px 16px; border-bottom: 1px solid #eee; vertical-align: middle; }}
                    tr:last-child td {{ border-bottom: none; }}
                    .prompt-box {{ background: white; padding: 12px 20px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
                </style>
            </head>
            <body>
                <h1>Model Comparison Report</h1>
                <div class="prompt-box"><strong>Prompt:</strong> {prompt}</div>
                <table>
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Generated Image</th>
                            <th>Time (s)</th>
                            <th>Steps</th>
                            <th>Guidance</th>
                            <th>Seed</th>
                        </tr>
                    </thead>
                    <tbody>{rows}</tbody>
                </table>
            </body>
            </html>"""

    html_path = os.path.join(output_dir, f"comparison_{timestamp}.html")
    with open(html_path, "w") as f:
        f.write(html)
    print(f"\nComparison report saved to {html_path}")
    return html_path


def load_prompt_templates():
    if os.path.exists(PROMPTS_PATH):
        with open(PROMPTS_PATH, "r") as f:
            return json.load(f)
    default_templates = {
        "templates": {
            "portrait": "professional portrait of {subject}, {style} style, high quality, detailed",
            "landscape": "beautiful {location} landscape, {time_of_day}, {weather}, 8k quality"
        }
    }
    with open(PROMPTS_PATH, "w") as f:
        json.dump(default_templates, f, indent=4)
    return default_templates


def generate_from_template(model_key, template_name, variables, steps=None, guidance_scale=None, output_path=None):
    data = load_prompt_templates()
    templates = data.get("templates", {})

    if template_name not in templates:
        raise ValueError(f"Template '{template_name}' not found. Available: {list(templates.keys())}")

    template = templates[template_name]
    try:
        prompt = template.format(**variables)
    except KeyError as e:
        raise ValueError(f"Missing variable {e} for template '{template_name}'")

    print(f"Using prompt: {prompt}")
    pipe = load_model(model_key)
    return generate_image(pipe, prompt, output_path=output_path, steps=steps, guidance_scale=guidance_scale)


def main():
    config = load_config()

    print("=== Image Generator ===")
    print("Available models:", list(MODELS_CONFIG.keys()))
    model_key = input("Enter model key (default: sd_v1.5): ").strip() or "sd_v1.5"
    prompt = input("Enter prompt: ").strip()

    pipe = load_model(model_key)
    generate_image(pipe, prompt)


if __name__ == "__main__":
    main()