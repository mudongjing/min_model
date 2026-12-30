import torch
from diffusers import DiffusionPipeline

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

pipe = DiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    use_safetensors=True,
)

pipe = pipe.to(device)

print("训练时间步:", pipe.scheduler.config.num_train_timesteps)
print("预测类型:", pipe.scheduler.config.prediction_type)
print("Beta schedule:", pipe.scheduler.config.beta_schedule)

from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
)

scheduler_classes = {
    "DDIM": DDIMScheduler,
    "Euler": EulerDiscreteScheduler,
    "Euler Ancestral": EulerAncestralDiscreteScheduler,
    "DPM-Solver++": DPMSolverMultistepScheduler,
}

original_config = pipe.scheduler.config

for name, scheduler_class in scheduler_classes.items():
    pipe.scheduler = scheduler_class.from_config(original_config)

    generator = torch.Generator(device=pipe.device).manual_seed(42)

    result = pipe(
        prompt="A small cabin in a snowy forest",
        num_inference_steps=30,
        guidance_scale=7.5,
        generator=generator,
    )

    result.images[0].save(f"{name}.png")
