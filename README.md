## Prototype Development for Image Generation Using the Stable Diffusion Model and Gradio Framework

### AIM:
To design and deploy a prototype application for image generation utilizing the Stable Diffusion model, integrated with the Gradio UI framework for interactive user engagement and evaluation.

### PROBLEM STATEMENT:
To develop a Generative AI-based Text-to-Image application using the Stable Diffusion model and Gradio interface, which generates images based on text prompts entered by the user.

### DESIGN STEPS:

#### Step 1: Model Configuration and Loading
Import the required libraries and configure the Stable Diffusion model. Load the pre-trained model and set up the appropriate scheduler for image generation.

#### Step 2: Image Generation
Create a Python function that accepts a text prompt from the user and generates an image using the Stable Diffusion pipeline.

#### Step 3: Gradio Interface Development
Create a Gradio interface with a text input box, Submit button, and image output section. Launch the application to generate images from user-provided prompts.

### PROGRAM:
```python

import torch
import gradio as gr

from diffusers import (
    StableDiffusionPipeline,
    DPMSolverMultistepScheduler
)

from PIL import Image
from IPython.display import display

print("All libraries imported successfully!")
print("Gradio Version:", gr.__version__)
print("Torch Version:", torch.__version__)

model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

print("Device:", device)

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype
)

pipe = pipe.to(device)

print("Stable Diffusion model loaded successfully!")


pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
)

print("Scheduler configured successfully!")

def generate_image(prompt):

    if not prompt or not prompt.strip():
        raise gr.Error("Please enter an image prompt!")

    try:
        result = pipe(
            prompt,
            num_inference_steps=10,
            guidance_scale=7.5,
            height=512,
            width=512
        )

        return result.images[0]

    except Exception as e:
        raise gr.Error("Image generation error: " + str(e))


print("Image generation function created successfully!")

demo = gr.Interface(
    fn=generate_image,

    inputs=gr.Textbox(
        label="Enter your prompt",
        placeholder="Describe the image you want to generate",
        lines=3
    ),

    outputs=gr.Image(
        type="pil",
        label="Generated Image"
    ),

    title="AI Image Generation Using Generative AI",

    description="Generate AI images using text prompts.",

    examples=[
        "A beautiful pink butterfly in 3D",
        "A dog playing in a green park",
        "A futuristic city at night",
        "A beautiful sunset over mountains",
        "A futuristic robot powered by artificial intelligence"
    ],

    allow_flagging="never"
)

print("Gradio interface created successfully!")


demo.launch(share=False)
```

### OUTPUT:
<img width="1700" height="816" alt="image" src="https://github.com/user-attachments/assets/e37edc08-f241-4675-b2d7-80a66330d1d7" />


### RESULT:
Successfully developed a Generative AI Text-to-Image application using Stable Diffusion and Gradio. The application accepts text prompts and generates corresponding images.
