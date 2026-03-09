import gradio as gr
import numpy as np
import torch
from PIL import Image
from diffusers import AutoPipelineForInpainting
import os
import cv2
from ultralytics import YOLO

# --- Load Models and Application State ---
# Check if a CUDA-compatible GPU is available for the inpainting model
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# Load a pre-trained inpainting model from Hugging Face
inpainting_pipeline = AutoPipelineForInpainting.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=dtype,
).to(device)

# Load the YOLOv8 object detection model
yolo_model = YOLO('yolov8n.pt')

# This class will hold the state of the application
class AppState:
    def __init__(self):
        self.last_pil_image = None
        self.last_boxes = None

app_state = AppState()

# --- GUI Utility Functions ---
def get_box_mask(image_pil, x1, y1, x2, y2):
    """Generates a mask from bounding box coordinates."""
    mask = Image.new("L", image_pil.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([x1, y1, x2, y2], fill=255)
    return mask

def get_detected_objects(image):
    """
    Performs detection on an image, annotates it, and populates
    the dropdown menu with detected objects.
    """
    if image is None:
        return None, gr.Dropdown.update(choices=[], visible=False, value=None)
    
    # Ensure the input is a PIL Image
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
    else:
        pil_image = image

    # Perform object detection with YOLO
    results = yolo_model(pil_image)
    boxes = results[0].boxes
    
    # Store the latest data in the state
    app_state.last_pil_image = pil_image
    app_state.last_boxes = boxes

    # Prepare the dropdown choices
    labels = []
    if boxes and boxes.xyxy.shape[0] > 0:
        classes = [yolo_model.names[int(cls)] for cls in boxes.cls]
        labels = [f"{cls} ({idx})" for idx, cls in enumerate(classes)]

    # Manually draw the annotations to ensure they appear correctly
    annotated_image = np.array(pil_image)
    if boxes and boxes.xyxy.shape[0] > 0:
        for idx, box in enumerate(boxes.xyxy):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            label = labels[idx]

            # Draw the rectangle
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw the label text
            cv2.putText(
                annotated_image,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            
    return annotated_image, gr.Dropdown.update(choices=labels, visible=bool(labels))

def inpaint_selected_object(selected_box_label, prompt):
    """
    Removes a selected object using the inpainting model.
    """
    if app_state.last_pil_image is None or app_state.last_boxes is None or selected_box_label is None:
        gr.Error("Please upload an image and select an object first.")
        return None
    
    # Extract the index from the label, e.g., "person (0)" -> 0
    try:
        selected_box_idx = int(selected_box_label.split('(')[-1].replace(')', ''))
    except (IndexError, ValueError):
        gr.Error("Invalid object selection. Please select an object from the list.")
        return None
    
    # Get the bounding box of the selected object
    box_coords = app_state.last_boxes.xyxy[selected_box_idx]
    x1, y1, x2, y2 = int(box_coords[0]), int(box_coords[1]), int(box_coords[2]), int(box_coords[3])

    # Generate a mask from the bounding box
    mask_image = get_box_mask(app_state.last_pil_image, x1, y1, x2, y2)
    
    # Run the inpainting pipeline with the original image and the mask
    inpainted_image = inpainting_pipeline(
        prompt=prompt,
        image=app_state.last_pil_image,
        mask_image=mask_image,
    ).images[0]
    
    return inpainted_image

def remove_all_background(image_input, prompt):
    """
    Creates a large mask around all detected objects to remove the entire background.
    """
    if image_input is None or app_state.last_boxes is None:
        return None
    
    # Ensure the input is a PIL Image
    if isinstance(image_input, np.ndarray):
        pil_image = Image.fromarray(image_input)
    else:
        pil_image = image_input

    image_size = pil_image.size
    
    # Create a full-size black mask
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)

    # Draw a white box for each detected object to preserve it
    for box in app_state.last_boxes.xyxy:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        draw.rectangle([x1, y1, x2, y2], fill=255)
    
    # The mask is now inverted: the objects are white, the background is black.
    # We need to invert it so the background is white (to be inpainted).
    inverted_mask = Image.fromarray(255 - np.array(mask))

    # Run the inpainting pipeline
    inpainted_image = inpainting_pipeline(
        prompt=prompt,
        image=pil_image,
        mask_image=inverted_mask,
    ).images[0]
    
    return inpainted_image

def save_image(output_image_input, filename):
    """Saves the last generated image."""
    if output_image_input is None:
        gr.Error("No image to save.")
        return
    
    if not filename:
        filename = "inpainted_image.png"
    
    # Ensure the input is a PIL Image before saving
    if isinstance(output_image_input, np.ndarray):
        output_image_pil = Image.fromarray(output_image_input)
    else:
        output_image_pil = output_image_input

    output_image_pil.save(filename)
    gr.Info(f"Image saved as {filename}")

# --- GUI Layout ---
with gr.Blocks(title="Cluttered Object De-clutterer") as demo:
    gr.Markdown("# Cluttered Object De-clutterer")
    gr.Markdown("This application uses YOLOv8 for object detection and a pre-trained inpainting model to remove a selected object or the entire background. ")

    with gr.Row():
        # Input components
        with gr.Column(scale=1):
            input_image = gr.Image(label="Upload a Photo or use Webcam", sources=["upload", "webcam"], type="pil", interactive=True)
            
            detect_button = gr.Button("Detect Objects")
            
            detected_objects_dropdown = gr.Dropdown(label="Select an object to remove", visible=False)
            
            with gr.Row():
                inpaint_object_button = gr.Button("Remove Selected Object")
                inpaint_background_button = gr.Button("Remove All Background")
            
            with gr.Row():
                save_filename = gr.Textbox(label="Save as...", placeholder="e.g., my_image.png", value="inpainted_image.png")
                save_button = gr.Button("Save Image")
            
        # Output component
        with gr.Column(scale=1):
            output_image = gr.Image(label="Processed Image", interactive=False, type="pil")

    # --- Event Handlers ---
    # Trigger object detection when the user clicks the detect button
    detect_button.click(
        fn=get_detected_objects,
        inputs=input_image,
        outputs=[output_image, detected_objects_dropdown]
    )

    # Trigger inpainting for a selected object
    inpaint_object_button.click(
        fn=inpaint_selected_object,
        inputs=[detected_objects_dropdown, gr.Textbox(value="a clean background", visible=False)],
        outputs=output_image
    )
    
    # Trigger inpainting for the entire background
    inpaint_background_button.click(
        fn=lambda p: remove_all_background(p, "a clean background"),
        inputs=output_image,
        outputs=output_image
    )

    # Save the output image
    save_button.click(
        fn=save_image,
        inputs=[output_image, save_filename],
        outputs=None
    )

if __name__ == "__main__":
    demo.launch(share=True)
