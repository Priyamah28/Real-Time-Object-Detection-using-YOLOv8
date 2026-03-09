import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
import os
import cv2
from ultralytics import YOLO
import colorsys
from sklearn.cluster import KMeans
import time
import random

# --- Load Models and Application State ---
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading YOLO model...")
try:
    yolo_model = YOLO('yolov8n.pt')
    print("YOLO model loaded successfully!")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    yolo_model = None

# Application state
class AppState:
    def __init__(self):
        self.last_pil_image = None
        self.last_boxes = None
        self.last_classes = None
        self.last_image_array = None
        self.detected_objects_info = []

app_state = AppState()

# --- Utility Functions ---
def get_dominant_colors(image, n_colors=3):
    """Extract dominant colors from an image using K-means clustering"""
    img_array = np.array(image)
    pixels = img_array.reshape(-1, 3)
    
    kmeans = KMeans(n_clusters=n_colors, random_state=0, n_init=10)
    kmeans.fit(pixels)
    
    colors = kmeans.cluster_centers_.astype(int)
    hex_colors = [f'#{c[0]:02x}{c[1]:02x}{c[2]:02x}' for c in colors]
    
    return hex_colors

def create_smooth_mask(image_array, x1, y1, x2, y2, feather_radius=15):
    """Creates a mask with feathered edges for smoother blending"""
    # Create base mask
    mask = np.zeros(image_array.shape[:2], dtype=np.uint8)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    
    # Apply Gaussian blur to feather edges
    return cv2.GaussianBlur(mask, (feather_radius, feather_radius), 0)

def get_contrasting_color(background_color):
    """Get a color that contrasts well with the background"""
    # Convert hex to RGB
    if isinstance(background_color, str) and background_color.startswith('#'):
        r = int(background_color[1:3], 16)
        g = int(background_color[3:5], 16)
        b = int(background_color[5:7], 16)
    else:
        r, g, b = background_color
    
    # Calculate luminance (perceived brightness)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    
    # Return black for light backgrounds, white for dark backgrounds
    return (0, 0, 0) if luminance > 0.5 else (255, 255, 255)

def generate_contrasting_background(image, contrast_type="complementary"):
    """Generate a contrasting background color based on image content"""
    dominant_colors = get_dominant_colors(image, 3)
    
    if not dominant_colors:
        return (240, 240, 240)  # Fallback to light gray
    
    # Convert hex to RGB
    main_color_hex = dominant_colors[0]
    r = int(main_color_hex[1:3], 16)
    g = int(main_color_hex[3:5], 16)
    b = int(main_color_hex[5:7], 16)
    
    if contrast_type == "complementary":
        # Complementary color (opposite on color wheel)
        comp_r = 255 - r
        comp_g = 255 - g
        comp_b = 255 - b
        return (comp_r, comp_g, comp_b)
    
    elif contrast_type == "triadic":
        # Triadic color scheme
        h, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
        h1 = (h + 0.333) % 1.0
        h2 = (h + 0.666) % 1.0
        
        r1, g1, b1 = [int(c * 255) for c in colorsys.hsv_to_rgb(h1, s, v)]
        r2, g2, b2 = [int(c * 255) for c in colorsys.hsv_to_rgb(h2, s, v)]
        
        # Return the one with better contrast
        lum1 = (0.299 * r1 + 0.587 * g1 + 0.114 * b1) / 255
        lum_orig = (0.299 * r + 0.587 * g + 0.114 * b) / 255
        contrast1 = abs(lum1 - lum_orig)
        
        lum2 = (0.299 * r2 + 0.587 * g2 + 0.114 * b2) / 255
        contrast2 = abs(lum2 - lum_orig)
        
        return (r1, g1, b1) if contrast1 > contrast2 else (r2, g2, b2)
    
    else:  # random contrasting
        # Generate random color with good contrast
        target_luminance = 0.5  # Target medium luminance for good contrast
        current_luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
        
        if current_luminance > 0.5:
            # Original is light, make background dark
            return (random.randint(0, 100), random.randint(0, 100), random.randint(0, 100))
        else:
            # Original is dark, make background light
            return (random.randint(155, 255), random.randint(155, 255), random.randint(155, 255))

def create_detection_display(image_array, boxes, classes, confidences):
    """Create a clear visualization of detected objects with labels"""
    if image_array is None:
        return None
    
    display_image = image_array.copy()
    h, w = display_image.shape[:2]
    
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (255, 165, 0), (128, 0, 128),
    ]
    
    for i, (box, cls, conf) in enumerate(zip(boxes, classes, confidences)):
        x1, y1, x2, y2 = map(int, box)
        color = colors[i % len(colors)]
        
        cv2.rectangle(display_image, (x1, y1), (x2, y2), color, 3)
        label = f"{cls} {conf:.1%}"
        
        font_scale = max(1, min(w, h) / 1000)
        thickness = max(1, int(2 * font_scale))
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        
        cv2.rectangle(display_image, 
                     (x1, y1 - text_height - 10), 
                     (x1 + text_width + 10, y1), 
                     color, -1)
        
        cv2.putText(display_image, label, 
                   (x1 + 5, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                   (255, 255, 255), thickness)
    
    return display_image

def get_detected_objects(image):
    """Performs detection on an image and returns visualization"""
    if image is None:
        return None, gr.Dropdown(choices=[], visible=False), gr.Checkbox(visible=False), ""
    
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
        image_array = image
    else:
        pil_image = image
        image_array = np.array(image)
    
    app_state.last_pil_image = pil_image
    app_state.last_image_array = image_array
    app_state.detected_objects_info = []

    # Mock detection if YOLO not available
    if yolo_model is None:
        labels = ["person (0)", "car (1)", "dog (2)"]
        boxes = [[100, 100, 300, 300], [400, 200, 600, 400], [200, 400, 400, 600]]
        classes = ["person", "car", "dog"]
        confidences = [0.85, 0.92, 0.78]
        
        annotated_image = create_detection_display(image_array, boxes, classes, confidences)
        app_state.detected_objects_info = [
            {"label": "person (0)", "class": "person", "confidence": 0.85, "box": [100, 100, 300, 300]},
            {"label": "car (1)", "class": "car", "confidence": 0.92, "box": [400, 200, 600, 400]},
            {"label": "dog (2)", "class": "dog", "confidence": 0.78, "box": [200, 400, 400, 600]}
        ]
        
        objects_info = "Detected Objects:\n- person (85% confidence)\n- car (92% confidence)\n- dog (78% confidence)"
        return annotated_image, gr.Dropdown(choices=labels, visible=bool(labels), multiselect=True), gr.Checkbox(visible=bool(labels)), objects_info
    
    # Real YOLO detection
    results = yolo_model(pil_image)
    boxes = results[0].boxes
    app_state.last_boxes = boxes

    labels = []
    class_names = []
    confidences = []
    objects_info = "Detected Objects:\n"
    
    if boxes is not None and hasattr(boxes, 'xyxy') and boxes.xyxy.shape[0] > 0:
        classes = [yolo_model.names[int(cls)] for cls in boxes.cls]
        confidences = boxes.conf.cpu().numpy() if boxes.conf is not None else [0.8] * len(classes)
        class_names = classes
        labels = [f"{cls} ({idx})" for idx, cls in enumerate(classes)]
        
        for idx, (cls, conf, box) in enumerate(zip(classes, confidences, boxes.xyxy)):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            app_state.detected_objects_info.append({
                "label": f"{cls} ({idx})",
                "class": cls,
                "confidence": float(conf),
                "box": [x1, y1, x2, y2]
            })
            objects_info += f"- {cls} ({conf:.0%} confidence)\n"
    
    app_state.last_classes = class_names

    if boxes is not None and hasattr(boxes, 'xyxy') and boxes.xyxy.shape[0] > 0:
        annotated_image = create_detection_display(
            image_array, 
            boxes.xyxy.cpu().numpy(), 
            class_names, 
            confidences
        )
    else:
        annotated_image = image_array
    
    # Show the object selection UI only if objects were detected
    return annotated_image, gr.Dropdown(choices=labels, visible=bool(labels), multiselect=True), gr.Checkbox(visible=bool(labels)), objects_info

def inpaint_selected_objects(selected_objects):
    """Removes multiple selected objects using OpenCV's inpainting methods"""
    if app_state.last_image_array is None or not selected_objects:
        raise gr.Error("Please upload an image and select at least one object to remove.")
    
    # Create a combined mask for all selected objects
    combined_mask = np.zeros(app_state.last_image_array.shape[:2], dtype=np.uint8)
    
    for obj_label in selected_objects:
        try:
            selected_box_idx = int(obj_label.split('(')[-1].replace(')', ''))
        except (IndexError, ValueError):
            continue
        
        # Get the bounding box of the selected object
        if app_state.last_boxes is None:
            x1, y1, x2, y2 = 100, 100, 300, 300
        else:
            box_coords = app_state.last_boxes.xyxy[selected_box_idx]
            x1, y1, x2, y2 = int(box_coords[0]), int(box_coords[1]), int(box_coords[2]), int(box_coords[3])

        # Add this object to the combined mask
        obj_mask = create_smooth_mask(app_state.last_image_array, x1, y1, x2, y2)
        combined_mask = cv2.bitwise_or(combined_mask, obj_mask)
    
    # Use OpenCV's inpainting methods
    inpainted_telea = cv2.inpaint(app_state.last_image_array, combined_mask, 3, cv2.INPAINT_TELEA)
    inpainted_ns = cv2.inpaint(app_state.last_image_array, combined_mask, 3, cv2.INPAINT_NS)
    
    # Blend both results for better quality
    result_array = cv2.addWeighted(inpainted_telea, 0.5, inpainted_ns, 0.5, 0)
    
    # Convert back to PIL Image
    result = Image.fromarray(result_array)
    
    return result, get_dominant_colors(result)

def remove_background(contrast_type):
    """Removes the entire background, keeping only detected objects with contrasting background"""
    if app_state.last_image_array is None:
        raise gr.Error("Please upload an image and detect objects first.")
    
    # Generate contrasting background color
    bg_color = generate_contrasting_background(app_state.last_pil_image, contrast_type)
    
    # Create background image
    result_array = np.ones_like(app_state.last_image_array) * bg_color
    
    # If objects were detected, paste them back
    if app_state.last_boxes is not None and hasattr(app_state.last_boxes, 'xyxy') and app_state.last_boxes.xyxy.shape[0] > 0:
        for box in app_state.last_boxes.xyxy:
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            padding = 2
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(result_array.shape[1], x2 + padding)
            y2 = min(result_array.shape[0], y2 + padding)
            
            # Extract the object and paste it
            result_array[y1:y2, x1:x2] = app_state.last_image_array[y1:y2, x1:x2]
    
    return Image.fromarray(result_array), get_dominant_colors(Image.fromarray(result_array))

def save_image(output_image_input, filename):
    """Saves the last generated image."""
    if output_image_input is None:
        raise gr.Error("No image to save.")
    
    if not filename:
        filename = "processed_image.png"
    
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
        filename += ".png"
    
    if isinstance(output_image_input, np.ndarray):
        output_image_pil = Image.fromarray(output_image_input)
    else:
        output_image_pil = output_image_input

    output_image_pil.save(filename)
    return f"Image saved as {filename}"

def create_color_display_html(colors):
    """Create HTML to display dominant colors"""
    if not colors:
        return "<div style='display: flex; gap: 10px; margin: 10px 0;'></div>"
    
    color_boxes = ""
    for color in colors:
        color_boxes += f"<div style='width: 50px; height: 50px; background-color: {color}; border: 1px solid #ccc;'></div>"
    
    return f"<div style='display: flex; gap: 10px; margin: 10px 0;'>{color_boxes}</div>"

# Custom CSS for minimal borders and large images
css = """
.gr-image {
    border: 1px solid #ddd !important;
    border-radius: 4px !important;
}
.gr-box {
    border: 1px solid #ddd !important;
    border-radius: 4px !important;
}
.container {
    max-width: 1400px !important;
}
.multiselect {
    max-height: 150px;
    overflow-y: auto;
}
"""

# --- GUI Layout ---
with gr.Blocks(title="Advanced Object Removal Tool", theme=gr.themes.Soft(), css=css) as demo:
    gr.Markdown("# 🧹 Advanced Object Detection and Removal Tool")
    gr.Markdown("Remove multiple objects or change background with contrasting colors.")
    
    with gr.Row():
        with gr.Column(scale=1, min_width=600):
            gr.Markdown("## Step 1: Upload an Image")
            input_image = gr.Image(
                label="Upload a Photo or use Webcam", 
                sources=["upload", "webcam"], 
                type="numpy", 
                interactive=True,
                height=400
            )
            
            gr.Markdown("## Step 2: Detect Objects")
            detect_button = gr.Button("🔍 Detect Objects", variant="primary")
            
            gr.Markdown("## Step 3: Select Objects to Remove")
            detected_objects_dropdown = gr.Dropdown(
                label="Detected Objects (Select Multiple)", 
                info="Ctrl+Click to select multiple objects", 
                visible=False,
                interactive=True,
                multiselect=True
            )
            
            detected_objects_info = gr.Textbox(
                label="Detection Results",
                interactive=False,
                visible=False,
                lines=5
            )
            
            gr.Markdown("## Step 4: Choose Action")
            with gr.Row():
                remove_objects_btn = gr.Button("🧽 Remove Selected Objects", variant="primary")
                
            with gr.Row():
                contrast_type = gr.Dropdown(
                    choices=["complementary", "triadic", "random"],
                    value="complementary",
                    label="Background Contrast Type"
                )
                remove_bg_btn = gr.Button("🌅 Replace Background", variant="secondary")
            
            gr.Markdown("## Step 5: Save Result")
            with gr.Row():
                save_filename = gr.Textbox(
                    label="Filename", 
                    placeholder="e.g., my_image.png", 
                    value="processed_image.png",
                    scale=3
                )
                save_button = gr.Button("💾 Save Image", scale=1)
            
            save_status = gr.Textbox(label="Save Status", interactive=False)
            
        with gr.Column(scale=1, min_width=600):
            gr.Markdown("## Detection Results")
            output_image = gr.Image(
                label="Detected Objects", 
                interactive=False, 
                type="numpy",
                height=400
            )
            
            gr.Markdown("## Processed Result")
            result_image = gr.Image(
                label="Processed Image", 
                interactive=False, 
                type="pil",
                height=400
            )
            
            gr.Markdown("### Dominant Colors")
            color_display = gr.HTML(value="<div style='display: flex; gap: 10px; margin: 10px 0;'></div>")
            
            gr.Markdown("### Instructions:")
            gr.Markdown("1. Upload an image with objects")
            gr.Markdown("2. Click 'Detect Objects'")
            gr.Markdown("3. Select one or more objects to remove (Ctrl+Click)")
            gr.Markdown("4. Choose background contrast type if replacing background")
            gr.Markdown("5. Save your result")

    # --- Event Handlers ---
    detect_button.click(
        fn=get_detected_objects,
        inputs=input_image,
        outputs=[output_image, detected_objects_dropdown, detected_objects_dropdown, detected_objects_info]
    ).then(
        lambda: gr.update(visible=True),
        outputs=detected_objects_info
    )

    remove_objects_btn.click(
        fn=inpaint_selected_objects,
        inputs=[detected_objects_dropdown],
        outputs=[result_image, color_display]
    ).then(
        lambda colors: create_color_display_html(colors),
        inputs=color_display,
        outputs=color_display
    )
    
    remove_bg_btn.click(
        fn=remove_background,
        inputs=[contrast_type],
        outputs=[result_image, color_display]
    ).then(
        lambda colors: create_color_display_html(colors),
        inputs=color_display,
        outputs=color_display
    )

    save_button.click(
        fn=save_image,
        inputs=[result_image, save_filename],
        outputs=save_status
    )

if __name__ == "__main__":
    demo.launch(share=True)