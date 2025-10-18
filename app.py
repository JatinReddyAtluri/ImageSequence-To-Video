from flask import Flask, request, jsonify, send_from_directory, render_template
import os
import cv2
import numpy as np
import subprocess
from werkzeug.utils import secure_filename
import shutil
import logging
import time

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "default_secret_key")

# Configure logging
logging.basicConfig(level=logging.DEBUG)

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
VIDEO_OUTPUT_FOLDER = 'output_video'
TEMP_FOLDER = 'temp'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIDEO_OUTPUT_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)

def allowed_file(filename):
    """Check if the file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def interpolate_frames(images, factor=2):
    """Generate intermediate frames between consecutive images"""
    interpolated_images = []
    for i in range(len(images) - 1):
        current_image = images[i]
        next_image = images[i + 1]
        interpolated_images.append(current_image)

        for j in range(1, factor):
            alpha = j / factor
            blended_image = cv2.addWeighted(current_image, 1 - alpha, next_image, alpha, 0)
            interpolated_images.append(blended_image)

    interpolated_images.append(images[-1])
    return interpolated_images

def create_video_from_images(image_folder, frame_rate=30, interpolation_factor=2):
    """Create a video from a sequence of images with interpolation"""
    logging.debug(f"Creating video from images in {image_folder}")
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    images = sorted([img for img in os.listdir(image_folder) if img.lower().endswith(image_extensions)])

    if not images:
        raise ValueError("No image files found.")
    
    logging.debug(f"Found {len(images)} images to process.")

    frame = cv2.imread(os.path.join(image_folder, images[0]))
    if frame is None:
        raise ValueError("Could not read the first image.")
    
    height, width, _ = frame.shape

    image_list = []
    for img_name in images:
        img_path = os.path.join(image_folder, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (width, height))
            image_list.append(img)

    if len(image_list) < 2:
        raise ValueError("Need at least 2 readable images.")
    
    interpolated_images = interpolate_frames(image_list, interpolation_factor)

    temp_avi_path = os.path.join(TEMP_FOLDER, f'temp_output_{int(time.time())}.avi')
    writer = cv2.VideoWriter(temp_avi_path, cv2.VideoWriter_fourcc(*'XVID'), frame_rate, (width, height))
    for img in interpolated_images:
        writer.write(img)
    writer.release()

    logging.debug(f"Video created temporarily at {temp_avi_path}")
    return temp_avi_path

def process_video_with_ffmpeg(input_video_path, output_video_path):
    """Process the video using ffmpeg to create a high-quality MP4"""
    try:
        command = [
            'ffmpeg', '-i', input_video_path,
            '-vcodec', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-y',  # Overwrite output file if it exists
            output_video_path
        ]
        subprocess.run(command, check=True, capture_output=True)
        logging.debug(f"Final video saved: {output_video_path}")
        return True
    except subprocess.CalledProcessError as e:
        logging.error(f"FFmpeg error: {e.stderr.decode()}")
        return False
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        return False

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    """Handle the image upload and video creation process"""
    if 'images' not in request.files:
        logging.error('No images part in the request.')
        return jsonify({'error': 'No file part'}), 400

    files = request.files.getlist('images')
    if not files or all(file.filename == '' for file in files):
        logging.error("No valid files selected")
        return jsonify({'error': 'No files selected'}), 400

    # Get parameters from form
    try:
        frame_rate = int(request.form.get('frame_rate', 30))
        interpolation_factor = int(request.form.get('interpolation_factor', 2))
        
        if frame_rate < 10 or frame_rate > 60:
            return jsonify({'error': 'Frame rate should be between 10 and 60'}), 400
        if interpolation_factor < 1 or interpolation_factor > 10:
            return jsonify({'error': 'Interpolation factor should be between 1 and 10'}), 400
    except ValueError:
        logging.error('Invalid frame rate or interpolation factor.')
        return jsonify({'error': 'Invalid parameters'}), 400

    # Clear the upload folder
    upload_timestamp = int(time.time())
    current_upload_folder = f"{UPLOAD_FOLDER}_{upload_timestamp}"
    os.makedirs(current_upload_folder, exist_ok=True)

    # Save all files
    saved_files = []
    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(current_upload_folder, filename)
            file.save(file_path)
            saved_files.append(file_path)

    if len(saved_files) < 2:
        shutil.rmtree(current_upload_folder, ignore_errors=True)
        logging.error("Not enough images to process video")
        return jsonify({'error': 'Please upload at least 2 valid image files'}), 400

    try:
        # Create video
        temp_video_path = create_video_from_images(
            current_upload_folder, 
            frame_rate=frame_rate, 
            interpolation_factor=interpolation_factor
        )
        
        # Generate unique output filename
        output_filename = f'video_{upload_timestamp}.mp4'
        final_video_path = os.path.join(VIDEO_OUTPUT_FOLDER, output_filename)
        
        # Process to MP4
        if process_video_with_ffmpeg(temp_video_path, final_video_path):
            # Clean up temp files
            shutil.rmtree(current_upload_folder, ignore_errors=True)
            os.remove(temp_video_path) if os.path.exists(temp_video_path) else None
            
            return jsonify({
                'message': 'Video created successfully',
                'video_url': f'/download/{output_filename}',
                'filename': output_filename
            })
        else:
            return jsonify({'error': 'Failed to process video with FFmpeg'}), 500
            
    except Exception as e:
        logging.error(f"Error creating video: {str(e)}")
        # Clean up on error
        shutil.rmtree(current_upload_folder, ignore_errors=True)
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download(filename):
    """Serve the generated video file for download"""
    return send_from_directory(
        VIDEO_OUTPUT_FOLDER, 
        filename, 
        as_attachment=True,
        download_name=filename
    )

@app.route('/preview/<filename>')
def preview(filename):
    """Serve a video for preview in browser"""
    return send_from_directory(VIDEO_OUTPUT_FOLDER, filename)

# Clean old files periodically (would implement with a scheduled task in production)
def cleanup_old_files():
    """Remove files older than 1 hour"""
    current_time = time.time()
    
    # Clean upload folders
    for item in os.listdir('.'):
        if item.startswith('uploads_') and os.path.isdir(item):
            folder_timestamp = int(item.split('_')[1]) if len(item.split('_')) > 1 else 0
            if current_time - folder_timestamp > 3600:  # 1 hour
                shutil.rmtree(item, ignore_errors=True)
    
    # Clean old videos
    for item in os.listdir(VIDEO_OUTPUT_FOLDER):
        file_path = os.path.join(VIDEO_OUTPUT_FOLDER, item)
        if os.path.isfile(file_path) and current_time - os.path.getmtime(file_path) > 3600:
            os.remove(file_path)
    
    # Clean temp folder
    for item in os.listdir(TEMP_FOLDER):
        file_path = os.path.join(TEMP_FOLDER, item)
        if os.path.isfile(file_path):
            os.remove(file_path)

# Schedule cleanup task periodically (for development, you could test by calling cleanup_old_files())
if __name__ == '__main__':
    app.run(debug=True)
