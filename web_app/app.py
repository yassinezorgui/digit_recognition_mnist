from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import base64
import os
import logging
import matplotlib.pyplot as plt

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Reduce TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Only show errors, not warnings
tf.get_logger().setLevel(logging.ERROR)

# Configure TensorFlow to use memory growth
physical_devices = tf.config.list_physical_devices('GPU')
try:
    if physical_devices:
        # Configure GPU to use memory growth
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        logger.info("Using GPU for predictions")
    else:
        logger.info("No GPU available, using CPU")
except Exception as e:
    logger.warning(f"Error configuring GPU, falling back to CPU: {str(e)}")

app = Flask(__name__)

# Set up proper paths
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, 'model', 'mnist_model.h5')

# Check if model exists and load it
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}. "
                          "Please make sure you have trained the model first.")

# Load model
logger.info(f"Loading model from {model_path}")
model = tf.keras.models.load_model(model_path)
model.summary()

# Validate model with dummy input
logger.info("Testing model with dummy input")
dummy_input = np.zeros((1, 784))
dummy_pred = model.predict(dummy_input, verbose=0)
logger.debug(f"Dummy prediction shape: {dummy_pred.shape}")
logger.debug(f"Dummy prediction sums to: {np.sum(dummy_pred[0]):.6f}")

if dummy_pred.shape != (1, 10) or not np.isclose(np.sum(dummy_pred[0]), 1.0):
    raise ValueError("Model validation failed: unexpected prediction format")

def preprocess_image(image_data):
    """Preprocess the input image for digit recognition.
    
    Args:
        image_data: Base64 encoded image string
        
    Returns:
        numpy.ndarray: Preprocessed image array of shape (1, 784)
        
    Raises:
        ValueError: If image data is invalid or processing fails
    """
    try:
        # Decode base64 image
        image_data = base64.b64decode(image_data.split(',')[1])
        
        # Open image and convert to grayscale
        image = Image.open(io.BytesIO(image_data)).convert('L')
        
        # Resize to 28x28 with antialiasing
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Convert to numpy array and invert colors (black background to white background)
        image_array = 255 - np.array(image).astype('float32')
        
        # Log original image statistics
        logger.debug(f"Original image range: {image_array.min():.1f} to {image_array.max():.1f}")
        
        # Normalize to [0, 1]
        image_array = image_array / 255.0
        
        # Apply thresholding to make digits more pronounced
        threshold = 0.3  # Adjust this value if needed
        image_array = np.where(image_array > threshold, 1.0, 0.0)
        
        # Print debug information after processing
        print("Processed image range:", image_array.min(), "to", image_array.max())
        
        # Save debug image without using matplotlib (avoiding thread issues)
        debug_image = Image.fromarray((image_array * 255).astype('uint8'))
        debug_image.save('debug_input.png')
        
        # Check if the image is empty (all white or all black)
        if np.all(image_array == 0) or np.all(image_array == 1):
            print("Warning: Image appears to be empty!")
        
        # Reshape for model input
        image_array = image_array.reshape(1, 784)
        
        return image_array
    
    except Exception as e:
        print(f"Error in preprocessing: {str(e)}")
        raise

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle digit prediction requests.
    
    Returns:
        JSON response with prediction results or error information.
    """
    if not request.json or 'image' not in request.json:
        return jsonify({'error': 'No image data provided'}), 400
        
    try:
        # Get image data and preprocess
        image_data = request.json['image']
        processed_image = preprocess_image(image_data)
        
        # Validate input image
        if np.all(processed_image == 0) or np.all(processed_image == 1):
            logger.warning("Empty or invalid input image detected")
            return jsonify({
                'error': 'Empty or invalid input image. Please draw a digit.',
                'prediction': -1,
                'confidence': 0.0
            }), 400
        
        # Log debug information
        logger.debug("Input validation passed")
        logger.debug(f"Shape: {processed_image.shape}, "
                    f"Range: [{np.min(processed_image):.2f}, {np.max(processed_image):.2f}], "
                    f"Non-zero: {np.count_nonzero(processed_image)}")
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        if not isinstance(predictions, np.ndarray) or predictions.shape != (1, 10):
            raise ValueError(f"Unexpected prediction shape: {predictions.shape}")
        
        # Process results
        probabilities = predictions[0].tolist()
        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class])
        
        # Log prediction
        logger.info(f"Predicted digit {predicted_class} with {confidence:.2%} confidence")
        
        # Prepare response
        response = {
            'prediction': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities
        }
        
        # Add debug information in debug mode
        if app.debug:
            response['debug'] = {
                'shape': processed_image.shape,
                'range': {'min': float(np.min(processed_image)),
                         'max': float(np.max(processed_image))},
                'non_zero': int(np.count_nonzero(processed_image))
            }
        
        return jsonify(response)
    
    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({
            'error': 'Prediction failed',
            'details': str(e) if app.debug else None
        }), 500

if __name__ == '__main__':
    app.run(debug=True)