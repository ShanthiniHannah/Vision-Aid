import cv2
import torch
import torchvision
import numpy as np
from gtts import gTTS
import pygame
import tempfile
import os
import json
import time
import threading
import queue
import logging
from datetime import datetime
from collections import deque
from dataclasses import dataclass
from PIL import Image  # <-- ADDED IMPORT FOR EMOTION FIX
import warnings
warnings.filterwarnings('ignore')

# Check for optional packages
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
    print("✅ Ultralytics YOLO available")
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("⚠️ Ultralytics not installed. Run: pip install ultralytics")

try:
    import timm
    TIMM_AVAILABLE = True
    print("✅ TIMM available for advanced models")
except ImportError:
    TIMM_AVAILABLE = False
    print("⚠️ TIMM not installed. Run: pip install timm")

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
    print("✅ Transformers available for AI models")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not installed. Run: pip install transformers")

try:
    import easyocr
    EASYOCR_AVAILABLE = True
    print("✅ EasyOCR available for text reading")
except ImportError:
    EASYOCR_AVAILABLE = False
    print("⚠️ EasyOCR not installed. Run: pip install easyocr")

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    print("✅ MediaPipe available for gesture detection")
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("⚠️ MediaPipe not installed. Run: pip install mediapipe")

@dataclass
class VisionConfig:
    # Detection Models
    primary_model: str = 'yolov8s'
    use_ensemble: bool = True
    confidence_threshold: float = 0.25
    
    # Features
    emotion_detection: bool = True
    text_detection: bool = True
    gesture_detection: bool = True
    depth_estimation: bool = True
    
    # Performance
    process_every_frames: int = 3
    speak_interval: float = 4.0
    max_fps: int = 30

class ModelManager:
    """Simplified but robust model manager."""
    
    def __init__(self, config: VisionConfig):
        self.config = config
        self.models = {}
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"🔧 Using device: {self.device}")
        
        # Initialize models
        self._load_detection_model()
        self._load_specialized_models()
        
    def _load_detection_model(self):
        """Load primary detection model."""
        try:
            if ULTRALYTICS_AVAILABLE:
                print(f"📥 Loading {self.config.primary_model}...")
                self.models['detector'] = YOLO(f'{self.config.primary_model}.pt')
                print("✅ YOLO model loaded successfully")
            else:
                print("📥 Loading fallback YOLOv5 model...")
                self.models['detector'] = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
                self.models['detector'].to(self.device)
                print("✅ Fallback model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load detection model: {e}")
            raise
    
    def _load_specialized_models(self):
        """Load specialized models based on availability."""
        
        # Face detection (always available)
        try:
            self.models['face_cascade'] = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            print("✅ Face detection loaded")
        except Exception as e:
            print(f"⚠️ Face detection failed: {e}")
        
        # Emotion detection
        if TRANSFORMERS_AVAILABLE and self.config.emotion_detection:
            try:
                self.models['emotion'] = pipeline(
                    "image-classification",
                    model="trpakov/vit-face-expression",
                    device=0 if self.device == 'cuda' else -1
                )
                print("✅ Emotion detection loaded")
            except Exception as e:
                print(f"⚠️ Emotion detection failed: {e}")
        
        # OCR for text reading
        if EASYOCR_AVAILABLE and self.config.text_detection:
            try:
                self.models['ocr'] = easyocr.Reader(['en'])
                print("✅ Text reading (OCR) loaded")
            except Exception as e:
                print(f"⚠️ Text reading failed: {e}")
        
        # Gesture detection
        if MEDIAPIPE_AVAILABLE and self.config.gesture_detection:
            try:
                self.models['hands'] = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.7
                )
                print("✅ Gesture detection loaded")
            except Exception as e:
                print(f"⚠️ Gesture detection failed: {e}")
        
        # Depth estimation
        if self.config.depth_estimation:
            try:
                self.models['depth'] = torch.hub.load('intel-isl/MiDaS', 'MiDaS_small', trust_repo=True)
                self.models['depth'].to(self.device)
                self.models['depth'].eval()
                
                midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
                self.depth_transform = midas_transforms.small_transform
                print("✅ Depth estimation loaded")
            except Exception as e:
                print(f"⚠️ Depth estimation failed: {e}")
    
    def detect_objects(self, frame):
        """Detect objects in frame."""
        detections = []
        
        try:
            if ULTRALYTICS_AVAILABLE and 'detector' in self.models:
                results = self.models['detector'](frame, conf=self.config.confidence_threshold, verbose=False)
                
                if len(results) > 0 and hasattr(results[0], 'boxes') and results[0].boxes is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confidences = results[0].boxes.conf.cpu().numpy()
                    classes = results[0].boxes.cls.cpu().numpy()
                    names = results[0].names
                    
                    for box, conf, cls in zip(boxes, confidences, classes):
                        detections.append({
                            'bbox': [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
                            'confidence': float(conf),
                            'name': names[int(cls)]
                        })
            else:
                # Fallback to torch hub
                if 'detector' in self.models:
                    results = self.models['detector'](frame)
                    df = results.pandas().xyxy[0]
                    
                    for _, row in df.iterrows():
                        detections.append({
                            'bbox': [int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])],
                            'confidence': float(row['confidence']),
                            'name': row['name']
                        })
                    
        except Exception as e:
            print(f"Detection error: {e}")
        
        return detections
    
    def analyze_emotions(self, frame, face_boxes):
        """Analyze emotions in detected faces."""
        emotions = []
        
        if 'emotion' not in self.models or len(face_boxes) == 0:
            return emotions
        
        try:
            for box in face_boxes:
                x, y, w, h = box
                face_region = frame[y:y+h, x:x+w]
                
                if face_region.size > 0:
                    face_rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
                    
                    # FIX 1: Convert NumPy array to PIL Image
                    pil_image = Image.fromarray(face_rgb)
                    result = self.models['emotion'](pil_image)
                    
                    if result:
                        emotions.append({
                            'bbox': box,
                            'emotion': result[0]['label'],
                            'confidence': result[0]['score']
                        })
        except Exception as e:
            print(f"Emotion analysis error: {e}")
        
        return emotions
    
    def detect_text(self, frame):
        """Detect and read text in frame."""
        texts = []
        
        if 'ocr' not in self.models:
            return texts
        
        try:
            results = self.models['ocr'].readtext(frame)
            
            for (bbox, text, confidence) in results:
                if confidence > 0.5 and len(text.strip()) > 2:
                    texts.append({
                        'text': text.strip(),
                        'confidence': confidence,
                        'bbox': bbox
                    })
        except Exception as e:
            print(f"Text detection error: {e}")
        
        return texts
    
    def detect_gestures(self, frame):
        """Detect hand gestures."""
        gestures = []
        
        if 'hands' not in self.models:
            return gestures
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.models['hands'].process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    gesture = self._classify_gesture(hand_landmarks)
                    gestures.append({'gesture': gesture})
        except Exception as e:
            print(f"Gesture detection error: {e}")
        
        return gestures
    
    def _classify_gesture(self, landmarks):
        """Simple gesture classification."""
        # Get landmark positions
        points = []
        for lm in landmarks.landmark:
            points.append([lm.x, lm.y])
        
        # Simple gesture detection
        if len(points) >= 21:
            # Check if index finger is pointing up
            if points[8][1] < points[6][1] and points[12][1] > points[10][1]:
                return "pointing_up"
            # Check for peace sign
            elif points[8][1] < points[6][1] and points[12][1] < points[10][1]:
                return "peace_sign"
            # Check for fist (all fingers down)
            elif all(points[i][1] > points[i-2][1] for i in [8, 12, 16, 20]):
                return "fist"
        
        return "unknown"
    
    def estimate_depth(self, frame):
        """Estimate depth map."""
        if 'depth' not in self.models:
            return None
        
        try:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = self.depth_transform(img_rgb).to(self.device)
            
            with torch.no_grad():
                # FIX 2: Remove the .unsqueeze(0) call
                prediction = self.models['depth'](input_tensor)
                
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False
                ).squeeze()
            
            return prediction.cpu().numpy()
        except Exception as e:
            print(f"Depth estimation error: {e}")
        
        return None

class AdvancedVisionAid:
    """Ultra-Advanced Vision Aid with multiple AI models."""
    
    def __init__(self, config: VisionConfig, language: str = "en"):
        self.config = config
        self.language = language
        
        # Initialize pygame for audio
        pygame.init()
        pygame.mixer.init()
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize model manager
        self.model_manager = ModelManager(config)
        
        # System state
        self.cap = None
        self.running = False
        self.paused = False
        self.muted = False
        self.frame_count = 0
        
        # Performance tracking
        self.fps_history = deque(maxlen=30)
        self.last_speak_time = 0
        
        # Speech system
        self.speech_queue = queue.Queue(maxsize=5)
        self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
    
    def _speech_worker(self):
        """Handle text-to-speech in separate thread."""
        while self.running:
            try:
                text = self.speech_queue.get(timeout=1)
                if not self.muted:
                    self._speak(text)
                self.speech_queue.task_done()
            except queue.Empty:
                continue
    
    def _speak(self, text: str):
        """Convert text to speech."""
        if not text or self.muted:
            return
        
        print(f"🔊 {text}")
        
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                filename = fp.name
            
            tts = gTTS(text=text, lang=self.language, slow=False)
            tts.save(filename)
            
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
                if not self.running:
                    pygame.mixer.music.stop()
                    break
            
            pygame.mixer.music.unload()
            os.remove(filename)
            
        except Exception as e:
            print(f"Speech error: {e}")
    
    def _speak_async(self, text: str):
        """Add text to speech queue."""
        if text:
            try:
                self.speech_queue.put(text, block=False)
            except queue.Full:
                pass  # Skip if queue is full
    
    def process_frame(self, frame):
        """Process frame with all available models."""
        results = {
            'objects': [],
            'emotions': [],
            'texts': [],
            'gestures': [],
            'depth_map': None
        }
        
        # Object detection
        results['objects'] = self.model_manager.detect_objects(frame)
        
        # Face detection and emotion analysis
        if 'face_cascade' in self.model_manager.models:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.model_manager.models['face_cascade'].detectMultiScale(gray, 1.1, 4)
            results['emotions'] = self.model_manager.analyze_emotions(frame, faces)
        
        # Text detection
        results['texts'] = self.model_manager.detect_text(frame)
        
        # Gesture detection
        results['gestures'] = self.model_manager.detect_gestures(frame)
        
        # Depth estimation
        results['depth_map'] = self.model_manager.estimate_depth(frame)
        
        return results
    
    def generate_description(self, results):
        """Generate natural language description."""
        descriptions = []
        
        # Object descriptions
        objects = results.get('objects', [])
        if objects:
            # Sort by confidence and take top 3
            top_objects = sorted(objects, key=lambda x: x['confidence'], reverse=True)[:3]
            
            for obj in top_objects:
                desc = f"A {obj['name']}"
                
                # Add distance information if depth is available
                depth_map = results.get('depth_map')
                if depth_map is not None:
                    try:
                        x1, y1, x2, y2 = obj['bbox']
                        center_x, center_y = int((x1 + x2) // 2), int((y1 + y2) // 2)
                        
                        # Ensure coordinates are within bounds
                        if (0 <= center_y < depth_map.shape[0] and 
                            0 <= center_x < depth_map.shape[1]):
                            
                            depth_value = depth_map[center_y, center_x]
                            min_depth = np.min(depth_map)
                            max_depth = np.max(depth_map)
                            
                            if max_depth > min_depth:
                                norm_depth = (depth_value - min_depth) / (max_depth - min_depth)
                                
                                if norm_depth > 0.7:
                                    desc += " very close"
                                elif norm_depth > 0.4:
                                    desc += " nearby" 
                                else:
                                    desc += " in the distance"
                    except (IndexError, ValueError, TypeError):
                        # Skip depth info if there's any error
                        pass
                
                descriptions.append(desc)
        
        # Emotion descriptions
        emotions = results.get('emotions', [])
        if emotions:
            try:
                emotion_desc = f"Person appears {emotions[0]['emotion']}"
                descriptions.append(emotion_desc)
            except (KeyError, IndexError):
                pass
        
        # Text descriptions
        texts = results.get('texts', [])
        if texts:
            try:
                readable_texts = [t['text'] for t in texts if len(t['text']) > 2][:2]
                if readable_texts:
                    text_desc = f"Text visible: {', '.join(readable_texts)}"
                    descriptions.append(text_desc)
            except (KeyError, TypeError):
                pass
        
        # Gesture descriptions
        gestures = results.get('gestures', [])
        if gestures:
            try:
                gesture_names = [g['gesture'] for g in gestures if g.get('gesture', 'unknown') != 'unknown']
                if gesture_names:
                    gesture_desc = f"Hand gesture detected: {gesture_names[0]}"
                    descriptions.append(gesture_desc)
            except (KeyError, TypeError):
                pass
        
        return ". ".join(descriptions) if descriptions else None
    
    def draw_overlay(self, frame, results):
        """Draw visual overlay with detection results."""
        
        # Draw object detections
        for obj in results.get('objects', []):
            x1, y1, x2, y2 = obj['bbox']
            confidence = obj['confidence']
            name = obj['name']
            
            # Color based on object type
            if name in ['person', 'car', 'truck', 'bus']:
                color = (0, 165, 255)  # Orange for important objects
            else:
                color = (0, 255, 0)    # Green for other objects
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{name} {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                          (x1 + label_size[0], y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw face detections with emotions
        for emotion in results.get('emotions', []):
            x, y, w, h = emotion['bbox']
            emotion_text = emotion['emotion']
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
            cv2.putText(frame, f"Emotion: {emotion_text}", 
                        (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Draw text detections
        for text_info in results.get('texts', []):
            text = text_info['text'][:20]  # Limit text length
            bbox = text_info['bbox']
            
            # Convert bbox to rectangle coordinates
            if len(bbox) == 4 and isinstance(bbox[0], (list, tuple)):
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                x1, y1 = int(min(x_coords)), int(min(y_coords))
                x2, y2 = int(max(x_coords)), int(max(y_coords))
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"Text: {text}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Draw gesture information
        gestures = results.get('gestures', [])
        if gestures:
            gesture_text = f"Gesture: {gestures[0]['gesture']}"
            cv2.putText(frame, gesture_text, (10, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    def draw_performance_info(self, frame):
        """Draw performance information."""
        try:
            # Calculate average FPS
            avg_fps = float(np.mean(self.fps_history)) if len(self.fps_history) > 0 else 0.0
            
            # Get last results safely
            last_objects = getattr(self, 'last_results', {}).get('objects', [])
            object_count = len(last_objects) if last_objects else 0
            
            # Performance text
            perf_info = [
                f"FPS: {avg_fps:.1f}",
                f"Frame: {self.frame_count}",
                f"Objects: {object_count}",
                f"Models: {len(self.model_manager.models)}"
            ]
            
            # Draw background for text
            overlay = frame.copy()
            cv2.rectangle(overlay, (frame.shape[1] - 200, 10), 
                          (frame.shape[1] - 10, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Draw performance text
            for i, text in enumerate(perf_info):
                y_pos = 35 + i * 20
                cv2.putText(frame, text, (frame.shape[1] - 190, y_pos), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Status indicators
            status_y = frame.shape[0] - 30
            if self.paused:
                cv2.putText(frame, "PAUSED", (10, status_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if self.muted:
                cv2.putText(frame, "MUTED", (120, status_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        except Exception as e:
            # If drawing performance info fails, just skip it
            pass
    
    def run(self):
        """Main application loop."""
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("❌ Cannot open webcam!")
            return
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.max_fps)
        
        # Start systems
        self.running = True
        self.speech_thread.start()
        
        print("\n🎬 VisionAid is running!")
        print("Controls: Q=Quit, P=Pause, M=Mute, S=Screenshot")
        
        self.last_results = {}
        screenshot_count = 0
        
        try:
            while self.running:
                start_time = time.time()
                
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to capture frame")
                    break
                
                self.frame_count += 1
                frame = cv2.flip(frame, 1)  # Mirror for user-friendly view
                
                # Process frame periodically
                if (self.frame_count % self.config.process_every_frames == 0 and 
                    not self.paused):
                    
                    self.last_results = self.process_frame(frame)
                    
                    # Generate description and announce
                    description = self.generate_description(self.last_results)
                    current_time = time.time()
                    
                    if (description and 
                        current_time - self.last_speak_time > self.config.speak_interval):
                        self._speak_async(description)
                        self.last_speak_time = current_time
                
                # Draw overlays
                self.draw_overlay(frame, self.last_results)
                self.draw_performance_info(frame)
                
                # Calculate FPS
                frame_time = time.time() - start_time
                if frame_time > 0:
                    fps = 1.0 / frame_time
                    self.fps_history.append(fps)
                
                # Display frame
                window_title = "Ultra-Advanced VisionAid"
                if self.paused:
                    window_title += " [PAUSED]"
                if self.muted:
                    window_title += " [MUTED]"
                
                cv2.imshow(window_title, frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("👋 Quitting...")
                    break
                elif key == ord('p'):
                    self.paused = not self.paused
                    status = "paused" if self.paused else "resumed"
                    print(f"🔄 System {status}")
                    if not self.muted:
                        self._speak_async(f"System {status}")
                elif key == ord('m'):
                    self.muted = not self.muted
                    status = "muted" if self.muted else "unmuted"
                    print(f"🔊 Audio {status}")
                elif key == ord('s'):
                    screenshot_name = f"visionaid_screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(screenshot_name, frame)
                    screenshot_count += 1
                    print(f"📸 Screenshot saved: {screenshot_name}")
                    if not self.muted:
                        self._speak_async("Screenshot saved")
                
        except KeyboardInterrupt:
            print("\n⚠️ Interrupted by user")
        except Exception as e:
            print(f"❌ Runtime error: {e}")
            self.logger.error(f"Runtime error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("🧹 Cleaning up resources...")
        
        self.running = False
        
        # Final message
        if not self.muted:
            self._speak_async("VisionAid shutting down. Thank you!")
        
        # Wait for speech to finish
        if self.speech_thread.is_alive():
            self.speech_thread.join(timeout=3)
        
        # Release camera
        if self.cap:
            self.cap.release()
        
        # Close windows
        cv2.destroyAllWindows()
        pygame.quit()
        
        print("✅ Cleanup complete")

def main():
    """Main entry point with interactive setup."""
    print("=" * 70)
    print("🚀 Ultra-Advanced VisionAid - Multi-Model AI Vision Assistant 🚀")
    print("=" * 70)
    
    # Show available features
    print("\n🤖 Available Features:")
    features = [
        ("Object Detection", "✅" if ULTRALYTICS_AVAILABLE else "⚠️"),
        ("Emotion Recognition", "✅" if TRANSFORMERS_AVAILABLE else "⚠️"),
        ("Text Reading (OCR)", "✅" if EASYOCR_AVAILABLE else "⚠️"),
        ("Gesture Detection", "✅" if MEDIAPIPE_AVAILABLE else "⚠️"),
        ("Depth Estimation", "✅"),
        ("Face Detection", "✅"),
        ("Multi-language TTS", "✅")
    ]
    
    for feature, status in features:
        print(f"   {status} {feature}")
    
    # Configuration selection
    print("\n⚙️ Select Configuration:")
    print("1. High Performance (Best accuracy, requires good GPU)")
    print("2. Balanced (Good balance, recommended)")
    print("3. Fast (Lower accuracy, works on any device)")
    
    choice = input("\nSelect mode (1-3) [default: 2]: ").strip()
    
    if choice == "1":
        config = VisionConfig(
            primary_model='yolov8l',
            process_every_frames=2,
            speak_interval=3.0,
            emotion_detection=TRANSFORMERS_AVAILABLE,
            text_detection=EASYOCR_AVAILABLE,
            gesture_detection=MEDIAPIPE_AVAILABLE
        )
        print("🔥 High Performance mode selected")
    elif choice == "3":
        config = VisionConfig(
            primary_model='yolov8n',
            process_every_frames=5,
            speak_interval=5.0,
            emotion_detection=False,
            text_detection=False,
            gesture_detection=False
        )
        print("⚡ Fast mode selected")
    else:
        config = VisionConfig(
            primary_model='yolov8s',
            process_every_frames=3,
            speak_interval=4.0,
            emotion_detection=TRANSFORMERS_AVAILABLE,
            text_detection=EASYOCR_AVAILABLE,
            gesture_detection=MEDIAPIPE_AVAILABLE
        )
        print("⚖️ Balanced mode selected")
    
    # Language selection
    print("\n🗣️ Select Language:")
    languages = {
        "1": {"code": "en", "name": "English"},
        "2": {"code": "hi", "name": "हिंदी (Hindi)"},
        "3": {"code": "ta", "name": "தமிழ் (Tamil)"},
        "4.": {"code": "es", "name": "Español"},
        "5": {"code": "fr", "name": "Français"}
    }
    
    for key, lang in languages.items():
        print(f"   {key}. {lang['name']}")
    
    lang_choice = input("\nSelect language (1-5) [default: 1]: ").strip()
    language = languages.get(lang_choice, languages["1"])
    
    print(f"\n🎬 Starting VisionAid with:")
    print(f"   📱 Model: {config.primary_model}")
    print(f"   🗣️ Language: {language['name']}")
    print(f"   🎯 Features: {sum([config.emotion_detection, config.text_detection, config.gesture_detection, config.depth_estimation])} active")
    print(f"   ⚡ Processing: Every {config.process_every_frames} frames")
    
    print("\n⌨️ Controls:")
    print("   Q - Quit application")
    print("   P - Pause/Resume processing")
    print("   M - Mute/Unmute audio")
    print("   S - Save screenshot")
    
    input("\nPress Enter to start VisionAid...")
    
    try:
        app = AdvancedVisionAid(config, language=language['code'])
        app.run()
    except Exception as e:
        print(f"\n❌ Application error: {e}")
        logging.error(f"Application error: {e}")
    
    print("\n👋 Thank you for using Ultra-Advanced VisionAid!")
    print("💡 For support and updates, visit our GitHub repository")

if __name__ == "__main__":
    main()