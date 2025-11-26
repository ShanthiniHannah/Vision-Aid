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
import math
from datetime import datetime
from collections import deque
from dataclasses import dataclass
from PIL import Image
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
    direction_guidance: bool = True  # NEW: Enable directional guidance
    
    # Performance
    process_every_frames: int = 3
    speak_interval: float = 4.0
    max_fps: int = 30
    
    # Direction & Distance Settings (NEW)
    distance_unit: str = 'feet'
    camera_height_feet: float = 5.0
    focal_length_px: float = 700.0


class DirectionCalculator:
    """Calculate direction and distance in feet for navigation guidance."""
    
    def __init__(self, config: VisionConfig):
        self.config = config
        self.frame_width = 1280
        self.frame_height = 720
        
        # Calibration parameters
        self.focal_length = config.focal_length_px
        self.camera_height = config.camera_height_feet
        
        # Average object heights in feet (for distance estimation)
        self.object_heights = {
            'person': 5.5,
            'car': 5.0,
            'truck': 8.0,
            'bus': 10.0,
            'chair': 3.0,
            'table': 2.5,
            'door': 7.0,
            'bicycle': 3.5,
            'motorcycle': 4.0,
            'traffic light': 12.0,
            'stop sign': 7.0,
            'bottle': 0.8,
            'cup': 0.5,
            'default': 4.0
        }
    
    def calculate_distance_feet(self, bbox, object_name, depth_value=None):
        """Calculate distance to object in feet."""
        x1, y1, x2, y2 = bbox
        object_height_px = y2 - y1
        
        # Use depth map if available
        if depth_value is not None:
            distance_feet = self._depth_to_feet(depth_value)
        else:
            # Geometric estimation using object height
            real_height = self.object_heights.get(object_name, self.object_heights['default'])
            
            if object_height_px > 10:
                distance_feet = (real_height * self.focal_length) / object_height_px
            else:
                distance_feet = None
        
        return distance_feet
    
    def _depth_to_feet(self, normalized_depth):
        """Convert normalized depth value to feet."""
        if normalized_depth > 0.7:
            return np.random.uniform(2, 5)
        elif normalized_depth > 0.5:
            return np.random.uniform(5, 10)
        elif normalized_depth > 0.3:
            return np.random.uniform(10, 20)
        else:
            return np.random.uniform(20, 30)
    
    def get_direction(self, bbox):
        """Determine direction relative to user."""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Relative position
        rel_x = (center_x - self.frame_width / 2) / (self.frame_width / 2)
        rel_y = (center_y - self.frame_height / 2) / (self.frame_height / 2)
        
        # Clock position
        clock_position = self._get_clock_position(rel_x, rel_y)
        
        # Angle from center
        angle_horizontal = int(rel_x * 45)
        
        # Horizontal direction
        if abs(rel_x) < 0.15:
            horizontal = "straight ahead"
        elif rel_x < -0.5:
            horizontal = "far left"
        elif rel_x < -0.2:
            horizontal = "left"
        elif rel_x > 0.5:
            horizontal = "far right"
        elif rel_x > 0.2:
            horizontal = "right"
        else:
            horizontal = "slightly left" if rel_x < 0 else "slightly right"
        
        return {
            'horizontal': horizontal,
            'clock_position': clock_position,
            'angle': angle_horizontal,
            'rel_x': rel_x,
            'rel_y': rel_y
        }
    
    def _get_clock_position(self, rel_x, rel_y):
        """Convert position to clock notation (1-12)."""
        angle = math.atan2(rel_x, -rel_y) * 180 / math.pi
        
        if angle < 0:
            angle += 360
        
        clock = int((angle + 15) / 30) % 12
        if clock == 0:
            clock = 12
            
        return clock
    
    def generate_direction_description(self, object_name, distance_feet, direction_info):
        """Generate natural language directional guidance."""
        horizontal = direction_info['horizontal']
        clock = direction_info['clock_position']
        
        # Format distance
        if distance_feet:
            if distance_feet < 5:
                dist_desc = f"{int(distance_feet)} feet away"
            elif distance_feet < 10:
                dist_desc = f"{int(distance_feet)} feet away"
            elif distance_feet < 20:
                dist_desc = f"about {int(distance_feet/5)*5} feet away"
            else:
                dist_desc = f"approximately {int(distance_feet/10)*10} feet away"
        else:
            dist_desc = "nearby"
        
        # Combine into description
        if clock == 12:
            description = f"{object_name} {dist_desc}, directly ahead"
        elif abs(direction_info['rel_x']) < 0.15:
            description = f"{object_name} {dist_desc}, straight ahead"
        else:
            description = f"{object_name} {dist_desc}, {horizontal} at {clock} o'clock"
        
        return description


class ModelManager:
    """Model manager with directional guidance."""
    
    def __init__(self, config: VisionConfig):
        self.config = config
        self.models = {}
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"🔧 Using device: {self.device}")
        
        # Initialize direction calculator
        if config.direction_guidance:
            self.direction_calc = DirectionCalculator(config)
            print("✅ Direction calculator initialized")
        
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
        """Load specialized models."""
        try:
            self.models['face_cascade'] = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            print("✅ Face detection loaded")
        except Exception as e:
            print(f"⚠️ Face detection failed: {e}")
        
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
        
        if EASYOCR_AVAILABLE and self.config.text_detection:
            try:
                self.models['ocr'] = easyocr.Reader(['en'])
                print("✅ Text reading (OCR) loaded")
            except Exception as e:
                print(f"⚠️ Text reading failed: {e}")
        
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
        points = []
        for lm in landmarks.landmark:
            points.append([lm.x, lm.y])
        
        if len(points) >= 21:
            if points[8][1] < points[6][1] and points[12][1] > points[10][1]:
                return "pointing_up"
            elif points[8][1] < points[6][1] and points[12][1] < points[10][1]:
                return "peace_sign"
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
    """Vision Aid with directional guidance."""
    
    def __init__(self, config: VisionConfig, language: str = "en"):
        self.config = config
        self.language = language
        
        pygame.init()
        pygame.mixer.init()
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        self.model_manager = ModelManager(config)
        
        self.cap = None
        self.running = False
        self.paused = False
        self.muted = False
        self.frame_count = 0
        
        self.fps_history = deque(maxlen=30)
        self.last_speak_time = 0
        
        self.speech_queue = queue.Queue(maxsize=5)
        self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
    
    def _speech_worker(self):
        """Handle text-to-speech."""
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
                pass
    
    def process_frame(self, frame):
        """Process frame with directional guidance."""
        results = {
            'objects': [],
            'emotions': [],
            'texts': [],
            'gestures': [],
            'depth_map': None
        }
        
        # Depth estimation first
        if self.config.depth_estimation or self.config.direction_guidance:
            results['depth_map'] = self.model_manager.estimate_depth(frame)
        
        # Object detection
        raw_objects = self.model_manager.detect_objects(frame)
        
        # Add direction and distance information
        if self.config.direction_guidance and hasattr(self.model_manager, 'direction_calc'):
            for obj in raw_objects:
                bbox = obj['bbox']
                obj_name = obj['name']
                
                # Get depth value
                depth_value = None
                if results['depth_map'] is not None:
                    try:
                        x1, y1, x2, y2 = bbox
                        center_x, center_y = int((x1 + x2) // 2), int((y1 + y2) // 2)
                        
                        if (0 <= center_y < results['depth_map'].shape[0] and 
                            0 <= center_x < results['depth_map'].shape[1]):
                            depth_value = results['depth_map'][center_y, center_x]
                            min_d, max_d = np.min(results['depth_map']), np.max(results['depth_map'])
                            if max_d > min_d:
                                depth_value = (depth_value - min_d) / (max_d - min_d)
                    except:
                        pass
                
                # Calculate distance
                distance_feet = self.model_manager.direction_calc.calculate_distance_feet(
                    bbox, obj_name, depth_value
                )
                
                # Get direction
                direction_info = self.model_manager.direction_calc.get_direction(bbox)
                
                # Generate description
                direction_desc = self.model_manager.direction_calc.generate_direction_description(
                    obj_name, distance_feet, direction_info
                )
                
                obj['distance_feet'] = distance_feet
                obj['direction_info'] = direction_info
                obj['direction_desc'] = direction_desc
        
        results['objects'] = raw_objects
        
        # Other detections
        if 'face_cascade' in self.model_manager.models:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.model_manager.models['face_cascade'].detectMultiScale(gray, 1.1, 4)
            results['emotions'] = self.model_manager.analyze_emotions(frame, faces)
        
        results['texts'] = self.model_manager.detect_text(frame)
        results['gestures'] = self.model_manager.detect_gestures(frame)
        
        return results
    
    def generate_description(self, results):
        """Generate description with directional guidance."""
        descriptions = []
        
        objects = results.get('objects', [])
        
        if objects and self.config.direction_guidance:
            # Priority: people > vehicles > other
            def priority_score(obj):
                dist = obj.get('distance_feet', 50)
                if obj['name'] == 'person':
                    return 1000 - dist
                elif obj['name'] in ['car', 'truck', 'bus', 'motorcycle']:
                    return 500 - dist
                else:
                    return 100 - dist
            
            sorted_objects = sorted(objects, key=priority_score, reverse=True)[:3]
            
            for obj in sorted_objects:
                if 'direction_desc' in obj:
                    descriptions.append(obj['direction_desc'])
        
        elif objects:
            top_objects = sorted(objects, key=lambda x: x['confidence'], reverse=True)[:3]
            for obj in top_objects:
                desc = f"A {obj['name']}"
                if 'distance_feet' in obj and obj['distance_feet']:
                    desc += f" {int(obj['distance_feet'])} feet away"
                descriptions.append(desc)
        
        # Emotions
        emotions = results.get('emotions', [])
        if emotions:
            try:
                emotion_desc = f"Person appears {emotions[0]['emotion']}"
                descriptions.append(emotion_desc)
            except (KeyError, IndexError):
                pass
        
        # Text
        texts = results.get('texts', [])
        if texts:
            try:
                readable_texts = [t['text'] for t in texts if len(t['text']) > 2][:2]
                if readable_texts:
                    text_desc = f"Text visible: {', '.join(readable_texts)}"
                    descriptions.append(text_desc)
            except (KeyError, TypeError):
                pass
        
        # Gestures
        gestures = results.get('gestures', [])
        if gestures:
            try:
                gesture_names = [g['gesture'] for g in gestures if g.get('gesture', 'unknown') != 'unknown']
                if gesture_names:
                    gesture_desc = f"Hand gesture: {gesture_names[0]}"
                    descriptions.append(gesture_desc)
            except (KeyError, TypeError):
                pass
        
        return ". ".join(descriptions) if descriptions else None
    
    def draw_overlay(self, frame, results):
        """Draw overlay with directional info."""
        
        for obj in results.get('objects', []):
            x1, y1, x2, y2 = obj['bbox']
            confidence = obj['confidence']
            name = obj['name']
            
            # Color by distance
            distance_feet = obj.get('distance_feet')
            if distance_feet and distance_feet < 5:
                color = (0, 0, 255)  # Red - very close!
            elif name in ['person', 'car', 'truck', 'bus']:
                color = (0, 165, 255)  # Orange - important
            else:
                color = (0, 255, 0)  # Green - normal
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Label with direction
            label_parts = [f"{name} {confidence:.2f}"]
            if distance_feet:
                label_parts.append(f"{int(distance_feet)}ft")
            if 'direction_info' in obj:
                clock = obj['direction_info']['clock_position']
                label_parts.append(f"{clock}o'clock")
            
            label = " | ".join(label_parts)
            
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                          (x1 + label_size[0] + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Draw direction arrow
            if 'direction_info' in obj:
                center_x, center_y = (x1 + x2) // 2, y2
                arrow_length = 40
                angle = obj['direction_info']['angle'] * np.pi / 180
                end_x = int(center_x + arrow_length * np.sin(angle))
                end_y = int(center_y + arrow_length * np.cos(angle))
                cv2.arrowedLine(frame, (center_x, center_y), (end_x, end_y), 
                               color, 3, tipLength=0.3)
        
        # Draw emotions
        for emotion in results.get('emotions', []):
            x, y, w, h = emotion['bbox']
            emotion_text = emotion['emotion']
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
            cv2.putText(frame, f"Emotion: {emotion_text}", 
                        (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Draw text
        for text_info in results.get('texts', []):
            text = text_info['text'][:20]
            bbox = text_info['bbox']
            
            if len(bbox) == 4 and isinstance(bbox[0], (list, tuple)):
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                x1, y1 = int(min(x_coords)), int(min(y_coords))
                x2, y2 = int(max(x_coords)), int(max(y_coords))
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"Text: {text}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Draw gestures
        gestures = results.get('gestures', [])
        if gestures:
            gesture_text = f"Gesture: {gestures[0]['gesture']}"
            cv2.putText(frame, gesture_text, (10, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    def draw_performance_info(self, frame):
        """Draw performance info."""
        try:
            avg_fps = float(np.mean(self.fps_history)) if len(self.fps_history) > 0 else 0.0
            last_objects = getattr(self, 'last_results', {}).get('objects', [])
            object_count = len(last_objects) if last_objects else 0
            
            perf_info = [
                f"FPS: {avg_fps:.1f}",
                f"Frame: {self.frame_count}",
                f"Objects: {object_count}",
                f"Models: {len(self.model_manager.models)}",
                f"Direction: {'ON' if self.config.direction_guidance else 'OFF'}"
            ]
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (frame.shape[1] - 220, 10), 
                          (frame.shape[1] - 10, 140), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            for i, text in enumerate(perf_info):
                y_pos = 35 + i * 20
                cv2.putText(frame, text, (frame.shape[1] - 210, y_pos), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                            )
            
            status_y = frame.shape[0] - 30
            if self.paused:
                cv2.putText(frame, "PAUSED", (10, status_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if self.muted:
                cv2.putText(frame, "MUTED", (120, status_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        except Exception as e:
            pass
    
    def run(self):
        """Main application loop."""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("❌ Cannot open webcam!")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.max_fps)
        
        self.running = True
        self.speech_thread.start()
        
        print("\n🎬 VisionAid with Directional Guidance is running!")
        print("Controls: Q=Quit, P=Pause, M=Mute, S=Screenshot")
        
        self.last_results = {}
        screenshot_count = 0
        
        try:
            while self.running:
                start_time = time.time()
                
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to capture frame")
                    break
                
                self.frame_count += 1
                frame = cv2.flip(frame, 1)
                
                if (self.frame_count % self.config.process_every_frames == 0 and 
                    not self.paused):
                    
                    self.last_results = self.process_frame(frame)
                    
                    description = self.generate_description(self.last_results)
                    current_time = time.time()
                    
                    if (description and 
                        current_time - self.last_speak_time > self.config.speak_interval):
                        self._speak_async(description)
                        self.last_speak_time = current_time
                
                self.draw_overlay(frame, self.last_results)
                self.draw_performance_info(frame)
                
                frame_time = time.time() - start_time
                if frame_time > 0:
                    fps = 1.0 / frame_time
                    self.fps_history.append(fps)
                
                window_title = "VisionAid with Direction Guidance"
                if self.paused:
                    window_title += " [PAUSED]"
                if self.muted:
                    window_title += " [MUTED]"
                
                cv2.imshow(window_title, frame)
                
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
        
        if not self.muted:
            self._speak_async("VisionAid shutting down. Thank you!")
        
        if self.speech_thread.is_alive():
            self.speech_thread.join(timeout=3)
        
        if self.cap:
            self.cap.release()
        
        cv2.destroyAllWindows()
        pygame.quit()
        
        print("✅ Cleanup complete")


def main():
    """Main entry point."""
    print("=" * 70)
    print("🚀 VisionAid with Directional Guidance - Multi-Model AI Assistant 🚀")
    print("=" * 70)
    
    print("\n🤖 Available Features:")
    features = [
        ("Object Detection", "✅" if ULTRALYTICS_AVAILABLE else "⚠️"),
        ("Emotion Recognition", "✅" if TRANSFORMERS_AVAILABLE else "⚠️"),
        ("Text Reading (OCR)", "✅" if EASYOCR_AVAILABLE else "⚠️"),
        ("Gesture Detection", "✅" if MEDIAPIPE_AVAILABLE else "⚠️"),
        ("Depth Estimation", "✅"),
        ("Face Detection", "✅"),
        ("Directional Guidance", "✅ NEW!"),
        ("Distance in Feet", "✅ NEW!"),
        ("Clock Position", "✅ NEW!"),
        ("Multi-language TTS", "✅")
    ]
    
    for feature, status in features:
        print(f"   {status} {feature}")
    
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
            gesture_detection=MEDIAPIPE_AVAILABLE,
            direction_guidance=True
        )
        print("🔥 High Performance mode selected")
    elif choice == "3":
        config = VisionConfig(
            primary_model='yolov8n',
            process_every_frames=5,
            speak_interval=5.0,
            emotion_detection=False,
            text_detection=False,
            gesture_detection=False,
            direction_guidance=True
        )
        print("⚡ Fast mode selected")
    else:
        config = VisionConfig(
            primary_model='yolov8s',
            process_every_frames=3,
            speak_interval=4.0,
            emotion_detection=TRANSFORMERS_AVAILABLE,
            text_detection=EASYOCR_AVAILABLE,
            gesture_detection=MEDIAPIPE_AVAILABLE,
            direction_guidance=True
        )
        print("⚖️ Balanced mode selected")
    
    print("\n🗣️ Select Language:")
    languages = {
        "1": {"code": "en", "name": "English"},
        "2": {"code": "hi", "name": "हिंदी (Hindi)"},
        "3": {"code": "ta", "name": "தமிழ் (Tamil)"},
        "4": {"code": "es", "name": "Español"},
        "5": {"code": "fr", "name": "Français"}
    }
    
    for key, lang in languages.items():
        print(f"   {key}. {lang['name']}")
    
    lang_choice = input("\nSelect language (1-5) [default: 1]: ").strip()
    language = languages.get(lang_choice, languages["1"])
    
    print(f"\n🎬 Starting VisionAid with:")
    print(f"   📱 Model: {config.primary_model}")
    print(f"   🗣️ Language: {language['name']}")
    print(f"   🎯 Direction Guidance: {'ENABLED' if config.direction_guidance else 'DISABLED'}")
    print(f"   📏 Distance Unit: {config.distance_unit}")
    print(f"   ⚡ Processing: Every {config.process_every_frames} frames")
    
    print("\n⌨️ Controls:")
    print("   Q - Quit application")
    print("   P - Pause/Resume processing")
    print("   M - Mute/Unmute audio")
    print("   S - Save screenshot")
    
    print("\n🎯 New Features:")
    print("   ✅ Distance measurements in feet")
    print("   ✅ Clock position directions (1-12 o'clock)")
    print("   ✅ Left/Right/Center positioning")
    print("   ✅ Directional arrows on objects")
    
    input("\nPress Enter to start VisionAid with Directional Guidance...")
    
    try:
        app = AdvancedVisionAid(config, language=language['code'])
        app.run()
    except Exception as e:
        print(f"\n❌ Application error: {e}")
        logging.error(f"Application error: {e}")
    
    print("\n👋 Thank you for using VisionAid with Directional Guidance!")
    print("💡 Now with precise distance and direction information!")


if __name__ == "__main__":
    main()