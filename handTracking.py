import mediapipe as mp
import cv2
import pyautogui
import time
import numpy as np
import math

class PrecisionHandMouseController:
    def __init__(self, draw_landmarks=True, show_debug=False):
        # Camera setup with optimized settings
        self.capture = cv2.VideoCapture(0)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        self.capture.set(cv2.CAP_PROP_FPS, 30)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # MediaPipe setup
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            model_complexity=0
        )
        self.mpDraw = mp.solutions.drawing_utils
        
        # Screen properties
        self.screen_w, self.screen_h = pyautogui.size()
        
        # Display options
        self.draw_landmarks = draw_landmarks
        self.show_debug = show_debug
        
        # Mouse control state
        self.is_clicking = False
        self.click_start_time = 0
        self.debounce_time = 0.1  # Prevent rapid clicking
        
        # Precision control system
        self.precision_mode = False
        self.precision_threshold = 30  # pixels for precision activation
        self.precision_scale = 0.3  # How much to slow down in precision mode
        self.normal_scale = 1.5  # Normal movement sensitivity
        
        # Multi-level smoothing for different movement types
        self.smooth_x, self.smooth_y = self.screen_w // 2, self.screen_h // 2
        self.raw_smooth_x, self.raw_smooth_y = 0, 0
        
        # Movement history for velocity-based smoothing
        self.movement_history = []
        self.history_size = 5
        
        # Performance optimization
        self.skip_frames = 0
        self.process_every_n_frames = 2
        self.last_mouse_move_time = 0
        self.mouse_move_delay = 0.008  # ~120 FPS mouse updates for smoothness
        
        # FPS tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        
        # PyAutoGUI optimization
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0

    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two landmarks"""
        return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)

    def is_pinching(self, thumb_tip, index_tip, frame_shape):
        """Detect if thumb and index finger are pinching"""
        h, w = frame_shape[:2]
        
        # Calculate distance in pixels
        distance_normalized = self.calculate_distance(thumb_tip, index_tip)
        distance_pixels = distance_normalized * min(w, h)
        
        # Pinch threshold - adjust this value for sensitivity
        pinch_threshold = 30  # pixels
        
        return distance_pixels < pinch_threshold

    def detect_precision_mode(self, current_x, current_y):
        """Detect if user wants precision mode based on movement patterns"""
        # Add current position to history
        self.movement_history.append((current_x, current_y))
        if len(self.movement_history) > self.history_size:
            self.movement_history.pop(0)
        
        if len(self.movement_history) < 3:
            return False
        
        # Calculate movement variance (small movements = precision needed)
        positions = np.array(self.movement_history)
        variance = np.var(positions, axis=0)
        avg_variance = np.mean(variance)
        
        # If movements are very small and controlled, enable precision mode
        return avg_variance < 50  # Adjust threshold as needed

    def apply_smart_smoothing(self, target_x, target_y):
        """Apply velocity-based smoothing with precision control"""
        # Calculate movement distance
        dx = target_x - self.smooth_x
        dy = target_y - self.smooth_y
        distance = math.sqrt(dx*dx + dy*dy)
        
        # Determine smoothing factor based on distance and precision mode
        if self.precision_mode or distance < self.precision_threshold:
            # Precision mode: heavy smoothing, slow movement
            smoothing = 0.15
            max_jump = 2  # Maximum pixels per update in precision mode
        elif distance > 100:
            # Fast movement: light smoothing for responsiveness
            smoothing = 0.8
            max_jump = 15
        else:
            # Normal movement: balanced smoothing
            smoothing = 0.4
            max_jump = 8
        
        # Apply smoothing
        new_x = self.smooth_x + dx * smoothing
        new_y = self.smooth_y + dy * smoothing
        
        # Limit maximum jump distance
        if distance > max_jump:
            ratio = max_jump / distance
            new_x = self.smooth_x + dx * ratio
            new_y = self.smooth_y + dy * ratio
        
        return int(new_x), int(new_y)

    def process_hand(self, frame, hand_landmarks):
        """Process hand landmarks and control mouse"""
        h, w = frame.shape[:2]
        lm = hand_landmarks.landmark
        
        # Key landmarks for thumb-index pinch control
        thumb_tip = lm[4]    # Thumb tip
        index_tip = lm[8]    # Index finger tip
        index_mcp = lm[5]    # Index finger base (for reference)
        
        # Calculate raw screen coordinates from index finger
        cx = int(index_tip.x * w)
        cy = int(index_tip.y * h)
        
        # Map to screen with enhanced sensitivity zones
        # Create a "dead zone" at edges to prevent cursor from getting stuck
        edge_margin = 0.05  # 5% margin
        usable_w = w * (1 - 2 * edge_margin)
        usable_h = h * (1 - 2 * edge_margin)
        
        # Normalize to usable area
        norm_x = max(0, min(1, (cx - w * edge_margin) / usable_w))
        norm_y = max(0, min(1, (cy - h * edge_margin) / usable_h))
        
        # Apply sensitivity scaling
        target_x = int(norm_x * self.screen_w)
        target_y = int(norm_y * self.screen_h)
        
        # Detect precision mode
        self.precision_mode = self.detect_precision_mode(target_x, target_y)
        
        # Apply smart smoothing
        self.smooth_x, self.smooth_y = self.apply_smart_smoothing(target_x, target_y)
        
        # Update mouse position with throttling
        current_time = time.time()
        if current_time - self.last_mouse_move_time > self.mouse_move_delay:
            try:
                pyautogui.moveTo(self.smooth_x, self.smooth_y, duration=0, _pause=False)
                self.last_mouse_move_time = current_time
            except pyautogui.FailSafeException:
                pass
        
        # Pinch detection for clicking
        is_pinching = self.is_pinching(thumb_tip, index_tip, frame.shape)
        
        # Handle clicking with debouncing
        if is_pinching and not self.is_clicking:
            if current_time - self.click_start_time > self.debounce_time:
                try:
                    pyautogui.mouseDown(_pause=False)
                    self.is_clicking = True
                    self.click_start_time = current_time
                except pyautogui.FailSafeException:
                    pass
        elif not is_pinching and self.is_clicking:
            try:
                pyautogui.mouseUp(_pause=False)
                self.is_clicking = False
            except pyautogui.FailSafeException:
                pass
        
        # Visual feedback
        if self.draw_landmarks:
            # Draw hand skeleton
            self.mpDraw.draw_landmarks(
                frame, hand_landmarks, self.mpHands.HAND_CONNECTIONS,
                landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                    color=(0, 255, 0), thickness=1, circle_radius=2
                ),
                connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                    color=(0, 255, 0), thickness=1
                )
            )
            
            # Highlight thumb and index finger
            thumb_px = (int(thumb_tip.x * w), int(thumb_tip.y * h))
            index_px = (int(index_tip.x * w), int(index_tip.y * h))
            
            # Draw connection line between thumb and index
            color = (0, 0, 255) if is_pinching else (255, 0, 0)
            cv2.line(frame, thumb_px, index_px, color, 2)
            
            # Draw circles on thumb and index
            cv2.circle(frame, thumb_px, 5, (255, 255, 0), -1)  # Yellow thumb
            cv2.circle(frame, index_px, 5, (0, 255, 255), -1)  # Cyan index
        
        # Debug information
        if self.show_debug:
            debug_info = [
                f"Pinch: {'YES' if is_pinching else 'NO'}",
                f"Click: {'ON' if self.is_clicking else 'OFF'}",
                f"Precision: {'ON' if self.precision_mode else 'OFF'}",
                f"Mouse: ({self.smooth_x}, {self.smooth_y})"
            ]
            
            for i, info in enumerate(debug_info):
                cv2.putText(frame, info, (10, 60 + i * 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def calculate_fps(self):
        """Calculate and return current FPS"""
        self.fps_counter += 1
        elapsed_time = time.time() - self.fps_start_time
        
        if elapsed_time >= 1.0:
            fps = self.fps_counter / elapsed_time
            self.fps_counter = 0
            self.fps_start_time = time.time()
            return fps
        return None

    def run(self):
        """Main execution loop"""
        print("Starting Precision Hand Mouse Controller...")
        print("Controls:")
        print("  - Point with INDEX FINGER to move cursor")
        print("  - PINCH thumb and index finger to click")
        print("  - Release pinch to unclick")
        print("  - Small movements auto-enable precision mode")
        print("  - 'q' to quit, 'l' to toggle landmarks, 'd' to toggle debug")
        
        while True:
            ret, frame = self.capture.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Process every nth frame for performance
            if self.skip_frames % self.process_every_n_frames == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = self.hands.process(rgb_frame)
                
                if result.multi_hand_landmarks:
                    for hand_landmarks in result.multi_hand_landmarks:
                        self.process_hand(frame, hand_landmarks)
            
            self.skip_frames += 1
            
            # Display FPS and mode info
            fps = self.calculate_fps()
            if fps:
                color = (0, 255, 255) if self.precision_mode else (255, 255, 255)
                mode_text = " [PRECISION]" if self.precision_mode else ""
                cv2.putText(frame, f'FPS: {fps:.1f}{mode_text}', (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Click status indicator
            if self.is_clicking:
                frame_height = frame.shape[0]
                cv2.putText(frame, 'CLICKING', (10, frame_height - 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Precision Hand Mouse', frame)
            
            # Handle controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):
                self.draw_landmarks = not self.draw_landmarks
                print(f"Landmarks: {'ON' if self.draw_landmarks else 'OFF'}")
            elif key == ord('d'):
                self.show_debug = not self.show_debug
                print(f"Debug info: {'ON' if self.show_debug else 'OFF'}")
        
        self.cleanup()

    def cleanup(self):
        """Clean up resources"""
        # Release any held mouse buttons
        if self.is_clicking:
            try:
                pyautogui.mouseUp(_pause=False)
            except pyautogui.FailSafeException:
                pass
        
        self.capture.release()
        cv2.destroyAllWindows()
        print("Precision hand mouse stopped.")


if __name__ == "__main__":
    controller = PrecisionHandMouseController(draw_landmarks=True, show_debug=False)
    controller.run()