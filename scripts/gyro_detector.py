"""Real-time gyroscope velocity-based detector for Smarting24 LSL stream.

This script connects to an LSL stream containing gyroscope data (3-axis angular velocity),
detects head movements (left/right/forward/backward), and sends WASD key presses.

SMARTING24 DEVICE ORIENTATION (worn on back of head):
- Dimensions: ~50mm x 40mm x 15mm 
- When worn normally with USB port facing down:
  - X-axis: Roll (head tilt left/right - ear to shoulder)
  - Y-axis: Pitch (head tilt forward/backward - chin to chest)  
  - Z-axis: Yaw (head rotation left/right - looking left/right)

VELOCITY-BASED DETECTION:
- Uses angular velocity directly (deg/s) instead of integrated angles
- Prevents re-triggering: Once a direction is detected, it won't trigger again
  until velocity drops below return threshold (prevents spam)
- Baseline calibration removes drift/bias

WASD MAPPING (customizable):
  W = Forward (head tilt forward, Y-axis positive velocity)
  S = Backward (head tilt backward, Y-axis negative velocity)
  A = Left (head tilt left, X-axis negative velocity)
  D = Right (head tilt right, X-axis positive velocity)

Example usage:
  python scripts\\gyro_detector.py --vel-forward 80 --vel-back 80 --vel-left 100 --vel-right 100 --vel-return 20 --scale-factor 1.0

All parameters are customizable via command line arguments.
--vel-forward 80      # Forward threshold (Y+ velocity, deg/s)
--vel-backward 80     # Backward threshold (Y- velocity, deg/s)
--vel-left 100        # Left threshold (X- velocity, deg/s)
--vel-right 100       # Right threshold (X+ velocity, deg/s)
--vel-return 20       # Must drop below this to unlock
--scale-factor 1.0    # Convert raw to deg/s
--calibration-duration 2.0
--smoothing-window 5  # Samples to average
--key-mapping "forward:w,backward:s,left:a,right:d"
--output-keys         # Actually send keypresses
--verbose             # Show velocity details
"""
import time
import argparse
from pathlib import Path
import sys
from typing import List, Tuple, Optional
from collections import deque

import numpy as np
from pylsl import StreamInlet, resolve_byprop

try:
    from pynput.keyboard import Controller as KBController, Key, Listener
    _kb = KBController()
    _keyboard_available = True
except Exception:
    _kb = None
    _keyboard_available = False
    print("Warning: pynput not available. Install with: pip install pynput")


class VelocityDetector:
    """Velocity-based gyroscope detector with hysteresis to prevent re-triggering."""
    
    def __init__(self, 
                 # Velocity thresholds for each direction (deg/s)
                 vel_forward: float = 80.0,
                 vel_backward: float = 80.0,
                 vel_left: float = 100.0,
                 vel_right: float = 100.0,
                 # Return threshold - velocity must drop below this to re-enable detection
                 vel_return: float = 20.0,
                 # Deadzone - minimum velocity to consider as movement (filters noise)
                 deadzone_x: float = 5.0,
                 deadzone_y: float = 5.0,
                 deadzone_z: float = 5.0,
                 # Scale factor to convert raw values to deg/s
                 scale_factor: float = 1.0,
                 # Calibration duration
                 calibration_duration: float = 2.0,
                 # Smoothing window for velocity (number of samples)
                 smoothing_window: int = 5,
                 # Enable automatic drift correction (slowly adjusts baseline when stationary)
                 enable_drift_correction: bool = False,
                 # Axis inversions (flip polarity if directions are reversed)
                 invert_x: bool = False,
                 invert_y: bool = False,
                 invert_z: bool = False):
        
        self.vel_forward = vel_forward
        self.vel_backward = vel_backward
        self.vel_left = vel_left
        self.vel_right = vel_right
        self.vel_return = vel_return
        self.deadzone_x = deadzone_x
        self.deadzone_y = deadzone_y
        self.deadzone_z = deadzone_z
        self.scale_factor = scale_factor
        self.calibration_duration = calibration_duration
        self.smoothing_window = smoothing_window
        self.drift_correction_enabled = enable_drift_correction
        self.invert_x = invert_x
        self.invert_y = invert_y
        self.invert_z = invert_z
        
        # Saturation detection - ignore corrupted samples from LSL stream
        # Typical gyro raw values are -10000 to +10000, saturation is > 30000
        self.saturation_threshold = 30000.0  # If any axis exceeds this (raw), sample is corrupted
        self.last_valid_sample = None
        self.saturation_count = 0
        self.sample_debug_count = 0  # For initial debugging
        
        # Baseline (average at rest) - subtract from raw values
        self.baseline = np.array([0.0, 0.0, 0.0])
        self.baseline_initialized = False
        
        # Calibration
        self.is_calibrating = False
        self.calibration_samples = []
        
        # Smoothing buffer for velocity
        self.velocity_buffer = deque(maxlen=smoothing_window)
        
        # Drift correction buffer - tracks recent low-velocity samples to update baseline
        self.drift_correction_buffer = deque(maxlen=100)
        self.drift_update_threshold = 10.0  # Only update baseline if velocity < this (deg/s)
        
        # Stationary detection - auto re-zero when no movement detected
        self.stationary_threshold = 2.0  # deg/s - if all axes below this, consider stationary
        self.stationary_buffer = deque(maxlen=50)  # Track recent velocities to detect stillness
        self.is_stationary = False
        self.stationary_count = 0
        self.stationary_required = 25  # Number of consecutive stationary samples needed
        
        # State tracking - which directions are currently "locked out"
        # Once triggered, direction stays locked until velocity returns to baseline
        self.direction_active = {
            'forward': False,
            'backward': False,
            'left': False,
            'right': False
        }
        
    def start_calibration(self):
        """Begin calibration - device should be stationary."""
        self.is_calibrating = True
        self.calibration_samples = []
        # RESET baseline to zero - this ensures recalibration works properly
        self.baseline = np.array([0.0, 0.0, 0.0])
        self.baseline_initialized = False
        # Clear all buffers to start fresh
        self.velocity_buffer.clear()
        self.drift_correction_buffer.clear()
        self.stationary_buffer.clear()
        # Reset stationary detection
        self.stationary_count = 0
        self.is_stationary = False
        # Reset all active states
        for key in self.direction_active:
            self.direction_active[key] = False
        print("\n" + "="*60)
        print("CALIBRATION STARTED")
        print(f"   Keep device STILL at desired ZERO position for {self.calibration_duration} seconds...")
        print("="*60)
        
    def add_calibration_sample(self, gyro_sample: np.ndarray):
        """Add sample during calibration."""
        # Apply scale factor first, then store for baseline calculation
        scaled_sample = gyro_sample * self.scale_factor
        self.calibration_samples.append(scaled_sample.copy())
        
    def finish_calibration(self, sfreq: float):
        """Complete calibration and compute baseline."""
        if len(self.calibration_samples) >= int(self.calibration_duration * sfreq * 0.8):
            self.baseline = np.mean(self.calibration_samples, axis=0)
            self.baseline_initialized = True
            self.is_calibrating = False
            
            # Show some raw samples for debugging
            if len(self.calibration_samples) > 0:
                sample_raw = self.calibration_samples[0] / self.scale_factor  # Reverse scale to show raw
                print(f"\n  DEBUG - Sample raw value: X={sample_raw[0]:.2f}, Y={sample_raw[1]:.2f}, Z={sample_raw[2]:.2f}")
            
            print("\n" + "="*60)
            print("CALIBRATION COMPLETE - ZERO REFERENCE SET")
            print(f"  Baseline (scaled): X={self.baseline[0]:.2f}, Y={self.baseline[1]:.2f}, Z={self.baseline[2]:.2f}")
            print(f"\n  Current position = ZERO reference")
            print(f"  All velocities measured as DIFFERENCE from this point")
            print(f"\n  Velocity Thresholds (deg/s):")
            print(f"    Forward:  {self.vel_forward:>6.1f}")
            print(f"    Backward: {self.vel_backward:>6.1f}")
            print(f"    Left:     {self.vel_left:>6.1f}")
            print(f"    Right:    {self.vel_right:>6.1f}")
            print(f"    Return:   {self.vel_return:>6.1f}")
            print(f"\n  Deadzones (deg/s):")
            print(f"    X-axis:   {self.deadzone_x:>6.1f}")
            print(f"    Y-axis:   {self.deadzone_y:>6.1f}")
            print(f"    Z-axis:   {self.deadzone_z:>6.1f}")
            print(f"\n  Scale Factor: {self.scale_factor}")
            print(f"  Drift Correction: {'ENABLED' if self.drift_correction_enabled else 'DISABLED'}")
            print("="*60)
            print("Ready! Tilt your head to send commands.")
            print("Press 'R' to recalibrate to NEW zero position, 'Q' to quit.\n")
            return True
        else:
            print("⚠ Not enough calibration samples, retrying...")
            self.is_calibrating = False
            return False
            
    def process_sample(self, gyro_sample: np.ndarray) -> Tuple[Optional[str], np.ndarray]:
        """
        Process gyro sample and detect direction.
        
        Args:
            gyro_sample: Raw 3-axis gyro data [X, Y, Z]
            
        Returns:
            (direction, corrected_velocity) where direction is 'forward', 'backward', 'left', 'right', or None
        """
        # DEBUG: Show first 5 raw samples to verify channels are correct
        if self.sample_debug_count < 5:
            print(f"DEBUG Raw sample #{self.sample_debug_count + 1}: X={gyro_sample[0]:.2f}, Y={gyro_sample[1]:.2f}, Z={gyro_sample[2]:.2f}")
            self.sample_debug_count += 1
            if self.sample_debug_count == 5:
                print("(Debug output complete - should see small values if gyro channels correct)\n")
        
        # SATURATION CHECK: Detect corrupted samples from LSL stream
        # When EEG channels saturate, they corrupt the gyro channels too
        if np.any(np.abs(gyro_sample) > self.saturation_threshold):
            self.saturation_count += 1
            if self.saturation_count == 1:
                print(f"\n⚠️  SATURATION DETECTED - Ignoring corrupted samples...")
                print(f"    Raw values: X={gyro_sample[0]:.1f}, Y={gyro_sample[1]:.1f}, Z={gyro_sample[2]:.1f}")
            # Return last valid velocity (or zero if none)
            if self.last_valid_sample is not None:
                return None, self.last_valid_sample
            else:
                return None, np.array([0.0, 0.0, 0.0])
        else:
            # Valid sample - reset saturation counter
            if self.saturation_count > 0:
                print(f"✓ Saturation cleared after {self.saturation_count} corrupted samples\n")
                self.saturation_count = 0
        
        # Apply scale factor first, then subtract baseline (baseline is in scaled units)
        scaled = gyro_sample * self.scale_factor
        corrected = scaled - self.baseline
        
        # Add to smoothing buffer
        self.velocity_buffer.append(corrected.copy())
        
        # Compute smoothed velocity (average over buffer)
        if len(self.velocity_buffer) >= self.smoothing_window:
            smoothed_vel = np.mean(list(self.velocity_buffer), axis=0)
        else:
            smoothed_vel = corrected
        
        # STATIONARY DETECTION: Check if device has stopped moving
        # If no movement detected, automatically update baseline to current position (auto re-zero)
        vel_magnitude = np.linalg.norm(smoothed_vel)
        self.stationary_buffer.append(vel_magnitude)
        
        # Check if device is stationary (all recent velocities are low)
        if len(self.stationary_buffer) >= 10:
            recent_velocities = list(self.stationary_buffer)[-10:]
            max_recent_vel = max(recent_velocities)
            
            if max_recent_vel < self.stationary_threshold:
                self.stationary_count += 1
                
                # If stationary for enough samples, update baseline to current position
                if self.stationary_count >= self.stationary_required:
                    if not self.is_stationary:
                        # Just became stationary - update baseline to lock in new position
                        self.baseline = scaled.copy()
                        self.is_stationary = True
                        # Recalculate corrected velocity with new baseline
                        corrected = scaled - self.baseline
                        # Clear buffers
                        self.velocity_buffer.clear()
                        self.velocity_buffer.append(corrected.copy())
                        smoothed_vel = corrected
            else:
                # Movement detected
                self.stationary_count = 0
                self.is_stationary = False
        
        # Continuous drift correction: if velocity is very low (device likely stationary),
        # slowly update baseline to compensate for sensor drift
        if self.drift_correction_enabled:
            if vel_magnitude < self.drift_update_threshold:
                # Device is stationary - track the raw scaled value for baseline update
                self.drift_correction_buffer.append(scaled.copy())
                
                # Update baseline every 50 samples when stationary
                if len(self.drift_correction_buffer) >= 50:
                    # Use exponential moving average to slowly adjust baseline
                    recent_baseline = np.mean(list(self.drift_correction_buffer), axis=0)
                    alpha = 0.05  # Slow adaptation rate
                    self.baseline = self.baseline * (1 - alpha) + recent_baseline * alpha
            
        # Extract axis velocities
        # AXIS MAPPING for Smarting24 (worn on back of head):
        vel_x = smoothed_vel[0]  # X-axis: Roll (left/right tilt)
        vel_y = smoothed_vel[1]  # Y-axis: Pitch (forward/backward tilt)
        vel_z = smoothed_vel[2]  # Z-axis: Yaw (rotation) - NOT USED for WASD
        
        # Apply axis inversions if needed
        if self.invert_x:
            vel_x = -vel_x
        if self.invert_y:
            vel_y = -vel_y
        if self.invert_z:
            vel_z = -vel_z
        
        # AUTO-RESET: If velocity exceeds double the threshold, reset that axis baseline
        # This prevents getting stuck in extreme positions
        if abs(vel_x) > max(self.vel_left, self.vel_right) * 2.0:
            # Extreme X velocity - reset X baseline to current position
            self.baseline[0] = scaled[0]
            vel_x = 0.0
            self.direction_active['left'] = False
            self.direction_active['right'] = False
            print(f"[AUTO-RESET X-axis: {scaled[0]:.2f}]")
            
        if abs(vel_y) > max(self.vel_forward, self.vel_backward) * 2.0:
            # Extreme Y velocity - reset Y baseline to current position
            self.baseline[1] = scaled[1]
            vel_y = 0.0
            self.direction_active['forward'] = False
            self.direction_active['backward'] = False
            print(f"[AUTO-RESET Y-axis: {scaled[1]:.2f}]")
        
        # Apply deadzones - ignore velocities below noise threshold
        # ALSO: If within deadzone, immediately unlock ALL directions (instant return to rest)
        within_deadzone_x = abs(vel_x) < self.deadzone_x
        within_deadzone_y = abs(vel_y) < self.deadzone_y
        within_deadzone_z = abs(vel_z) < self.deadzone_z
        
        if within_deadzone_x:
            vel_x = 0.0
            # Instantly unlock left/right when returning to deadzone
            self.direction_active['left'] = False
            self.direction_active['right'] = False
            
        if within_deadzone_y:
            vel_y = 0.0
            # Instantly unlock forward/backward when returning to deadzone
            self.direction_active['forward'] = False
            self.direction_active['backward'] = False
            
        if within_deadzone_z:
            vel_z = 0.0
        
        detected_direction = None
        
        # Check each direction and update lock state
        
        # FORWARD: Y-axis positive velocity (head tilts forward)
        if vel_y > self.vel_forward:
            if not self.direction_active['forward']:
                detected_direction = 'forward'
                self.direction_active['forward'] = True
        elif abs(vel_y) < self.vel_return and not within_deadzone_y:
            # Unlock if dropped below return threshold (but not already unlocked by deadzone)
            self.direction_active['forward'] = False
            
        # BACKWARD: Y-axis negative velocity (head tilts backward)
        if vel_y < -self.vel_backward:
            if not self.direction_active['backward']:
                detected_direction = 'backward'
                self.direction_active['backward'] = True
        elif abs(vel_y) < self.vel_return and not within_deadzone_y:
            self.direction_active['backward'] = False
            
        # LEFT: X-axis negative velocity (head tilts left)
        if vel_x < -self.vel_left:
            if not self.direction_active['left']:
                detected_direction = 'left'
                self.direction_active['left'] = True
        elif abs(vel_x) < self.vel_return and not within_deadzone_x:
            self.direction_active['left'] = False
            
        # RIGHT: X-axis positive velocity (head tilts right)
        if vel_x > self.vel_right:
            if not self.direction_active['right']:
                detected_direction = 'right'
                self.direction_active['right'] = True
        elif abs(vel_x) < self.vel_return and not within_deadzone_x:
            self.direction_active['right'] = False
        
        # Store last valid velocity for saturation handling
        self.last_valid_sample = smoothed_vel.copy()
        
        return detected_direction, smoothed_vel


def send_keypress(direction: str, key_map: dict):
    """Send a single keypress for the detected direction."""
    if not _keyboard_available:
        return
        
    key = key_map.get(direction)
    if key:
        try:
            _kb.press(key)
            _kb.release(key)
            print(f">>> {direction.upper():9s} detected -> Key '{key}' pressed")
        except Exception as e:
            print(f"Error sending key: {e}")


def parse_channel_indices(channels_arg: str) -> List[int]:
    """Parse comma-separated channel indices."""
    return [int(x.strip()) for x in channels_arg.split(',')]


def parse_key_mapping(mapping_arg: str) -> dict:
    """
    Parse key mapping string.
    
    Format: "forward:w,backward:s,left:a,right:d"
    """
    mapping = {}
    for pair in mapping_arg.split(','):
        direction, key = pair.split(':')
        mapping[direction.strip()] = key.strip()
    return mapping


def on_key_press(key, detector: VelocityDetector):
    """Keyboard listener callback."""
    try:
        # Handle 'r' or 'R' for recalibration
        if hasattr(key, 'char') and key.char and key.char.lower() == 'r':
            detector.start_calibration()
        # Handle 'q' or 'Q' to quit
        elif hasattr(key, 'char') and key.char and key.char.lower() == 'q':
            print("\n[Quit requested]")
            return False  # Stop listener
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="Gyroscope velocity-based detector for Smarting24")
    
    # Stream parameters
    ap.add_argument('--sfreq', type=float, default=0.0, 
                    help='Sampling rate (Hz). If 0, auto-detect from stream')
    ap.add_argument('--gyro-channels', type=str, default='0,1,2',
                    help='Gyroscope channel indices as CSV (e.g., "0,1,2")')
    ap.add_argument('--stream-type', type=str, default='EEG',
                    help='LSL stream type to connect to (default: EEG)')
    
    # Velocity thresholds (deg/s)
    ap.add_argument('--vel-forward', type=float, default=80.0,
                    help='Velocity threshold for forward tilt (deg/s)')
    ap.add_argument('--vel-backward', type=float, default=80.0,
                    help='Velocity threshold for backward tilt (deg/s)')
    ap.add_argument('--vel-left', type=float, default=100.0,
                    help='Velocity threshold for left tilt (deg/s)')
    ap.add_argument('--vel-right', type=float, default=100.0,
                    help='Velocity threshold for right tilt (deg/s)')
    ap.add_argument('--vel-return', type=float, default=20.0,
                    help='Return threshold - velocity must drop below this to unlock (deg/s)')
    
    # Deadzone thresholds (noise filtering)
    ap.add_argument('--deadzone-x', type=float, default=5.0,
                    help='Deadzone for X-axis - ignores velocity below this (deg/s)')
    ap.add_argument('--deadzone-y', type=float, default=5.0,
                    help='Deadzone for Y-axis - ignores velocity below this (deg/s)')
    ap.add_argument('--deadzone-z', type=float, default=5.0,
                    help='Deadzone for Z-axis - ignores velocity below this (deg/s)')
    
    # Processing parameters
    ap.add_argument('--scale-factor', type=float, default=1.0,
                    help='Scale factor to convert raw values to deg/s')
    ap.add_argument('--calibration-duration', type=float, default=2.0,
                    help='Calibration duration in seconds')
    ap.add_argument('--smoothing-window', type=int, default=5,
                    help='Number of samples to average for velocity smoothing')
    ap.add_argument('--enable-drift-correction', action='store_true',
                    help='Enable automatic drift correction (adjusts baseline when stationary)')
    
    # Axis inversions
    ap.add_argument('--invert-x', action='store_true',
                    help='Invert X-axis polarity (flip left/right)')
    ap.add_argument('--invert-y', action='store_true',
                    help='Invert Y-axis polarity (flip forward/backward)')
    ap.add_argument('--invert-z', action='store_true',
                    help='Invert Z-axis polarity (flip rotation)')
    
    # Key mapping
    ap.add_argument('--key-mapping', type=str, default='forward:w,backward:s,left:a,right:d',
                    help='Key mapping (e.g., "forward:w,backward:s,left:a,right:d")')
    ap.add_argument('--output-keys', action='store_true',
                    help='Enable keyboard output (default: disabled, just prints)')
    
    # Debug options
    ap.add_argument('--verbose', action='store_true',
                    help='Print detailed velocity information')
    
    args = ap.parse_args()
    
    # Parse key mapping
    key_map = parse_key_mapping(args.key_mapping)
    
    # Parse gyro channel indices
    gyro_channels = parse_channel_indices(args.gyro_channels)
    if len(gyro_channels) != 3:
        print(f"Error: Expected 3 gyro channels, got {len(gyro_channels)}")
        return
    
    # Find LSL stream
    print(f"Looking for LSL stream (type='{args.stream_type}')...")
    streams = resolve_byprop('type', args.stream_type, timeout=5.0)
    if not streams:
        print(f"Error: No LSL stream of type '{args.stream_type}' found")
        return
    
    stream_info = streams[0]
    print(f"Found stream: {stream_info.name()}")
    print(f"  Channels: {stream_info.channel_count()}")
    print(f"  Sampling rate: {stream_info.nominal_srate()} Hz")
    
    # Get sampling rate
    sfreq = args.sfreq if args.sfreq > 0 else stream_info.nominal_srate()
    if sfreq <= 0:
        print("Error: Could not determine sampling rate")
        return
    print(f"  Using sfreq: {sfreq} Hz")
    
    # Create inlet
    inlet = StreamInlet(stream_info, max_buflen=int(sfreq * 2))
    
    # Create detector
    detector = VelocityDetector(
        vel_forward=args.vel_forward,
        vel_backward=args.vel_backward,
        vel_left=args.vel_left,
        vel_right=args.vel_right,
        vel_return=args.vel_return,
        deadzone_x=args.deadzone_x,
        deadzone_y=args.deadzone_y,
        deadzone_z=args.deadzone_z,
        scale_factor=args.scale_factor,
        calibration_duration=args.calibration_duration,
        smoothing_window=args.smoothing_window,
        enable_drift_correction=args.enable_drift_correction,
        invert_x=args.invert_x,
        invert_y=args.invert_y,
        invert_z=args.invert_z
    )
    
    # Start calibration
    detector.start_calibration()
    
    # Start keyboard listener if available
    if _keyboard_available:
        listener = Listener(on_press=lambda key: on_key_press(key, detector))
        listener.start()
        print("Keyboard listener active (press 'R' to recalibrate, 'Q' to quit)")
    else:
        print("Keyboard listener unavailable (pynput not installed)")
    
    print("\nStarting detection loop...\n")
    
    try:
        sample_count = 0
        while True:
            # Pull sample from LSL
            sample, timestamp = inlet.pull_sample(timeout=1.0)
            if sample is None:
                continue
            
            sample_count += 1
            
            # Extract gyro channels
            try:
                gyro_sample = np.array([sample[ch] for ch in gyro_channels])
            except IndexError:
                print(f"Error: Channel indices {gyro_channels} out of range (stream has {len(sample)} channels)")
                break
            
            # Handle calibration
            if detector.is_calibrating:
                detector.add_calibration_sample(gyro_sample)
                if len(detector.calibration_samples) >= int(detector.calibration_duration * sfreq):
                    detector.finish_calibration(sfreq)
                continue
            
            # Process sample
            direction, velocity = detector.process_sample(gyro_sample)
            
            # Print verbose info
            if args.verbose and sample_count % 50 == 0:
                print(f"Velocity: X={velocity[0]:>7.2f}, Y={velocity[1]:>7.2f}, Z={velocity[2]:>7.2f}  |  "
                      f"Active: {[k for k, v in detector.direction_active.items() if v]}")
            
            # Handle detected direction
            if direction is not None:
                if args.output_keys:
                    send_keypress(direction, key_map)
                else:
                    key = key_map.get(direction, '?')
                    print(f">>> {direction.upper():9s} detected (would send '{key}' key)")
                    
    except KeyboardInterrupt:
        print("\n\nStopped by user (Ctrl+C)")
    finally:
        if _keyboard_available:
            try:
                listener.stop()
            except:
                pass
        print("Cleanup complete.")


if __name__ == '__main__':
    main()
