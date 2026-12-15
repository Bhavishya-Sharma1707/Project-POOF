"""Webcam teleport effect. Python 3.11; see README.md."""
import argparse
import math
import time
from collections import deque
from contextlib import nullcontext

import cv2
import mediapipe as mp
import numpy as np
import pyvirtualcam

# Seconds; change these to taste.
SHIMMER = 0.32
FADE_OUT = 0.22
FADE_IN = 0.38
COOLDOWN = 3.0
CAPTURE_DELAY = 4.0
WAVE_WINDOW = 1.65
WAVE_DISTANCE = 0.055  # fraction of frame width per stroke
WAVE_STROKES = 3     # three alternating strokes (two reversals)
MASK_LOW, MASK_HIGH = 0.20, 0.75
OUT_TIME = SHIMMER + FADE_OUT

class Wave:
    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = self.extreme = None
        self.direction = 0
        self.strokes = deque()
        self.last_seen = None
        self.label = None

    def update(self, x, label, now):
        if self.last_seen is None or now - self.last_seen > 0.25 or label != self.label:
            self.reset()
        self.last_seen, self.label = now, label
        if self.anchor is None:
            self.anchor = self.extreme = x
            return False
        if self.direction == 0:
            delta = x - self.anchor
            if abs(delta) >= WAVE_DISTANCE:
                self.direction = 1 if delta > 0 else -1
                self.extreme = x
                self.strokes.append(now)
        elif (x - self.extreme) * self.direction > 0:
            self.extreme = x
        elif (self.extreme - x) * self.direction >= WAVE_DISTANCE:
            self.direction *= -1
            self.extreme = x
            self.strokes.append(now)
        while self.strokes and now - self.strokes[0] > WAVE_WINDOW:
            self.strokes.popleft()
        if len(self.strokes) >= WAVE_STROKES:
            self.reset()
            return True
        return False

def open_palm(hand, aspect):
    p = np.array([(l.x * aspect, l.y) for l in hand.landmark])
    # All four non-thumb fingers must be extended away from the wrist.
    return all(np.linalg.norm(p[t] - p[0]) >
               1.15 * np.linalg.norm(p[t-2] - p[0])
               for t in (8, 12, 16, 20))

def ease(x):
    x = float(np.clip(x, 0, 1))
    return x*x*(3-2*x)

class Teleport:
    """Toggle visibility; never automatically return from the hidden state."""
    def __init__(self):
        self.hidden = False
        self.start = None
        self.ready_at = 0.0

    def ready(self, now):
        return self.start is None and now >= self.ready_at

    def trigger(self, now):
        if self.ready(now):
            self.start = now
            return True
        return False

    def tick(self, now):
        duration = FADE_IN if self.hidden else OUT_TIME
        if self.start is not None and now-self.start >= duration:
            self.hidden = not self.hidden
            self.start = None
            self.ready_at = now + COOLDOWN

def phase(t, appearing):
    """Person opacity, shimmer strength and ripple radius progress."""
    if appearing:
        p = ease(t/FADE_IN)
        return p, math.sin(math.pi*p), p
    if t < SHIMMER:
        return 1., ease(t/SHIMMER), t/SHIMMER
    p = ease((t-SHIMMER)/FADE_OUT)
    return 1-p, 1-p, 0.7+0.3*p

def render(frame, bg, mask, elapsed, appearing):
    opacity, strength, radius = phase(elapsed, appearing)
    if opacity == 0 and strength == 0:
        return bg.copy()
    a = np.clip((mask - MASK_LOW)/(MASK_HIGH-MASK_LOW), 0, 1)
    a = cv2.GaussianBlur(a, (5,5), 0)
    matte = a[..., None] * opacity
    # Composite a live foreground onto the frozen empty room.
    out = frame.astype(np.float32)*matte + bg.astype(np.float32)*(1-matte)
    if strength > 0:
        h,w = a.shape
        binary = (a > 0.45).astype(np.uint8)
        kernel = np.ones((9,9), np.uint8)
        rim = cv2.dilate(binary,kernel).astype(np.float32)-cv2.erode(binary,kernel).astype(np.float32)
        halo = cv2.GaussianBlur(rim, (0,0), 7)
        ys,xs = np.where(binary)
        ring = np.zeros_like(a)
        if len(xs):
            cx,cy = int((xs.min()+xs.max())/2), int((ys.min()+ys.max())/2)
            rx = max(20, int((xs.max()-xs.min())/2*(0.65+0.65*radius)))
            ry = max(20, int((ys.max()-ys.min())/2*(0.65+0.65*radius)))
            cv2.ellipse(ring,(cx,cy),(rx,ry),0,0,360,1.,3,cv2.LINE_AA)
            ring = cv2.GaussianBlur(ring,(0,0),3)
        # BGR: bright cyan-blue glow with a soft outer halo.
        glow = np.clip((0.65*rim+0.9*halo+0.65*ring)*strength,0,1)
        color = np.array([255.,195.,65.],dtype=np.float32)
        out = out*(1-glow[...,None]) + color*glow[...,None]
        # A moving blue shimmer band through the person silhouette.
        y = np.arange(h,dtype=np.float32)[:,None]/max(h-1,1)
        band = np.exp(-((y-radius)/0.07)**2)*a*strength*0.40
        out = out*(1-band[...,None])+color*band[...,None]
    return np.ascontiguousarray(np.clip(out,0,255).astype(np.uint8))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--height',type=int,default=480)
    parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--preview-only',action='store_true')
    parser.add_argument('--no-mirror',action='store_true',help='Disable mirrored camera output')
    args = parser.parse_args()
    if min(args.width,args.height,args.fps) <= 0 or args.width%2 or args.height%2:
        parser.error('Use positive FPS and positive even dimensions.')
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam. Close other camera apps or try --camera 1.')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
        cap.set(cv2.CAP_PROP_FPS,args.fps)
        cam_ctx = nullcontext(None) if args.preview_only else pyvirtualcam.Camera(
            width=args.width,height=args.height,fps=args.fps,
            fmt=pyvirtualcam.PixelFormat.BGR,backend='obs')
        wave = Wave()
        bg = None
        due = None
        teleport = Teleport()
        require_release = False
        released_since = None
        notice, notice_until = '',0.
        with cam_ctx as cam, mp.solutions.hands.Hands(max_num_hands=1,
                model_complexity=0,min_detection_confidence=0.65,
                min_tracking_confidence=0.65) as hands, \
                mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as segment:
            print('Preview only' if cam is None else 'Virtual camera: '+cam.device)
            print('B = capture background after countdown; T = test; Q = quit')
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Webcam stopped delivering frames.')
                frame = cv2.resize(frame,(args.width,args.height))
                if not args.no_mirror:
                    frame = cv2.flip(frame,1)
                rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                now = time.monotonic()
                teleport.tick(now)
                if due is not None and now >= due:
                    mask = segment.process(rgb).segmentation_mask
                    if mask is not None and np.mean(mask > 0.5) < 0.025:
                        bg = frame.copy()
                        notice = 'Background saved! Return to frame.'
                    else:
                        notice = 'Person detected / capture failed. Press B and leave frame.'
                    notice_until = now+4
                    due = None
                    teleport.ready_at = now+1
                    wave.reset()
                ready = bg is not None and due is None and teleport.ready(now)
                # Always use the real webcam for gesture detection, even when
                # meeting participants see only the empty-room background.
                if bg is not None and due is None:
                    small = cv2.resize(rgb,(320, max(1,round(320*args.height/args.width))))
                    result = hands.process(small)
                    palm = bool(result.multi_hand_landmarks) and open_palm(
                        result.multi_hand_landmarks[0],args.width/args.height)
                    if require_release:
                        if not palm:
                            if released_since is None:
                                released_since = now
                            elif now-released_since >= 0.25:
                                require_release = False
                        else:
                            released_since = None
                        wave.reset()
                    elif ready and palm:
                        hand = result.multi_hand_landmarks[0]
                        x = float(np.mean([hand.landmark[i].x for i in (0,5,9,13,17)]))
                        label = result.multi_handedness[0].classification[0].label
                        if wave.update(x,label,now):
                            teleport.trigger(now)
                            require_release = True
                            released_since = None
                    else:
                        wave.reset()
                else:
                    wave.reset()
                output = bg.copy() if teleport.hidden and bg is not None else frame
                if teleport.start is not None:
                    mask = segment.process(rgb).segmentation_mask
                    if mask is None:
                        mask = np.ones(frame.shape[:2],dtype=np.float32)
                    output = render(frame,bg,mask,now-teleport.start,teleport.hidden)
                if cam is not None:
                    cam.send(np.ascontiguousarray(output))
                # UI is drawn only on a separate preview; meetings see clean video.
                preview = output.copy()
                if due is not None:
                    status = f'Leave frame: capture in {max(0,math.ceil(due-now))}s'
                elif teleport.start is not None:
                    status = 'REAPPEARING' if teleport.hidden else 'VANISHING'
                elif now < notice_until:
                    status = notice
                elif bg is None:
                    status = 'Press B to capture empty room'
                elif now < teleport.ready_at:
                    status = f'Cooldown: {teleport.ready_at-now:.1f}s'
                else:
                    status = ('HIDDEN - ' if teleport.hidden else 'VISIBLE - ') + ('lower hand to rearm' if require_release else 'wave to toggle')
                cv2.rectangle(preview,(0,0),(args.width,50),(15,15,15),-1)
                cv2.putText(preview,status,(7,19),cv2.FONT_HERSHEY_SIMPLEX,0.42,(80,240,255),1,cv2.LINE_AA)
                cv2.putText(preview,'B Background | T Test | Q Quit',(7,40),cv2.FONT_HERSHEY_SIMPLEX,0.48,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('Teleport - local preview',preview)
                key = cv2.waitKey(1)&0xff
                if key in (ord('q'),27):
                    break
                if key == ord('b') and teleport.start is None:
                    due = time.monotonic()+CAPTURE_DELAY
                    wave.reset()
                if key == ord('t') and ready and due is None and teleport.start is None:
                    teleport.trigger(time.monotonic())
                    require_release = True
                    released_since = None
                    wave.reset()
                if cam is not None:
                    cam.sleep_until_next_frame()
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()


