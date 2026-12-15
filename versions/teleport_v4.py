"""Project BAMF V4 - silhouette-seeded procedural smoke teleportation.

Requires the same Python 3.11 / MediaPipe / OpenCV / pyvirtualcam environment
as V2/V3. Video is processed locally; the virtual camera receives clean frames.
"""
import argparse
import math
import time
from contextlib import nullcontext

import cv2
import mediapipe as mp
import numpy as np
import pyvirtualcam

# Seconds; smoke outlives the body cut. All animation uses wall-clock time.
CUT_TIME = 0.080
ARRIVAL_DELAY = 0.085
ARRIVAL_POP = 0.065
SMOKE_TAIL = 0.85
OUT_TIME = CUT_TIME + SMOKE_TAIL
IN_TIME = ARRIVAL_DELAY + ARRIVAL_POP + SMOKE_TAIL
FLASH_TIME = 0.065
COOLDOWN = 0.50
CAPTURE_DELAY = 4.0
RELEASE_TIME = 0.15
MASK_LOW, MASK_HIGH = 0.25, 0.78
MIN_PERSON_AREA = 0.006


def clamp01(x):
    return float(np.clip(x, 0., 1.))


def ease(x):
    x = clamp01(x)
    return x * x * (3. - 2. * x)


class Wave:
    """A purposeful open-palm stroke followed by a reversal.

    Time starts with the first stroke, not merely raising the palm.
    A stationary hand cannot trigger it.
    """
    def __init__(self, distance=.045, window=1.10, strokes=2):
        self.distance, self.window, self.required = distance, window, strokes
        self.reset()

    def reset(self):
        self.anchor = self.extreme = None
        self.direction = self.count = 0
        self.first = self.last_seen = None

    def update(self, x, now):
        if (self.last_seen is None or now-self.last_seen > .32 or
                (self.first is not None and now-self.first > self.window)):
            self.reset()
        self.last_seen = now
        if self.anchor is None:
            self.anchor = self.extreme = x
            return False
        if self.direction == 0:
            delta = x - self.anchor
            if abs(delta) >= self.distance:
                self.direction = 1 if delta > 0 else -1
                self.extreme = x
                self.first, self.count = now, 1
            return False
        if (x-self.extreme)*self.direction > 0:
            self.extreme = x
        elif (self.extreme-x)*self.direction >= self.distance:
            self.direction *= -1
            self.extreme = x
            self.count += 1
            if self.count >= self.required:
                self.reset()
                return True
        return False


def open_palm(hand, aspect):
    p = np.array([(l.x*aspect, l.y) for l in hand.landmark], dtype=np.float32)
    # Allow one partly bent finger, so close-up waves do not need perfection.
    return sum(np.linalg.norm(p[t]-p[0]) > 1.13*np.linalg.norm(p[t-2]-p[0])
               for t in (8, 12, 16, 20)) >= 3


class MaskTracker:
    def __init__(self):
        self.previous = None
        self.kernel = np.ones((3, 3), np.uint8)

    def reset(self):
        self.previous = None

    def update(self, probability, shape):
        if probability is None:
            self.reset()
            return None
        h, w = shape
        if probability.shape != shape:
            probability = cv2.resize(probability, (w, h), interpolation=cv2.INTER_LINEAR)
        a = np.clip((probability-MASK_LOW)/(MASK_HIGH-MASK_LOW), 0., 1.).astype(np.float32)
        if cv2.countNonZero((a > .5).astype(np.uint8)) < h*w*MIN_PERSON_AREA:
            self.reset()
            return None
        # Shrink 1 pixel, then feather across a 5-pixel kernel. High motion
        # gets more current-frame weight; stationary edges remain stable.
        a = cv2.erode(a, self.kernel, iterations=1)
        a = cv2.GaussianBlur(a, (5, 5), 1.15)
        if self.previous is not None:
            motion = np.abs(a-self.previous)
            weight = np.clip(.70 + motion*.95, .70, 1.)
            a = a*weight + self.previous*(1.-weight)
        self.previous = a
        return a


def bbox(mask):
    ys, xs = np.where(mask > .40)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1


def choose_landing(mask, old_offset, fraction):
    """Choose a different on-screen landing without wrapping or cutting off body."""
    bounds = bbox(mask)
    if bounds is None or fraction == 0:
        return 0
    w = mask.shape[1]
    x0, _, x1, _ = bounds
    # Keep all detected foreground on screen. A tiny margin is used only if
    # available; a full-width close-up may simply have no room to teleport.
    lo, hi = -x0, w-x1
    step = max(1, round(w*fraction))
    candidates = (int(np.clip(old_offset+step, lo, hi)),
                  int(np.clip(old_offset-step, lo, hi)))
    # Prefer roomier sides on the first landing. Alternate away from the
    # current location on subsequent landings, never adding cumulative drift.
    return max(candidates, key=lambda q: (abs(q-old_offset), min(q-lo, hi-q), q))


def translate(a, dx):
    """Integer horizontal shift with zero padding (no wrapping or resampling)."""
    if not dx:
        return a
    w = a.shape[1]
    out = np.zeros_like(a)
    if dx >= w or dx <= -w:
        return out
    if dx > 0:
        out[:, dx:] = a[:, :w-dx]
    else:
        out[:, :w+dx] = a[:, -dx:]
    return out


def composite(frame, bg, mask, opacity, offset, raw_if_unshifted=True):
    if opacity <= 0. or mask is None:
        return bg.copy()
    if not offset and opacity >= 1. and raw_if_unshifted:
        return frame.copy()
    a = translate(mask, offset) * opacity
    foreground = translate(frame, offset)
    return cv2.blendLinear(foreground,bg,a,1.-a)


def fractal_noise(rng, size, octaves=(4, 8, 16, 32)):
    """Fractal value noise from independent smooth random lattices, no dithering."""
    field = np.zeros((size, size), np.float32)
    amplitude, total = 1., 0.
    for resolution in octaves:
        coarse = rng.random((resolution, resolution), dtype=np.float32)
        field += amplitude*cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
        total += amplitude
        amplitude *= .56
    return np.clip(field/total, 0., 1.)


class PuffAtlas:
    """Precompute organic, soft density sprites once, then resize and drift."""
    def __init__(self, seed=319, variants=16, size=96):
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[-1:1:complex(0, size), -1:1:complex(0, size)].astype(np.float32)
        self.sprites = []
        for _ in range(variants):
            n = fractal_noise(rng, size)
            warp1 = fractal_noise(rng, size, (3, 6, 12))
            warp2 = fractal_noise(rng, size, (3, 6, 12))
            nx = x + (warp1-.5)*.42
            ny = y + (warp2-.5)*.42
            radius = np.sqrt(nx*nx+ny*ny)
            # Scalloped radial boundary: internal turbulence plus soft wisps.
            edge = np.clip((1.-radius+(n-.5)*.58)/.48, 0., 1.)
            profile = edge*edge*(3.-2.*edge)
            cloud = profile*(.24+.95*n**1.45)
            cloud *= np.clip((1.-np.sqrt(x*x+y*y))/.18, 0., 1.)
            self.sprites.append(np.ascontiguousarray(cloud.astype(np.float32)))


class Smoke:
    """Burst particles originate in the transformed silhouette, then move freely.

    All random properties are sampled once per teleport. The sprites are
    continuously advected and expanded; no frame-by-frame random flicker.
    """
    def __init__(self, mask, atlas, count, seed):
        self.h, self.w = mask.shape
        self.gh, self.gw = max(24, self.h//2), max(24, self.w//2)
        self.sx, self.sy = self.gw/self.w, self.gh/self.h
        self.atlas = atlas
        rng = np.random.default_rng(seed)
        bounds = bbox(mask)
        if bounds is None:
            raise ValueError("Smoke needs a valid foreground mask")
        x0, y0, x1, y1 = bounds
        self.center = ((x0+x1)*.5*self.sx, (y0+y1)*.5*self.sy)
        actual = (mask > .46).astype(np.uint8)
        # Stratified seeding prevents large holes in the body with a random sample.
        points = []
        divisions = max(3, int(math.sqrt(count*.96)))
        for a, b in zip(np.linspace(y0,y1,divisions+1,dtype=int)[:-1],
                        np.linspace(y0,y1,divisions+1,dtype=int)[1:]):
            for c, d in zip(np.linspace(x0,x1,divisions+1,dtype=int)[:-1],
                            np.linspace(x0,x1,divisions+1,dtype=int)[1:]):
                ys, xs = np.where(actual[a:b,c:d])
                if len(xs):
                    k = int(rng.integers(len(xs)))
                    points.append((xs[k]+c,ys[k]+a))
        ys, xs = np.where(actual)
        if not len(xs):
            ys,xs = np.where(mask > .40)
        if len(points) < count:
            pick = rng.choice(len(xs), count-len(points), replace=True)
            points.extend(zip(xs[pick],ys[pick]))
        if len(points) > count:
            points = [points[i] for i in rng.choice(len(points),count,replace=False)]
        self.particles = []
        short_body = min((x1-x0)*self.sx,(y1-y0)*self.sy)
        canvas_short=min(self.gh,self.gw)
        base = float(np.clip(short_body*.14, 5., canvas_short*.095))
        cx,cy=self.center
        for px,py in points:
            x,y=px*self.sx,py*self.sy
            radial_x=(x-cx)/max(1.,(x1-x0)*self.sx*.5)
            radial_y=(y-cy)/max(1.,(y1-y0)*self.sy*.5)
            vx=radial_x*base*rng.uniform(.65,1.9)+rng.uniform(-base*.45,base*.45)
            vy=radial_y*base*.42-base*rng.uniform(.9,2.6)
            r=base*rng.uniform(.65,1.55)
            self.particles.append((x,y,vx,vy,r,int(rng.integers(len(atlas.sprites))),
                                   rng.uniform(.72,1.25),rng.uniform(0,math.tau)))
        # A short-lived, turbulent core hides the cut along the actual silhouette.
        self.core=cv2.resize(mask,(self.gw,self.gh),interpolation=cv2.INTER_AREA)
        noise=fractal_noise(rng,128)
        self.core *= .45+.80*cv2.resize(noise,(self.gw,self.gh),interpolation=cv2.INTER_LINEAR)

    def field(self, elapsed, duration):
        p=clamp01(elapsed/duration)
        if p >= 1.:
            return np.zeros((self.gh,self.gw),np.float32)
        # Strong initial burst, then progressively disperse and dissolve.
        fade=(1.-ease((p-.12)/.88))
        spread=1.-math.exp(-3.9*p)
        density=np.zeros((self.gh,self.gw),np.float32)
        for x,y,vx,vy,r,variant,weight,phase in self.particles:
            px=x+vx*spread+r*.30*math.sin(phase+4.5*p)*spread
            py=y+vy*spread+r*.13*math.cos(phase+5.*p)*spread
            radius=max(2,int(r*(.95+1.05*p)+.5))
            size=2*radius+1
            sprite=cv2.resize(self.atlas.sprites[variant],(size,size),interpolation=cv2.INTER_LINEAR)
            left,top=int(round(px))-radius,int(round(py))-radius
            right,bottom=left+size,top+size
            xx0,yy0=max(0,left),max(0,top)
            xx1,yy1=min(self.gw,right),min(self.gh,bottom)
            if xx1<=xx0 or yy1<=yy0:
                continue
            density[yy0:yy1,xx0:xx1] += (
                sprite[yy0-top:yy1-top,xx0-left:xx1-left]*weight*fade*1.35)
        density+=self.core*(1.-ease(elapsed/.20))*2.0
        return density

    def overlay(self, image, elapsed, duration, flash=True, clear_mask=None):
        density=self.field(elapsed,duration)
        if clear_mask is not None:
            # On arrival the body pops through the center of the cloud;
            # the outer billows remain at full density and continue drifting.
            reveal=ease((elapsed-ARRIVAL_DELAY)/ARRIVAL_POP)
            inner=cv2.resize(clear_mask,(self.gw,self.gh),interpolation=cv2.INTER_AREA)
            inner=cv2.GaussianBlur(inner,(5,5),1.0)
            density*=1.-.94*reveal*inner
        if density.max() < .0001:
            return image
        alpha=1.-np.exp(-density*1.23)
        # Near black smoke. Lighter indigo is seen in thin areas, not as a
        # solid purple blob. A fine screen-like rim colors only density edges.
        thin=np.clip(alpha*(1.-alpha)*2.6,0.,1.)
        inner=cv2.erode(alpha,np.ones((3,3),np.uint8))
        rim=np.clip((alpha-inner)*1.8,0.,1.)
        dark=np.array([27.,12.,16.],np.float32)   # BGR
        indigo=np.array([65.,28.,33.],np.float32)
        color=dark+(indigo-dark)*thin[...,None]
        # Vectorized native OpenCV blending avoids large full-frame float64
        # temporaries and keeps the expensive density math at half resolution.
        a=cv2.resize(alpha,(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        pigment=cv2.resize(color.astype(np.uint8),(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        out=cv2.blendLinear(image,pigment,1.-a,a)
        strength=np.array([40.,15.,32.],np.float32)
        f=1.-ease(elapsed/FLASH_TIME) if flash and elapsed<FLASH_TIME else 0.
        strength+=np.array([27.,10.,20.],np.float32)*f
        glow=cv2.resize((rim[...,None]*strength).astype(np.uint8),(self.w,self.h),
                        interpolation=cv2.INTER_LINEAR)
        out=cv2.add(out,glow)
        if f>0.:
            delta=round(f*4.)
            out=cv2.add(out,(delta,delta,delta,0))
        return np.ascontiguousarray(out)


class Teleport:
    def __init__(self):
        self.hidden=False
        self.offset=0
        self.target_offset=0
        self.start=None
        self.smoke=None
        self.ready_at=0.

    def ready(self, now):
        return self.start is None and now >= self.ready_at

    def trigger(self, now, mask, atlas, puffs, fraction, seed):
        if not self.ready(now) or mask is None:
            return False
        self.target_offset=choose_landing(mask,self.offset,fraction) if self.hidden else self.offset
        seed_mask=translate(mask,self.target_offset)
        if bbox(seed_mask) is None:
            return False
        self.smoke=Smoke(seed_mask,atlas,puffs,seed)
        self.start=now
        return True

    def tick(self, now):
        if self.start is None:
            return
        if now-self.start >= (IN_TIME if self.hidden else OUT_TIME):
            self.hidden=not self.hidden
            if not self.hidden:
                self.offset=self.target_offset
            self.start=None
            self.smoke=None
            self.ready_at=now+COOLDOWN

    def opacity(self, now):
        if self.start is None:
            return 0. if self.hidden else 1.
        t=max(0.,now-self.start)
        if self.hidden:
            return ease((t-ARRIVAL_DELAY)/ARRIVAL_POP)
        return 1.-ease(t/CUT_TIME)

    def render(self,frame,bg,mask,now,flash=True):
        if bg is None:
            return frame.copy()
        opacity=self.opacity(now)
        offset=self.target_offset if self.start is not None and self.hidden else self.offset
        if self.start is None and not self.hidden and offset==0:
            return frame.copy()
        out=composite(frame,bg,mask,opacity,offset)
        if self.start is not None:
            out=self.smoke.overlay(out,max(0.,now-self.start),
                                   IN_TIME if self.hidden else OUT_TIME,flash,
                                   translate(mask,offset) if self.hidden and mask is not None else None)
        return out


def main():
    parser=argparse.ArgumentParser(description="Project BAMF V4 - real-time camera teleportation")
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--height',type=int,default=480)
    parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--preview-only',action='store_true')
    parser.add_argument('--no-mirror',action='store_true')
    parser.add_argument('--shift',type=float,default=.20,help='landing shift as fraction of frame width (0 for no shift)')
    parser.add_argument('--puffs',type=int,default=72,help='number of smoke puffs (24-160)')
    parser.add_argument('--wave-distance',type=float,default=.045)
    parser.add_argument('--wave-window',type=float,default=1.10)
    parser.add_argument('--wave-strokes',type=int,choices=(2,3),default=2)
    parser.add_argument('--no-flash',action='store_true',help='disable brief brightness change')
    args=parser.parse_args()
    if (min(args.width,args.height,args.fps)<=0 or args.width%2 or args.height%2
            or not 0<=args.shift<=.45 or not 24<=args.puffs<=160
            or not .015<=args.wave_distance<=.20 or not .3<=args.wave_window<=3.0):
        parser.error('Use positive even dimensions, FPS > 0, shift 0-.45, puffs 24-160, valid wave settings.')
    # The renderer and webcam share a CPU: limit OpenCV worker overhead.
    cv2.setNumThreads(2)
    atlas=PuffAtlas()
    rng=np.random.default_rng()
    cap=cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam. Close other camera apps or try --camera 1.')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
        cap.set(cv2.CAP_PROP_FPS,args.fps)
        cam_ctx=nullcontext(None) if args.preview_only else pyvirtualcam.Camera(
            width=args.width,height=args.height,fps=args.fps,
            fmt=pyvirtualcam.PixelFormat.BGR,backend='obs')
        wave=Wave(args.wave_distance,args.wave_window,args.wave_strokes)
        tracker=MaskTracker()
        teleport=Teleport()
        bg=None
        due=None
        release=False
        released_since=None
        pending=False
        notice=''
        notice_until=0.
        last_fps_time=time.monotonic()
        frame_count=0
        measured_fps=0.
        with cam_ctx as cam, mp.solutions.hands.Hands(max_num_hands=1,
                model_complexity=0,min_detection_confidence=.60,
                min_tracking_confidence=.60) as hands, \
                mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as segment:
            print('Preview only' if cam is None else 'Virtual camera: '+cam.device)
            print('B: capture background | Wave: teleport | T: manual test | R: reset position | Q: quit')
            while True:
                loop_start=time.monotonic()
                ok,frame=cap.read()
                if not ok:
                    raise RuntimeError('Webcam stopped delivering frames.')
                frame=cv2.resize(frame,(args.width,args.height))
                if not args.no_mirror:
                    frame=cv2.flip(frame,1)
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                now=time.monotonic()
                teleport.tick(now)
                if due is not None and now>=due:
                    probability=segment.process(rgb).segmentation_mask
                    if probability is not None and np.mean(probability>.5)<.025:
                        bg=frame.copy()
                        teleport=Teleport()
                        tracker.reset()
                        notice='Background saved! Return to frame.'
                        release=False
                        released_since=None
                    else:
                        notice='Person detected / capture failed. Press B and leave frame.'
                    notice_until=now+3.
                    due=None
                    teleport.ready_at=now+.50
                    wave.reset()

                ready=bg is not None and due is None and teleport.ready(now)
                triggered=pending and ready
                pending=False
                # A real webcam frame is always used, even in the invisible state.
                # Avoid expensive hand inference during smoke once rearmed.
                if bg is not None and due is None and (ready or release):
                    hand_w=min(320,args.width)
                    small=cv2.resize(rgb,(hand_w,max(1,round(hand_w*args.height/args.width))))
                    result=hands.process(small)
                    stamp=time.monotonic()
                    palm=bool(result.multi_hand_landmarks) and open_palm(
                        result.multi_hand_landmarks[0],args.width/args.height)
                    if release:
                        if palm:
                            released_since=None
                        elif released_since is None:
                            released_since=stamp
                        elif stamp-released_since>=RELEASE_TIME:
                            release=False
                            released_since=None
                        wave.reset()
                    elif ready and palm:
                        hand=result.multi_hand_landmarks[0]
                        x=float(np.mean([hand.landmark[i].x for i in (0,5,9,13,17)]))
                        triggered=triggered or wave.update(x,stamp)
                    elif not ready or (wave.last_seen is not None and stamp-wave.last_seen>.32):
                        # Brief landmark/palm-confidence dropouts need not restart a wave.
                        wave.reset()
                else:
                    wave.reset()

                stamp=time.monotonic()
                active=teleport.start is not None
                opacity=teleport.opacity(stamp)
                needs_mask=(triggered or (active and (opacity>0. or
                            (teleport.hidden and stamp-teleport.start>=ARRIVAL_DELAY-.055))) or
                            (not active and not teleport.hidden and teleport.offset!=0))
                mask=None
                if needs_mask and bg is not None:
                    probability=segment.process(rgb).segmentation_mask
                    mask=tracker.update(probability,frame.shape[:2])
                elif not active:
                    tracker.reset()
                if triggered and mask is not None:
                    if teleport.trigger(stamp,mask,atlas,args.puffs,args.shift,
                                        int(rng.integers(2**31-1))):
                        # Set the clock after initialization so the burst always
                        # gets its first rendered frame, even on a slower CPU.
                        teleport.start=time.monotonic()
                        release=True
                        released_since=None
                        wave.reset()
                        if teleport.hidden and teleport.target_offset==teleport.offset and args.shift>0:
                            notice='No safe sideways room; move farther from camera.'
                            notice_until=now+3.
                elif triggered:
                    notice='No reliable person mask. Step into the frame.'
                    notice_until=now+2.
                    wave.reset()

                output=teleport.render(frame,bg,mask,time.monotonic(),not args.no_flash)
                if cam is not None:
                    cam.send(np.ascontiguousarray(output))
                preview=output.copy()
                stamp=time.monotonic()
                frame_count+=1
                if stamp-last_fps_time>=1.:
                    measured_fps=frame_count/(stamp-last_fps_time)
                    frame_count=0
                    last_fps_time=stamp
                if due is not None:
                    status=f'Leave frame: capture in {max(0,math.ceil(due-stamp))}s'
                elif teleport.start is not None:
                    status='REAPPEARING' if teleport.hidden else 'VANISHING'
                elif stamp<notice_until:
                    status=notice
                elif bg is None:
                    status='Press B to capture empty room'
                elif not teleport.ready(stamp):
                    status=f'Cooldown: {teleport.ready_at-stamp:.1f}s'
                else:
                    status=('HIDDEN - ' if teleport.hidden else 'VISIBLE - ')+(
                        'lower hand to rearm' if release else 'wave to toggle')
                cv2.rectangle(preview,(0,0),(args.width,49),(15,15,15),-1)
                cv2.putText(preview,status,(7,17),cv2.FONT_HERSHEY_SIMPLEX,.42,(200,170,255),1,cv2.LINE_AA)
                cv2.putText(preview,f'B Background | T Test | R Reset | Q Quit   {measured_fps:.0f} fps',
                            (7,39),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('Project BAMF V4 - local preview',preview)
                key=cv2.waitKey(1)&0xff
                if key in (ord('q'),27):
                    break
                if key==ord('b') and teleport.start is None:
                    due=time.monotonic()+CAPTURE_DELAY
                    wave.reset()
                if key==ord('t') and bg is not None and due is None and teleport.ready(time.monotonic()):
                    pending=True
                if key==ord('r') and teleport.start is None and not teleport.hidden:
                    teleport.offset=0
                    tracker.reset()
                if cam is not None:
                    cam.sleep_until_next_frame()
                else:
                    # Keep preview cadence comparable to actual virtual camera.
                    delay=1./args.fps-(time.monotonic()-loop_start)
                    if delay>0:
                        time.sleep(delay)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()


