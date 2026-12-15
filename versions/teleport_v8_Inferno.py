"""Project POOF V8 - smoke teleportation + directional fire + Inferno disintegration VFX.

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
    return float(max(0.,min(1.,x)))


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
        self.core=cv2.GaussianBlur(cv2.resize(mask,(self.gw,self.gh),interpolation=cv2.INTER_AREA),(0,0),2.0)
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
        # Neutral, softly shaded cloud vapor. Light comes from above-left;
        # denser cores are gray, lit billows are off-white, rims are airy.
        alpha=1.-np.exp(-density*1.18)
        smooth=cv2.GaussianBlur(density,(0,0),1.8)
        # Contrast from overlapping noise lobes rather than flat white fill.
        detail=np.tanh((density-smooth)*.65)
        soft_alpha=cv2.GaussianBlur(alpha,(0,0),3.0)
        dx=cv2.Sobel(soft_alpha,cv2.CV_32F,1,0,ksize=3,scale=.125)
        dy=cv2.Sobel(soft_alpha,cv2.CV_32F,0,1,ksize=3,scale=.125)
        light=np.clip((dx+dy)*7.,-1.,1.)
        # Interior shadows, softly lit ridges, subtle cool/neutral tint.
        shade=np.clip(234.-49.*alpha+13.*detail+32.*light,135.,251.)
        color=np.stack((np.clip(shade+3.,0,255),shade,np.clip(shade+1.,0,255)),axis=2)
        inner=cv2.erode(alpha,np.ones((3,3),np.uint8))
        rim=np.clip((alpha-inner)*1.8,0.,1.)
        # Vectorized native OpenCV blending avoids large full-frame float64
        # temporaries and keeps the expensive density math at half resolution.
        a=cv2.resize(alpha,(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        pigment=cv2.resize(color.astype(np.uint8),(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        out=cv2.blendLinear(image,pigment,1.-a,a)
        strength=np.array([4.,4.,4.],np.float32)
        f=1.-ease(elapsed/FLASH_TIME) if flash and elapsed<FLASH_TIME else 0.
        strength+=np.array([7.,7.,7.],np.float32)*f
        glow=cv2.resize((rim[...,None]*strength).astype(np.uint8),(self.w,self.h),
                        interpolation=cv2.INTER_LINEAR)
        out=cv2.add(out,glow)
        if f>0.:
            delta=round(f*4.)
            out=cv2.add(out,(delta,delta,delta,0))
        return np.ascontiguousarray(out)


class Teleport:
    """The foreground is never cut out or placed onto a still photo.

    Visible means the exact live frame; hidden means the exact captured empty
    room. A brief cloud overlay conceals the full-frame switch. The mask only
    positions smoke, never alters the camera image or the person's position.
    """
    def __init__(self):
        self.hidden=False
        self.start=None
        self.smoke=None
        self.seed_mask=None
        self.ready_at=0.

    def ready(self, now):
        return self.start is None and now >= self.ready_at

    def trigger(self, now, mask, atlas, puffs, seed):
        if not self.ready(now) or mask is None or bbox(mask) is None:
            return False
        self.seed_mask=mask.copy()
        self.smoke=Smoke(self.seed_mask,atlas,puffs,seed)
        self.start=now
        return True

    def tick(self, now):
        if self.start is None:
            return
        if now-self.start >= (IN_TIME if self.hidden else OUT_TIME):
            self.hidden=not self.hidden
            self.start=None
            self.smoke=None
            self.seed_mask=None
            self.ready_at=now+COOLDOWN

    def showing_live(self, now):
        if self.start is None:
            return not self.hidden
        t=max(0.,now-self.start)
        # Once the opaque burst is on screen, switch the entire frame in one
        # step, not as a cropped foreground. Reverse this below on arrival.
        return t>=ARRIVAL_DELAY if self.hidden else t<CUT_TIME

    def render(self,frame,bg,now,flash=True):
        if bg is None:
            return frame.copy()
        out=(frame if self.showing_live(now) else bg).copy()
        if self.start is not None:
            out=self.smoke.overlay(out,max(0.,now-self.start),
                                   IN_TIME if self.hidden else OUT_TIME,flash,
                                   self.seed_mask if self.hidden else None)
        return out



class HandPose:
    """3D palm direction, pointing pose, and normalized snap geometry."""
    def __init__(self, hand, width, height):
        p=np.array([(l.x*width,l.y*height,l.z*width) for l in hand.landmark],np.float32)
        p_snap=p.copy()
        p_snap[:,2]*=.45
        pw=float(np.linalg.norm(p_snap[5]-p_snap[17]))
        pl=float(np.linalg.norm(p_snap[0]-p_snap[9]))
        self.scale=float(np.clip(.5*(pw+pl),10.,min(width,height)*.42))
        center=(p[0]+p[5]+p[9]+p[13]+p[17])/5.
        wrist_axis=p[9]-p[0]
        self.wave_x=float(center[0]/width)
        self.snap_gap=float(np.linalg.norm(p_snap[4]-p_snap[12])/self.scale)
        self.pinch_xy=(p[4,:2]+p[12,:2])*.5
        self.hand_center=center[:2].copy()
        self.palm=open_palm(hand,width/height)
        curled=[np.linalg.norm(p_snap[t]-p_snap[0])<1.05*np.linalg.norm(p_snap[t-2]-p_snap[0])
                for t in (8,12,16,20)]
        extended=[np.linalg.norm(p_snap[t]-p_snap[0])>1.13*np.linalg.norm(p_snap[t-2]-p_snap[0])
                  for t in (8,12,16,20)]
        self.fist=bool(curled[0] and curled[1] and sum(curled)>=3)
        self.point=bool(extended[0] and sum(curled[1:])>=2)
        # Estimate broadside palm orientation from its plane. A camera-facing
        # hand is open and the normal has a large Z component.
        normal=np.cross(p[5]-p[0],p[17]-p[0])
        normal_len=max(float(np.linalg.norm(normal)),1.e-6)
        self.palm_facing=float(abs(normal[2])/normal_len)>.33
        self.fire_pose=(self.palm and self.palm_facing) or self.point
        axis=wrist_axis.copy()
        anchor=center+.25*wrist_axis
        if self.point:
            index_axis=p[8]-p[5]
            # Wrist-to-middle-knuckle remains the stable reference; the
            # extended index adds directional intent in the pointing pose.
            axis=.35*wrist_axis/max(float(np.linalg.norm(wrist_axis)),1.e-6)+.65*index_axis/max(float(np.linalg.norm(index_axis)),1.e-6)
            anchor=p[8]+.05*(p[8]-p[5])
        axis=axis/max(float(np.linalg.norm(axis)),1.e-6)
        self.axis=axis.astype(np.float32)
        self.depth=float(np.clip(abs(axis[2]),0.,1.))
        self.toward=float(np.clip(-axis[2],0.,1.))
        self.anchor=np.array([np.clip(anchor[0],0,width-1),
                              np.clip(anchor[1],0,height-1)],np.float32)


class FaceGuard:
    """Reject pinch/release gestures close to detected faces (e.g. glasses)."""
    def __init__(self, width, height):
        self.w,self.h=width,height
        self.boxes=[]
        self.last_scan=-100.
        self.last_found=-100.

    def update(self, detector, rgb, now, fast=False):
        if now-self.last_scan < (.13 if fast else .24):
            return
        self.last_scan=now
        result=detector.process(rgb)
        fresh=[]
        for detection in result.detections or []:
            box=detection.location_data.relative_bounding_box
            fresh.append((box.xmin*self.w,box.ymin*self.h,
                          box.width*self.w,box.height*self.h))
        if fresh:
            self.boxes=fresh
            self.last_found=now
        elif now-self.last_found>.60:
            self.boxes=[]

    def blocked(self,pose,now):
        if pose is None or now-self.last_found>.65:
            return False
        for x,y,w,h in self.boxes:
            cx,cy=x+w*.5,y+h*.5
            rx=max(w*.78,pose.scale*.82)
            ry=max(h*.78,pose.scale*.82)
            for point in (pose.pinch_xy,pose.hand_center):
                if ((point[0]-cx)/rx)**2+((point[1]-cy)/ry)**2<=1.:
                    return True
        return False


class VisualSnap:
    """Fast thumb/middle-finger release, with face exclusion."""
    def __init__(self,pinch=.30,release=.62,window=.22):
        self.pinch,self.release,self.window=pinch,release,window
        self.last_trigger=-100.
        self.reset()

    def reset(self):
        self.armed=False
        self.last_pinched=None
        self.pinched_gap=None
        self.last_seen=None

    def update(self,gap,now,allowed=True):
        if not allowed:
            self.reset()
            return False
        if gap is None:
            if self.last_seen is not None and now-self.last_seen>.18:
                self.reset()
            return False
        if self.last_seen is not None and now-self.last_seen>.18:
            self.reset()
        self.last_seen=now
        if now-self.last_trigger<.30:
            self.armed=False
            return False
        if gap<=self.pinch:
            self.armed=True
            self.last_pinched=now
            self.pinched_gap=gap
            return False
        if self.armed:
            elapsed=now-self.last_pinched
            if elapsed>self.window:
                self.reset()
                return False
            speed=(gap-self.pinched_gap)/max(elapsed,.015)
            if gap>=self.release and speed>=1.40:
                self.last_trigger=now
                self.reset()
                return True
        return False


def smooth01_array(a):
    a=np.clip(a,0.,1.)
    return a*a*(3.-2.*a)


def periodic_noise(rng,size,octaves):
    """Seamless tiled fractal field, without a scrolling texture seam."""
    field=np.zeros((size,size),np.float32)
    coords=np.arange(size,dtype=np.float32)/size
    gx,gy=np.meshgrid(coords,coords)
    amplitude,total=1.,0.
    for n in octaves:
        coarse=rng.random((n,n),dtype=np.float32)
        field+=amplitude*cv2.remap(coarse,gx*n,gy*n,cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_WRAP)
        total+=amplitude
        amplitude*=.56
    return np.clip(field/total,0.,1.)


class DirectionalFireRenderer:
    """Half-resolution continuous fire core + particle combustion + optical VFX."""
    def __init__(self, seed=917, scale=.50):
        self.scale=scale
        rng=np.random.default_rng(seed)
        self.noise=periodic_noise(rng,256,(4,9,18,38))
        self.noise2=periodic_noise(rng,256,(6,13,27,55))
        self.atlas=PuffAtlas(seed=seed+1,variants=16,size=64)
        self.shape=None
        self.sprite_cache={}
        self.shake=True

    def prepare(self,h,w):
        if self.shape==(h,w):
            return
        self.shape=h,w
        self.gh,self.gw=max(24,round(h*self.scale)),max(24,round(w*self.scale))
        self.sx,self.sy=self.gw/w,self.gh/h
        self.x,self.y=np.meshgrid(np.arange(self.gw,dtype=np.float32),
                                  np.arange(self.gh,dtype=np.float32))
        self.fx,self.fy=np.meshgrid(np.arange(w,dtype=np.float32),
                                    np.arange(h,dtype=np.float32))

    def sampled(self,tex,u,v):
        # Time offsets are already wrapped at call sites. OpenCV's periodic
        # border handles negative/out-of-tile coordinates natively.
        return cv2.remap(tex,u.astype(np.float32,copy=False),v.astype(np.float32,copy=False),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

    def geometry(self,pixel_shape,palm,size,depth,level):
        h,w=pixel_shape
        reach=float(np.clip(palm*size,45.,max(w,h)*.70))
        # A near-head-on wrist axis contracts smoothly into a sphere.
        perspective=ease((depth-.42)/.46)
        reach*= (.24+.76*ease(level))*(1.-.79*perspective)
        return reach,perspective

    def core_fields(self,anchor,axis,palm,age,level,size,depth):
        # All fields live in half-resolution coordinates.
        ax,ay=anchor[0]*self.sx,anchor[1]*self.sy
        p=max(7.,palm*self.sx)
        dx,dy=float(axis[0]),float(axis[1])
        reach,perspective=self.geometry(self.shape,palm,size,depth,level)
        length=max(6.,reach*self.sx)
        ex,ey=ax+length*dx,ay+length*dy
        margin=p*(1.75 if perspective>.02 else 1.45)+6.
        x0=max(0,int(math.floor(min(ax,ex)-margin)))
        x1=min(self.gw,int(math.ceil(max(ax,ex)+margin))+1)
        y0=max(0,int(math.floor(min(ay,ey)-margin)))
        y1=min(self.gh,int(math.ceil(max(ay,ey)+margin))+1)
        full=np.zeros((self.gh,self.gw,3),np.float32)
        if x1<=x0 or y1<=y0:
            return full,reach,perspective
        gx,gy=self.x[y0:y1,x0:x1],self.y[y0:y1,x0:x1]
        u=(gx-ax)*dx+(gy-ay)*dy
        v=-(gx-ax)*dy+(gy-ay)*dx
        q=np.clip(u/length,0.,1.)
        texture=self.sampled(self.noise,u*2.0-(age*250.)%256.,
                             v*2.4+(age*27.)%256.)
        hottex=self.sampled(self.noise2,u*3.8-(age*385.)%256.,
                            v*3.1-(age*42.)%256.)
        # Multiple turbulent flame streaks around a tapering bright core.
        envelope=smooth01_array((u+p*.08)/(p*.16))*smooth01_array((length-u)/(p*.38+1.))
        width=(p*(.23+.70*q)*(.42+.58*np.sqrt(np.maximum(.08,1.-q))) + 1.4)
        bend=(texture-.5)*width*1.38+np.sin(q*11.-age*16.)*width*.32*q
        offset=v-bend
        shell=np.exp(-1.20*(offset/width)**2)*envelope*(.35+.98*hottex)
        filament=np.exp(-((v-bend*.62)/(p*(.135-.074*q)+.75))**2)*envelope
        filament*=smooth01_array((.98-q)/.23)*(.67+.43*hottex)
        ribbon=np.exp(-((offset-width*.42)/(width*.35+.5))**2)*envelope
        ribbon+=.72*np.exp(-((offset+width*.43)/(width*.32+.5))**2)*envelope
        ribbon*=np.clip((texture-.33)*1.6,0.,1.)
        shell=np.clip((shell+.48*ribbon),0.,1.5)
        body_gain=level*(1.-perspective)
        emission=np.empty((y1-y0,x1-x0,3),np.float32)
        emission[:,:,0]=(.025*shell+.68*filament)*body_gain
        emission[:,:,1]=(.68*shell+1.05*filament)*body_gain
        emission[:,:,2]=(1.82*shell+1.28*filament)*body_gain

        # Camera-facing perspective: projected reach collapses; a turbulent,
        # expanding sphere takes its place. Radius follows apparent palm size.
        sphere_gain=level*perspective
        if sphere_gain>.001:
            cx,cy=ax+dx*p*.34*(1.-perspective),ay+dy*p*.34*(1.-perspective)
            radius=p*(.67+.25*math.sin(age*5.8)+.46*level)
            xx=(gx-cx)/max(radius,2.)
            yy=(gy-cy)/max(radius,2.)
            n=self.sampled(self.noise,gx*3.5-(age*111.)%256.,
                           gy*3.5+(age*158.)%256.)
            rr=np.sqrt(xx*xx+yy*yy)+(n-.5)*.68
            sphere=smooth01_array((1.22-rr)/.42)*(.53+.78*n)
            inner=np.exp(-rr*rr*4.6)*sphere
            emission[:,:,0]+=sphere_gain*(.045*sphere+1.15*inner)
            emission[:,:,1]+=sphere_gain*(.63*sphere+1.15*inner)
            emission[:,:,2]+=sphere_gain*(1.89*sphere+1.25*inner)
        full[y0:y1,x0:x1]=emission
        return full,reach,perspective

    def stamp(self,field,sprite,cx,cy,radius,amount):
        r=max(1,int(radius+.5)); d=2*r+1
        left,top=round(cx)-r,round(cy)-r
        right,bottom=left+d,top+d
        x0,x1=max(0,left),min(self.gw,right)
        y0,y1=max(0,top),min(self.gh,bottom)
        if x1<=x0 or y1<=y0:
            return
        key=(id(sprite),d)
        blob=self.sprite_cache.get(key)
        if blob is None:
            blob=cv2.resize(sprite,(d,d),interpolation=cv2.INTER_LINEAR)
            if len(self.sprite_cache)>=700:
                self.sprite_cache.clear()
            self.sprite_cache[key]=blob
        blob=blob[y0-top:y1-top,x0-left:x1-left]
        if field.ndim==3:
            field[y0:y1,x0:x1]+=blob[...,None]*amount
        else:
            field[y0:y1,x0:x1]+=blob*amount

    def render(self,frame,anchor,axis,palm,age,level,size,depth,particles,flicker,ignition,now):
        h,w=frame.shape[:2]
        self.prepare(h,w)
        emission=np.zeros((self.gh,self.gw,3),np.float32)
        smoke=np.zeros((self.gh,self.gw),np.float32)
        if level>.001 and anchor is not None:
            emission,_,_=self.core_fields(anchor,axis,palm,age,level,size,depth)
        # Advection is world-space, so old puffs and embers do not stick to
        # the turning palm. Radii grow, hot colors cool into drifting smoke.
        for particle in particles:
            x,y,vx,vy,t,life,r,variant,phase,ember=particle
            q=clamp01(t/life)
            if q>=1.:
                continue
            cx,cy=x*self.sx,y*self.sy
            if ember:
                power=(1.-q)**.65*(.82+.18*math.sin(t*42.+phase))
                c=np.array([.16,.70,1.],np.float32)*power*2.1
                self.stamp(emission,self.atlas.sprites[variant],cx,cy,
                           max(.65,r*self.sx),c)
                continue
            radius=r*self.sx*(1.+2.7*q)
            hot=1.-ease((q-.48)/.42)
            if hot>.001:
                # New flame is white/yellow; warm red remains at the edges.
                pigment=np.array([max(0.,1.-3.9*q)*.60,
                                  max(.08,1.-1.25*q)*.93,1.],np.float32)
                self.stamp(emission,self.atlas.sprites[variant],cx,cy,radius,
                           pigment*hot*.54*(1.-.40*q))
            if q>.57:
                sm=ease((q-.57)/.18)*(1.-ease((q-.85)/.15))
                self.stamp(smoke,self.atlas.sprites[variant],cx,cy,radius*1.22,sm*.26)

        # Convert accumulated radiance into saturated display pigment while
        # retaining a colored boundary instead of whitening the entire plume.
        heat=np.clip(emission[:,:,2],0.,2.4)
        radiance=1.-cv2.exp(-emission*1.02)
        # Glow and scene light cover the beam and nearby wall/skin, not a
        # rectangular patch. Softened large-scale falloff makes the orange
        # light read as illumination even outside the flame itself.
        narrow=cv2.GaussianBlur(heat,(0,0),3.)
        p=max(10.,palm*self.sx)
        wide_small=cv2.resize(np.clip(heat,0.,1.),(max(8,self.gw//3),max(8,self.gh//3)),interpolation=cv2.INTER_AREA)
        wide=cv2.resize(cv2.GaussianBlur(wide_small,(0,0),max(2.,p*.13)),
                        (self.gw,self.gh),interpolation=cv2.INTER_LINEAR)
        palm_light=np.zeros_like(heat)
        if anchor is not None and level>0:
            xx=(self.x-anchor[0]*self.sx)/(p*2.15)
            yy=(self.y-anchor[1]*self.sy)/(p*2.15)
            palm_light=np.exp(-.90*(xx*xx+yy*yy))*level
        lighting=np.clip((.64*palm_light+.72*wide+.12*narrow)*flicker,0.,1.)
        # Heat shimmer: noise-driven displacement only around hot air. It
        # never replaces the background or shapes the body.
        halo=np.clip(cv2.GaussianBlur(np.clip(heat,0.,1.),(0,0),4.)*1.5,0.,1.)
        def up(a):
            return cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR)
        nx=cv2.resize(np.roll(self.noise,(int(age*92)%256,int(age*51)%256),(0,1)),
                      (self.gw,self.gh),interpolation=cv2.INTER_LINEAR)-.5
        ny=cv2.resize(np.roll(self.noise2,(int(age*56)%256,int(age*80)%256),(0,1)),
                      (self.gw,self.gh),interpolation=cv2.INTER_LINEAR)-.5
        bx,by,bw,bh=cv2.boundingRect((halo>.008).astype(np.uint8))
        refracted=frame.copy()
        if bw and bh:
            x0=max(0,int(bx/self.sx)-3);x1=min(w,int((bx+bw)/self.sx)+4)
            y0=max(0,int(by/self.sy)-3);y1=min(h,int((by+bh)/self.sy)+4)
            sl=np.s_[y0:y1,x0:x1]
            refracted[sl]=cv2.remap(frame,self.fx[sl]+up(nx*halo)[sl]*4.2,
                                   self.fy[sl]+up(ny*halo)[sl]*4.2,
                                   cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        warm=up((lighting[...,None]*np.array([6.,46.,104.],np.float32)).astype(np.uint8))
        lit=cv2.add(refracted,warm)
        # A restrained neutral charcoal smoke veil at the flame's cool tips.
        smoke_alpha=up(np.clip(1.-np.exp(-smoke*.92),0.,.35).astype(np.float32))
        if smoke.max()>.0001:
            tint=np.full_like(lit,44)
            lit=cv2.blendLinear(lit,tint,1.-smoke_alpha,smoke_alpha)
        # Local opacity + additive bloom. Low-res field is smoothly upscaled.
        peak=np.maximum(np.maximum(radiance[:,:,0],radiance[:,:,1]),radiance[:,:,2])
        opacity=np.clip(peak*1.17,0.,.96)
        denom=np.maximum(peak,1e-4)
        pigment=(np.clip(radiance/denom[...,None],0.,1.)*255.).astype(np.uint8)
        a=up(opacity.astype(np.float32))
        out=cv2.blendLinear(lit,up(pigment),1.-a,a)
        bloom=cv2.GaussianBlur(radiance,(0,0),3.2)*np.array([24.,40.,58.],np.float32)
        out=cv2.add(out,up(np.clip(bloom,0.,255.).astype(np.uint8)))
        # Tiny, short ignition impulse (can be disabled); no ongoing shake.
        if self.shake and ignition is not None and now-ignition<.12:
            t=now-ignition
            power=(1.-ease(t/.12))*min(1.7,w/420.)
            M=np.float32([[1,0,power*math.sin(t*93.)],[0,1,power*math.cos(t*84.)]])
            out=cv2.warpAffine(out,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        return np.ascontiguousarray(out)


class DirectionalFire:
    """Snap arms the capability; palm/point fires, fist or second snap disarms."""
    def __init__(self,renderer,seed=27,size_multiplier=4.2,frame_shape=(480,640)):
        self.renderer=renderer
        self.rng=np.random.default_rng(seed)
        self.size_multiplier=size_multiplier
        self.frame_shape=frame_shape
        self.last_time=None
        self.reset()

    def reset(self):
        self.on=False
        self.firing=False
        self.level=0.
        self.anchor=None
        self.aim3=None
        self.axis=np.array([0.,-1.],np.float32)
        self.depth=0.
        self.palm=40.
        self.last_seen=None
        self.ignited_at=None
        self.activation=0.
        self.fist_since=None
        self.sparks=[]
        self.credit=0.
        self.size_history=[]
        self.push_until=-100.
        self.push_level=0.
        self.flicker=1.

    def toggle(self,now,pose):
        if self.on:
            self.stop()
            return True
        if pose is None:
            return False
        self.on=True
        self.activation=now
        self.fist_since=None
        self.last_seen=now
        self.anchor=pose.anchor.copy()
        self.palm=pose.scale
        self.aim3=pose.axis.copy()
        self.size_history=[]
        return True

    def stop(self):
        self.on=False
        self.firing=False
        self.fist_since=None
        self.credit=0.

    def observe(self,pose,now,allow=True,snap_armed=False):
        dt=1./30 if self.last_time is None else float(np.clip(now-self.last_time,0.,.10))
        self.last_time=now
        if not allow:
            self.reset()
            return
        if pose is not None:
            self.last_seen=now
            if self.anchor is None:
                self.anchor=pose.anchor.copy()
                self.palm=pose.scale
            else:
                motion=float(np.linalg.norm(pose.anchor-self.anchor))/max(self.palm,1.)
                follow=float(np.clip(.72+motion*.5,.72,1.))
                self.anchor+=follow*(pose.anchor-self.anchor)
                self.palm+=.58*(pose.scale-self.palm)
            # Smooth in 3D rather than separately averaging atan2 angles.
            self.aim3=pose.axis.copy() if self.aim3 is None else (.70*self.aim3+.30*pose.axis)
            self.aim3/=max(float(np.linalg.norm(self.aim3)),1.e-6)
            proj=self.aim3[:2]
            if np.linalg.norm(proj)>.17:
                self.axis=(proj/max(float(np.linalg.norm(proj)),1.e-6)).astype(np.float32)
            self.depth+=.30*(abs(float(self.aim3[2]))-self.depth)
            self.size_history.append((now,pose.scale))
            self.size_history=[(t,k) for t,k in self.size_history if now-t<=.28]
            old=self.size_history[0][1]
            if len(self.size_history)>=3 and pose.scale>old*1.18 and (pose.toward>.30 or getattr(pose,"palm_facing",False)):
                self.push_until=now+.24
            if self.on and now-self.activation>.62 and pose.fist:
                if self.fist_since is None:
                    self.fist_since=now
                elif now-self.fist_since>=.32:
                    self.stop()
            else:
                self.fist_since=None
        else:
            self.fist_since=None
            if self.last_seen is not None and now-self.last_seen>.80:
                self.stop()

        # Open hand or pointing triggers continuous projection. A quick push
        # while armed gives a perspective fireball/short-burst boost.
        tracked=pose is not None
        pushing=now<self.push_until
        self.push_level=float(np.clip(self.push_level+dt/(.085 if pushing else -.20),0.,1.))
        target=bool(self.on and tracked and not pose.fist and not snap_armed and (pose.fire_pose or pushing))
        if target and not self.firing:
            self.ignited_at=now
        self.firing=target
        # Explicit 150 ms ramp-up / 200 ms ramp-down, independent of FPS.
        self.level=float(np.clip(self.level+dt/(.15 if target else -.20),0.,1.))
        self.flicker=.88+.24*self.rng.random()
        for p in self.sparks:
            q=clamp01(p[4]/p[5])
            p[0]+=p[2]*dt
            p[1]+=p[3]*dt
            p[2]+=math.sin(now*7.+p[8])*self.palm*.34*dt
            p[3]-=self.palm*(.3+q)*dt
            if q>.55:
                p[2]*=max(0.,1.-dt*2.8)
                p[3]*=max(0.,1.-dt*.8)
            p[4]+=dt
        self.sparks=[p for p in self.sparks if p[4]<p[5]]
        if target and self.anchor is not None:
            reach,perspective=self.renderer.geometry(self.frame_shape,self.palm,
                                             self.size_multiplier,self.effective_depth,self.level)
            self.credit+=dt*(90.+100.*self.level)
            n=min(12,int(self.credit));self.credit-=n
            for _ in range(n):
                if len(self.sparks)>=150:
                    break
                r=self.rng
                sphere=r.random()<perspective
                ember=r.random()<.16
                if sphere:
                    ang=r.uniform(0.,math.tau)
                    direction=np.array([math.cos(ang),math.sin(ang)])
                    velocity=self.palm*r.uniform(1.2,3.5)
                else:
                    ang=r.uniform(-.25,.25)
                    dx,dy=self.axis
                    direction=np.array([dx*math.cos(ang)-dy*math.sin(ang),
                                        dx*math.sin(ang)+dy*math.cos(ang)])
                    velocity=max(self.palm*1.5,reach)*r.uniform(1.7,2.6)
                life=r.uniform(.26,.49) if not ember else r.uniform(.22,.55)
                if ember:
                    velocity*=r.uniform(1.05,1.42)
                    radius=r.uniform(.9,2.2)
                else:
                    radius=max(2.,self.palm*r.uniform(.045,.125))
                pos=self.anchor+np.array([r.normal(0,self.palm*.07),r.normal(0,self.palm*.07)])
                self.sparks.append([float(pos[0]),float(pos[1]),
                    float(direction[0]*velocity),float(direction[1]*velocity),0.,life,
                    radius,int(r.integers(len(self.renderer.atlas.sprites))),r.uniform(0,math.tau),ember])

    @property
    def effective_depth(self):
        return max(self.depth,.94*ease(self.push_level))

    def render(self,frame,now):
        if self.level<=.001 and not self.sparks:
            return frame
        # Keep a stable clock for the procedural noise, even when re-arming.
        age=now-self.activation
        return self.renderer.render(frame,self.anchor,self.axis,self.palm,age,
            ease(self.level),self.size_multiplier,self.effective_depth,self.sparks,
            self.flicker,self.ignited_at,now)


INFERNO_TIME=2.80
INFERNO_IGNITE=.52
INFERNO_DISSOLVE=1.58
INFERNO_TAIL=INFERNO_TIME-INFERNO_IGNITE-INFERNO_DISSOLVE


class DoubleSnap:
    """Delay a single snap briefly so two snaps cannot also toggle hand fire."""
    def __init__(self,window=1.0,debounce=.30):
        self.window=window
        self.debounce=debounce
        self.first=None

    def reset(self):
        self.first=None

    def event(self,now):
        if self.first is not None:
            gap=now-self.first
            if self.debounce<=gap<=self.window:
                self.reset()
                return 'double'
            if gap<self.debounce:
                return None
        self.first=now
        return None

    def tick(self,now):
        if self.first is not None and now-self.first>self.window:
            self.reset()
            return 'single'
        return None


class Inferno:
    """Half-resolution layered fire, dissolve and analytically advected ashes.

    Ash particles are sampled only from foreground; each activates exactly
    when the noisy bottom-to-top edge crosses its seed. Reassembly reverses
    these deterministic paths. The live source is unchanged after the effect.
    """
    def __init__(self,mask,seed,appearing=False,ash_count=420,scale=.5):
        self.h,self.w=mask.shape
        self.gh,self.gw=max(24,round(self.h*scale)),max(24,round(self.w*scale))
        self.sx,self.sy=self.gw/self.w,self.gh/self.h
        self.appearing=appearing
        self.seed=seed
        rng=np.random.default_rng(seed)
        self.bounds=bbox(mask)
        x0,y0,x1,y1=self.bounds
        self.x0,self.y0,self.x1,self.y1=x0*self.sx,y0*self.sy,x1*self.sx,y1*self.sy
        self.bw=max(12.,self.x1-self.x0);self.bh=max(12.,self.y1-self.y0)
        self.x,self.y=np.meshgrid(np.arange(self.gw,dtype=np.float32),np.arange(self.gh,dtype=np.float32))
        self.noise=periodic_noise(rng,128,(4,9,19,36))
        self.noise2=periodic_noise(rng,128,(6,13,27))
        m=cv2.resize(mask,(self.gw,self.gh),interpolation=cv2.INTER_AREA).astype(np.float32)
        self.mask=m.copy()
        # Score remains stable throughout the effect, so temporal thresholding
        # will not flicker or respawn the same body pixels every frame.
        noise=cv2.resize(self.noise,(self.gw,self.gh),interpolation=cv2.INTER_LINEAR)
        self.score=np.clip((self.y1-self.y)/self.bh+(noise-.5)*.26,0.,1.)
        ys,xs=np.where(m>.45)
        count=min(ash_count,len(xs))
        pick=rng.choice(len(xs),count,replace=False)
        self.ax=xs[pick].astype(np.float32);self.ay=ys[pick].astype(np.float32)
        self.birth=INFERNO_IGNITE+self.score[ys[pick],xs[pick]]*INFERNO_DISSOLVE
        self.vx=rng.normal(0,self.bw*.28,count).astype(np.float32)
        self.vy=rng.uniform(-self.bh*.48,-self.bh*.15,count).astype(np.float32)
        self.life=rng.uniform(.58,1.28,count).astype(np.float32)
        self.radius=rng.uniform(.75,2.0,count).astype(np.float32)
        self.phase=rng.uniform(0,math.tau,count).astype(np.float32)
        self.lobes=[]
        # Wide rear fire wall: independently flickering upward tongues.
        cx=(self.x0+self.x1)*.5
        for i in range(11):
            offset=(i-5)/5
            self.lobes.append((cx+offset*self.bw*.70,rng.uniform(.72,1.24)*self.bh,
                               rng.uniform(.12,.23)*self.bw,rng.uniform(0,math.tau)))
        self.full_score=cv2.resize(self.score,(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        self.fx,self.fy=np.meshgrid(np.arange(self.w,dtype=np.float32),np.arange(self.h,dtype=np.float32))

    def time(self,t):
        return INFERNO_TIME-t if self.appearing else t

    def progress(self,t):
        return clamp01((self.time(t)-INFERNO_IGNITE)/INFERNO_DISSOLVE)

    def fields(self,age,amount):
        # Noise advection is native OpenCV; half-res analytic tongues rather
        # than costly fluid simulation or volume rendering.
        X,Y=self.x,self.y
        n=cv2.remap(self.noise,X*2.15+(age*38.)%128.,Y*2.4+(age*160.)%128.,
                    cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        n2=cv2.remap(self.noise2,X*3.65-(age*51.)%128.,Y*3.8+(age*235.)%128.,
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        emission=np.zeros((self.gh,self.gw,3),np.float32)
        base_y=min(self.gh-1.,self.y1+self.bh*.07)
        height_scale=.35+.65*ease(amount)
        for cx,height,width,phase in self.lobes:
            top=height*height_scale*(.91+.10*math.sin(age*6.7+phase))
            margin=width*2.05+3.
            x0=max(0,int(cx-margin));x1=min(self.gw,int(cx+margin)+1)
            y0=max(0,int(base_y-top)-4);y1=min(self.gh,int(base_y)+5)
            if x1<=x0 or y1<=y0:
                continue
            sl=np.s_[y0:y1,x0:x1]
            gx,gy=X[sl],Y[sl]
            nn,nn2=n[sl],n2[sl]
            q=np.clip((base_y-gy)/max(top,2.),0.,1.)
            center=cx+width*(.40*np.sin(q*9.+phase+age*5.)+(nn-.5)*1.2)*q
            radius=width*(.64+.48*np.sin(q*np.pi))*np.maximum(.035,1.-q)**.70+1.
            d=np.abs(gx-center)/radius
            side=1.-smooth01_array((d-.25)/.94)
            gate=smooth01_array((base_y-gy+4.)/12.)*smooth01_array((top-base_y+gy)/(top*.12+1.))
            shape=side*gate*(.42+.88*nn2)
            hot=np.exp(-d*d*4.5)*gate*(1.-q)*(.65+.55*nn)
            emission[y0:y1,x0:x1,0]+=amount*(.035*shape+.55*hot)
            emission[y0:y1,x0:x1,1]+=amount*(.48*shape+.82*hot)
            emission[y0:y1,x0:x1,2]+=amount*(1.17*shape+.86*hot)
        energy=1.-cv2.exp(-emission)
        alpha=np.clip(np.maximum(np.maximum(energy[:,:,0],energy[:,:,1]),energy[:,:,2])*1.15,0,.96)
        peak=np.maximum(alpha,1e-4)
        pigment=np.clip(energy/peak[...,None]*1.12,0.,1.)
        return alpha,pigment,energy

    def render(self,frame,bg,mask,t):
        age=self.time(t)
        if age<=0.:
            return frame.copy()
        if age>=INFERNO_TIME:
            return bg.copy()
        p=self.progress(t)
        if mask is None:
            # Cached seed matte if segmentation momentarily misses.
            mask=cv2.resize(self.mask,(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        if p<=0.:
            removed=np.zeros_like(mask)
        elif p>=1.:
            removed=mask
        else:
            removed=smooth01_array((p-self.full_score+.016)/.032)*mask
        kept=np.clip(mask-removed,0.,1.).astype(np.float32)
        # Only the swept part of the silhouette changes to the empty photo.
        # Outside the short transition the caller uses the exact raw/photo frames.
        if self.appearing or p>=1.:
            base=cv2.blendLinear(frame,bg,kept,1.-kept)
            # Blend the untouched original room back in at the last instant.
            if self.appearing and p<.12:
                base=cv2.blendLinear(frame,base,np.full_like(mask,1.-p/.12),np.full_like(mask,p/.12))
        else:
            base=cv2.blendLinear(frame,bg,1.-removed,removed)
        amount=ease(age/.43)*(1.-ease((age-2.06)/.74))
        alpha,pigment,energy=self.fields(age,amount)
        lowkeep=cv2.resize(kept,(self.gw,self.gh),interpolation=cv2.INTER_AREA)
        # Back layer is occluded by remaining body. Low front flame is
        # restricted to lower torso/shoulders; face never gets a full veil.
        rear=alpha*(1.-lowkeep)
        lower=smooth01_array((self.y-(self.y0+self.bh*.48))/(self.bh*.20+1.))
        front=alpha*lowkeep*lower*.55
        coverage=np.clip(rear+front,0.,.97)
        def up(z):
            return cv2.resize(z,(self.w,self.h),interpolation=cv2.INTER_LINEAR)
        # Local emitted light and blur, with small irregular flicker.
        flicker=.94+.08*math.sin(age*23.1)+.04*math.sin(age*41.7)
        heat=cv2.GaussianBlur(alpha,(0,0),max(4.,self.bw*.12))
        warm=up((np.clip(heat*flicker,0,1)[...,None]*np.array([3.,39.,89.],np.float32)).astype(np.uint8))
        out=cv2.add(base,warm)
        ca=up(coverage.astype(np.float32))
        out=cv2.blendLinear(out,up((pigment*255.).astype(np.uint8)),1.-ca,ca)
        bloom=cv2.GaussianBlur(energy,(0,0),3.)
        out=cv2.add(out,up((bloom*np.array([9.,20.,31.],np.float32)).astype(np.uint8)))
        # Render only ashes born at the moving threshold; existing particles
        # move independently, cool and eventually vanish. Reverse paths
        # converge on their silhouette positions during reconstruction.
        delta=age-self.birth
        alive=np.where((delta>=0)&(delta<self.life))[0]
        ash=np.zeros((self.gh,self.gw,3),np.uint8)
        matte=np.zeros((self.gh,self.gw),np.float32)
        for i in alive:
            d=float(delta[i]); q=d/float(self.life[i])
            x=float(self.ax[i]+self.vx[i]*d+math.sin(self.phase[i]+d*7.)*self.bw*.055*d)
            y=float(self.ay[i]+self.vy[i]*d+self.bh*.16*d*d)
            if not (0<=x<self.gw and 0<=y<self.gh):
                continue
            r=max(1,int(self.radius[i]*(1.+.3*q)))
            opacity=(1.-q)**.64
            hot=max(0.,1.-q*3.)
            col=(int(21+20*hot),int(23+91*hot),int(25+212*hot))
            cx,cy=int(x),int(y)
            cv2.circle(ash,(cx,cy),r,col,-1,cv2.LINE_AA)
            cv2.circle(matte,(cx,cy),r,float(opacity),-1)
        if len(alive):
            ma=up(matte)
            out=cv2.blendLinear(out,up(ash),1.-ma,ma)
        # Wisps over the upper plume during the last .7s, shaded charcoal.
        smoke_gain=ease((age-1.72)/.38)*(1.-ease((age-2.42)/.38))
        if smoke_gain>0:
            n=cv2.remap(self.noise2,self.x*2.7,self.y*2.7+(age*95.)%128.,
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
            cx=(self.x0+self.x1)*.5
            puff=np.exp(-((self.x-cx)/(self.bw*.68+1.))**2-((self.y-(self.y0+self.bh*.30-(age-1.7)*self.bh*.28))/(self.bh*.42+1.))**2)
            sm=up(np.clip(puff*(.4+.8*n)*smoke_gain*.27,0,.35).astype(np.float32))
            out=cv2.blendLinear(out,np.full_like(out,45),1.-sm,sm)
        # A small heat-haze displacement confined to visible hot pixels.
        if amount>.02:
            halo=up(cv2.GaussianBlur(coverage,(0,0),2.5))
            bx,by,bw,bh=cv2.boundingRect((coverage>.012).astype(np.uint8))
            if bw and bh:
                x0=max(0,int(bx/self.sx)-3);x1=min(self.w,int((bx+bw)/self.sx)+4)
                y0=max(0,int(by/self.sy)-3);y1=min(self.h,int((by+bh)/self.sy)+4)
                sl=np.s_[y0:y1,x0:x1]
                fx,fy=self.fx[sl],self.fy[sl]
                dx=halo[sl]*np.sin(fy*.09+age*22.)*1.6
                dy=halo[sl]*np.sin(fx*.10+age*19.)*.8
                out[sl]=cv2.remap(out,fx+dx,fy+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        return np.ascontiguousarray(out)


class InfernoState:
    def __init__(self):
        self.start=None
        self.effect=None
        self.mask=None
        self.last_mask=-100.

    def begin(self,hidden,now,mask,seed,ash_count,scale):
        if self.start is not None or mask is None or bbox(mask) is None:
            return False
        self.effect=Inferno(mask,seed,hidden,ash_count,scale)
        self.mask=mask.copy()
        self.last_mask=now
        self.start=now
        return True

    def finish(self,now,teleport):
        if self.start is not None and now-self.start>=INFERNO_TIME:
            teleport.hidden=not self.effect.appearing
            teleport.ready_at=now+COOLDOWN
            self.start=None
            self.effect=None
            self.mask=None
            return True
        return False


def main():
    parser=argparse.ArgumentParser(description="Project POOF V8 - Inferno, directional fire, and smoke teleportation")
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--width',type=int,default=640)
    parser.add_argument('--height',type=int,default=480)
    parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--preview-only',action='store_true')
    parser.add_argument('--no-mirror',action='store_true')
    parser.add_argument('--puffs',type=int,default=72,help='number of smoke puffs (24-160)')
    parser.add_argument('--wave-distance',type=float,default=.045)
    parser.add_argument('--wave-window',type=float,default=1.10)
    parser.add_argument('--wave-strokes',type=int,choices=(2,3),default=2)
    parser.add_argument('--no-flash',action='store_true',help='disable brief brightness change')
    parser.add_argument('--fire-size',type=float,default=4.2,help='projection reach relative to palm size (1.2-6.0)')
    parser.add_argument('--no-shake',action='store_true',help='disable tiny ignition camera shake')
    parser.add_argument('--fast-fire',action='store_true',help='reduce effects render grid for slower CPUs')
    parser.add_argument('--snap-pinch',type=float,default=.30,help='normalized thumb-middle contact threshold')
    parser.add_argument('--snap-release',type=float,default=.62,help='normalized fast-release threshold')
    parser.add_argument('--snap-window',type=float,default=.22,help='maximum seconds between pinch and release')
    parser.add_argument('--ashes',type=int,default=420,help='Inferno ash particle cap (300-500)')
    parser.add_argument('--lock-exposure',action='store_true',help='best-effort camera exposure lock; restored on exit')
    args=parser.parse_args()
    if (min(args.width,args.height,args.fps)<=0 or args.width%2 or args.height%2
            or not 24<=args.puffs<=160 or not 300<=args.ashes<=500
            or not .015<=args.wave_distance<=.20 or not .3<=args.wave_window<=3.0
            or not 1.2<=args.fire_size<=6.0 or not .12<=args.snap_pinch<=.5
            or not args.snap_pinch+.12<=args.snap_release<=1.2
            or not .12<=args.snap_window<=.6):
        parser.error('Invalid dimensions, FPS, puffs, fire size or gesture thresholds; see --help.')
    # The renderer and webcam share a CPU: limit OpenCV worker overhead.
    cv2.setNumThreads(2)
    atlas=PuffAtlas()
    rng=np.random.default_rng()
    cap=cv2.VideoCapture(args.camera)
    exposure_restore=None
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam. Close other camera apps or try --camera 1.')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
        cap.set(cv2.CAP_PROP_FPS,args.fps)
        if args.lock_exposure:
            # Camera backend support varies. Do not promise that this works
            # on all cameras; restore the reported setting on exit.
            old=cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
            current=cap.get(cv2.CAP_PROP_EXPOSURE)
            if old>.20 and np.isfinite(current):
                exposure_restore=(old,current)
                ok=cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,.25)
                ok=cap.set(cv2.CAP_PROP_EXPOSURE,current) and ok
                print('Exposure lock requested; verify camera response.' if ok else 'Camera did not accept exposure lock.')
            else:
                print('Camera exposure lock appears unsupported.')
        cam_ctx=nullcontext(None) if args.preview_only else pyvirtualcam.Camera(
            width=args.width,height=args.height,fps=args.fps,
            fmt=pyvirtualcam.PixelFormat.BGR,backend='obs')
        wave=Wave(args.wave_distance,args.wave_window,args.wave_strokes)
        tracker=MaskTracker()
        teleport=Teleport()
        inferno=InfernoState()
        double_snap=DoubleSnap()
        inferno_pending=False
        snap=VisualSnap(args.snap_pinch,args.snap_release,args.snap_window)
        renderer=DirectionalFireRenderer(int(rng.integers(2**31-1)),scale=.35 if args.fast_fire else .50)
        renderer.shake=not (args.no_shake or args.no_flash)
        hand_fire=DirectionalFire(renderer,size_multiplier=args.fire_size,
                                  frame_shape=(args.height,args.width),
                                  seed=int(rng.integers(2**31-1)))
        face_guard=FaceGuard(args.width,args.height)
        fire_pending=False
        fist_lock=False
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
                mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as segment, \
                mp.solutions.face_detection.FaceDetection(model_selection=0,min_detection_confidence=.55) as faces:
            print('Preview only' if cam is None else 'Virtual camera: '+cam.device)
            print('B: capture room | Wave: smoke | Snap: arm/disarm | Open palm / point: fire | Fist: off')
            print('Double snap or I: Inferno | T: smoke | F: arm fire | X: off | Q: quit')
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
                inferno.finish(now,teleport)
                if due is not None and now>=due:
                    probability=segment.process(rgb).segmentation_mask
                    if probability is not None and np.mean(probability>.5)<.025:
                        bg=frame.copy()
                        teleport=Teleport()
                        inferno=InfernoState()
                        double_snap.reset()
                        tracker.reset()
                        hand_fire.reset()
                        snap.reset()
                        fist_lock=False
                        notice='Background saved! Return to frame.'
                        release=False
                        released_since=None
                    else:
                        notice='Person detected / capture failed. Press B and leave frame.'
                    notice_until=now+3.
                    due=None
                    teleport.ready_at=now+.50
                    wave.reset()

                ready=bg is not None and due is None and teleport.ready(now) and inferno.start is None
                triggered=pending and ready
                pending=False
                fire_allowed=due is None and not teleport.hidden and teleport.start is None and inferno.start is None
                snap_allowed=due is None and teleport.start is None and inferno.start is None
                pose=None
                stamp=now
                # Hand flame can work without a captured room. Teleport still
                # uses the REAL camera while invisible for the return gesture.
                if due is None and (snap_allowed or ready or release):
                    hand_w=min(320,args.width)
                    small=cv2.resize(rgb,(hand_w,max(1,round(hand_w*args.height/args.width))))
                    result=hands.process(small)
                    stamp=time.monotonic()
                    if result.multi_hand_landmarks:
                        pose=HandPose(result.multi_hand_landmarks[0],args.width,args.height)
                palm=pose is not None and pose.palm
                near_face=False
                if snap_allowed and pose is not None:
                    if snap.armed or pose.snap_gap<=args.snap_pinch+.10:
                        face_guard.update(faces,small,stamp,fast=True)
                    near_face=face_guard.blocked(pose,stamp)
                snap_fired=False
                if not snap_allowed:
                    snap.reset()
                    double_snap.reset()
                    fist_lock=False
                elif fist_lock:
                    # Reopening a deliberately closed fist is NOT a new snap.
                    snap.reset()
                    if pose is None or (not pose.fist and pose.snap_gap>=snap.release):
                        fist_lock=False
                else:
                    snap_fired=snap.update(pose.snap_gap if pose is not None else None,stamp,not near_face)
                # A single snap is committed only after the double-snap
                # window expires. F remains instantaneous for hand-fire tests.
                snap_action=double_snap.tick(stamp)
                if snap_fired:
                    action=double_snap.event(stamp)
                    if action=='double':
                        inferno_pending=True
                        snap_action=None
                if fire_allowed and (snap_action=='single' or fire_pending):
                    if hand_fire.toggle(stamp,pose):
                        wave.reset()
                        notice_until=0.
                    else:
                        notice='Show your hand, then press F or snap to arm.'
                        notice_until=stamp+2.
                fire_pending=False
                was_on=hand_fire.on
                hand_fire.observe(pose,stamp,fire_allowed,snap.armed)
                if was_on and not hand_fire.on and pose is not None and pose.fist:
                    fist_lock=True
                    snap.reset()

                # Gesture arbitration: a snap charge/flame and hand waves do
                # not compete. Extinguish fire first to use the wave.
                if release:
                    if palm:
                        released_since=None
                    elif released_since is None:
                        released_since=stamp
                    elif stamp-released_since>=RELEASE_TIME:
                        release=False
                        released_since=None
                    wave.reset()
                elif hand_fire.on or hand_fire.level>.02 or snap.armed or snap_fired or double_snap.first is not None or inferno_pending:
                    wave.reset()
                elif ready and palm:
                    triggered=triggered or wave.update(pose.wave_x,stamp)
                elif not ready or (wave.last_seen is not None and stamp-wave.last_seen>.32):
                    wave.reset()

                stamp=time.monotonic()
                # Segmentation is needed only once per gesture, to seed the
                # cloud around the real body. Raw live frames otherwise pass
                # through unchanged, so no cutout or virtual-background halo.
                mask=None
                if triggered and bg is not None:
                    tracker.reset()
                    probability=segment.process(rgb).segmentation_mask
                    mask=tracker.update(probability,frame.shape[:2])
                if triggered and mask is not None:
                    if teleport.trigger(stamp,mask,atlas,args.puffs,
                                        int(rng.integers(2**31-1))):
                        teleport.start=time.monotonic()
                        hand_fire.reset()
                        snap.reset()
                        release=True
                        released_since=None
                        wave.reset()
                elif triggered:
                    notice='No reliable person mask. Step into the frame.'
                    notice_until=now+2.
                    wave.reset()

                if inferno_pending:
                    inferno_pending=False
                    if ready:
                        probability=segment.process(rgb).segmentation_mask
                        tracker.reset()
                        mask=tracker.update(probability,frame.shape[:2])
                        if inferno.begin(teleport.hidden,stamp,mask,int(rng.integers(2**31-1)),
                                         args.ashes,.35 if args.fast_fire else .50):
                            inferno.start=time.monotonic()
                            hand_fire.reset()
                            wave.reset()
                            snap.reset()
                            double_snap.reset()
                        else:
                            notice='Inferno needs a clear body silhouette.'
                            notice_until=stamp+2.
                    elif bg is None:
                        notice='Capture an empty room with B before Inferno.'
                        notice_until=stamp+2.

                render_time=time.monotonic()
                output=teleport.render(frame,bg,render_time,not args.no_flash)
                if inferno.start is not None:
                    # Refresh the silhouette at a modest cadence only during
                    # the dissolve. A failed mask leaves the previous one.
                    if render_time-inferno.last_mask>.105:
                        prob=segment.process(rgb).segmentation_mask
                        fresh=tracker.update(prob,frame.shape[:2])
                        if fresh is not None:
                            inferno.mask=fresh
                        inferno.last_mask=render_time
                    output=inferno.effect.render(frame,bg,inferno.mask,
                                               min(INFERNO_TIME,render_time-inferno.start))
                elif fire_allowed and teleport.start is None:
                    output=hand_fire.render(output,render_time)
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
                elif inferno.start is not None:
                    status='INFERNO - REASSEMBLING' if inferno.effect.appearing else 'INFERNO - DISINTEGRATING'
                elif teleport.start is not None:
                    status='REAPPEARING' if teleport.hidden else 'VANISHING'
                elif stamp<notice_until:
                    status=notice
                elif hand_fire.firing:
                    status='FIREBALL' if hand_fire.effective_depth>.72 else 'DIRECTIONAL FIRE - hold fist or X to stop'
                elif hand_fire.on:
                    status='FIRE ARMED - open palm or point to fire'
                elif near_face and pose is not None and pose.snap_gap<=args.snap_pinch:
                    status='Move hand away from face to snap' 
                elif double_snap.first is not None:
                    status='SNAP 1 - second snap for Inferno'
                elif snap.armed:
                    status='SNAP READY - release thumb / middle finger quickly'
                elif bg is None:
                    status='Snap or F: arm fire | B: capture room for smoke' 
                elif not teleport.ready(stamp):
                    status=f'Cooldown: {teleport.ready_at-stamp:.1f}s'
                else:
                    status=('HIDDEN - ' if teleport.hidden else 'VISIBLE - ')+(
                        'lower hand to rearm' if release else 'wave: smoke | snap: arm fire')
                cv2.rectangle(preview,(0,0),(args.width,49),(15,15,15),-1)
                cv2.putText(preview,status,(7,17),cv2.FONT_HERSHEY_SIMPLEX,.42,(225,225,225),1,cv2.LINE_AA)
                cv2.putText(preview,f'B Room | T Smoke | F Fire | I Inferno | X Off | Q   {measured_fps:.0f} fps',
                            (7,39),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('Project POOF V8 - local preview',preview)
                key=cv2.waitKey(1)&0xff
                if key in (ord('q'),27):
                    break
                if key==ord('b') and teleport.start is None and inferno.start is None:
                    due=time.monotonic()+CAPTURE_DELAY
                    hand_fire.reset()
                    snap.reset()
                    wave.reset()
                if key==ord('t') and bg is not None and due is None and teleport.ready(time.monotonic()) and inferno.start is None:
                    pending=True
                if key==ord('i') and due is None and teleport.start is None and inferno.start is None:
                    inferno_pending=True
                    double_snap.reset()
                if key==ord('f') and due is None and teleport.start is None and inferno.start is None and not teleport.hidden:
                    fire_pending=True
                if key==ord('x'):
                    hand_fire.stop()
                    snap.reset()
                    fist_lock=True
                    double_snap.reset()
                if cam is not None:
                    cam.sleep_until_next_frame()
                else:
                    # Keep preview cadence comparable to actual virtual camera.
                    delay=1./args.fps-(time.monotonic()-loop_start)
                    if delay>0:
                        time.sleep(delay)
    finally:
        if exposure_restore is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE,exposure_restore[1])
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,exposure_restore[0])
        cap.release()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()




