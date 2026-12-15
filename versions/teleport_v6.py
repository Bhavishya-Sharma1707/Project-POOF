"""Project POOF V6 - smoke teleportation + snap-activated hand fire.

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
    """Pixel-space palm geometry from MediaPipe's 21 landmarks."""
    def __init__(self, hand, width, height):
        p=np.array([(l.x*width,l.y*height,l.z*width*.45)
                    for l in hand.landmark],np.float32)
        palm_width=np.linalg.norm(p[5]-p[17])
        palm_length=np.linalg.norm(p[0]-p[9])
        self.scale=float(np.clip(.5*(palm_width+palm_length),10.,min(width,height)*.40))
        center=(p[0]+p[5]+p[9]+p[13]+p[17])/5.
        # Near upper palm, where the gas-like flame appears to originate.
        anchor=center+.19*(p[9]-p[0])
        self.anchor=np.array([np.clip(anchor[0],0,width-1),
                              np.clip(anchor[1],0,height-1)],np.float32)
        self.wave_x=float(np.mean(p[[0,5,9,13,17],0])/width)
        self.snap_gap=float(np.linalg.norm(p[4]-p[12])/self.scale)
        self.palm=open_palm(hand,width/height)
        curled=[np.linalg.norm(p[t]-p[0])<1.05*np.linalg.norm(p[t-2]-p[0])
                for t in (8,12,16,20)]
        self.fist=bool(curled[0] and curled[1] and sum(curled)>=3)


class VisualSnap:
    """Thumb/middle-finger contact followed by a quick release.

    No microphone, audio recording, external APIs, or extra packages.
    Camera FPS/visibility limit actual snap recognition; F is the backup.
    """
    def __init__(self,pinch=.32,release=.62,window=.28):
        self.pinch,self.release,self.window=pinch,release,window
        self.last_trigger=-100.
        self.reset()

    def reset(self):
        self.armed=False
        self.last_pinched=None
        self.last_seen=None

    def update(self,gap,now):
        if gap is None:
            if self.last_seen is not None and now-self.last_seen>.18:
                self.reset()
            return False
        if self.last_seen is not None and now-self.last_seen>.18:
            self.reset()
        self.last_seen=now
        if now-self.last_trigger<.58:
            self.armed=False
            return False
        if gap<=self.pinch:
            self.armed=True
            self.last_pinched=now
            return False
        if self.armed:
            if now-self.last_pinched>self.window:
                self.reset()
                return False
            if gap>=self.release:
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


class FlameRenderer:
    """Original procedural flame: advected multifractal texture and hot tongues.

    All turbulence is animated continuously. A small fixed simulation canvas
    is composited only into a hand-local ROI; no full-frame background or
    person-mask compositing is involved.
    """
    def __init__(self, seed=917, size=(112,160)):
        rng=np.random.default_rng(seed)
        self.w,self.h=size
        self.x,self.y=np.meshgrid(np.linspace(-1,1,self.w,dtype=np.float32),
                                  np.linspace(1.25,-.32,self.h,dtype=np.float32))
        self.mapx=((self.x+1.)*.5*170.).astype(np.float32)
        self.mapy=((1.25-self.y)*128.).astype(np.float32)
        self.noise1=periodic_noise(rng,256,(5,11,23,47))
        self.noise2=periodic_noise(rng,256,(8,17,36,61))
        # Temperature-to-color LUT, in OpenCV BGR channel order.
        stops=np.array([0.,.16,.32,.52,.72,.87,1.])
        pigments=np.array([[0,9,100],[0,27,222],[1,76,255],[8,147,255],
                           [35,211,255],[148,246,255],[242,255,255]],np.float32)
        self.lut=np.stack([np.interp(np.linspace(0,1,256),stops,pigments[:,i])
                           for i in range(3)],axis=1).astype(np.uint8)
        # Each tongue has a different height, taper, position and flicker rate.
        self.tongues=[(-.39,.57,.15,0.2,7.1),(-.21,.82,.21,2.4,5.5),
                      (.00,1.00,.26,1.2,5.0),(.22,.78,.19,4.1,6.2),
                      (.39,.52,.15,5.3,7.6)]
        self.palm_glow=np.exp(-((self.x/.44)**2+((self.y+.04)/.22)**2)*1.35).astype(np.float32)

    def field(self, age, strength, lean=0.):
        # Tile sampling drifts steadily upward rather than randomly flashing.
        tx=np.remainder(self.mapx+9.*math.sin(age*1.7),256.).astype(np.float32)
        ty=np.remainder(self.mapy+(age*105.)%256.,256.).astype(np.float32)
        n1=cv2.remap(self.noise1,tx,ty,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        n2=cv2.remap(self.noise2,
                     np.remainder(self.mapx*1.55-(age*19.)%256.,256.).astype(np.float32),
                     np.remainder(self.mapy*1.32+(age*159.)%256.,256.).astype(np.float32),
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        s=clamp01(strength)
        # Grow into place during ignition; shrink as fuel disappears.
        height_scale=.33+.67*ease(s)
        y=self.y/max(height_scale,.01)
        x=self.x
        body=np.zeros_like(x)
        inner=np.zeros_like(x)
        flicker=.91+.07*math.sin(age*8.8)+.035*math.sin(age*17.1)
        for offset,span,width,phase,rate in self.tongues:
            top=span*flicker*(.88+.14*math.sin(age*rate+phase)+.08*math.sin(age*rate*1.73+phase))
            q=np.clip(y/max(top,.15),0.,1.)
            center=offset*(.52+.71*q)+(.10+.14*q)*np.sin(age*4.2+phase+q*5.)*q+lean*q*q
            center+=(n1-.5)*(.10+.32*q)+(n2-.5)*(.035+.10*q)
            taper=width*(.78+.58*np.sin(np.pi*q))*(1.-q)**.64+.012
            d=np.abs(x-center)/taper
            side=1.-smooth01_array((d-.37)/.88)
            tip=smooth01_array((top-y)/(.12+.07*top))
            base_line=-.075+.12*np.abs(x)**1.5+(n1-.5)*.07
            base=smooth01_array((y-base_line)/.13)
            f=side*tip*base
            body=np.maximum(body,f)
            inner=np.maximum(inner,np.maximum(0.,1.-d)*tip*base)
        # A lower lobe ties the tongues together, without a solid triangular edge.
        base=((x+(n1-.5)*.10)/.26)**2+((y-.055)/.20)**2
        root=np.exp(-base*1.9)*smooth01_array((y+.06)/.10)
        body=np.maximum(body,.87*root)
        shaped=np.clip(body*(.48+.70*n1+.19*n2),0.,1.)
        alpha=shaped*s*.98
        # Hot inner core, progressively cooler orange/red edges and flame tips.
        temp=np.clip(.08+.40*body+.23*inner+.26*(1.-np.clip(y,0,1))+
                     .32*(n1-.5)+.18*(n2-.5)-.20*np.clip(y,0,1),0.,1.)
        return alpha.astype(np.float32),self.lut[(temp*255.).astype(np.uint8)]

    def overlay(self,image,anchor,palm,age,strength,size_multiplier=2.65,lean=0.):
        h,w=image.shape[:2]
        height=float(np.clip(palm*size_multiplier,36.,h*.49))
        extent=height*.65
        left,right=int(math.floor(anchor[0]-extent)),int(math.ceil(anchor[0]+extent))
        top,bottom=int(math.floor(anchor[1]-1.25*height)),int(math.ceil(anchor[1]+.32*height))
        if right<=left or bottom<=top:
            return image
        x0,x1=max(0,left),min(w,right)
        y0,y1=max(0,top),min(h,bottom)
        if x1<=x0 or y1<=y0:
            return image
        alpha,color=self.field(age,strength,lean)
        # Diffuse emitted light illuminates the palm and immediate surroundings.
        radiance=cv2.GaussianBlur(alpha,(0,0),7.)*.72+self.palm_glow*strength*.44
        radiance=np.clip(radiance,0.,1.)
        warm=(radiance[...,None]*np.array([3.,48.,98.],np.float32)).astype(np.uint8)
        dims=(right-left,bottom-top)

        def projected(local):
            a=cv2.resize(local,dims,interpolation=cv2.INTER_LINEAR)
            return a[y0-top:y1-top,x0-left:x1-left]

        a=projected(alpha)
        pigment=projected(color)
        crop=image[y0:y1,x0:x1]
        # Heat haze is confined to the hot air around/above the flame.
        # Displacement is sub-2 pixels at normal scale and fades with fire.
        hot_air=np.clip(cv2.GaussianBlur(alpha,(0,0),5.5)*1.35,0.,1.)*(1.-alpha*.80)
        hot_air*=smooth01_array((self.y-.13)/.35)
        hx=hot_air*np.sin(self.y*19.+self.x*12.-age*13.)
        hy=hot_air*np.sin(self.x*20.-self.y*7.+age*11.)
        xx,yy=np.meshgrid(np.arange(x1-x0,dtype=np.float32),
                          np.arange(y1-y0,dtype=np.float32))
        amp=min(2.2,height*.010)
        refracted=cv2.remap(crop,xx+projected(hx)*amp,yy+projected(hy)*amp,
                            cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        lit=cv2.add(refracted,projected(warm))
        # Alpha is local to the flame. Elsewhere the actual webcam is intact.
        image[y0:y1,x0:x1]=cv2.blendLinear(lit,pigment,1.-a,a)
        return image


class HandFire:
    """Tracks the hand, toggles fire, and advects independent world-space sparks."""
    def __init__(self, renderer, seed=27, size_multiplier=2.65):
        self.renderer=renderer
        self.rng=np.random.default_rng(seed)
        self.size_multiplier=size_multiplier
        self.anchor=None
        self.palm=0.
        self.lean=0.
        self.on=False
        self.level=0.
        self.last_seen=None
        self.last_time=None
        self.ignited_at=0.
        self.fist_since=None
        self.sparks=[]
        self.spawn_credit=0.

    def reset(self):
        self.on=False
        self.level=0.
        self.lean=0.
        self.anchor=None
        self.last_seen=None
        self.fist_since=None
        self.sparks.clear()
        self.spawn_credit=0.

    def toggle(self,now,pose):
        if self.on:
            self.stop()
            return True
        if pose is None:
            return False
        self.anchor=pose.anchor.copy()
        self.palm=pose.scale
        self.lean=0.
        self.last_seen=now
        self.on=True
        self.ignited_at=now
        self.level=max(self.level,.26)
        self.fist_since=None
        return True

    def stop(self):
        self.on=False
        self.fist_since=None
        self.spawn_credit=0.

    def observe(self,pose,now,allow=True,snap_armed=False):
        dt=1./30. if self.last_time is None else float(np.clip(now-self.last_time,0.,.10))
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
                movement=float(np.linalg.norm(pose.anchor-self.anchor))/max(self.palm,1.)
                follow=float(np.clip(.72+movement*.5,.72,1.))
                velocity=(pose.anchor[0]-self.anchor[0])*follow/max(dt,.01)
                desired_lean=float(np.clip(-velocity/max(self.palm,10.)*.055,-.30,.30))
                self.lean+=.42*(desired_lean-self.lean)
                self.anchor+=follow*(pose.anchor-self.anchor)
                self.palm+=.64*(pose.scale-self.palm)
            if self.on and now-self.ignited_at>.85 and pose.fist:
                if self.fist_since is None:
                    self.fist_since=now
                elif now-self.fist_since>=.34:
                    self.stop()
            else:
                self.fist_since=None
        else:
            self.fist_since=None
            if self.last_seen is not None and now-self.last_seen>.45:
                self.stop()

        tracking=self.last_seen is not None and now-self.last_seen<=.16
        target=1. if self.on and tracking else 0.
        tau=.075 if target>self.level else .10
        self.level+=(target-self.level)*(1.-math.exp(-dt/tau))
        if self.level<.008:
            self.level=0.
        # Sparks live independently in camera space, even as the palm moves.
        for p in self.sparks:
            p[0]+=p[2]*dt
            p[1]+=p[3]*dt
            p[2]+=math.sin(now*5.+p[6])*self.palm*.22*dt
            p[3]-=self.palm*.18*dt
            p[4]+=dt
        self.sparks=[p for p in self.sparks if p[4]<p[5]]
        if self.on and tracking and self.anchor is not None:
            self.spawn_credit+=dt*(22.+27.*self.level)
            n=min(6,int(self.spawn_credit))
            self.spawn_credit-=n
            for _ in range(n):
                if len(self.sparks)>=85:
                    break
                r=self.rng
                x=self.anchor[0]+r.uniform(-.22,.22)*self.palm
                y=self.anchor[1]-r.uniform(.12,.78)*self.palm
                vx=r.uniform(-.82,.82)*self.palm
                vy=-r.uniform(1.5,3.4)*self.palm
                self.sparks.append([x,y,vx,vy,0.,r.uniform(.24,.69),
                                    r.uniform(0.,math.tau),r.uniform(.6,1.4)])

    def render(self,frame,now):
        if self.level==0. and not self.sparks:
            return frame
        out=frame.copy()
        if self.anchor is not None and self.level>0.:
            out=self.renderer.overlay(out,self.anchor,self.palm,
                                      max(0.,now-self.ignited_at)*1.0,
                                      self.level,self.size_multiplier,self.lean)
        if self.sparks:
            h,w=out.shape[:2]
            sparks=np.zeros_like(out)
            for x,y,vx,vy,age,life,phase,r in self.sparks:
                if not (0<=x<w and 0<=y<h):
                    continue
                fade=(1.-age/life)**.72*(.78+.22*math.sin(age*31.+phase))
                color=tuple(int(c*fade) for c in (42,193,255))
                tail=(int(x-vx*.023),int(y-vy*.023))
                cv2.line(sparks,tail,(int(x),int(y)),color,1,cv2.LINE_AA)
                cv2.circle(sparks,(int(x),int(y)),max(1,round(r)),color,-1,cv2.LINE_AA)
            out=cv2.add(out,sparks)
        return np.ascontiguousarray(out)


def main():
    parser=argparse.ArgumentParser(description="Project POOF V6 - real-time smoke teleportation and hand fire")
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
    parser.add_argument('--fire-size',type=float,default=2.65,help='flame height relative to palm size (1.2-4.5)')
    parser.add_argument('--snap-pinch',type=float,default=.32,help='normalized thumb-middle contact threshold')
    parser.add_argument('--snap-release',type=float,default=.62,help='normalized fast-release threshold')
    parser.add_argument('--snap-window',type=float,default=.28,help='maximum seconds between pinch and release')
    args=parser.parse_args()
    if (min(args.width,args.height,args.fps)<=0 or args.width%2 or args.height%2
            or not 24<=args.puffs<=160
            or not .015<=args.wave_distance<=.20 or not .3<=args.wave_window<=3.0
            or not 1.2<=args.fire_size<=4.5 or not .12<=args.snap_pinch<=.5
            or not args.snap_pinch+.12<=args.snap_release<=1.2
            or not .12<=args.snap_window<=.6):
        parser.error('Invalid dimensions, FPS, puffs, fire size or gesture thresholds; see --help.')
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
        snap=VisualSnap(args.snap_pinch,args.snap_release,args.snap_window)
        hand_fire=HandFire(FlameRenderer(),size_multiplier=args.fire_size,
                           seed=int(rng.integers(2**31-1)))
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
                mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as segment:
            print('Preview only' if cam is None else 'Virtual camera: '+cam.device)
            print('B: capture background | Wave: teleport | Snap: hand fire | Hold fist: extinguish')
            print('T: test smoke | F: toggle hand fire | X: extinguish | Q: quit')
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

                ready=bg is not None and due is None and teleport.ready(now)
                triggered=pending and ready
                pending=False
                fire_allowed=due is None and not teleport.hidden and teleport.start is None
                pose=None
                stamp=now
                # Hand flame can work without a captured room. Teleport still
                # uses the REAL camera while invisible for the return gesture.
                if due is None and (fire_allowed or ready or release):
                    hand_w=min(320,args.width)
                    small=cv2.resize(rgb,(hand_w,max(1,round(hand_w*args.height/args.width))))
                    result=hands.process(small)
                    stamp=time.monotonic()
                    if result.multi_hand_landmarks:
                        pose=HandPose(result.multi_hand_landmarks[0],args.width,args.height)
                palm=pose is not None and pose.palm
                snap_fired=False
                if not fire_allowed:
                    snap.reset()
                    fist_lock=False
                elif fist_lock:
                    # Reopening a deliberately closed fist is NOT a new snap.
                    snap.reset()
                    if pose is None or (not pose.fist and pose.snap_gap>=snap.release):
                        fist_lock=False
                else:
                    snap_fired=snap.update(pose.snap_gap if pose is not None else None,stamp)
                if fire_allowed and (snap_fired or fire_pending):
                    if hand_fire.toggle(stamp,pose):
                        wave.reset()
                        notice_until=0.
                    else:
                        notice='Show your hand, then press F or snap.'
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
                elif hand_fire.on or hand_fire.level>.02 or snap.armed or snap_fired:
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

                render_time=time.monotonic()
                output=teleport.render(frame,bg,render_time,not args.no_flash)
                if fire_allowed and teleport.start is None:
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
                elif teleport.start is not None:
                    status='REAPPEARING' if teleport.hidden else 'VANISHING'
                elif stamp<notice_until:
                    status=notice
                elif hand_fire.on:
                    status='FIRE ACTIVE - snap again or hold a fist to stop'
                elif snap.armed:
                    status='SNAP READY - release thumb / middle finger quickly'
                elif bg is None:
                    status='Snap or F: hand fire | B: capture room for smoke' 
                elif not teleport.ready(stamp):
                    status=f'Cooldown: {teleport.ready_at-stamp:.1f}s'
                else:
                    status=('HIDDEN - ' if teleport.hidden else 'VISIBLE - ')+(
                        'lower hand to rearm' if release else 'wave: smoke | snap: fire')
                cv2.rectangle(preview,(0,0),(args.width,49),(15,15,15),-1)
                cv2.putText(preview,status,(7,17),cv2.FONT_HERSHEY_SIMPLEX,.42,(225,225,225),1,cv2.LINE_AA)
                cv2.putText(preview,f'B Room | T Smoke | F Fire | X Off | Q Quit   {measured_fps:.0f} fps',
                            (7,39),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('Project POOF V6 - local preview',preview)
                key=cv2.waitKey(1)&0xff
                if key in (ord('q'),27):
                    break
                if key==ord('b') and teleport.start is None:
                    due=time.monotonic()+CAPTURE_DELAY
                    hand_fire.reset()
                    snap.reset()
                    wave.reset()
                if key==ord('t') and bg is not None and due is None and teleport.ready(time.monotonic()):
                    pending=True
                if key==ord('f') and due is None and teleport.start is None and not teleport.hidden:
                    fire_pending=True
                if key==ord('x'):
                    hand_fire.stop()
                    snap.reset()
                    fist_lock=True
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



