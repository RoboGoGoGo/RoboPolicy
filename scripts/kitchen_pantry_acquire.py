"""Try a round-package grasp using public cameras and public robot telemetry."""

import json
import sys

import numpy as np
import torch
from kitchen_mug_acquire import MugGuidedGrasp
from kitchen_stereo_servo import vision_image
from kitchen_vision_detector import pixel_from_heat
from scipy.spatial.transform import Rotation

from robopolicy.view_geometry import triangulate

TASK = "RoboScenarioPlacePantryPackageOnPrepStation"


class PantryVisualAcquire(MugGuidedGrasp):
    """Use an antipodal down grasp for cans, with confidence and visual lift evidence."""

    target_task = TASK

    def __init__(self, detector, calibration, contract, *, keypoints_only=False):
        self.keypoints_only = keypoints_only
        super().__init__(detector,calibration,contract)

    def reset(self):
        super().reset()
        self.samples = []
        self.lift_seen = False
        self.reported = False
        self.vision_rejection = None

    def estimate(self, public):
        images = np.stack([vision_image(public[name],self.size) for name in self.names])
        pixels = torch.from_numpy(images).permute(0,3,1,2).float()/255.
        with torch.inference_mode():
            heat,confidence,depth,masks = self.net.with_mask(pixels)
            points = pixel_from_heat(heat,self.size).numpy()
            scores = confidence.sigmoid().numpy()
            mask_support = masks.sigmoid().flatten(1).amax(1).numpy()
        if min(scores)<.52 or (not self.keypoints_only and min(mask_support)<.18):
            self.vision_rejection = {"gate":"visibility","confidence":scores.tolist(),"mask_peak":mask_support.tolist()}
            return None
        fuse = triangulate(list(zip(self.cameras,points,map(float,scores),strict=True)),
                           max_pixel_error=7.,max_ray_error=.05)
        if fuse is None:
            self.vision_rejection = {"gate":"stereo_agreement","pixels":points.tolist()}
            return None
        location = fuse.point
        camera_depth = [float((cam.rotation.T@(location-cam.origin))[2]) for cam in self.cameras]
        if np.max(np.abs(np.asarray(camera_depth)-depth.numpy()))>.19:
            self.vision_rejection = {"gate":"depth_agreement","depth_m":depth.tolist(),"stereo_depth_m":camera_depth}
            return None
        x,y,z = location
        # Camera triangulation returns coordinates above the native controller origin,
        # not heights above the kitchen floor.
        if not (.15<=x<=1.05 and abs(y)<=.69 and .10<=z<=.67):
            self.vision_rejection = {"gate":"controller_workspace","estimate_m":location.tolist()}
            return None
        self.vision_rejection = None
        return location

    def action(self, public, state):
        if self.complete:
            return None
        self.ticks += 1
        self.age += 1
        tool = self.matrix@state[self.tool_xyz]+self.origin
        tool_rotation = self.matrix@Rotation.from_quat(state[self.tool_quat]).as_matrix()
        if self.stage=="locate":
            candidate = self.estimate(public)
            if candidate is None:
                self.complete = True
                print(json.dumps({"pantry_visual_acquire":"no_matching_stereo_target","detail":self.vision_rejection}),
                      file=sys.stderr,flush=True)
                return None
            self.target = candidate.copy()
            along = np.array([0.,1.,0.])
            if along@tool_rotation[:,0]<0:
                along *= -1
            down = np.array([0.,0.,-1.])
            self.orientation = np.column_stack((along,np.cross(down,along),down))
            self.stage,self.age = "align",0
        if self.stage=="align":
            if self.age%6==0:
                candidate = self.estimate(public)
                if candidate is not None and np.linalg.norm(candidate-self.target)<.065:
                    self.target = .80*self.target+.20*candidate
            above = self.target+[0.,0.,.14]
            ang = Rotation.from_matrix(self.orientation@tool_rotation.T).magnitude()
            if np.linalg.norm(tool-above)<.034 and ang<.47:
                self.stage,self.age = "descend",0
            elif self.age>=76:
                self.complete = True
                print(json.dumps({"pantry_visual_acquire":"alignment_timeout","position_error_m":
                                  float(np.linalg.norm(tool-above)),"orientation_error_rad":ang}),
                      file=sys.stderr,flush=True)
                return None
            else:
                return self.wrist_action(tool,tool_rotation,above,-1.)
        pinch = self.target+[0.,0.,.006]
        if self.stage=="descend":
            if np.linalg.norm(tool-pinch)<.020:
                self.stage,self.age = "pinch",0
            elif self.age>=57:
                self.complete = True
                print(json.dumps({"pantry_visual_acquire":"descend_timeout","position_error_m":
                                  float(np.linalg.norm(tool-pinch))}),file=sys.stderr,flush=True)
                return None
            else:
                return self.wrist_action(tool,tool_rotation,pinch,-1.)
        if self.stage=="pinch":
            if self.age<22:
                return self.wrist_action(tool,tool_rotation,pinch,1.)
            self.stage,self.age = "lift",0
        if self.stage=="lift":
            goal = pinch+[0.,0.,.16]
            if self.age%6==0:
                candidate = self.estimate(public)
                if candidate is not None:
                    self.samples.append(float(candidate[2]-self.target[2]))
            if self.age>=52 or (self.age>=18 and np.linalg.norm(tool-goal)<.033):
                self.complete = True
                self.lift_seen = sum(height>.065 for height in self.samples)>=2
                print(json.dumps({"pantry_visual_acquire_ticks":self.ticks,
                                  "positive_visual_lift_evidence":self.lift_seen,
                                  "max_visual_height_gain_m":max(self.samples,default=0.)}),file=sys.stderr,flush=True)
                return None
            return self.wrist_action(tool,tool_rotation,goal,1.)
        return None
