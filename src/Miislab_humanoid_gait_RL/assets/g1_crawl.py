"""Training pose and contact geometry for the G1 quadrupedal sprint."""

from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils.prims import clone

CRAWL_PITCH = 1.38
CRAWL_HEIGHT = 0.4
SUPPORT_RADIUS = 0.05
CRAWL_JOINT_POS = {
    # Flat-ground inverse-kinematics solution for the pads defined below.
    ".*_hip_pitch_joint": -1.069510,
    "left_hip_roll_joint": 0.103523,
    "right_hip_roll_joint": -0.103523,
    "left_hip_yaw_joint": -0.172515,
    "right_hip_yaw_joint": 0.172515,
    ".*_knee_joint": 1.143917,
    ".*_ankle_pitch_joint": -0.399537,
    "left_ankle_roll_joint": 0.011142,
    "right_ankle_roll_joint": -0.011142,
    ".*_shoulder_pitch_joint": -1.158960,
    "left_shoulder_roll_joint": 0.373875,
    "right_shoulder_roll_joint": -0.373875,
    "left_shoulder_yaw_joint": 0.132439,
    "right_shoulder_yaw_joint": -0.132439,
    ".*_elbow_pitch_joint": 0.868154,
}
SUPPORT_LINKS = ("left_palm_link", "right_palm_link", "left_ankle_roll_link", "right_ankle_roll_link")
SUPPORT_OFFSETS = ((0.03, 0, 0), (0.03, 0, 0), (0.035, 0, -0.025), (0.035, 0, -0.025))
UNSAFE_LINKS = (
    "pelvis",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_elbow_roll_link",
    "right_elbow_roll_link",
)


@clone
def spawn_crawl_g1(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Add palm and sole contact pads to the USD before cloning the articulation."""
    from pxr import Gf, UsdGeom, UsdPhysics

    root = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)
    stage = root.GetStage()
    for link, offset in zip(SUPPORT_LINKS, SUPPORT_OFFSETS, strict=True):
        if "ankle" in link:
            sole = UsdPhysics.CollisionAPI.Get(stage, f"{prim_path}/{link}/Cube")
            if sole:
                sole.CreateCollisionEnabledAttr(False).Set(False)
        pad = UsdGeom.Sphere.Define(stage, f"{prim_path}/{link}/CrawlPad")
        pad.CreateRadiusAttr(SUPPORT_RADIUS)
        pad.AddTranslateOp().Set(Gf.Vec3d(*offset))
        pad.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.55, 0.14)])
        UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
    for link in UNSAFE_LINKS:
        if link == "torso_link":
            continue  # The ordinary G1 torso already has its own collider.
        guard = UsdGeom.Sphere.Define(stage, f"{prim_path}/{link}/CrawlFallContact")
        guard.CreateRadiusAttr(0.055 if link == "pelvis" else 0.043)
        guard.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(guard.GetPrim())
    return root
