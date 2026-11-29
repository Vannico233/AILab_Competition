import math
import numpy as np
from scipy.spatial.transform import Rotation

PROMPT = (
    "Face the center of the refrigerator. With the right arm staying still, "
    "grasp the green paddle with the rolled left wrist, pull the door to about 40 degrees, "
    "release the paddle, then push the door open with the left gripper and withdraw."
)


def open_with_left(e, option, result):
    from env.controller.simulator_core import fk, pose, transform, Miss
    from scipy.optimize import least_squares
    from door_contact import PADDLE

    hand = "left"
    e.wrist = hand
    door = "/World/UpperDoor"

    def angle():
        return e.angle("UpperDoor", "z")

    def joint_values(side):
        return np.array([e.dc.get_dof_position(e.dof(f"{side}_arm_joint{k}")) for k in range(1, 8)])

    e.right_initial = joint_values("right")
    e.right_drift = 0.0
    e.push_contact_ticks = 0
    e.push_contact_gain = 0.0
    e.push_links = set()
    old_ticks = e.ticks

    def gripper_contact():
        return any(any("/World/UpperDoor/" in p for p in pair) and
                   any("/World/R1/left_gripper_" in p for p in pair) for pair in e.contact)

    def ticks(n):
        if getattr(e, "checking_push", False):
            for _ in range(n):
                before = angle()
                old_ticks(1)
                for pair in e.contact:
                    if not any("/World/UpperDoor/" in p for p in pair):
                        continue
                    arm = [p for p in pair if "/World/R1/" in p]
                    if any("/left_gripper_" not in p for p in arm):
                        raise Miss(f"Arm collision while pushing: {arm}")
                    e.push_links.update(arm)
                if gripper_contact():
                    e.push_contact_ticks += 1
                    e.push_contact_gain += max(0.0, angle() - before)
        else:
            old_ticks(n)
        e.right_drift = max(e.right_drift, float(np.max(abs(joint_values("right") - e.right_initial))))

    e.ticks = ticks
    b = e.link("base_link")
    f = e.world("/World/Fridge/Shelf")
    result.update(
        centerline_error_m=float(abs(b[0, 3] - f[0, 3])),
        heading_deg=float(np.degrees(np.arctan2(b[1, 0], b[0, 0]))),
    )
    assert result["centerline_error_m"] < 0.001 and abs(result["heading_deg"] - 90) < 0.1
    axis = Rotation.from_euler("y", option["tilt"], degrees=True).apply([1.0, 0.0, 0.0])
    location = np.array([option["x"], -0.0075, option["z"]])

    def grasp(gap):
        return e.world(door) @ pose(location - gap * axis, axis, [0, 1, 0])

    e.mark("Left hand / approach the upper edge of the green paddle")
    e.grip(hand, False)
    e.approach_door(hand, grasp(0.065), seed=option["seed"], tol=0.011)
    for gap in (0.035, 0.012, 0.0):
        e.approach_door(hand, grasp(gap), tol=0.0055)
    if abs(angle()) > 5:
        raise Miss(f"Door disturbed before grasp: {angle():.1f}")
    e.grip(hand, True, PADDLE)
    e.mark("Left hand / pull the door to 40 degrees")
    e.pulling = True
    held = np.linalg.solve(e.world(door), e.tcp(hand))
    hinge = e.world(door)[:3, 3].copy()

    def leaf(a):
        return transform(hinge, Rotation.from_euler("z", a, degrees=True))

    for a in np.arange(angle() + 2, 45.0, 2):
        e.follow_door(hand, leaf(a) @ held, part=PADDLE, tol=0.014)
        if angle() >= 39:
            break
    release = angle()
    if not 36 <= release <= 44 or not e.both(hand, PADDLE):
        raise Miss(f"Grasp at release invalid: {release:.1f}")
    e.pulling = False
    e.mark("Left hand / open fingers and switch to a push")
    e.grip(hand, False)
    if e.both(hand, PADDLE):
        raise Miss("Paddle still pinched")
    start = angle()
    result.update(left_pull_deg=release, angle_after_release_deg=start)
    # Positive door-local Y is the inside of the open leaf. Its back face is at 30 mm.
    from pxr import Usd, UsdGeom
    def lower_edge():
        cache = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
        inverse = UsdGeom.XformCache().GetLocalToWorldTransform(e.stage.GetPrimAtPath(door)).GetInverse()
        minima = []
        for link in e.stage.GetPrimAtPath("/World/R1").GetChildren():
            if not link.GetName().startswith("left_gripper"):
                continue
            for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh):
                    bound = cache.ComputeWorldBound(prim)
                    bound.Transform(inverse)
                    box = bound.ComputeAlignedRange()
                    minima.append(float(box.GetMin()[1]))
        if not minima:
            raise Miss("Cannot measure the left gripper geometry")
        return min(minima)

    def go(m, tol=.009):
        # The rolled pull posture is near a wrist limit. Preserve position and allow
        # the wrist to rotate as the elbow retracts, then follow the moving leaf.
        chain = e.chains[hand]
        lo, hi = np.array([bounds for _, axis, bounds in chain if axis is not None]).T
        joints = [e.dof(f"left_arm_joint{k}") for k in range(1,8)]
        previous = None
        for _ in range(7):
            tip = e.tcp(hand)
            if np.linalg.norm(tip[:3,3]-m[:3,3]) <= tol:
                return
            q = np.clip(joint_values(hand),lo+.0003,hi-.0003)
            mount = tip @ np.linalg.inv(fk(chain,q))
            def loss(v):
                t = mount @ fk(chain,v)
                return np.r_[2.5*(t[:3,3]-m[:3,3]),.036*(t[:3,0]-m[:3,0]),
                             .014*(t[:3,1]-m[:3,1]),.005*(v-q)]
            cmd = least_squares(loss,q,bounds=(lo+.0001,hi-.0001),max_nfev=120).x
            if previous is not None:
                cmd = np.clip(cmd + .85*np.clip(previous-q,-.12,.12),lo+.0001,hi-.0001)
            previous = cmd.copy()
            e.record(dict(op="joint_posture",targets={f"left_arm_joint{k}":float(v) for k,v in enumerate(cmd,1)}))
            increment = .012 if getattr(e,"checking_push",False) else .038
            for u in np.linspace(0,1,max(4,math.ceil(np.max(abs(cmd-q))/increment)))[1:]:
                for joint,v in zip(joints,q+(cmd-q)*(u*u*(3-2*u))):
                    e.dc.set_dof_position_target(joint,float(v))
                e.ticks(5)
            e.ticks(16)
        err=np.linalg.norm(e.tcp(hand)[:3,3]-m[:3,3])
        if err>tol and not (getattr(e,"checking_push",False) and gripper_contact() and err<.045):
            raise Miss(f"Left-hand waypoint missed by {err:.3f} m")

    e.mark("Left hand / retract from the paddle")
    origin = e.tcp(hand)[:3,3].copy()
    lift = e.tcp(hand).copy()
    lift[:3,3] -= .045*b[:3,0]
    lift[2,3] += .055
    go(lift, tol=.019)
    result["measured_retraction_m"] = float((origin-e.tcp(hand)[:3,3]) @ b[:3,0])
    if result["measured_retraction_m"] < .024:
        raise Miss("Left hand did not retract away from the paddle")
    e.grip(hand, True)
    e.mark("Left hand / pass the free edge and extend to the left side")
    edge_frame = e.world(door).copy()
    staging = np.linalg.solve(edge_frame, e.tcp(hand))
    # Round the free edge above the green paddle before turning inward.
    for xyz in ((-.525,-.015,.190),(-.525,.038,.190),(-.495,.100,.190)):
        staging[:3,3] = xyz
        go(edge_frame @ staging,tol=.022)
    if abs(angle()-start)>12:
        raise Miss("Door disturbed before rightward push")
    # Once past the paddle, move inward along the face to push the panel.
    staging[0,3] = -.365
    go(e.world(door) @ staging, tol=.018)
    clearance = lower_edge() - .030
    if clearance < .004:
        staging[1,3] += .010 - clearance
        go(e.world(door) @ staging, tol=.018)
        clearance = lower_edge() - .030
    result["whole_gripper_clearance_m"] = clearance
    if clearance <= 0 or gripper_contact():
        raise Miss(f"Gripper has not cleared the inside face: {clearance:.4f} m")
    e.mark("Left hand / push the leaf to the right from its inside face")
    e.checking_push = True
    ready = np.linalg.solve(e.world(door), e.tcp(hand))
    ready[1,3] -= clearance + .006
    # Approach the back face gradually so the first impact does not fling the leaf.
    for fraction in np.linspace(0.,1.,8)[1:]:
        target = ready.copy()
        target[1,3] += (1-fraction)*(clearance+.006)
        go(e.world(door) @ target, tol=.006)
        if gripper_contact():
            break
    # Maintain pressure with one accelerating sweep. Pausing at each intermediate
    # pose lets this freely hinged door coast ahead of the gripper.
    chain = e.chains[hand]
    lo, hi = np.array([bounds for _,axis,bounds in chain if axis is not None]).T
    joints=[e.dof(f"left_arm_joint{k}") for k in range(1,8)]
    start_angle=angle()
    mount=e.tcp(hand) @ np.linalg.inv(fk(chain,joint_values(hand)))
    reference=ready.copy()
    reference[1,3] -= .007
    q=np.clip(joint_values(hand),lo+.001,hi-.001)
    for target_angle in np.arange(start_angle+2.,101.,2.):
        if angle()>=96.: break
        goal=leaf(target_angle) @ reference
        def sweep_loss(v):
            m=mount @ fk(chain,v)
            return np.r_[2.5*(m[:3,3]-goal[:3,3]),.04*(m[:3,0]-goal[:3,0]),
                         .02*(m[:3,1]-goal[:3,1]),.004*(v-q)]
        target=least_squares(sweep_loss,q,bounds=(lo+.0001,hi-.0001),max_nfev=80).x
        e.record(dict(op="joint_posture",targets={f"left_arm_joint{k}":float(v) for k,v in enumerate(target,1)}))
        duration=max(2,int(120*(math.sqrt((target_angle-start_angle)/48.)-math.sqrt(max(0.,target_angle-start_angle-2.)/48.))))
        for u in np.linspace(0.,1.,duration+1)[1:]:
            for joint,value in zip(joints,q+(target-q)*u):
                e.dc.set_dof_position_target(joint,float(value))
            e.ticks(1)
        q=target
    e.ticks(12)
    result.update(
        left_push_contact_ticks=e.push_contact_ticks,
        left_push_contact_gain_deg=e.push_contact_gain,
        left_push_end_deg=angle(),
        left_push_links=sorted(e.push_links),
    )
    e.mark("Left hand / withdraw above the paddle")
    g = e.tcp(hand).copy()
    g[2, 3] += .045
    g[:3, 3] += .080 * e.world(door)[:3, 1]
    go(g, tol=.020)
    e.checking_push = False
    e.ticks(160)
    first = angle()
    e.ticks(100)
    last = angle()
    for _ in range(5):
        if last > 90 and abs(last - first) <= 1:
            break
        first = last
        e.ticks(100)
        last = angle()
    result.update(previous_door_deg=first, final_hand_touches_door=bool(gripper_contact()))
    result.update(door_deg=last, right_max_joint_drift_deg=float(np.degrees(e.right_drift)))
    if (
        last <= 90
        or abs(last - first) > 1
        or gripper_contact()
        or e.push_contact_gain < 15
        or e.push_contact_ticks < 8
        or e.right_drift > math.radians(0.75)
    ):
        raise Miss(f"Final check: {result}")
    assert all(
        a["action"].get("hand", "left") == "left"
        and all("right" not in k for k in a["action"].get("targets", {}))
        for a in e.actions
    )
    return dict(result, **e.grasp_metrics)
