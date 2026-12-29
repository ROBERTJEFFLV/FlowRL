"""Optional Isaac Lab scene adapter. Only explicitly declared, pre-step fields are read."""

_FIELDS = {
    "position": (lambda s: s["robot"].data.root_pos_w, "m", "world"),
    "velocity": (lambda s: s["robot"].data.root_lin_vel_w, "m/s", "world"),
    "angular_velocity": (lambda s: s["robot"].data.root_ang_vel_b, "rad/s", "body"),
    "joint_position": (lambda s: s["robot"].data.joint_pos, None, None),
    "ray_hits": (lambda s: s["height_scanner"].data.ray_hits_w, "m", "world"),
}


def scene_fields(scene, prefix="provider", selected=None):
    values, metadata = {}, {}
    for name, (read, unit, frame) in _FIELDS.items():
        if selected is not None and f"{prefix}/{name}" not in selected:
            continue
        try:
            value = read(scene)
        except (AttributeError, KeyError):
            continue
        if value is not None:
            values[name] = value
            metadata[name] = {"unit": unit, "frame": frame, "source": "isaac"}
    return values, metadata
