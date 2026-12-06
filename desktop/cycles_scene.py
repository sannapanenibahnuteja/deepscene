"""Executed by Blender's Python, never imported by the desktop interpreter."""
import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector


def point_at(obj, target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat("-Z", "Y").to_euler()


def material(name, color, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    return mat


def create_demo(path):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    profile = [(0, 0), (.32, 0), (.39, .04), (.42, .18), (.46, .95), (.45, 1),
               (.4, 1), (.395, .95), (.36, .18), (0, .14)]
    vertices = [(r*math.cos(i*2*math.pi/96), r*math.sin(i*2*math.pi/96), z) for r, z in profile for i in range(96)]
    faces = []
    for j in range(len(profile)-1):
        for i in range(96):
            a, b = j*96+i, j*96+(i+1)%96
            faces.append((a, b, b+96, a+96))
    mesh = bpy.data.meshes.new("Wheel-thrown mug")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mug = bpy.data.objects.new("Ceramic mug", mesh)
    bpy.context.collection.objects.link(mug)
    ceramic = material("Terracotta ceramic", (.31, .065, .028), .32)
    mug.data.materials.append(ceramic)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    bpy.ops.mesh.primitive_torus_add(major_radius=.29, minor_radius=.07, major_segments=64, minor_segments=20,
                                    location=(.46, 0, .56), rotation=(math.pi/2, 0, 0))
    handle = bpy.context.object
    handle.name = "Ceramic handle"
    handle.scale.z = 1.18
    handle.data.materials.append(ceramic)
    for polygon in handle.data.polygons:
        polygon.use_smooth = True
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", export_cameras=False, export_lights=False)


def render(config):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=config["model"])
    imported = list(bpy.context.scene.objects)
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        raise ValueError("The model contains no mesh geometry.")
    if sum(len(obj.data.vertices) for obj in meshes) > 2_000_000:
        raise ValueError("Model exceeds the two-million vertex limit; simplify before importing.")
    # Only imported mesh geometry is rendered; use our explicit camera/lights.
    for obj in imported:
        if obj.type in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    imported = list(bpy.context.scene.objects)
    parent = bpy.data.objects.new("DeepScene object placement", None)
    bpy.context.collection.objects.link(parent)
    for obj in imported:
        if obj.type not in {"LIGHT", "CAMERA"} and obj.parent is None:
            obj.parent = parent
    bpy.context.view_layer.update()
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    high = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    extent = max(high-low)
    if extent < 1e-6:
        raise ValueError("Model has zero-sized geometry.")
    scale = 2/extent
    centre = Vector(((low.x+high.x)/2, (low.y+high.y)/2, low.z))
    parent.matrix_world = (Matrix.Rotation(math.radians(config["rotation"]), 4, "Z")
                           @ Matrix.Scale(scale, 4) @ Matrix.Translation(-centre))
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(config["samples"])
    scene.cycles.use_denoising = True
    scene.cycles.adaptive_threshold = .025
    scene.cycles.max_bounces = int(config.get("bounces", 8))
    scene.cycles.diffuse_bounces = min(4, scene.cycles.max_bounces)
    scene.cycles.glossy_bounces = min(4, scene.cycles.max_bounces)
    scene.cycles.transmission_bounces = scene.cycles.max_bounces
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.seed = int(config.get("seed", 42))
    device_used = "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for compute in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = compute
            prefs.get_devices()
            gpu = [device for device in prefs.devices if device.type == compute]
            if gpu:
                for device in prefs.devices:
                    device.use = device.type == compute
                scene.cycles.device = "GPU"
                device_used = compute
                break
        except (TypeError, RuntimeError):
            continue
    width, height = config["size"]
    cap = int(config["max_side"])
    factor = min(1, cap/max(width, height))
    scene.render.resolution_x = max(64, round(width*factor))
    scene.render.resolution_y = max(64, round(height*factor))
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.filepath = config["output"]
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = float(config["exposure"])

    bpy.ops.object.camera_add()
    camera = bpy.context.object
    elevation = math.radians(config["camera_elevation"])
    camera.location = (0, -8*math.cos(elevation), 8*math.sin(elevation))
    point_at(camera, (0, 0, 0))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 6
    scene.camera = camera
    bpy.context.view_layer.update()
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    def bounds():
        projected = [world_to_camera_view(scene, camera, p) for p in points]
        return min(p.x for p in projected), min(p.y for p in projected), max(p.x for p in projected), max(p.y for p in projected)
    x, y, w, h = config["placement"]
    x0, y0, x1, y1 = bounds()
    camera.data.ortho_scale *= max((x1-x0)/(w*.8), (y1-y0)/(h*.74))
    bpy.context.view_layer.update()
    x0, y0, x1, y1 = bounds()
    desired = (x+w*.5, 1-(y+h*.82)+(y1-y0)*.5)
    # Measure Blender's camera shift convention; works for either aspect ratio.
    for axis, target in zip(("shift_x", "shift_y"), desired):
        i = 0 if axis == "shift_x" else 1
        values = bounds()
        centre = (values[i]+values[i+2])*.5
        before = getattr(camera.data, axis)
        setattr(camera.data, axis, before+.01)
        values = bounds()
        shifted = (values[i]+values[i+2])*.5
        setattr(camera.data, axis, before+(target-centre)*.01/(shifted-centre))
    # A Cycles shadow catcher receives ray-traced shadows on a support plane.
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.006))
    plane = bpy.context.object
    plane.name = "Estimated support surface"
    plane.is_shadow_catcher = True
    plane.data.materials.append(material("Estimated surface", config["surface_color"], .65))
    scene.world = bpy.data.worlds.new("Studio ambient")
    scene.world.use_nodes = True
    world = scene.world.node_tree.nodes.get("Background")
    world.inputs["Color"].default_value = (.82, .86, 1, 1)
    world.inputs["Strength"].default_value = .35
    bpy.ops.object.light_add(type="AREA")
    light = bpy.context.object
    azimuth = math.radians(config["light_angle"])
    light.location = (4*math.sin(azimuth), -4*math.cos(azimuth), 6)
    light.data.energy = 650
    light.data.shape = "DISK"
    light.data.size = float(config["softness"])
    light.data.color = (1, .93, .83)
    point_at(light, (0, 0, .7))
    print("DEEPSCENE_GEOMETRY_READY", flush=True)
    # Save explicitly: render.filepath interprets braces in Windows sandbox or
    # user directory names as filename templates, while save_render is literal.
    bpy.ops.render.render(write_still=False)
    bpy.data.images["Render Result"].save_render(config["output"], scene=scene)
    Path(config["metadata"]).write_text(json.dumps({
        "renderer": "Blender Cycles", "blender_version": bpy.app.version_string,
        "device": device_used, "samples": scene.cycles.samples, "max_bounces": scene.cycles.max_bounces,
        "seed": scene.cycles.seed, "quality": config.get("quality", "3d"),
        "working_size": [scene.render.resolution_x, scene.render.resolution_y],
        "mesh_objects": len(meshes), "vertices": sum(len(obj.data.vertices) for obj in meshes),
        "camera": "orthographic; manually estimated elevation", "shadow_model": "Cycles shadow catcher",
        "settings": {key: config[key] for key in ("rotation", "camera_elevation", "light_angle", "softness", "exposure")},
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--")+1:]
    if args[0] == "--create-demo":
        create_demo(args[1])
    else:
        render(json.loads(Path(args[0]).read_text(encoding="utf-8")))
