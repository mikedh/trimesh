// render the GLB that `trimesh.viewer.notebook.scene_to_html` embeds as base64
import {
  AxesHelper,
  Box3,
  Color,
  DirectionalLight,
  DoubleSide,
  GridHelper,
  LinearSRGBColorSpace,
  Material,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  Scene,
  Sphere,
  Vector3,
  WebGLRenderer,
} from "three";
import { TrackballControls } from "three/examples/jsm/controls/TrackballControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

// how far each arrow key press rotates, as [camera axis, radians]
const ARROWS: Record<string, [number, number]> = {
  ArrowLeft: [1, 0.07],
  ArrowRight: [1, -0.07],
  ArrowUp: [0, 0.07],
  ArrowDown: [0, -0.07],
};

async function main() {
  // python replaces the placeholder with the scene
  const response = await fetch("data:;base64,$B64GLTF");
  const gltf = await new GLTFLoader().parseAsync(await response.arrayBuffer(), "");

  const scene = new Scene();
  scene.background = new Color(0xffffff);
  scene.add(gltf.scene);
  const bounds = new Box3().setFromObject(gltf.scene);
  const { center, radius } = bounds.getBoundingSphere(new Sphere());
  const size = bounds.getSize(new Vector3());

  // this light follows the camera
  const light = new DirectionalLight(0xffffff, 1.75 * Math.PI);
  scene.add(light);

  // long enough to stick out of the geometry
  const axes = new AxesHelper(radius * 2);
  // the grid is drawn on XZ so rotate it to XY, just below the lowest point
  const side = 2 * Math.max(size.x, size.y);
  const grid = new GridHelper(side, 8).rotateX(Math.PI / 2);
  grid.position.set(center.x, center.y, bounds.min.z - size.z / 100);
  axes.visible = grid.visible = false;
  scene.add(axes, grid);

  const renderer = new WebGLRenderer({ antialias: true });
  // trimesh exports sRGB colors as if they were linear, so don't convert them again
  renderer.outputColorSpace = LinearSRGBColorSpace;
  renderer.setPixelRatio(window.devicePixelRatio);
  document.body.append(renderer.domElement);

  const camera = gltf.cameras[0] as PerspectiveCamera;
  const controls = new TrackballControls(camera, renderer.domElement);
  controls.rotateSpeed = 1.0;
  controls.panSpeed = 0.8;
  controls.staticMoving = true;
  // these hold-to-drag keys collide with the hotkeys
  controls.keys = ["", "", ""];
  controls.target.copy(center);

  // draw at most once per frame, and only when something changed
  let frame = 0;
  const draw = () => {
    frame ||= requestAnimationFrame(() => {
      frame = 0;
      light.position.copy(camera.position);
      renderer.render(scene, camera);
    });
  };
  const resize = () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    controls.handleResize();
    draw();
  };
  const update = () => controls.update();
  controls.addEventListener("change", draw);
  window.addEventListener("resize", resize);
  window.addEventListener("pointermove", update);
  window.addEventListener("wheel", update);
  resize();
  update();
  const start = { position: camera.position.clone(), up: camera.up.clone() };

  // the side each material was loaded with, to restore after showing both
  const sides = new Map<Material, Material["side"]>();
  scene.traverse((node) => {
    if (node instanceof Mesh) sides.set(node.material, node.material.side);
  });
  let cull = true;

  // the same letters as `trimesh.viewer.windowed.SceneViewer`
  const hotkeys: Record<string, () => void> = {
    a: () => (axes.visible = !axes.visible),
    c: () => {
      cull = !cull;
      for (const [material, side] of sides) {
        material.side = cull ? side : DoubleSide;
        material.needsUpdate = true;
      }
    },
    f: () => {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen();
    },
    g: () => (grid.visible = !grid.visible),
    w: () => {
      for (const material of sides.keys()) {
        (material as MeshStandardMaterial).wireframe = !(material as MeshStandardMaterial).wireframe;
      }
    },
    z: () => {
      camera.position.copy(start.position);
      camera.up.copy(start.up);
      controls.target.copy(center);
      update();
    },
  };

  window.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key in ARROWS) {
      const [column, angle] = ARROWS[event.key];
      const axis = new Vector3().setFromMatrixColumn(camera.matrix, column);
      camera.position.sub(controls.target).applyAxisAngle(axis, angle).add(controls.target);
      camera.up.applyAxisAngle(axis, angle);
      update();
      event.preventDefault();
    }
    hotkeys[event.key.toLowerCase()]?.();
    draw();
  });
}

main();
