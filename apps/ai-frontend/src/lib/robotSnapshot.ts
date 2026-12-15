/**
 * Ảnh chụp mô hình 3D của robot cho thẻ robot, khi robot chưa có ảnh riêng (`preview.*` trong thư mục robot).
 *
 * Trình duyệt đầu tiên cần ảnh dựng URDF một lần ngoài màn hình (cùng cách nạp, ánh sáng, góc nhìn và góc khớp ban đầu với
 * trình xem 3D ở trang robot), nền trong suốt để hợp cả giao diện sáng / tối, rồi gửi PNG lên `PUT /api/robots/{id}/snapshot`.
 * Backend lưu lại, nên người sau chỉ tải ảnh, GPU không dựng lại (ảnh gắn với file URDF: URDF đổi thì dựng lại).
 * Mỗi lần chỉ dựng một robot (hàng đợi), và mỗi robot chỉ dựng một lần trong một trang.
 */

const W = 640;
const H = 480;
const MESH_WAIT_MS = 20000;

let queue: Promise<unknown> = Promise.resolve();
const inflight = new Map<string, Promise<string | null>>();

/** URL ảnh (object URL) sau khi dựng và gửi lên; null khi không dựng được (không có WebGL, URDF / mesh lỗi). */
export function ensureRobotSnapshot(robotId: string, urdfPath: string): Promise<string | null> {
  let p = inflight.get(robotId);
  if (!p) {
    p = queue.then(() => renderAndUpload(robotId, urdfPath)).catch(() => null);
    queue = p;
    inflight.set(robotId, p);
  }
  return p;
}

async function renderAndUpload(robotId: string, urdfPath: string): Promise<string | null> {
  const blob = await render(robotId, urdfPath);
  if (!blob) return null;
  // Lưu không được (máy chưa cấu hình chỗ lưu, mất mạng) thì vẫn hiện ảnh vừa dựng; lần sau dựng lại.
  await fetch(`/api/robots/${encodeURIComponent(robotId)}/snapshot`, {
    method: "PUT",
    headers: { "Content-Type": "image/png" },
    body: blob,
  }).catch(() => undefined);
  return URL.createObjectURL(blob);
}

async function render(robotId: string, urdfPath: string): Promise<Blob | null> {
  const THREE = await import("three");
  const { default: URDFLoader } = await import("urdf-loader");

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  let renderer: InstanceType<typeof THREE.WebGLRenderer>;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  } catch {
    return null;
  }
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x2a3442, 2.4));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(3, -4, 6);
  scene.add(sun);
  const camera = new THREE.PerspectiveCamera(35, W / H, 0.01, 2000);
  camera.up.set(0, 0, 1);

  const base = `/api/robots/${encodeURIComponent(robotId)}/design/files/`;
  const urdfUrl = base + urdfPath.split("/").map(encodeURIComponent).join("/");
  const manager = new THREE.LoadingManager();
  let started = false;
  manager.onStart = () => {
    started = true;
  };
  const meshesDone = new Promise<void>((resolve) => {
    manager.onLoad = () => resolve();
  });
  const loader = new URDFLoader(manager);
  loader.workingPath = urdfUrl.slice(0, urdfUrl.lastIndexOf("/") + 1);
  // package://<gói>/... như trình xem 3D: thư mục <gói> trên đường dẫn của file URDF, không thấy thì ngay ở thư mục robot.
  const segs = urdfPath.split("/");
  loader.packages = (pkg: string) => {
    const i = segs.lastIndexOf(pkg);
    const dir = i >= 0 ? segs.slice(0, i + 1) : [pkg];
    return base + dir.map(encodeURIComponent).join("/");
  };

  try {
    const res = await fetch(urdfUrl);
    if (!res.ok) return null;
    const robot = loader.parse(await res.text());
    // Góc ban đầu như trình xem: 0 nếu trong giới hạn, không thì mép gần 0 nhất.
    for (const [name, joint] of Object.entries(robot.joints)) {
      const { lower, upper } = joint.limit ?? {};
      if (joint.jointType === "revolute" || joint.jointType === "prismatic") {
        const lo = Number.isFinite(lower) ? Number(lower) : 0;
        const hi = Number.isFinite(upper) ? Number(upper) : 0;
        robot.setJointValue(name, Math.min(Math.max(0, lo), hi));
      }
    }
    scene.add(robot);
    await new Promise((r) => setTimeout(r, 0));
    if (started) await Promise.race([meshesDone, new Promise((r) => setTimeout(r, MESH_WAIT_MS))]);

    robot.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(robot);
    if (box.isEmpty()) return null;
    const size = box.getSize(new THREE.Vector3()).length() || 1;
    const center = box.getCenter(new THREE.Vector3());
    camera.position.copy(center).add(new THREE.Vector3(size * 0.9, -size * 1.3, size * 0.6));
    camera.near = Math.max(size / 1000, 0.001);
    camera.far = size * 100 + 100;
    camera.lookAt(center);
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
    return await new Promise<Blob | null>((resolve) => canvas.toBlob((b) => resolve(b), "image/png"));
  } catch {
    return null;
  } finally {
    scene.traverse((o) => {
      const mesh = o as { geometry?: { dispose?: () => void }; material?: unknown };
      mesh.geometry?.dispose?.();
      const mats = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
      for (const m of mats) (m as { dispose?: () => void }).dispose?.();
    });
    renderer.dispose();
    renderer.forceContextLoss();
  }
}
