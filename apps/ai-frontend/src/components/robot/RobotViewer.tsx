"use client";

import { Box, Grid3X3, RotateCcw, Search, SlidersHorizontal, Undo2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import URDFLoader, { type URDFRobot } from "urdf-loader";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * Xem thiết kế robot từ URDF (three.js + urdf-loader, cùng cách với trình xem của app Robot), kèm thanh trượt cho từng khớp
 * trong giới hạn URDF. Chỉ xem: không gửi gì tới robot. File URDF / mesh lấy qua `/api/robots/{id}/design/files/...`.
 */

export type ViewerJoint = { name: string; lower: number | null; upper: number | null };

const deg = (rad: number) => (rad * 180) / Math.PI;

/** Góc ban đầu của thanh trượt: 0 nếu nằm trong giới hạn, không thì mép gần 0 nhất (vd J1 phải có dải [-6,14; -0,14]). */
const start = (j: ViewerJoint) => Math.min(Math.max(0, j.lower ?? 0), j.upper ?? 0);

/** Nhóm khớp theo tiền tố tên (left_yellowarm_…, right_…) để danh sách thanh trượt dễ đọc. */
function groupOf(name: string): string {
  const side = name.startsWith("left") ? "Trái" : name.startsWith("right") ? "Phải" : "Khác";
  const part = /arm/.test(name) ? "cánh tay" : "bàn tay";
  return side === "Khác" ? "Khác" : `${side} · ${part}`;
}

export function RobotViewer({ robotId, urdfPath, joints }: { robotId: string; urdfPath: string; joints: ViewerJoint[] }) {
  const host = useRef<HTMLDivElement>(null);
  const robotRef = useRef<URDFRobot | null>(null);
  const resetView = useRef<() => void>(() => {});
  const [values, setValues] = useState<Record<string, number>>({});
  const [collision, setCollision] = useState(false);
  const [grid, setGrid] = useState(true);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [showJoints, setShowJoints] = useState(false);
  const options = useRef({ collision, grid });
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const jointsRef = useRef(joints);

  useEffect(() => {
    options.current = { collision, grid };
    const robot = robotRef.current;
    if (robot) {
      robot.traverse((o) => {
        if ((o as { isURDFCollider?: boolean }).isURDFCollider) o.visible = collision;
        if ((o as { isURDFVisual?: boolean }).isURDFVisual) o.visible = !collision;
      });
    }
    if (gridRef.current) gridRef.current.visible = grid;
  }, [collision, grid]);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let disposed = false;
    let frame = 0;
    const base = `/api/robots/${encodeURIComponent(robotId)}/design/files/`;
    const urdfUrl = base + urdfPath.split("/").map(encodeURIComponent).join("/");

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#10151c");
    const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 2000);
    camera.up.set(0, 0, 1);
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setStatus("error");
      setError("Trình duyệt không bật được WebGL: bật tăng tốc phần cứng để xem robot.");
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.appendChild(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    scene.add(new THREE.HemisphereLight(0xdde8ff, 0x2a3442, 2.4));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(3, -4, 6);
    scene.add(sun);
    const floor = new THREE.GridHelper(4, 40, 0x3b4b5e, 0x222c38);
    floor.rotation.x = Math.PI / 2;
    floor.visible = options.current.grid;
    gridRef.current = floor;
    scene.add(floor);
    scene.add(new THREE.AxesHelper(0.25));

    const manager = new THREE.LoadingManager();
    manager.onError = (url) => {
      if (!disposed) setError(`Không tải được mesh: ${decodeURIComponent(url.split("/").pop() ?? url)}`);
    };
    const loader = new URDFLoader(manager);
    loader.parseCollision = true;
    loader.workingPath = urdfUrl.slice(0, urdfUrl.lastIndexOf("/") + 1);
    // package://<gói>/... → thư mục <gói> nằm trên đường dẫn của file URDF (vd urdf_usd/<gói>/robots/x.urdf);
    // không thấy thì coi <gói> nằm ngay ở thư mục robot.
    const segs = urdfPath.split("/");
    loader.packages = (pkg: string) => {
      const i = segs.lastIndexOf(pkg);
      const dir = i >= 0 ? segs.slice(0, i + 1) : [pkg];
      return base + dir.map(encodeURIComponent).join("/");
    };

    resetView.current = () => {
      const robot = robotRef.current;
      if (!robot) return;
      robot.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(robot);
      const size = box.getSize(new THREE.Vector3()).length() || 1;
      const center = box.isEmpty() ? new THREE.Vector3(0, 0, 0.5) : box.getCenter(new THREE.Vector3());
      controls.target.copy(center);
      camera.position.copy(center).add(new THREE.Vector3(size * 0.9, -size * 1.3, size * 0.6));
      camera.near = Math.max(size / 1000, 0.001);
      camera.far = size * 100 + 100;
      camera.updateProjectionMatrix();
      controls.update();
    };

    fetch(urdfUrl)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.text();
      })
      .then((xml) => {
        if (disposed) return;
        const robot = loader.parse(xml);
        robot.traverse((o) => {
          if ((o as { isURDFCollider?: boolean }).isURDFCollider) o.visible = options.current.collision;
        });
        // Đặt mô hình đúng góc ban đầu của thanh trượt, để hình và số khớp nhau ngay khi mở.
        jointsRef.current.forEach((j) => robot.setJointValue(j.name, start(j)));
        robotRef.current = robot;
        scene.add(robot);
        manager.onLoad = () => {
          if (!disposed) {
            resetView.current();
            setStatus("ready");
          }
        };
        resetView.current();
      })
      .catch((e: unknown) => {
        if (disposed) return;
        setStatus("error");
        setError(`Không tải được URDF: ${e instanceof Error ? e.message : String(e)}`);
      });

    const resize = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    resize();
    const tick = () => {
      frame = requestAnimationFrame(tick);
      controls.update();
      renderer.render(scene, camera);
    };
    tick();

    return () => {
      disposed = true;
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      scene.traverse((child) => {
        const mesh = child as THREE.Mesh;
        mesh.geometry?.dispose();
        const mats = mesh.material ? (Array.isArray(mesh.material) ? mesh.material : [mesh.material]) : [];
        mats.forEach((m) => m.dispose());
      });
      renderer.dispose();
      renderer.domElement.remove();
      robotRef.current = null;
    };
  }, [robotId, urdfPath]);

  const setJoint = (name: string, value: number) => {
    robotRef.current?.setJointValue(name, value);
    setValues((v) => ({ ...v, [name]: value }));
  };

  const resetJoints = () => {
    joints.forEach((j) => robotRef.current?.setJointValue(j.name, start(j)));
    setValues({});
  };

  const groups = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const map = new Map<string, ViewerJoint[]>();
    joints
      .filter((j) => j.lower !== null && j.upper !== null && (!q || j.name.toLowerCase().includes(q)))
      .forEach((j) => map.set(groupOf(j.name), [...(map.get(groupOf(j.name)) ?? []), j]));
    return [...map.entries()];
  }, [joints, filter]);

  return (
    <div className={cn("grid overflow-hidden rounded-xl border bg-card", showJoints && "lg:grid-cols-[minmax(0,1fr)_18rem]")}>
      <div className="relative min-h-[26rem] overflow-hidden bg-[#10151c]">
        <div ref={host} className="absolute inset-0 [&>canvas]:size-full" aria-label="Mô hình 3D của robot" role="img" />
        <div className="absolute top-3 left-3 flex flex-wrap gap-1.5">
          <ToggleChip active={!collision} onClick={() => setCollision(false)}>
            <Box className="size-3.5" aria-hidden /> Hình hiển thị
          </ToggleChip>
          <ToggleChip active={collision} onClick={() => setCollision(true)}>
            <Box className="size-3.5" aria-hidden /> Hình va chạm
          </ToggleChip>
          <ToggleChip active={grid} onClick={() => setGrid((g) => !g)}>
            <Grid3X3 className="size-3.5" aria-hidden /> Lưới
          </ToggleChip>
          <ToggleChip active={false} onClick={() => resetView.current()}>
            <RotateCcw className="size-3.5" aria-hidden /> Góc nhìn
          </ToggleChip>
          <ToggleChip active={showJoints} onClick={() => setShowJoints((v) => !v)}>
            <SlidersHorizontal className="size-3.5" aria-hidden /> Thử khớp
          </ToggleChip>
        </div>
        {status !== "ready" || error ? (
          <div className="absolute inset-x-3 bottom-3 rounded-lg bg-black/60 px-3 py-2 text-xs text-white">
            {error || "Đang tải URDF và mesh…"}
          </div>
        ) : (
          <div className="absolute right-3 bottom-3 text-xs text-white/50 max-sm:hidden">Kéo để xoay · cuộn để phóng to</div>
        )}
      </div>

      {showJoints ? (
      <div className="flex max-h-[32rem] min-h-0 flex-col border-t lg:border-t-0 lg:border-l">
        <div className="flex items-center gap-2 border-b p-3">
          <div className="relative flex-1">
            <Search className="absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <input
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Tìm khớp"
              aria-label="Tìm khớp"
              className="h-8 w-full rounded-md border border-input bg-background pr-2 pl-8 text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/30"
            />
          </div>
          <Button variant="outline" size="sm" onClick={resetJoints} title="Đưa mọi khớp về 0 (hoặc mép giới hạn gần 0 nhất)">
            <Undo2 aria-hidden /> Về 0
          </Button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-3">
          {groups.length === 0 ? <p className="text-sm text-muted-foreground">Không có khớp nào khớp.</p> : null}
          {groups.map(([group, list]) => (
            <div key={group} className="mb-4 last:mb-0">
              <div className="mb-2 text-xs font-medium tracking-wide text-muted-foreground uppercase">
                {group} ({list.length})
              </div>
              <div className="grid gap-3">
                {list.map((j) => {
                  const lo = j.lower as number;
                  const hi = j.upper as number;
                  const v = values[j.name] ?? start(j);
                  return (
                    <label key={j.name} className="grid gap-1">
                      <span className="flex justify-between gap-2 text-xs">
                        <span className="truncate font-mono" title={j.name}>
                          {j.name}
                        </span>
                        <span className="shrink-0 font-mono text-muted-foreground tabular-nums">{deg(v).toFixed(0)}°</span>
                      </span>
                      <input
                        type="range"
                        min={lo}
                        max={hi}
                        step={(hi - lo) / 200 || 0.01}
                        value={v}
                        onChange={(e) => setJoint(j.name, Number(e.target.value))}
                        className="w-full accent-[var(--primary)]"
                      />
                    </label>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
        <p className="border-t p-3 text-xs text-muted-foreground">Thanh trượt đi trong giới hạn URDF.</p>
      </div>
      ) : null}
    </div>
  );
}

function ToggleChip({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-medium backdrop-blur transition-colors",
        active ? "bg-white/90 text-slate-900" : "bg-black/45 text-white/85 hover:bg-black/60",
      )}
    >
      {children}
    </button>
  );
}
