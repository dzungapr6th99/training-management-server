"use client";

import { useState } from "react";

import type { components } from "@/lib/api/schema";

type Body = components["schemas"]["Shop2BenchJobRequest"];
type Criterion = NonNullable<Body["main_criteria"]>[number];
type Role = "main" | "extra" | "off";
type Values = { capture: NonNullable<Body["capture"]>; roles: Record<Criterion, Role> };

const CRITERIA: { code: Criterion; name: string; fails: string }[] = [
  { code: "item", name: "Đúng món", fails: "nhấc lên món khác" },
  { code: "grasp", name: "Gắp được ngay lần đầu", fails: "gắp trượt, làm đổ món khi gắp" },
  { code: "hold", name: "Không làm rơi", fails: "tuột hoặc rơi khi đang mang" },
  { code: "neighbors", name: "Không xê dịch món khác", fails: "đẩy món khác quá 2 cm hoặc làm đổ" },
  { code: "place", name: "Đặt đứng trên quầy", fails: "đặt nghiêng quá 20°, đổ, rơi khỏi quầy" },
  { code: "finish", name: "Giao xong trong thời gian", fails: "không chạm tới món, đứng yên, hết giờ" },
];

export function useEvalOptions() {
  const [value, set] = useState<Values>({
    capture: "head",
    roles: { item: "main", grasp: "main", hold: "main", neighbors: "main", place: "main", finish: "main" },
  });
  const of = (role: Role) => CRITERIA.map((c) => c.code).filter((c) => value.roles[c] === role);
  return {
    value,
    set,
    /** Câu báo lỗi khi chưa chọn tiêu chí chính nào. */
    problem: of("main").length ? "" : "Chọn ít nhất một tiêu chí chính.",
    body: { capture: value.capture, main_criteria: of("main"), extra_criteria: of("extra") },
  };
}

/** Tick tiêu chí cần chấm, trong đó cái nào là chính; và cách quay ca lỗi. */
export function EvalOptions({
  value,
  onChange,
  disabled = false,
}: {
  value: Values;
  onChange: (v: Values) => void;
  disabled?: boolean;
}) {
  const setRole = (code: Criterion, role: Role) => onChange({ ...value, roles: { ...value.roles, [code]: role } });
  return (
    <fieldset className="grid gap-2 text-sm" disabled={disabled}>
      <legend className="mb-1">Tiêu chí chấm</legend>
      <p className="text-muted-foreground">
        {disabled
          ? "Cổng 2 luôn chấm đủ mọi tiêu chí và quay lỗi bằng camera đầu."
          : "Hỏng tiêu chí chính: cảnh không đạt và dừng ngay. Hỏng tiêu chí còn lại: ghi lỗi, cảnh chạy tiếp và vẫn có thể đạt."}
      </p>
      {disabled ? null : (
        <>
          <div className="overflow-x-auto">
            <table className="text-left">
              <thead>
                <tr>
                  <th className="pr-4">Chấm</th>
                  <th className="pr-4">Chính</th>
                  <th className="pr-4">Tiêu chí</th>
                  <th>Hỏng khi</th>
                </tr>
              </thead>
              <tbody>
                {CRITERIA.map((c) => {
                  const role = value.roles[c.code];
                  return (
                    <tr key={c.code} className="border-t">
                      <td className="py-1">
                        <input
                          type="checkbox"
                          aria-label={`Chấm: ${c.name}`}
                          checked={role !== "off"}
                          onChange={(e) => setRole(c.code, e.target.checked ? "extra" : "off")}
                        />
                      </td>
                      <td>
                        <input
                          type="checkbox"
                          aria-label={`Tiêu chí chính: ${c.name}`}
                          checked={role === "main"}
                          onChange={(e) => setRole(c.code, e.target.checked ? "main" : "extra")}
                        />
                      </td>
                      <td className="pr-4">{c.name}</td>
                      <td className="text-muted-foreground">{c.fails}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <label className="grid max-w-md gap-1">
            Quay ca lỗi (từ đầu đến 5 giây sau lỗi)
            <select
              className="rounded border bg-background p-2"
              value={value.capture}
              onChange={(e) => onChange({ ...value, capture: e.target.value as Values["capture"] })}
            >
              <option value="head">Camera đầu</option>
              <option value="head,outside">Camera đầu và camera ngoài (tốn thêm VRAM)</option>
              <option value="off">Không quay (không vào Quản lý eval)</option>
            </select>
          </label>
          <p className="text-xs text-muted-foreground">
            Chạy lại một lượt cũ khi bật quay: chỉ các ca lỗi chưa có video được chạy lại để quay, tỉ lệ đạt cũ giữ
            nguyên.
          </p>
        </>
      )}
    </fieldset>
  );
}
