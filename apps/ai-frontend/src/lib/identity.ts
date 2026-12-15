"use client";

import { useCallback, useEffect, useState } from "react";

import { api, type Schema } from "@/lib/api/client";

export type Identity = Schema<"Identity">;
export type AuthMode = "dev" | "cloudflare" | "fixed";

export interface AuthState {
  me: Identity | null;
  authMode: AuthMode | null;
  loading: boolean;
  refresh: () => void;
}

/**
 * Trạng thái đăng nhập + chế độ xác thực của backend (`GET /api/features` và `GET /api/me`).
 */
export function useAuthState(): AuthState {
  const [me, setMe] = useState<Identity | null>(null);
  const [authMode, setAuthMode] = useState<AuthMode | null>(null);
  const [loading, setLoading] = useState(true);
  const [nonce, setNonce] = useState(0);

  const refresh = useCallback(() => {
    setLoading(true);
    setNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    let live = true;
    Promise.all([
      api.GET("/api/features").catch(() => ({ data: undefined })),
      api.GET("/api/me").catch(() => ({ data: undefined })),
    ]).then(([featRes, meRes]) => {
      if (!live) return;
      const mode = (featRes.data as { auth_mode?: AuthMode } | undefined)?.auth_mode ?? null;
      setAuthMode(mode);
      setMe(meRes.data ?? null);
      setLoading(false);
    });
    return () => {
      live = false;
    };
  }, [nonce]);

  return { me, authMode, loading, refresh };
}

/**
 * Người đang dùng app, hỏi backend (`GET /api/me`) từ trình duyệt: khi app chạy sau Cloudflare Access hoặc
 * chế độ fixed, request của trình duyệt mang JWT / cookie đăng nhập nên backend biết tài khoản và vai trò.
 * `null` khi đang hỏi hoặc chưa đăng nhập.
 * Ở chế độ dev (`mode: "dev"`) giao diện vẫn dùng công tắc vai trò (cookie), xem src/lib/role.ts.
 */
export function useIdentity(): Identity | null {
  return useAuthState().me;
}

/**
 * Được thêm tác vụ không (ADR-023): chỉ admin, vì tác vụ quyết định kịch bản và mốc so sánh của cả lab. Chế độ dev
 * (không đăng nhập) không kiểm. Chưa biết người dùng (đang tải) thì ẩn; backend vẫn là nơi chặn thật (403).
 */
export function canAddTask(me: Identity | null): boolean {
  return me ? me.mode === "dev" || !!me.admin : false;
}
