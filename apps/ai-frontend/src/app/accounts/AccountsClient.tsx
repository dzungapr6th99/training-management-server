"use client";

import { RefreshCw, Shield, UserCheck } from "lucide-react";
import { useCallback, useState } from "react";

import { Notice, Tag } from "@/components/app";
import { formatDateTime } from "@/lib/format";

export type AccountSummary = {
  email: string;
  role: "engineer" | "reviewer";
  admin: boolean;
  created_at: string;
  last_login_at?: string | null;
};

export function AccountsClient({
  initialAccounts,
  isAdmin,
}: {
  initialAccounts: AccountSummary[];
  isAdmin: boolean;
}) {
  const [accounts, setAccounts] = useState<AccountSummary[]>(initialAccounts);
  const [busyEmail, setBusyEmail] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const reload = useCallback(async () => {
    setRefreshing(true);
    setErr(null);
    try {
      const res = await fetch("/api/auth/accounts", { cache: "no-store", credentials: "include" });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.detail || `HTTP ${res.status}`);
      }
      setAccounts((await res.json()) as AccountSummary[]);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Không tải được danh sách tài khoản");
    } finally {
      setRefreshing(false);
    }
  }, []);

  async function updateRole(email: string, role: "engineer" | "reviewer", admin: boolean) {
    setBusyEmail(email);
    setErr(null);
    try {
      const res = await fetch(`/api/auth/accounts/${encodeURIComponent(email)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ role, admin }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok) throw new Error(data?.detail || `HTTP ${res.status}`);
      setAccounts((prev) => prev.map((a) => (a.email === email ? (data as AccountSummary) : a)));
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Không cập nhật được phân quyền");
    } finally {
      setBusyEmail(null);
    }
  }

  if (!isAdmin) {
    return (
      <Notice tone="warn">
        Chỉ tài khoản <strong>Admin</strong> mới xem và phân quyền được cho các tài khoản đăng nhập bằng email.
      </Notice>
    );
  }

  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="m-0 text-sm text-muted-foreground">
          Tài khoản đăng nhập bằng Email OTP mặc định có vai trò <strong>Kỹ sư</strong>. Admin có thể nâng lên{" "}
          <strong>Người duyệt</strong> hoặc <strong>Admin</strong> ngay tại đây.
        </p>
        <button
          type="button"
          onClick={() => void reload()}
          disabled={refreshing}
          className="inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs text-muted-foreground hover:bg-accent hover:text-foreground disabled:opacity-50"
        >
          <RefreshCw className={`size-3.5 ${refreshing ? "animate-spin" : ""}`} />
          Làm mới
        </button>
      </div>

      {err ? <Notice tone="error">{err}</Notice> : null}

      {accounts.length === 0 ? (
        <Notice>Chưa có tài khoản email nào đăng nhập qua OTP.</Notice>
      ) : (
        <div className="overflow-x-auto rounded-xl border bg-card">
          <table className="w-full text-left text-sm">
            <thead className="border-b bg-muted/40 text-xs text-muted-foreground">
              <tr>
                <th className="px-4 py-2.5 font-medium">Email</th>
                <th className="px-4 py-2.5 font-medium">Quyền hiện tại</th>
                <th className="px-4 py-2.5 font-medium">Phân quyền</th>
                <th className="px-4 py-2.5 font-medium">Đăng nhập gần nhất</th>
              </tr>
            </thead>
            <tbody className="divide-y">
              {accounts.map((acc) => {
                const saving = busyEmail === acc.email;
                const value = acc.admin ? "admin" : acc.role;
                return (
                  <tr key={acc.email} className="hover:bg-muted/20">
                    <td className="px-4 py-3 font-mono text-xs">{acc.email}</td>
                    <td className="px-4 py-3">
                      {acc.admin ? (
                        <Tag tone="review">
                          <Shield className="mr-1 inline size-3" />
                          Admin
                        </Tag>
                      ) : acc.role === "reviewer" ? (
                        <Tag tone="info">
                          <UserCheck className="mr-1 inline size-3" />
                          Người duyệt
                        </Tag>
                      ) : (
                        <Tag tone="neutral">Kỹ sư</Tag>
                      )}
                    </td>
                    <td className="px-4 py-3">
                      <select
                        aria-label={`Phân quyền cho ${acc.email}`}
                        disabled={saving}
                        value={value}
                        onChange={(e) => {
                          const v = e.target.value;
                          if (v === "admin") void updateRole(acc.email, "reviewer", true);
                          else if (v === "reviewer") void updateRole(acc.email, "reviewer", false);
                          else void updateRole(acc.email, "engineer", false);
                        }}
                        className="h-8 rounded-md border bg-background px-2.5 text-xs disabled:opacity-50"
                      >
                        <option value="engineer">Kỹ sư</option>
                        <option value="reviewer">Người duyệt</option>
                        <option value="admin">Admin</option>
                      </select>
                    </td>
                    <td className="px-4 py-3 text-xs text-muted-foreground">
                      {acc.last_login_at ? formatDateTime(acc.last_login_at) : formatDateTime(acc.created_at)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
