/**
 * Vai trò khi chưa có đăng nhập (nhóm chốt 15/11: đăng nhập để sau; roadmap D4).
 *
 * Hai vai trò theo PRD FR7: Engineer, Reviewer. Lưu ở cookie `role` để Server Component đọc được.
 * Đây KHÔNG phải bảo mật: chỉ thay cho đăng nhập ở MVP. Chặn ghi quyết định ở backend theo D4.
 */
export const ROLES = ["engineer", "reviewer"] as const;
export type Role = (typeof ROLES)[number];

export const ROLE_COOKIE = "role";
export const DEFAULT_ROLE: Role = "engineer";

export const ROLE_LABEL: Record<Role, string> = {
  engineer: "Kỹ sư",
  reviewer: "Người duyệt",
};

export function parseRole(value: string | undefined | null): Role {
  return (ROLES as readonly string[]).includes(value ?? "") ? (value as Role) : DEFAULT_ROLE;
}
