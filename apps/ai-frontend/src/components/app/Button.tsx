import Link from "next/link";

import { Button as UiButton } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * Nút theo wireframe: primary (việc chính của màn), secondary, approve (Reviewer đồng ý), danger (từ chối, hủy).
 * Có `href` thì là link điều hướng; không thì là <button>.
 * Không có nút nào gửi lệnh tới robot thật (constitution I, NFR1).
 */
export type ButtonKind = "primary" | "secondary" | "approve" | "danger";

const VARIANT = { primary: "default", secondary: "outline", approve: "default", danger: "destructive" } as const;
const EXTRA: Record<ButtonKind, string> = {
  primary: "",
  secondary: "",
  approve: "bg-success text-white hover:bg-success/85",
  danger: "",
};

type LinkProps = { kind?: ButtonKind; href: string; children: React.ReactNode; className?: string };
type NativeProps = { kind?: ButtonKind } & React.ButtonHTMLAttributes<HTMLButtonElement>;

export function Button(props: LinkProps | NativeProps) {
  if ("href" in props) {
    const kind = props.kind ?? "secondary";
    return (
      <UiButton asChild size="lg" variant={VARIANT[kind]} className={cn("px-3.5", EXTRA[kind], props.className)}>
        <Link href={props.href}>{props.children}</Link>
      </UiButton>
    );
  }
  const { kind = "secondary", type = "button", className, ...rest } = props;
  return (
    <UiButton type={type} size="lg" variant={VARIANT[kind]} className={cn("px-3.5", EXTRA[kind], className)} {...rest} />
  );
}
