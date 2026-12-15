import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { cookies } from "next/headers";

import { CopilotProvider } from "@/components/CopilotProvider";
import { QueueDock } from "@/components/QueueDock";
import { AppShell } from "@/components/shell/AppShell";
import { TooltipProvider } from "@/components/ui/tooltip";
import { NAV_WIDE_COOKIE } from "@/lib/nav";
import { parseRole, ROLE_COOKIE } from "@/lib/role";
import { cn } from "@/lib/utils";

import "./globals.css";

// Inter cho chữ của toàn web, JetBrains Mono cho mã checkpoint và số; cả hai có bộ chữ tiếng Việt.
const sans = Inter({
  subsets: ["latin", "vietnamese"],
  variable: "--font-sans",
});
const code = JetBrains_Mono({
  subsets: ["latin", "vietnamese"],
  weight: ["400", "500", "600"],
  variable: "--font-code",
});

export const metadata: Metadata = {
  title: "GraspTransfer · Training",
  description: "Huấn luyện policy gắp vật, chuỗi kiểm tra trước khi thử thật",
};

export default async function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  const store = await cookies();
  const role = parseRole(store.get(ROLE_COOKIE)?.value);
  return (
    <html lang="vi" className={cn("font-sans", sans.variable, code.variable)} suppressHydrationWarning>
      <body>
          <TooltipProvider delayDuration={200}>
            <CopilotProvider>
              <AppShell role={role} initialWide={false}>
                <main className="mx-auto w-full max-w-7xl min-w-0 px-4 py-6 pb-20 md:px-8 md:py-8 md:pb-20">{children}</main>
                <QueueDock />
              </AppShell>
            </CopilotProvider>
          </TooltipProvider>
      </body>
    </html>
  );
}
