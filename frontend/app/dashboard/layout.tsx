"use client";

import { useEffect, useState } from "react";
import { useRouter, usePathname } from "next/navigation";
import Link from "next/link";
import { MotionConfig, motion } from "framer-motion";
import {
  LayoutDashboard,
  FolderKanban,
  FileBarChart2,
  Cpu,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
  LogOut,
  LogIn,
  Sparkles,
} from "lucide-react";
import { getUser, clearToken } from "@/lib/api";
import NeuralBackdrop from "@/components/NeuralBackdrop";
import BrandMark from "@/components/BrandMark";

const navItems = [
  { href: "/dashboard", label: "Dashboard", Icon: LayoutDashboard },
  { href: "/dashboard/datasets", label: "Datasets", Icon: FolderKanban },
  { href: "/dashboard/reports", label: "Reports", Icon: FileBarChart2 },
  { href: "/dashboard/models", label: "Models", Icon: Cpu },
  { href: "/dashboard/settings", label: "Settings", Icon: Settings },
];

export default function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const [user, setUser] = useState<any>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  useEffect(() => {
    setUser(getUser());
  }, []);

  const handleLogout = () => {
    clearToken();
    setUser(null);
    router.replace("/login");
  };

  const displayName = user?.name || "Guest User";
  const displayEmail = user?.email || "Browsing without login";

  return (
    <MotionConfig reducedMotion="user">
      <div className="relative min-h-screen flex bg-grid-pattern">
        <NeuralBackdrop />

        <aside
          style={{ width: sidebarOpen ? 260 : 76 }}
          className="fixed top-0 left-0 bottom-0 z-40 flex flex-col border-r border-indigo-500/15 bg-[#090c1c] transition-[width] duration-150 ease-out"
        >
          <div className="flex items-center justify-between px-4 py-5 border-b border-indigo-500/15">
            <Link href="/dashboard" className="flex items-center gap-3 min-w-0">
              <BrandMark size={34} />
              {sidebarOpen && (
                <div className="flex flex-col min-w-0">
                  <span className="gradient-text font-extrabold text-base tracking-tight leading-none">
                    AI MADAC
                  </span>
                  <span className="text-[10px] font-medium text-slate-400 tracking-wider uppercase mt-1 flex items-center gap-1">
                    <Sparkles className="w-2.5 h-2.5 text-cyan-400" aria-hidden="true" />
                    Gemini Copilot
                  </span>
                </div>
              )}
            </Link>
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              aria-label={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/5 transition-colors cursor-pointer"
            >
              {sidebarOpen ? (
                <PanelLeftClose className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
              ) : (
                <PanelLeftOpen className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
              )}
            </button>
          </div>

          <nav className="flex-1 px-3 py-4 flex flex-col gap-1">
            {navItems.map((item) => {
              const Icon = item.Icon;
              const isActive =
                pathname === item.href ||
                (item.href !== "/dashboard" && pathname.startsWith(item.href));

              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`relative flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-colors ${
                    isActive ? "text-white" : "text-slate-400 hover:text-slate-100"
                  }`}
                >
                  {isActive && (
                    <motion.div
                      layoutId="sidebar-active-pill"
                      transition={{ type: "spring", stiffness: 450, damping: 32 }}
                      className="absolute inset-0 rounded-xl bg-gradient-to-r from-indigo-500/25 via-blue-500/15 to-cyan-500/10 border border-indigo-400/30 shadow-[0_0_20px_rgba(99,102,241,0.18)]"
                    />
                  )}
                  <Icon
                    className={`w-[18px] h-[18px] shrink-0 relative z-10 ${
                      isActive ? "text-cyan-300" : "text-slate-400"
                    }`}
                    strokeWidth={1.8}
                    aria-hidden="true"
                  />
                  {sidebarOpen && <span className="relative z-10 truncate">{item.label}</span>}
                </Link>
              );
            })}
          </nav>

          <div className="p-3 border-t border-indigo-500/15 flex flex-col gap-2.5">
            <div className="flex items-center gap-2.5 px-1">
              <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-400 flex items-center justify-center font-bold text-sm text-white shrink-0 shadow-md">
                {displayName.charAt(0).toUpperCase()}
              </div>
              {sidebarOpen && (
                <div className="flex flex-col min-w-0">
                  <span className="text-xs font-semibold text-slate-100 truncate">{displayName}</span>
                  <span className="text-[11px] text-slate-400 truncate">{displayEmail}</span>
                </div>
              )}
            </div>

            {user ? (
              <motion.button
                type="button"
                whileTap={{ scale: 0.97 }}
                onClick={handleLogout}
                aria-label="Logout"
                className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl border border-rose-500/25 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20 text-xs font-semibold transition-colors cursor-pointer"
              >
                <LogOut className="w-3.5 h-3.5" aria-hidden="true" />
                {sidebarOpen && <span>Logout</span>}
              </motion.button>
            ) : (
              <Link
                href="/login"
                aria-label="Sign in"
                className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl border border-indigo-500/30 bg-indigo-500/15 text-indigo-200 hover:bg-indigo-500/25 text-xs font-semibold transition-colors"
              >
                <LogIn className="w-3.5 h-3.5" aria-hidden="true" />
                {sidebarOpen && <span>Sign In</span>}
              </Link>
            )}
          </div>
        </aside>

        <main
          style={{ marginLeft: sidebarOpen ? 260 : 76 }}
          className="relative z-10 flex-1 min-h-screen px-6 py-7 lg:px-10 lg:py-8 min-w-0 transition-[margin-left] duration-150 ease-out"
        >
          {children}
        </main>
      </div>
    </MotionConfig>
  );
}
